"""L1 控制器（LIBERO）：把目标位姿 / 夹爪开合翻译成 robosuite OSC 增量动作。

与 ``skills/controller.SkillController`` 提供同一套方法签名，使
``skills/pick_place.PickPlaceSkill`` 无需修改即可运行：

    move_to_pose / set_gripper / tcp_pose / go_home / wait / hold
    tick / run_for / reset / gripper.value / spec / sim

底层差异（实测自 robosuite 1.4.1 OSC_POSE）：

- 控制频率 20Hz（每步 50ms），动作 7 维 = [Δx,Δy,Δz,Δrx,Δry,Δrz,夹爪]；
- 位置动作按 ``output_max=0.05m/步`` 缩放，实际每步约走指令的 20%；
- 旋转很慢（满幅约 0.005 rad/步），所以默认姿态保持 top-down、避免大角度旋转；
- 夹爪动作 **+1=闭合、-1=张开**（与直觉相反，已在映射里处理）；
- obs 里的 ``robot0_eef_quat`` 与世界系不一致，朝向一律取
  ``controller.ee_ori_mat``（世界系）。
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..skills.controller import Interrupted
from ..skills.ik import quat_to_mat, top_down_quat
from .backend import LiberoBackend

# robosuite OSC_POSE 的输出上限（每步）
POS_DELTA_MAX = 0.05  # m
ROT_DELTA_MAX = 0.5  # rad
# Panda 夹爪全开时的 qpos
GRIPPER_OPEN_QPOS = 0.04


def _rot_error(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
    """世界系旋转向量误差（轴角），与 SkillController 同定义。"""
    R_err = R_tgt @ R_cur.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R_err).flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class _Gripper:
    """夹爪状态：value=实测开度(0..255)，goal=目标开度。"""

    def __init__(self) -> None:
        self.value = 0.0
        self.goal = 255.0

    def set_goal(self, v: float) -> None:
        self.goal = float(min(max(v, 0.0), 255.0))

    def step(self) -> float:
        """返回本步该发送的夹爪动作：-1 张开 / +1 闭合 / 0 保持。"""
        if self.goal > self.value + 2.0:
            return -1.0
        if self.goal < self.value - 2.0:
            return 1.0
        return 0.0

    def converged(self, tol: float = 1e-2) -> bool:
        return abs(self.value - self.goal) <= tol * 255.0

    def sync(self, qpos) -> None:
        """用实测 qpos 更新开度（0=全闭，0.04=全开）。"""
        q = float(np.mean(np.abs(np.asarray(qpos, dtype=float))))
        self.value = 255.0 * min(max(q / GRIPPER_OPEN_QPOS, 0.0), 1.0)


class LiberoController:
    """LIBERO 上的 L1 控制器（与 SkillController 同接口）。"""

    def __init__(
        self,
        backend: LiberoBackend,
        *,
        on_tick=None,
        rot_gain: float = 1.0,
    ):
        self.backend = backend
        self.sim = backend  # 技能层通过 c.sim.get_body_pos(...) 取真值
        self.on_tick = on_tick
        self.rot_gain = float(rot_gain)
        self.dt = 1.0 / backend.control_freq
        self.ticks = 0
        self.cancel_event = None  # 任意带 is_set() 的对象
        self.realtime = False
        self.idle_active = False
        self.gripper = _Gripper()
        # 调用方（技能层）的“正下”基准姿态
        self._R_canon = quat_to_mat(top_down_quat(0.0))
        self._R0: np.ndarray | None = None  # 后端初始姿态（reset 后捕获）
        self._home_pos: np.ndarray | None = None
        self.sync()

    # ---- 状态同步 -------------------------------------------------
    @property
    def spec(self):
        """场景规格（跟随 backend 重建）。"""
        return self.backend.spec

    def sync(self) -> None:
        """从当前观测同步夹爪开度、home 位姿与基准姿态。"""
        obs = self.backend.obs
        if not obs:
            return
        self.gripper.sync(obs.get("robot0_gripper_qpos", [0.0, 0.0]))
        self._home_pos = np.asarray(
            obs.get("robot0_eef_pos", [0.0, 0.0, 0.0]), dtype=float
        ).copy()
        self._R0 = self._controller_R()
        self.ticks = 0

    def _controller_R(self) -> np.ndarray:
        ctrl = self.backend.env.robots[0].controller
        return np.asarray(ctrl.ee_ori_mat, dtype=float).copy()

    def reset(self) -> None:
        """环境 reset 之后同步控制器内部状态。"""
        self.idle_active = False
        self.sync()

    # ---- 读取 -----------------------------------------------------
    def arm_q(self) -> np.ndarray:
        return np.asarray(
            self.backend.obs.get("robot0_joint_pos", []), dtype=float
        ).copy()

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 (位置, 世界系旋转矩阵)。"""
        obs = self.backend.obs
        pos = np.asarray(obs.get("robot0_eef_pos", [0.0, 0.0, 0.0]), dtype=float)
        return pos.copy(), self._controller_R()

    # ---- 目标姿态映射 --------------------------------------------
    def _target_R(self, quat) -> np.ndarray:
        """把技能层的目标四元数映射到本后端的姿态约定。

        技能层的 ``top_down_quat(yaw)`` 表示“正下姿态绕世界 z 转 yaw”。
        本后端的“正下”是初始姿态 ``R0``（与 robosuite 约定相差固定旋转），
        因此先算出目标相对基准的世界系旋转 delta，再施加到 R0 上 —— 这样
        yaw=0 时目标恰好等于初始姿态，无需一上来就转 90°。
        """
        R_q = quat_to_mat(quat)
        R_delta = R_q @ self._R_canon.T
        assert self._R0 is not None, "请先 sync()/reset()"
        return R_delta @ self._R0

    # ---- 控制循环 -------------------------------------------------
    def _step(self, pos_cmd, rot_cmd) -> dict:
        grip = self.gripper.step()
        action = [
            float(pos_cmd[0]),
            float(pos_cmd[1]),
            float(pos_cmd[2]),
            float(rot_cmd[0]),
            float(rot_cmd[1]),
            float(rot_cmd[2]),
            grip,
        ]
        obs = self.backend.step(action)
        self.gripper.sync(obs.get("robot0_gripper_qpos", [0.0, 0.0]))
        self.ticks += 1
        if self.on_tick is not None:
            self.on_tick(self)
        return obs

    def _hold_step(self) -> dict:
        return self._step(np.zeros(3), np.zeros(3))

    def _check_cancel(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise Interrupted()

    def tick(self, n: int = 1) -> None:
        """推进 n 个控制周期（保持当前位姿）。"""
        for _ in range(n):
            self._hold_step()

    def run_for(self, seconds: float) -> None:
        n = max(1, int(round(seconds / self.dt)))
        for _ in range(n):
            self._check_cancel()
            self._hold_step()

    def wait(self, seconds: float) -> None:
        self.run_for(seconds)

    def hold(self) -> None:
        """保持当前位置（新指令抢占后的安全待命）。"""
        self.idle_active = False
        self._hold_step()

    # ---- 动作接口 -------------------------------------------------
    def move_to_pose(
        self,
        pos,
        quat,
        *,
        gripper: float | None = None,
        pos_tol: float = 0.015,
        rot_tol: float = 0.05,
        timeout: float = 8.0,
        blend_tol: float | None = None,
        blend_rot_tol: float | None = None,
    ) -> bool:
        """移动到目标末端位姿。gripper: 1=张开, 0=闭合, None=保持。

        blend_tol 非 None 时进入该容差圈立即返回（路点连续通过）。
        """
        self.idle_active = False
        pos = np.asarray(pos, dtype=float)
        R_tgt = self._target_R(quat)
        if gripper is not None:
            self.gripper.set_goal(255.0 * float(gripper))

        b_pos = float(blend_tol) if blend_tol is not None else pos_tol
        b_rot = float(blend_rot_tol) if blend_rot_tol is not None else rot_tol
        n_max = max(1, int(round(timeout / self.dt)))

        for _ in range(n_max):
            self._check_cancel()
            p, R = self.tcp_pose()
            pos_err = pos - p
            rot_err = _rot_error(R, R_tgt)
            if (
                float(np.linalg.norm(pos_err)) < b_pos
                and float(np.linalg.norm(rot_err)) < b_rot
            ):
                return True
            pos_cmd = np.clip(pos_err / POS_DELTA_MAX, -1.0, 1.0)
            rot_cmd = np.clip(
                rot_err * self.rot_gain / ROT_DELTA_MAX, -1.0, 1.0
            )
            self._step(pos_cmd, rot_cmd)

        p, R = self.tcp_pose()
        return (
            float(np.linalg.norm(pos - p)) < pos_tol
            and float(np.linalg.norm(_rot_error(R, R_tgt))) < rot_tol
        )

    def set_gripper(
        self,
        openness: float,
        timeout: float = 2.0,
        *,
        wait: bool = True,
    ) -> bool:
        """0=完全闭合，1=完全张开。wait=False 只更新目标立即返回。"""
        self.gripper.set_goal(255.0 * float(openness))
        if not wait:
            return True
        n = max(1, int(round(timeout / self.dt)))
        for _ in range(n):
            self._check_cancel()
            if self.gripper.converged():
                return True
            self._hold_step()
        return self.gripper.converged()

    def go_home(self, timeout: float = 8.0) -> bool:
        """回到初始末端位姿并张开夹爪。"""
        self.idle_active = False
        if self._home_pos is None:
            return False
        return self.move_to_pose(
            self._home_pos,
            top_down_quat(0.0),
            gripper=1.0,
            timeout=timeout,
            pos_tol=0.02,
            rot_tol=0.10,
        )

    # ---- 兼容接口（LIBERO 下无对应实现，保持空操作） --------------
    def set_realtime(self, enabled: bool) -> None:
        self.realtime = bool(enabled)

    def start_idle(self, amplitude: float = 1.0) -> None:
        self.idle_active = True

    def stop_idle(self) -> None:
        self.idle_active = False

    def idle_step(self) -> None:
        pass
