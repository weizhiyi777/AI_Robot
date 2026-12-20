"""L1 技能控制器：IK + 平滑限速 + 夹爪控制 + 定频控制循环。

物理 500Hz（model.opt.timestep=0.002），控制 100Hz（每 5 个物理步）。
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from ..sim.env import PandaSim
from ..sim.scene import DEFAULT_SPEC
from .ik import ARM_JOINT_NAMES, IKSolver, quat_to_mat
from .smoother import JointSmoother, Ramp


class Interrupted(Exception):
    """当前动作被新指令/新计划打断（用于平滑抢占）。"""


class SkillController:
    """把"目标位姿 / 夹爪开合"变成平滑的底层 ctrl 指令。"""

    def __init__(
        self,
        sim: PandaSim,
        *,
        control_hz: float = 100.0,
        vmax: float = 1.2,
        amax: float = 5.0,
        kp: float = 6.0,
        grip_rate: float = 600.0,
        on_tick=None,
    ):
        self.sim = sim
        # 场景规格（与 LiberoController 对齐，供技能层算抓取/释放高度）
        self.spec = DEFAULT_SPEC
        self.model = sim.model
        self.data = sim.data
        self.dt_phys = float(self.model.opt.timestep)
        self.decim = max(1, round(1.0 / (control_hz * self.dt_phys)))
        self.dt_ctrl = self.decim * self.dt_phys

        # 关节 / 执行器索引
        jids = np.array(
            [
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_JOINT, n
                )
                for n in ARM_JOINT_NAMES
            ],
            dtype=int,
        )
        aids = np.array(
            [
                mujoco.mj_name2id(
                    self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}"
                )
                for i in range(1, 8)
            ],
            dtype=int,
        )
        grip_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8"
        )
        if np.any(jids < 0) or np.any(aids < 0) or grip_id < 0:
            raise ValueError("模型缺少 Panda 关节/执行器")

        self.arm_qpos_adr = self.model.jnt_qposadr[jids].copy()
        self.arm_dof_adr = self.model.jnt_dofadr[jids].copy()
        self.arm_ctrl_ids = aids
        self.gripper_act_id = grip_id
        self._act_kp = self.model.actuator_gainprm[
            self.arm_ctrl_ids, 0
        ].copy()
        self.gravity_comp = True

        # IK 与平滑器
        self.ik = IKSolver(self.model, site_name="tcp")
        self.smoother = JointSmoother(
            self.arm_q(), vmax=vmax, amax=amax, dt=self.dt_ctrl, kp=kp
        )
        self.gripper = Ramp(
            float(self.data.ctrl[grip_id]),
            max_rate=grip_rate,
            dt=self.dt_ctrl,
        )
        self.ticks = 0
        self.on_tick = on_tick
        # 打断 / 实时节奏
        self.cancel_event = None  # 任意带 is_set() 的对象（如 threading.Event）
        self.realtime = False
        self._wall_t0: float | None = None
        self._sim_t0 = 0.0
        # 等待 LLM 期间的待命微动作（安全小幅摆动，避免画面静止）
        self.idle_active = False
        self._idle_base: np.ndarray | None = None
        self._idle_t = 0.0
        self._idle_amp = 1.0

    def set_realtime(self, enabled: bool) -> None:
        """按仿真时间实时节奏运行（交互演示用）。"""
        self.realtime = bool(enabled)
        self._wall_t0 = None

    def reset(self) -> None:
        """仿真数据 reset 之后同步重置控制器内部平滑状态。"""
        self.idle_active = False
        self._idle_base = None
        self._idle_t = 0.0
        self._wall_t0 = None
        q = self.arm_q()
        self.smoother.q = q.copy()
        self.smoother.v = np.zeros_like(q)
        self.smoother.goal = q.copy()
        grip = float(self.data.ctrl[self.gripper_act_id])
        self.gripper.value = grip
        self.gripper.goal = grip
        self.ticks = 0

    def _check_cancel(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise Interrupted()

    def _pace(self) -> None:
        if not self.realtime:
            return
        now = time.perf_counter()
        if self._wall_t0 is None:
            self._wall_t0 = now
            self._sim_t0 = float(self.data.time)
        target = self._wall_t0 + (float(self.data.time) - self._sim_t0)
        delay = target - now
        if delay > 0:
            time.sleep(delay)

    # ---- 状态读取 -------------------------------------------------
    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_adr].copy()

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        sid = self.ik.site_id
        pos = self.data.site_xpos[sid].copy()
        R = self.data.site_xmat[sid].reshape(3, 3).copy()
        return pos, R

    @staticmethod
    def _rot_error(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
        R_err = R_tgt @ R_cur.T
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R_err.flatten())
        v = np.zeros(3)
        mujoco.mju_quat2Vel(v, q, 1.0)
        return v

    # ---- 控制循环 -------------------------------------------------
    def tick(self, n: int = 1) -> None:
        """推进 n 个控制周期（每个周期含多个物理步）。"""
        for _ in range(n):
            q_cmd = self.smoother.step()
            # 重力/科氏力前馈补偿：抵消位置伺服静差
            if self.gravity_comp:
                bias = self.data.qfrc_bias[self.arm_dof_adr]
                q_cmd = q_cmd + bias / self._act_kp
            self.data.ctrl[self.arm_ctrl_ids] = q_cmd
            self.data.ctrl[self.gripper_act_id] = self.gripper.step()
            for _ in range(self.decim):
                mujoco.mj_step(self.model, self.data)
            self.ticks += 1
            if self.on_tick is not None:
                self.on_tick(self)
            self._pace()

    def run_for(self, seconds: float) -> None:
        n = max(1, int(round(seconds / self.dt_ctrl)))
        for _ in range(n):
            self.tick(1)
            self._check_cancel()

    def _run_until(self, cond, timeout: float) -> bool:
        max_ticks = max(1, int(timeout / self.dt_ctrl))
        for _ in range(max_ticks):
            self.tick(1)
            self._check_cancel()
            if cond():
                return True
        return False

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
        """平滑移动到目标末端位姿。gripper: 1=张开, 0=闭合, None=保持。

        blend_tol: 若非 None，则在进入该位置容差圈时立即返回，不等待
        关节速度清零；调用方可紧接着设置下一个目标，保留当前关节速度
        实现路点连续通过（拐角混合）。
        """
        self.idle_active = False
        pos = np.asarray(pos, dtype=float)
        quat = np.asarray(quat, dtype=float)
        res = self.ik.solve(self.data.qpos, pos, quat)
        if not res.success:
            # 边界附近 IK 可能只能收敛到几毫米误差；控制器完成判据本身
            # 允许 pos_tol/rot_tol，因此这里对“接近可达”的软成功也放行。
            soft_pos = min(0.008, pos_tol * 0.6)
            soft_rot = min(0.03, rot_tol * 0.6)
            if not (res.pos_err <= soft_pos and res.rot_err <= soft_rot):
                raise RuntimeError(
                    f"IK 未收敛: pos_err={res.pos_err:.4f}, "
                    f"rot_err={res.rot_err:.4f}"
                )

        self.smoother.set_goal(res.qpos[self.arm_qpos_adr])
        if gripper is not None:
            self.gripper.set_goal(255.0 * float(gripper))

        R_tgt = quat_to_mat(quat)

        if blend_tol is not None:
            b_pos = float(blend_tol)
            b_rot = float(
                blend_rot_tol if blend_rot_tol is not None else rot_tol
            )

            def done() -> bool:
                p, R = self.tcp_pose()
                return (
                    float(np.linalg.norm(pos - p)) < b_pos
                    and float(np.linalg.norm(self._rot_error(R, R_tgt)))
                    < b_rot
                )
        else:
            def done() -> bool:
                if not self.smoother.converged(tol=0.002):
                    return False
                p, R = self.tcp_pose()
                return (
                    float(np.linalg.norm(pos - p)) < pos_tol
                    and float(np.linalg.norm(self._rot_error(R, R_tgt)))
                    < rot_tol
                )

        return self._run_until(done, timeout)

    def hold(self) -> None:
        """平滑减速并保持当前位置（新指令抢占后的安全待命）。"""
        self.idle_active = False
        self.smoother.set_goal(self.smoother.q)
        self.gripper.set_goal(self.gripper.value)

    # ---- 待命微动作 -------------------------------------------------
    def start_idle(self, amplitude: float = 1.0) -> None:
        """从当前关节位置开始小幅呼吸式摆动（仅等待规划时调用）。"""
        if self.idle_active:
            return
        self._idle_base = self.smoother.q.copy()
        self._idle_t = 0.0
        self._idle_amp = float(amplitude)
        self.idle_active = True

    def stop_idle(self) -> None:
        """停止待命微动作并保持当前位置，准备执行新动作。"""
        if not self.idle_active:
            return
        self.idle_active = False
        self.smoother.set_goal(self.smoother.q)

    def idle_step(self) -> None:
        """推进待命微动作一个控制周期（在 tick 前调用，修改关节目标）。"""
        if not self.idle_active or self._idle_base is None:
            return
        self._idle_t += self.dt_ctrl
        w = 2.0 * np.pi * 0.5  # 0.5Hz 缓慢呼吸
        s = np.sin(w * self._idle_t)
        q = self._idle_base.copy()
        if len(q) >= 4:
            # 基座关节小幅水平摆动 + 腕部轻微俯仰，幅度仅数毫米级
            q[0] += self._idle_amp * 0.008 * s
            q[3] += self._idle_amp * 0.012 * np.sin(
                w * self._idle_t + 0.7
            )
        self.smoother.set_goal(q)

    def set_gripper(
        self,
        openness: float,
        timeout: float = 2.0,
        *,
        wait: bool = True,
    ) -> bool:
        """0=完全闭合，1=完全张开（线性平滑变化）。

        wait=False 时只更新夹爪目标并立即返回，让后续运动与开合重叠。
        """
        self.gripper.set_goal(255.0 * float(openness))
        if not wait:
            return True
        return self._run_until(
            lambda: self.gripper.converged(tol=1e-2), timeout
        )

    def wait(self, seconds: float) -> None:
        self.run_for(seconds)

    def go_home(self, timeout: float = 8.0) -> bool:
        """回到模型关键帧 home 姿态并张开夹爪。"""
        self.idle_active = False
        q_home = self.model.key_qpos[0, self.arm_qpos_adr].copy()
        self.smoother.set_goal(q_home)
        self.gripper.set_goal(255.0)
        return self._run_until(
            lambda: self.smoother.converged(tol=0.002)
            and self.gripper.converged(tol=1e-2),
            timeout,
        )
