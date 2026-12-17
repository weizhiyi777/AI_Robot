"""阻尼最小二乘（DLS）逆运动学：目标末端位姿 -> 7 关节角。"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]


def quat_to_rotvec(quat) -> np.ndarray:
    """四元数 (wxyz) -> 旋转向量（轴 * 角）。"""
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, np.asarray(quat, dtype=float), 1.0)
    return v


def quat_to_mat(quat) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, dtype=float))
    return R.reshape(3, 3)


def mat_to_quat(mat) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(mat, dtype=float).flatten())
    return q


def top_down_quat(yaw: float = 0.0) -> np.ndarray:
    """夹爪垂直向下（hand 局部 +z 指向世界 -z）的姿态四元数。

    世界 z 轴旋转 yaw 弧度；此时手指张合方向为世界 y 轴旋转 yaw。
    """
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    R_approach = np.column_stack(
        [(-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)]
    )
    return mat_to_quat(Rz @ R_approach)


@dataclass
class IKResult:
    qpos: np.ndarray
    pos_err: float
    rot_err: float
    iterations: int
    success: bool


class IKSolver:
    """基于 MuJoCo 雅可比的阻尼最小二乘 IK。"""

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str = "tcp",
        arm_joint_names: list[str] | None = None,
    ):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, site_name
        )
        if self.site_id < 0:
            raise ValueError(f"模型中没有 site: {site_name}")

        names = arm_joint_names or ARM_JOINT_NAMES
        self.joint_ids = np.array(
            [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
                for n in names
            ],
            dtype=int,
        )
        if np.any(self.joint_ids < 0):
            raise ValueError(f"模型缺少关节: {names}")
        self.qpos_adr = model.jnt_qposadr[self.joint_ids].copy()
        self.dof_adr = model.jnt_dofadr[self.joint_ids].copy()
        self.qlo = model.jnt_range[self.joint_ids, 0].copy()
        self.qhi = model.jnt_range[self.joint_ids, 1].copy()

    def solve(
        self,
        q_init: np.ndarray,
        target_pos,
        target_quat,
        *,
        max_iters: int = 100,
        damping: float = 0.05,
        max_step: float = 0.2,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
    ) -> IKResult:
        """求解 IK（主种子失败时用多初值重试，避免陷入局部极小）。"""
        q0 = np.array(q_init, dtype=float).copy()
        kw = dict(
            max_iters=max_iters,
            damping=damping,
            max_step=max_step,
            pos_tol=pos_tol,
            rot_tol=rot_tol,
        )
        best = self._solve_once(q0, target_pos, target_quat, **kw)
        if best.success:
            return best

        seeds: list[np.ndarray] = []
        if getattr(self.model, "nkey", 0) > 0:
            qh = q0.copy()
            qh[self.qpos_adr] = self.model.key_qpos[0, self.qpos_adr]
            seeds.append(qh)

        rng = np.random.default_rng(0)
        base = seeds[0] if seeds else q0
        for _ in range(3):
            qj = base.copy()
            qj[self.qpos_adr] = np.clip(
                base[self.qpos_adr]
                + rng.uniform(-0.3, 0.3, size=len(self.qpos_adr)),
                self.qlo,
                self.qhi,
            )
            seeds.append(qj)

        for seed in seeds:
            res = self._solve_once(seed, target_pos, target_quat, **kw)
            if res.success:
                return res
            if res.pos_err + res.rot_err < best.pos_err + best.rot_err:
                best = res
        return best

    def _solve_once(
        self,
        q_init: np.ndarray,
        target_pos,
        target_quat,
        *,
        max_iters: int = 100,
        damping: float = 0.05,
        max_step: float = 0.2,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
    ) -> IKResult:
        """从单个初始关节角出发的 DLS 求解。"""
        q = np.array(q_init, dtype=float).copy()
        target_pos = np.asarray(target_pos, dtype=float)
        R_t = quat_to_mat(target_quat)

        pos_err_norm = rot_err_norm = float("inf")
        for it in range(max_iters):
            self.data.qpos[:] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)

            p = self.data.site_xpos[self.site_id]
            R_c = self.data.site_xmat[self.site_id].reshape(3, 3)
            e_pos = target_pos - p
            e_rot = quat_to_rotvec(mat_to_quat(R_t @ R_c.T))

            pos_err_norm = float(np.linalg.norm(e_pos))
            rot_err_norm = float(np.linalg.norm(e_rot))
            if pos_err_norm < pos_tol and rot_err_norm < rot_tol:
                return IKResult(q, pos_err_norm, rot_err_norm, it + 1, True)

            err = np.concatenate([e_pos, e_rot])
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jacSite(
                self.model, self.data, jacp, jacr, self.site_id
            )
            J = np.vstack([jacp[:, self.dof_adr], jacr[:, self.dof_adr]])
            dq = J.T @ np.linalg.solve(
                J @ J.T + damping**2 * np.eye(6), err
            )
            step = np.linalg.norm(dq)
            if step > max_step:
                dq *= max_step / step
            q[self.qpos_adr] = np.clip(
                q[self.qpos_adr] + dq, self.qlo, self.qhi
            )

        return IKResult(
            q, pos_err_norm, rot_err_norm, max_iters, False
        )
