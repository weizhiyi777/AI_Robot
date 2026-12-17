"""平滑器（L1）：关节速度/加速度限幅 + 夹爪线性斜坡。"""

from __future__ import annotations

import numpy as np


class JointSmoother:
    """在线二阶限幅器：随时可改目标，输出连续无跳变的关节指令。"""

    def __init__(
        self,
        q_init,
        *,
        vmax=1.2,
        amax=5.0,
        dt: float = 0.01,
        kp: float = 6.0,
    ):
        self.q = np.asarray(q_init, dtype=float).copy()
        self.v = np.zeros_like(self.q)
        self.goal = self.q.copy()
        self.vmax = np.broadcast_to(
            np.asarray(vmax, dtype=float), self.q.shape
        ).copy()
        self.amax = np.broadcast_to(
            np.asarray(amax, dtype=float), self.q.shape
        ).copy()
        self.dt = dt
        self.kp = kp

    def set_goal(self, q_goal) -> None:
        self.goal = np.asarray(q_goal, dtype=float).copy()

    def step(self) -> np.ndarray:
        err = self.goal - self.q
        v_des = np.clip(self.kp * err, -self.vmax, self.vmax)
        self.v += np.clip(
            v_des - self.v, -self.amax * self.dt, self.amax * self.dt
        )

        next_q = self.q + self.v * self.dt
        # 防止越过目标（否则会在目标附近抖动）
        crossed = (next_q - self.goal) * err > 0.0
        next_q[crossed] = self.goal[crossed]
        self.v[crossed] = 0.0
        self.q = next_q
        return self.q.copy()

    def converged(self, tol: float = 1e-3) -> bool:
        return bool(
            np.max(np.abs(self.goal - self.q)) < tol
            and np.max(np.abs(self.v)) < tol
        )


class Ramp:
    """标量线性斜坡（用于夹爪开合）。"""

    def __init__(
        self, value: float = 0.0, *, max_rate: float = 600.0, dt: float = 0.01
    ):
        self.value = float(value)
        self.goal = float(value)
        self.max_rate = float(max_rate)
        self.dt = dt

    def set_goal(self, goal: float) -> None:
        self.goal = float(goal)

    def step(self) -> float:
        delta = np.clip(
            self.goal - self.value,
            -self.max_rate * self.dt,
            self.max_rate * self.dt,
        )
        self.value += float(delta)
        return self.value

    def converged(self, tol: float = 1e-2) -> bool:
        return abs(self.goal - self.value) < tol
