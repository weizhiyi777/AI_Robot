"""LIBERO 后端：包装 ``OffScreenRenderEnv``，实现本项目 SimBackend 约定。

对齐 ``sim/env.PandaSim`` 的常用接口，使 L1 技能层（``PickPlaceSkill``）
可以无改动地跑在 LIBERO 上：

    reset / step / render / get_body_pos / get_state / set_shadows / close
    data.time / spec / check_success / instruction

场景规格 ``SceneSpec`` 由 bddl（语义）+ 仿真真值（几何）共同生成。
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from ..sim.spec import ObjectSpec, ReceptacleSpec, SceneSpec
from . import compat
from .bddl import BddlTask

# 我们的相机名 -> LIBERO 相机名
CAMERA_MAP = {"front": "agentview", "wrist": "robot0_eye_in_hand"}

# 抓取时 TCP 相对桌面的高度（Panda 的 grip site 在指尖，0.03 可夹住碗壁）
DEFAULT_GRASP_DZ = 0.03
# 释放时 TCP 相对目标上表面的高度
DEFAULT_PLACE_DZ = 0.04
# 名字里带这些词的可抓物体同时作为“可放置目标”（盘子、篮子…）
RECEPTACLE_KEYWORDS = (
    "plate",
    "basket",
    "bin",
    "tray",
    "bowl",
    "ramekin",
    "pot",
    "pan",
    "box",
    "stove",
    "cabinet",
    "drawer",
)

RECEPTACLE_ALIASES = {
    "table": "table",
    "maintable": "table",
    "桌面": "table",
    "桌子": "table",
    "台面": "table",
}


class _BackendData:
    """只读数据视图，对齐 ``PandaSim.data`` 的常用字段。"""

    def __init__(self, backend: "LiberoBackend") -> None:
        self._b = backend

    @property
    def time(self) -> float:
        return self._b._t

    @property
    def qpos(self) -> np.ndarray:
        return self._b.env.sim.data.qpos

    @property
    def qvel(self) -> np.ndarray:
        return self._b.env.sim.data.qvel


class LiberoBackend:
    """LIBERO 场景后端。"""

    def __init__(
        self,
        suite_name: str = "libero_spatial",
        task_id: int = 0,
        episode: int = 0,
        *,
        width: int = 128,
        height: int = 128,
        control_freq: float = 20.0,
        on_demand_render: bool = True,
        settle_for_spec: bool = True,
    ):
        compat.bootstrap_gl()
        compat.ensure_torch()

        self.suite_name = suite_name
        self.task_id = task_id
        self.control_freq = float(control_freq)
        self.width = width
        self.height = height
        self._on_demand_render = bool(on_demand_render)
        self._settle_for_spec = bool(settle_for_spec)
        self._render_cache: dict[tuple, np.ndarray] = {}

        self.suite = compat.load_suite(suite_name)
        self.task = self.suite.get_task(task_id)
        self.bddl_path = self.suite.get_task_bddl_file_path(task_id)
        self.bddl = BddlTask.from_file(self.bddl_path)

        self.env = compat.make_env(
            self.bddl_path,
            width=width,
            height=height,
            control_freq=control_freq,
            use_camera_obs=not self._on_demand_render,
        )
        self._body_ids: dict[str, int | None] = {}
        self._t = 0.0
        self._obs: dict = {}
        self._render_shadows = True
        self.spec: SceneSpec | None = None
        self._episode = -1
        self.reset(episode)

    # ---- 语义信息 -------------------------------------------------
    @property
    def instruction(self) -> str:
        """自然语言任务指令。"""
        return self.bddl.language or getattr(self.task, "language", "")

    @property
    def name(self) -> str:
        return getattr(self.task, "name", "")

    # ---- 生命周期 -------------------------------------------------
    def reset(self, episode: int | None = None):
        """重置环境并加载指定初始状态；同时重建场景规格。"""
        self.env.reset()
        states = self.suite.get_task_init_states(self.task_id)
        if episode is None:
            episode = self._episode if self._episode >= 0 else 0
        self._episode = int(episode) % len(states)
        obs = self.env.set_init_state(states[self._episode])
        self._obs = obs if isinstance(obs, dict) else {}
        self._t = 0.0
        self._body_ids.clear()
        self._render_cache.clear()
        if self._settle_for_spec:
            # 初始状态里的物体往往略高于桌面，先零动作让它们落稳，
            # 否则按初始位姿生成的 receptacle 高度会偏高。
            for _ in range(10):
                self.step(np.zeros(7))
            self._t = 0.0
            self.spec = build_spec(self)
        else:
            self.spec = None
        return self._obs

    def step(self, action) -> dict:
        """执行一个控制周期（1/control_freq 秒），返回最新观测。"""
        obs, _reward, _done, _info = self.env.step(
            np.asarray(action, dtype=float)
        )
        self._obs = obs if isinstance(obs, dict) else self._obs
        self._render_cache.clear()
        self._t += 1.0 / self.control_freq
        return self._obs

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "LiberoBackend":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- 状态读取 -------------------------------------------------
    @property
    def model(self):
        """原生 MjModel（对齐 PandaSim；render_hello 的 nq/nv 校验用）。"""
        sim_model = self.env.sim.model
        return getattr(sim_model, "_model", sim_model)

    #: 场景文件路径（LIBERO 无单文件场景，对齐 PandaSim.scene_path）
    scene_path = None

    @property
    def obs(self) -> dict:
        return self._obs

    @property
    def data(self) -> _BackendData:
        return _BackendData(self)

    def body_id(self, name: str) -> int | None:
        if name in self._body_ids:
            return self._body_ids[name]
        model = self.env.sim.model
        bid: int | None
        try:
            bid = model.body_name2id(name)
        except Exception:  # noqa: BLE001
            bid = None
        if bid is None or bid < 0:
            bid = None
        self._body_ids[name] = bid
        return bid

    def get_body_pos(self, name: str) -> np.ndarray:
        """读取 body 世界坐标；不存在时返回零向量（对齐 PandaSim）。"""
        bid = self.body_id(name)
        if bid is None:
            return np.zeros(3)
        return self.env.sim.data.body_xpos[bid].copy()

    def get_state(self) -> dict:
        sim_data = self.env.sim.data
        return {
            "time": float(self._t),
            "qpos": sim_data.qpos.copy(),
            "qvel": sim_data.qvel.copy(),
            "ctrl": sim_data.ctrl.copy(),
        }

    def camera_pose(self, camera: str = "wrist"):
        """返回机器人自身相机的世界位姿与垂直视场角（由正运动学得到）。

        这只是相机（机器人传感器/手眼标定）位姿，不含任何物体真值坐标。
        """
        name = CAMERA_MAP.get(str(camera), str(camera))
        mw = self.env.sim.model
        model = mw._model
        cid = None
        for i in range(model.ncam):
            try:
                if mw.camera_id2name(i) == name:
                    cid = i
                    break
            except Exception:
                continue
        if cid is None:
            return None
        data = self.env.sim.data._data
        pos = np.asarray(data.cam_xpos[cid], dtype=float).copy()
        mat = np.asarray(data.cam_xmat[cid], dtype=float).reshape(3, 3).copy()
        fovy = float(model.cam_fovy[cid])
        return pos, mat, fovy

    def set_shadows(self, enabled: bool) -> None:
        """robosuite 渲染无阴影开关，仅记录（保持接口一致）。"""
        self._render_shadows = bool(enabled)

    # ---- 渲染 -----------------------------------------------------
    def render(
        self, width: int = 640, height: int = 480, camera=None
    ) -> np.ndarray:
        """返回当前相机画面（按需缩放）。

        ``on_demand_render=True``（默认）时只在真正需要图像时调用
        ``env.sim.render``，并按当前仿真状态缓存；``False`` 时复用
        env obs 中每步渲染的相机帧（兼容旧行为）。
        """
        key = CAMERA_MAP.get(str(camera), str(camera) if camera else "front")
        if self._on_demand_render:
            ck = (key, int(width), int(height))
            img = self._render_cache.get(ck)
            if img is None:
                img = self.env.sim.render(
                    width=int(width),
                    height=int(height),
                    camera_name=key,
                )
                if img is None:
                    raise KeyError(
                        f"没有相机 {camera!r}（可用: {sorted(CAMERA_MAP)}）"
                    )
                img = np.asarray(img)
                # 与原始 obs 图像保持一致：uint8 RGB (H,W,3)
                if img.shape[:2] != (int(height), int(width)):
                    img = np.asarray(
                        Image.fromarray(img).resize(
                            (int(width), int(height)), Image.BILINEAR
                        )
                    )
                self._render_cache[ck] = img
            return img
        img = self._obs.get(f"{key}_image")
        if img is None:
            raise KeyError(
                f"没有相机 {camera!r}（可用: {sorted(CAMERA_MAP)}）"
            )
        img = np.asarray(img)
        if (img.shape[1], img.shape[0]) != (width, height):
            img = np.asarray(
                Image.fromarray(img).resize((width, height), Image.BILINEAR)
            )
        return img

    # ---- 评测 -----------------------------------------------------
    def check_success(self) -> bool:
        """LIBERO 官方成功判定。"""
        return bool(self.env.check_success())


# ---------------------------------------------------------------------------
# 场景规格生成
# ---------------------------------------------------------------------------


def _table_top_z(backend: LiberoBackend) -> float:
    """从 table 相关 body 的 geom 计算桌面高度（box 顶面）。"""
    model, data = backend.env.sim.model, backend.env.sim.data
    best: float | None = None
    for i in range(model.nbody):
        name = model.body_id2name(i)
        if not name or "table" not in name:
            continue
        tops = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != i:
                continue
            gz = float(data.geom_xpos[g][2])
            if int(model.geom_type[g]) == 6:  # box
                gz += float(model.geom_size[g][2])
            tops.append(gz)
        if tops:
            cand = max(tops)
            best = cand if best is None else max(best, cand)
    if best is not None:
        return float(best)
    # 无桌面场景（如 LIBERO_Floor_Manipulation：物体直接在地面）：
    # 回落 0.90 会让 grasp/approach 目标飞到半空且超出地面机器人的臂展
    # （实测 move_to(物体上方) 必败）。用任务物体静止高度的中位数
    # 近似“支撑面 + 半高”（留 1.5cm 给指尖：贴地时 TCP 实际下限 ~5cm）。
    zs: list[float] = []
    for name in backend.bddl.objects:
        body = _find_body(backend, name)
        if body:
            z = float(backend.get_body_pos(body)[2])
            if abs(z) > 1e-6:
                zs.append(z)
    if zs:
        return max(0.0, float(np.median(zs)) - 0.015)
    return 0.90


def _find_body(backend: LiberoBackend, obj: str) -> str | None:
    """物体名 -> 仿真 body 名（LIBERO 约定优先 <name>_main，兜底模糊匹配）。"""
    for cand in (f"{obj}_main", obj):
        if backend.body_id(cand) is not None:
            return cand
    model = backend.env.sim.model
    for i in range(model.nbody):
        name = model.body_id2name(i)
        if name and obj in name:
            return name
    return None


def _object_width(backend: LiberoBackend, body: str) -> float:
    """物体水平方向最大尺寸（判断是否需要边缘捏取）。"""
    model, data = backend.env.sim.model, backend.env.sim.data
    bid = backend.body_id(body)
    if bid is None:
        return 0.0
    xs: list[float] = []
    ys: list[float] = []
    rbound = 0.0
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != bid:
            continue
        t = int(model.geom_type[g])
        p = np.asarray(data.geom_xpos[g], dtype=float)
        s = np.asarray(model.geom_size[g], dtype=float)
        if t == 6:  # box
            xs += [p[0] - s[0], p[0] + s[0]]
            ys += [p[1] - s[1], p[1] + s[1]]
        else:
            rbound = max(rbound, float(model.geom_rbound[g]))
    if xs:
        return float(max(max(xs) - min(xs), max(ys) - min(ys)))
    return rbound * 1.4 if rbound else 0.0  # 无 box 时用包围半径估


def build_spec(backend: LiberoBackend) -> SceneSpec:
    """由 bddl 语义 + 仿真真值生成 SceneSpec。"""
    bddl = backend.bddl
    table_top_z = _table_top_z(backend)

    objects: dict[str, ObjectSpec] = {}
    # 地面等无桌面场景（支撑面远低于常规桌面）：
    # - grasp_z 按物体实际高度（max(中心+5mm, 0.047)：0.047=实测 TCP 贴地下限，
    #   扁物体也要让手指咬住至少 2cm）
    # - 禁用边缘捏取（捏取假设容器有腔可入；实心罐/盒会用手指压住顶）
    ground = table_top_z < 0.3
    for name in bddl.objects:
        body = _find_body(backend, name)
        width = _object_width(backend, body or name)
        # 夹爪全开约 0.08m：明显更宽的物体（碗/盘）做不了中心抓取，
        # 需沿手指分离轴偏移做“边缘捏取”（一指在腔内、一指在外壁）。
        # 实测偏移 = width/2 - 0.012 可靠。
        grasp_offset = max(0.0, width / 2.0 - 0.012) if width > 0.07 else 0.0
        gz: float | None = None
        if ground:
            grasp_offset = 0.0
            pos = backend.get_body_pos(body or name)
            gz = round(max(float(pos[2]) + 0.005, 0.047), 4)
        objects[name] = ObjectSpec(
            name=name,
            body=body or name,
            label=name,
            grasp_dz=DEFAULT_GRASP_DZ,
            grasp_offset=round(grasp_offset, 4),
            size=round(width, 4),
            grasp_z=gz,
        )

    receptacles: dict[str, ReceptacleSpec] = {}

    def _add(name: str, body: str, center, top_z: float, inner: float, *, label: str = "") -> None:
        receptacles[name] = ReceptacleSpec(
            name=name,
            body=body,
            label=label or name,
            center=(float(center[0]), float(center[1])),
            top_z=float(top_z),
            inner=float(inner),
            z_lo=table_top_z,
            # 地面场景收紧高度区间：防物体悬空架在篮边仍报“在内”
            z_hi=float(top_z) + (0.08 if ground else 0.12),
            place_dz=DEFAULT_PLACE_DZ,
        )

    # 桌面本身也是合法放置目标
    _add("table", "table", (0.0, 0.0), table_top_z, 0.30, label="桌面")

    # 场景固定件（柜子、灶台…）
    for name, typ in bddl.fixtures.items():
        if typ == "table":
            continue
        body = _find_body(backend, name) or name
        pos = backend.get_body_pos(body)
        _add(name, body, pos[:2], float(pos[2]) + 0.05, 0.10, label=name)

    # 目标对象（盘子等）以及名字像容器的可抓物体
    candidates = set()
    # goal 目标是 region 名（如 basket_1_contain_region / *_cook_region /
    # *_top_side）时，逐级剥尾段映射到实体（物体/fixture），
    # 否则 receptacle 解析不到它，放置目标会退化成桌面。
    goal_t = bddl.goal_target
    # 官方 In 判定按 region 范围（可能只有 2cm 宽，且与实体中心不对齐）：
    # 记录 region 中点，receptacle 的放置中心改用它
    region_c: tuple[float, float] | None = None
    if bddl.goal_target and bddl.goal_target in bddl.regions:
        x1, y1, x2, y2 = bddl.regions[bddl.goal_target]
        region_c = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    if goal_t and goal_t not in objects and goal_t not in bddl.fixtures:
        parts = goal_t.split("_")
        for i in range(len(parts) - 1, 0, -1):
            cand = "_".join(parts[:i])
            if cand in objects or cand in bddl.fixtures:
                goal_t = cand
                break
    if goal_t:
        candidates.add(goal_t)
    for name in objects:
        if any(k in name for k in RECEPTACLE_KEYWORDS):
            candidates.add(name)
    for name in sorted(candidates):
        body = objects[name].body if name in objects else (_find_body(backend, name) or name)
        pos = backend.get_body_pos(body)
        if np.allclose(pos, 0.0):
            continue
        # 盘/碗类：上表面近似其 body 原点高度
        center = region_c if (region_c and name == goal_t) else (pos[0], pos[1])
        _add(name, body, center, float(pos[2]) + 0.015, 0.05 if ground else 0.07, label=name)

    workspace = {
        "x": (-0.50, 0.50),
        "y": (-0.40, 0.40),
        "z": (table_top_z + 0.008, 1.40),
    }

    default_object = bddl.goal_object or (
        next(iter(objects)) if objects else ""
    )
    default_receptacle = goal_t or "table"

    return SceneSpec(
        name=f"{backend.suite_name}:{backend.task_id}",
        table_top_z=table_top_z,
        objects=objects,
        receptacles=receptacles,
        workspace=workspace,
        default_object=default_object,
        default_receptacle=default_receptacle
        if default_receptacle in receptacles
        else "table",
        lift_dz=0.20,
        approach_dz=0.10,
        ground=ground,
        object_aliases={},
        receptacle_aliases=dict(RECEPTACLE_ALIASES),
    )
