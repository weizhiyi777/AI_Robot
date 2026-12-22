"""P5-2：纯视觉闭环辅助（只使用相机图像 + 机器人 proprio，不读物体真值）。

用于 hybrid 执行模式的最后几厘米精修：agentview 是固定相机，因此可以：

1. 在初始帧检测一次盘子中心并缓存（盘子在空间类任务中静止不动）；
2. 搬运阶段在盘子附近寻找“被夹持的碗”——取离盘子最近的高纹理深色
   团块（夹爪抓着的碗会随机械臂靠近盘子，其他碗/物体保持不动）；
3. 用图像误差 ``plate_px - bowl_px`` 做比例控制，输出小步末端增量动作。

这里不调用 ``backend.get_body_pos`` 等仿真真值；图像坐标到世界坐标的
转换系数是 agentview 相机标定常数（固定机位），不是物体位置真值。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# agentview 固定相机的近似图像雅可比（世界米 -> 像素），由相机安装方向决定。
# 像素方向：+y 对应图像 +x，+x 对应图像 -y（相机相对机器人基座旋转约 90°）。
# 该系数只用于比例控制；闭环每一步重新检测，因此标定略有偏差也能收敛。
# 由 agentview 相机固定安装参数和 LIBERO 桌面高度标定的像素-世界雅可比：
#   du/dy ≈ 350 px/m, du/dx ≈ 57 px/m
#   dv/dx ≈ -270 px/m, dv/dy ≈ 0 px/m
# 反解（桌面附近 z≈0.93）：
#   dx ≈ -0.00371 * ey
#   dy ≈  0.00286 * ex + 0.00060 * ey
_INV_J = np.array([[0.0, -0.00371], [0.00286, 0.00060]])

# LIBERO agentview 固定相机参数（用于把机器人 proprio 末端投影到前视像素）
_AGENT_POS = np.array(
    [0.6586131746834771, 0.0, 1.6103500240372424], dtype=np.float64
)
_AGENT_R = np.array(
    [
        [-7.268184498698815e-08, -0.6282664504107425, 0.7779982437565529],
        [0.9999999999999858, 7.268184498698815e-08, 1.521152659944569e-07],
        [-1.521152659944569e-07, 0.7779982437565529, 0.6282664504107283],
    ],
    dtype=np.float64,
)
_AGENT_FOVY = 45.0


def project_agentview(
    point: np.ndarray, width: int = 256, height: int = 256
) -> tuple[float, float]:
    """把世界坐标点投影到 agentview 像素（仅用固定相机标定，不读物体真值）。"""
    loc = _AGENT_R.T @ (np.asarray(point, dtype=np.float64) - _AGENT_POS)
    denom = -float(loc[2])
    if abs(denom) < 1e-6:
        return float("nan"), float("nan")
    f = 0.5 * height / np.tan(np.deg2rad(_AGENT_FOVY / 2.0))
    u = 0.5 * width + f * float(loc[0]) / denom
    # LIBERO 返回的 agentview 图像相对 MuJoCo 投影是上下翻转的（v 轴反向）。
    v = 0.5 * height + f * float(loc[1]) / denom
    return float(u), float(v)
# LIBERO OSC_POSE 控制下，action 1.0 约对应每步 1.1cm 的末端位移。
_ACTION_M_PER_UNIT = 0.011
_ACTION_LIMIT = 0.7


@dataclass
class DetectedCircle:
    x: float
    y: float
    r: float = 0.0


# ---------------------------------------------------------------------------
# 图像检测
# ---------------------------------------------------------------------------


def unproject_agentview(
    u: float, v: float, z: float, width: int = 256, height: int = 256
) -> np.ndarray:
    """把 agentview 像素 + 给定世界高度 z 反投影为相机射线与水平面的交点。

    仅使用固定相机标定和机器人 proprio 高度（不读取物体真值）。
    """
    f = 0.5 * height / np.tan(np.deg2rad(_AGENT_FOVY / 2.0))
    d = np.array(
        [(u - 0.5 * width) / f, (v - 0.5 * height) / f, -1.0],
        dtype=np.float64,
    )
    rw = _AGENT_R @ d
    t = (float(z) - float(_AGENT_POS[2])) / float(rw[2])
    return _AGENT_POS + t * rw


def detect_plate(img: np.ndarray) -> DetectedCircle | None:
    """在 agentview 图像中检测红色边纹的白色盘子（返回圆心像素坐标）。

    盘子特征是低饱和高亮白盘面 + 同心红色边纹。取面积合适、接近圆形
    的低饱和高亮连通域；机器人手臂白色区域通常在画面下半部分，用
    y < 0.72*H 过滤。该函数用于初始帧（碗尚未遮挡盘子时）检测并缓存。
    """
    if img is None or img.ndim != 3 or img.shape[2] < 3:
        return None
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    white = ((S < 30) & (V > 165)).astype(np.uint8)
    n, _lab, stats, cents = cv2.connectedComponentsWithStats(white, 8)
    best = None
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < 250 or area > 2000:
            continue
        if ww < 12 or hh < 10 or ww > 80 or hh > 80:
            continue
        ratio = ww / max(hh, 1)
        if not (0.65 <= ratio <= 1.9):
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if cy > 0.72 * h:
            continue
        # 白盘面内/边缘应带一点红色边纹；避免选到纯白机械臂反光。
        r = img[..., 0].astype(int)
        g = img[..., 1].astype(int)
        b = img[..., 2].astype(int)
        x0, x1 = max(0, x - 8), min(w, x + ww + 8)
        y0, y1 = max(0, y - 8), min(h, y + hh + 8)
        red = ((r[y0:y1, x0:x1] - g[y0:y1, x0:x1]) > 15) & (
            (r[y0:y1, x0:x1] - b[y0:y1, x0:x1]) > 10
        )
        red_frac = float(red.mean())
        if red_frac < 0.015:
            continue
        score = area * (1.0 + 2.0 * red_frac)
        if best is None or score > best[0]:
            best = (score, DetectedCircle(cx, cy))
    return None if best is None else best[1]


def _texture_peaks(img: np.ndarray, *, min_density: float = 180.0):
    """返回图像中高纹理、低饱和深色团块的局部峰值（按密度从高到低）。"""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (5, 5))
    mean2 = cv2.blur(g * g, (5, 5))
    lstd = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    # 碗是灰黑花纹（低饱和、中低亮度、强局部纹理）；桌面木纹和机械臂较平滑。
    tex = ((S < 42) & (V > 30) & (V < 205) & (lstd > 13)).astype(np.float32)
    dens = cv2.boxFilter(tex, -1, (25, 25), normalize=False)
    dil = cv2.dilate(dens, np.ones((25, 25), np.uint8))
    ys, xs = np.nonzero((dens == dil) & (dens >= min_density))
    out: list[tuple[float, float, float]] = []
    for x, y in zip(xs, ys):
        if y > int(0.75 * img.shape[0]):
            continue
        x0, x1 = max(0, int(x) - 15), min(img.shape[1], int(x) + 16)
        y0, y1 = max(0, int(y) - 15), min(img.shape[0], int(y) + 16)
        win = tex[y0:y1, x0:x1]
        wy, wx = np.nonzero(win)
        if len(wx) == 0:
            continue
        cx = float(wx.mean() + x0)
        cy = float(wy.mean() + y0)
        out.append((float(dens[y, x]), cx, cy))
    out.sort(reverse=True)
    dedup: list[tuple[float, float, float]] = []
    for d, cx, cy in out:
        if all(abs(cx - q[1]) + abs(cy - q[2]) > 15 for q in dedup):
            dedup.append((d, cx, cy))
    return dedup


def detect_bowl(
    img: np.ndarray,
    plate: DetectedCircle | None,
    *,
    max_dist: float = 85.0,
) -> DetectedCircle | None:
    """在 agentview 中找盘子附近纹理最强的深色团块（被搬运的碗）。

    静止物体和机械臂也会产生纹理峰值，但搬运中的目标碗会靠近盘子；
    因此在 ``max_dist`` 内优先选离盘子最近的峰值（其次看纹理密度）。
    """
    if img is None or img.ndim != 3 or img.shape[2] < 3:
        return None
    peaks = _texture_peaks(img)
    if not peaks:
        return None
    if plate is None:
        _d, cx, cy = peaks[0]
        return DetectedCircle(cx, cy)
    cand = []
    for dens, cx, cy in peaks:
        dist = float(np.hypot(cx - plate.x, cy - plate.y))
        if dist <= max_dist:
            # 距离越近越优先；同距离时纹理密度高的优先。
            cand.append((dist, -dens, cx, cy))
    if not cand:
        return None
    cand.sort()
    # 只在最靠前的若干候选中选密度足够者，避免把盘子边缘当碗。
    for dist, neg_dens, cx, cy in cand[:3]:
        if -neg_dens >= 180.0:
            return DetectedCircle(cx, cy)
    _dist, _nd, cx, cy = cand[0]
    return DetectedCircle(cx, cy)


def detect_bowl_near(
    img: np.ndarray,
    anchor: tuple[float, float],
    *,
    max_dist: float = 75.0,
    min_density: float = 100.0,
) -> DetectedCircle | None:
    """在 agentview 中找离给定像素锚点（通常是 proprio 夹爪投影）最近的高纹理团块。

    用于识别“正被夹持的目标碗”：静态的另一个碗/饼干盒会远离夹爪投影，
    因此不会被误选。
    """
    if img is None or img.ndim != 3 or img.shape[2] < 3:
        return None
    peaks = _texture_peaks(img, min_density=min_density)
    ax, ay = anchor
    cand = []
    for dens, cx, cy in peaks:
        dist = float(np.hypot(cx - ax, cy - ay))
        if dist <= max_dist:
            cand.append((dist, -dens, cx, cy))
    if not cand:
        return None
    cand.sort()
    # 距离夹爪投影最近的候选；再要求纹理密度不要太低
    for dist, neg_dens, cx, cy in cand[:3]:
        if -neg_dens >= min_density:
            return DetectedCircle(cx, cy)
    _dist, _nd, cx, cy = cand[0]
    return DetectedCircle(cx, cy)


def held_bowl_visible(wrist_img: np.ndarray) -> bool:
    """判断腕相机画面中是否出现被夹爪举起的碗（纯 RGB 特征）。

    夹住碗时，碗体是画面中上部一块较大的低饱和、中低亮度、带花纹纹理
    的连通域（面积通常 4000~14000px）；空夹爪或只看到桌面/盘子时没有
    这样的团块。该判据用于在触发视觉伺服前确认“确实夹着东西”，避免
    把机械臂/夹爪/其他静止碗误当成搬运中的目标碗。
    """
    if wrist_img is None or wrist_img.ndim != 3 or wrist_img.shape[2] < 3:
        return False
    hsv = cv2.cvtColor(wrist_img, cv2.COLOR_RGB2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    gray = cv2.cvtColor(wrist_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (5, 5))
    mean2 = cv2.blur(gray * gray, (5, 5))
    lstd = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    mask = (
        (S < 30) & (V > 45) & (V < 185) & (lstd > 9)
    ).astype(np.uint8)
    n, _lab, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    h, w = wrist_img.shape[:2]
    for i in range(1, n):
        _x, _y, ww, hh, area = stats[i]
        if area < 0.06 * w * h:  # ~4000px at 256x256
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        # 被举起的碗通常在画面中上部（左/右取决于抓取姿态），排除底部桌面上的其他碗。
        if 20.0 < cx < 0.92 * w and 25.0 < cy < 0.55 * h:
            return True
    return False


# ---------------------------------------------------------------------------
# 比例伺服
# ---------------------------------------------------------------------------


def servo_action(
    plate: DetectedCircle,
    bowl: DetectedCircle,
    *,
    gripper: float = 1.0,
    dz: float = 0.0,
) -> tuple[np.ndarray, tuple[float, float]]:
    """根据图像误差计算 7 维 LIBERO 动作，并返回 (action, 图像误差)。

    图像误差定义 ``e = plate - bowl``：希望被夹持的碗（bowl）移动到盘子中心。
    闭环每步重测，因此比例增益/像素标定不要求精确。
    """
    ex = plate.x - bowl.x
    ey = plate.y - bowl.y
    dx_m = float(_INV_J[0, 0] * ex + _INV_J[0, 1] * ey)
    dy_m = float(_INV_J[1, 0] * ex + _INV_J[1, 1] * ey)
    ax = float(np.clip(dx_m / _ACTION_M_PER_UNIT, -_ACTION_LIMIT, _ACTION_LIMIT))
    ay = float(np.clip(dy_m / _ACTION_M_PER_UNIT, -_ACTION_LIMIT, _ACTION_LIMIT))
    action = np.array([ax, ay, dz, 0.0, 0.0, 0.0, gripper], dtype=np.float32)
    return action, (ex, ey)


def pixel_error(plate: DetectedCircle, bowl: DetectedCircle) -> float:
    return float(np.hypot(plate.x - bowl.x, plate.y - bowl.y))


# ---------------------------------------------------------------------------
# 腕相机视角（top-down）检测与伺服
# ---------------------------------------------------------------------------


def detect_plate_wrist(img: np.ndarray) -> DetectedCircle | None:
    """在腕相机图像中通过红色同心边纹 + 圆拟合检测盘子中心。

    仅用 bbox 中心在盘子被碗/夹爪部分遮挡、或红色包装盒混入时会偏；
    这里对每个候选红色连通域做 RANSAC 圆拟合，并检查圆心区域确有
    低饱和高亮白盘面，过滤包装盒/机械臂等非盘红色物体。
    """
    if img is None or img.ndim != 3 or img.shape[2] < 3:
        return None
    h, w = img.shape[:2]
    r = img[..., 0].astype(int)
    g = img[..., 1].astype(int)
    b = img[..., 2].astype(int)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    red = (((r - g) > 18) & ((r - b) > 12) & (r > 100)).astype(np.uint8)
    n, lab, stats, _cents = cv2.connectedComponentsWithStats(red, 8)
    yy, xx = np.ogrid[:h, :w]
    rng = np.random.default_rng(0)
    best = None
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < 300:
            continue
        if ww < 35 or hh < 35:
            continue
        ratio = ww / max(hh, 1)
        if not (0.55 <= ratio <= 1.8):
            continue
        # 排除贴着画面边缘的红色包装盒/机械臂部件
        if x <= 2 or y <= 2 or (x + ww) >= w - 2 or (y + hh) >= h - 2:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = np.stack([xs, ys], axis=1).astype(np.float64)
        if len(pts) > 420:
            sel = rng.choice(len(pts), 420, replace=False)
            pts_fit = pts[sel]
        else:
            pts_fit = pts
        fit = _fit_circle_ransac(
            pts_fit, iters=420, tol=4.0, r_min=28.0, r_max=120.0
        )
        if fit is None:
            continue
        cx, cy, cr, _inl = fit
        if not (8.0 <= cx <= w - 8.0 and 8.0 <= cy <= h - 8.0):
            continue
        dist = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - cr)
        inlier_frac = float((dist <= 4.0).mean())
        if inlier_frac < 0.42:
            continue
        # 盘子中心应有白色盘面（低饱和、高亮），排除红色包装盒等。
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (0.48 * cr) ** 2
        if int(disk.sum()) < 30:
            continue
        white_frac = float(((S < 42) & (V > 140))[disk].mean())
        if white_frac < 0.45:
            continue
        score = float(inlier_frac) * white_frac * float(area)
        if best is None or score > best[0]:
            best = (score, DetectedCircle(float(cx), float(cy), float(cr)))
    return None if best is None else best[1]

def _fit_circle_ransac(
    points: np.ndarray,
    *,
    iters: int = 260,
    tol: float = 4.0,
    r_min: float = 40.0,
    r_max: float = 115.0,
):
    rng = np.random.default_rng(0)
    best = None
    best_in = 0
    n = len(points)
    if n < 12:
        return None
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        (x1, y1), (x2, y2), (x3, y3) = points[idx]
        d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        if abs(d) < 1e-6:
            continue
        s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
        ux = (
            s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)
        ) / d
        uy = (
            s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)
        ) / d
        rad = float(np.hypot(x1 - ux, y1 - uy))
        if rad < r_min or rad > r_max:
            continue
        err = np.abs(np.hypot(points[:, 0] - ux, points[:, 1] - uy) - rad)
        inl = int((err < tol).sum())
        if inl > best_in:
            best_in = inl
            best = (float(ux), float(uy), rad, inl)
    return best


def detect_bowl_wrist(img: np.ndarray) -> DetectedCircle | None:
    """在腕相机图像中拟合被夹爪举起的花纹碗的圆轮廓中心。

    碗体是画面中上部的大块低饱和、中低亮度、强纹理连通域；去掉顶部
    夹爪黑条后，对碗沿轮廓点做 RANSAC 圆拟合，返回碗的圆心/半径。
    """
    if img is None or img.ndim != 3 or img.shape[2] < 3:
        return None
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (5, 5))
    mean2 = cv2.blur(gray * gray, (5, 5))
    lstd = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    mask = (
        (S < 34) & (V > 42) & (V < 188) & (lstd > 8)
    ).astype(np.uint8)
    mask[:38, :] = 0  # 去掉顶部夹爪黑条
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    cands = []
    for i in range(1, n):
        _x, _y, ww, hh, area = stats[i]
        if area < 1800:
            continue
        cx, cy = float(cents[i][0]), float(cents[i][1])
        if cy > 0.72 * h:
            continue
        # 被举起的碗在画面上半部；排除右下角桌面上的其他碗
        if cx < 0.05 * w and cy > 0.6 * h:
            continue
        cands.append((int(area), i, cx, cy))
    cands.sort(reverse=True)
    best = None
    for area, idx, _cx0, _cy0 in cands[:2]:
        comp = (lab == idx).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(
            comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not cnts:
            continue
        pts = cnts[0].reshape(-1, 2).astype(float)
        keep = []
        for px, py in pts:
            xi, yi = int(px), int(py)
            if xi < 3 or yi < 3 or xi > w - 4 or yi > h - 4:
                continue
            y0, y1 = max(0, yi - 4), min(h, yi + 5)
            x0, x1 = max(0, xi - 4), min(w, xi + 5)
            patch = comp[y0:y1, x0:x1]
            outside = patch == 0
            if not outside.any():
                continue
            # 碗外沿邻接的是米色桌面（饱和度较高），借此排除夹爪/阴影边界
            if float(np.median(S[y0:y1, x0:x1][outside])) > 28.0:
                keep.append((px, py))
        if len(keep) < 12:
            continue
        fit = _fit_circle_ransac(np.asarray(keep, dtype=float))
        if fit is None:
            continue
        ux, uy, rad, inl = fit
        if not (-20.0 <= ux <= w + 20.0 and -20.0 <= uy <= 0.7 * h):
            continue
        if best is None or inl > best[0]:
            best = (inl, DetectedCircle(float(ux), float(uy), float(rad)))
    return None if best is None else best[1]


# 腕相机（随夹爪移动）图像雅可比：由 LIBERO 腕相机安装标定得到：
# 机器人 +x 1m -> 图像 y -857px；机器人 +y 1m -> 图像 x +1058px。
# （固定机位相机标定常数，不依赖物体真值；闭环每步重测。）
_WRIST_PX_PER_M_X = 857.0
_WRIST_PX_PER_M_Y = 1058.0


def servo_action_wrist(
    bowl: DetectedCircle,
    plate: DetectedCircle,
    *,
    gripper: float = 1.0,
    dz: float = 0.0,
) -> tuple[np.ndarray, tuple[float, float]]:
    """腕相机图误差 e = plate - bowl -> 7 维动作（与 agentview 伺服独立）。"""
    ex = bowl.x - plate.x
    ey = bowl.y - plate.y
    # e = bowl - plate；希望盘子投影移到碗的固定锚点像素：Δpix = -e
    # 机器人 +x 使图像 y 减小，机器人 +y 使图像 x 增大。
    dx_m = -ey / _WRIST_PX_PER_M_X
    dy_m = ex / _WRIST_PX_PER_M_Y
    ax = float(np.clip(dx_m / _ACTION_M_PER_UNIT, -_ACTION_LIMIT, _ACTION_LIMIT))
    ay = float(np.clip(dy_m / _ACTION_M_PER_UNIT, -_ACTION_LIMIT, _ACTION_LIMIT))
    action = np.array([ax, ay, dz, 0.0, 0.0, 0.0, gripper], dtype=np.float32)
    return action, (ex, ey)


# ---------------------------------------------------------------------------
# 腕相机：桌面碗体（低饱和纹理大团块）圆拟合 —— 用于抓取对齐
# ---------------------------------------------------------------------------


def detect_bowl_body_wrist(
    img: np.ndarray,
    *,
    min_area: int = 800,
    top_margin: int = 42,
    min_fill: float = 0.65,
) -> DetectedCircle | None:
    """在腕相机中检测桌面上/近处的目标碗（黑白纹理圆形碗体）。

    与 ``detect_bowl_rim_wrist`` 依赖黄色细环不同，这里用碗体本身
    “低饱和 + 中低亮度 + 强局部纹理”分割出圆形大团块，再对轮廓做
    RANSAC 圆拟合。对桌面木纹、彩色饼干盒、白/红盘子都有较好区分度。
    """
    if img is None or img.ndim != 3 or img.shape[2] < 3:
        return None
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    S, V = hsv[..., 1], hsv[..., 2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (5, 5))
    mean2 = cv2.blur(gray * gray, (5, 5))
    lstd = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    mask = ((S < 40) & (V > 35) & (V < 215) & (lstd > 7)).astype(np.uint8)
    mask[: int(top_margin), :] = 0  # 去掉顶部夹爪黑条
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _cents = cv2.connectedComponentsWithStats(mask, 8)
    cands = []
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < min_area or ww < 20 or hh < 20:
            continue
        fill = area / max(1, ww * hh)
        # 碗体近似圆盘；细长/稀疏黑块（柜子、夹爪杆）fill 较低
        if fill < min_fill:
            continue
        cands.append((area * min(fill, 0.8), i, area, fill))
    cands.sort(reverse=True)
    best = None
    for _score, idx, _area, _fill in cands[:3]:
        comp = (lab == idx).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(
            comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not cnts:
            continue
        pts = cnts[0].reshape(-1, 2).astype(float)
        if len(pts) < 15:
            continue
        keep = (
            (pts[:, 0] > 2)
            & (pts[:, 0] < w - 3)
            & (pts[:, 1] > top_margin + 2)
            & (pts[:, 1] < h - 3)
        )
        pts = pts[keep]
        if len(pts) < 15:
            continue
        fit = _fit_circle_ransac(
            pts, iters=420, tol=4.0, r_min=24.0, r_max=140.0
        )
        if fit is None:
            continue
        ux, uy, rad, inl = fit
        if inl < 18:
            continue
        if not (-30.0 <= ux <= w + 30.0 and -30.0 <= uy <= h + 10.0):
            continue
        if best is None or inl > best[0]:
            best = (inl, DetectedCircle(float(ux), float(uy), float(rad)))
    return None if best is None else best[1]


# ---------------------------------------------------------------------------
# 腕相机：碗沿（黄色）圆拟合 + 相机反投影
# ---------------------------------------------------------------------------


def detect_bowl_rim_wrist(
    img: np.ndarray, *, y_max_frac: float = 0.55
) -> DetectedCircle | None:
    """用腕相机中碗沿的黄色圆弧拟合被夹持碗的圆心。

    夹持时碗在腕相机里很大且常被画面边缘/夹爪截断，直接对纹理连通域
    拟合圆心容易偏；而碗沿有清晰的黄色细环，对剩余可见圆弧做 RANSAC
    圆拟合可以得到稳定圆心，即使只看到 1/3 圆弧也足够。
    """
    if img is None or img.ndim != 3 or img.shape[2] < 3:
        return None
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((H >= 18) & (H <= 38) & (S >= 60) & (V >= 100)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask[int(y_max_frac * h):, :] = 0
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None
    pts = np.stack([xs, ys], axis=1).astype(float)
    fit = _fit_circle_ransac(pts, iters=420, tol=3.0, r_min=45.0, r_max=135.0)
    if fit is None:
        return None
    cx, cy, rad, inl = fit
    if inl < 40:
        return None
    return DetectedCircle(float(cx), float(cy), float(rad))


def unproject_camera(
    u: float,
    v: float,
    z: float,
    cam_pos: np.ndarray,
    cam_R: np.ndarray,
    fovy: float,
    width: int = 256,
    height: int = 256,
) -> np.ndarray:
    """像素 + 给定世界高度 z → 相机射线与水平面的世界交点。"""
    f = 0.5 * height / np.tan(np.deg2rad(float(fovy) / 2.0))
    d = np.array(
        [(u - 0.5 * width) / f, (v - 0.5 * height) / f, -1.0],
        dtype=np.float64,
    )
    rw = np.asarray(cam_R, dtype=np.float64) @ d
    t = (float(z) - float(np.asarray(cam_pos, dtype=np.float64)[2])) / float(rw[2])
    return np.asarray(cam_pos, dtype=np.float64) + t * rw


def project_camera(
    point: np.ndarray,
    cam_pos: np.ndarray,
    cam_R: np.ndarray,
    fovy: float,
    width: int = 256,
    height: int = 256,
) -> tuple[float, float]:
    """世界点 → 相机像素（用于调试/验证相机标定，不参与真值读取逻辑）。"""
    loc = np.asarray(cam_R, dtype=np.float64).T @ (
        np.asarray(point, dtype=np.float64)
        - np.asarray(cam_pos, dtype=np.float64)
    )
    denom = -float(loc[2])
    f = 0.5 * height / np.tan(np.deg2rad(float(fovy) / 2.0))
    u = 0.5 * width + f * float(loc[0]) / denom
    v = 0.5 * height + f * float(loc[1]) / denom
    return float(u), float(v)
