"""内置插件 builtin:motion：视角/移动检测（v0.5）。

每秒约 30 次看前台窗口所在的屏幕，缩成灰度小图，用 OpenCV 光流算出整幅画面怎么动，变成很短的文字：

- 转视角：一次转完、停下后发一条 motion 事件，如「视角向左转约 40°」「视角向右转约 90°、向上约 15°」。
- 走动：画面持续向外扩散 = 往前走，向内收缩 = 往后退。开始时发「开始往前走」，停下时发「停下了（往前走了约 3 秒）」。

    {"name": "builtin:motion", "enabled": true, "options": {"apps": ["game.exe"], "fov": 90}}

- 角度是估计值：用视野角 fov（游戏设置里的水平视野，默认 90°）把画面移动的像素换算成角度。游戏全屏时最准。
- 普通软件里滚动网页、拖动地图也会被看成转视角/抬头低头，所以最好用 apps 只在某几个程序（游戏）里检测；
  不写 apps 就所有程序都检测。屏蔽的窗口是黑的，不会被看到。
- 画面上不动的部分（血条、小地图、准星）不参与计算；画面突然整个换掉（切场景、加载）时重新开始，不算转动。
- 只用 CPU，画面不出电脑。

python -m glance motion-test 录像.mp4 [--fov 90]：用录好的视频试一试，打印会发出的事件（调参数用）。
"""

import math
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

from .i18n import tr

FPS = 30.0  # 每秒看几次
WIDTH = 320  # 缩成多宽的小图再算光流
FOV = 90.0  # 水平视野角（度）
MIN_TURN = 10.0  # 一次转动至少多少度才发事件
STOP_S = 0.3  # 画面停住多久算「转完了」
MOVE_RATE = 0.1  # 画面每秒扩散/收缩多少（对数比例）算在走
MOVE_START_S = 0.4  # 持续走多久才算「开始走」（免得一晃就报）
RATE_WINDOW_S = 0.3  # 扩散速度取多长时间的平均
MOVE_STOP_S = 0.4  # 持续不走多久才算「停下」
MIN_PIXELS = 0.5  # 小图上一个点一帧至少动这么多像素才算在动
MAX_POINTS = 200
FROZEN_S = 10  # 在 apps 里的程序画面这么多秒完全不变：提醒一次截屏方式可能有问题
ZERO = (0.0, 0.0, 0.0, 0.0, 0.0)  # estimate() 的「没动」
PARALLAX = 0.25  # 各点水平移动角度的离散度超过它 = 近处比远处动得快（横移），不是转视角
VERT_MAX_SPREAD = 3.0  # 垂直离散度在 VERT_PARALLAX 和它之间 = 上升/下降（往前走时上下的点反向动，离散度远大于它）
VERT_PARALLAX = 0.4  # 垂直方向要求更高：方块游戏里抬头低头时约 1/3 的帧离散度超过 0.25
VERT_MAX_DEG = 1.5  # 一帧里画面上下移动超过这么多度：是在抬头低头，不是飞（实测飞起 p90 1.3°，抬头 p50 2°）
VERT_MAX_SCALE = 0.008  # 画面同时在放大/缩小（往前/后走，走路时画面会晃）：不算上升下降（实测走路 +0.017，飞 ≈0）
STRAFE_RATE = 3.0  # 横移时画面每秒平均移动多少度算在横着走
MIN_DEG = 0.1  # 一帧至少转这么多度才算在转


def to_small(bgr: np.ndarray, width: int = WIDTH) -> np.ndarray:
    """画面 -> 灰度小图（宽 width，保持比例）。"""
    h, w = bgr.shape[:2]
    size = (width, max(int(round(h * width / w)), 1))
    small = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small


def focal(width: int, fov: float) -> float:
    """视野角 fov（度）时，宽 width 的画面的焦距（像素）。"""
    return (width / 2) / math.tan(math.radians(fov) / 2)


def to_angles(pts: np.ndarray, w: int, h: int, f: float) -> np.ndarray:
    """小图上的点 -> (水平角, 垂直角)（度，以画面中心为 0）。

    视野宽时，转视角在画面边上比中间动得快好几倍；换成角度后，转多少度所有点就移多少度，才能拟合成一个整体的动作。
    """
    x, y = pts[:, 0] - w / 2, pts[:, 1] - h / 2
    az = np.degrees(np.arctan2(x, f))
    el = np.degrees(np.arctan2(y, f))
    return np.stack([az, el], axis=1).astype(np.float32)


def estimate(prev: np.ndarray, cur: np.ndarray, fov: float = FOV, guess=None):
    """两张灰度小图之间整幅画面的移动：(水平, 垂直, log_scale, 水平离散度, 垂直离散度)，前两个单位是度。

    水平 > 0 = 画面内容向右移（镜头向左转），垂直 > 0 = 内容向下移（镜头抬头），log_scale > 0 = 向外扩散（往前走）。
    离散度 = 各点水平移动角度的稳健标准差（MAD）/ 中位数：转视角时所有点移动的角度几乎一样（约 0.2）；
    横着走时近处的东西比远处动得快（视差），离散度大（1 以上）。
    没有可跟踪的纹理、或画面不动时返回 ZERO；画面整个换掉（跟丢）时返回 None。
    guess：上一帧的结果。转得快时（一帧十几度）光流直接找不到，先按上一帧的动作猜每个点去了哪里再找。
    """
    pts = cv2.goodFeaturesToTrack(prev, MAX_POINTS, 0.01, 8)
    if pts is None or len(pts) < 8:
        return ZERO
    if guess and (abs(guess[0]) >= 1 or abs(guess[1]) >= 1):
        result = _estimate(prev, cur, pts, fov, guess)
        if result is not None and result != ZERO:
            return result
    return _estimate(prev, cur, pts, fov, None)


def _estimate(prev, cur, pts, fov, guess):
    h, w = prev.shape[:2]
    f = focal(w, fov)
    if guess:  # 按上一帧的角度移动预测新位置
        a = to_angles(pts.reshape(-1, 2), w, h, f)
        az, el = np.radians(a[:, 0] + guess[0]), np.radians(a[:, 1] + guess[1])
        pred = np.stack([f * np.tan(np.clip(az, -1.5, 1.5)) + w / 2, f * np.tan(np.clip(el, -1.5, 1.5)) + h / 2], axis=1)
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, pred.reshape(-1, 1, 2).astype(np.float32), winSize=(21, 21),
                                                  maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    else:
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None, winSize=(21, 21), maxLevel=3)
    ok = status.ravel() == 1
    if ok.sum() < 0.3 * len(pts):
        return None
    p0, p1 = pts[ok].reshape(-1, 2), nxt[ok].reshape(-1, 2)
    moving = np.linalg.norm(p1 - p0, axis=1) >= MIN_PIXELS
    if moving.sum() < max(8, 0.2 * len(p0)):  # 动的点太少：不动的部分（界面、准星）占多数，算画面没动
        return ZERO
    a0, a1 = to_angles(p0[moving], w, h, f), to_angles(p1[moving], w, h, f)
    tol = max(math.degrees(math.atan(1.5 / f)), 0.2)  # 约 1.5 个像素
    m, inliers = cv2.estimateAffinePartial2D(a0, a1, ransacReprojThreshold=tol)
    if m is None:
        return None
    if inliers is not None and inliers.sum() < 0.3 * moving.sum():  # 动得乱七八糟（不是镜头在动）
        return ZERO
    scale = math.hypot(m[0, 0], m[1, 0])
    return (float(m[0, 2]), float(m[1, 2]), math.log(max(scale, 1e-6)),  # 角度坐标的原点就是画面中心
            _spread(a1[:, 0] - a0[:, 0]), _spread(a1[:, 1] - a0[:, 1]))


def _spread(flow: np.ndarray) -> float:
    """稳健的离散度：MAD / |中位数|（少数跟错的点不影响）。"""
    med = float(np.median(flow))
    mad = 1.4826 * float(np.median(np.abs(flow - med)))
    return mad / abs(med) if abs(med) > 1e-6 else float("inf")


class Tracker:
    """把每帧的移动攒成「一次转动」「开始/停止走动」。输入输出都不碰屏幕，方便测试。"""

    def __init__(self, fov: float = FOV, min_turn: float = MIN_TURN, stop_s: float = STOP_S, move_rate: float = MOVE_RATE,
                 move_start_s: float = MOVE_START_S, move_stop_s: float = MOVE_STOP_S, parallax: float = PARALLAX):
        self.fov = fov
        self.parallax = parallax
        self.min_turn = min_turn
        self.stop_s = stop_s
        self.move_rate = move_rate
        self.move_start_s = move_start_s
        self.move_stop_s = move_stop_s
        self._clear_turn()
        self.moving: str | None = None  # 正在走的方向 forward / backward
        self.move_since = 0.0
        self.rate = 0.0  # 平滑后的扩散速度（每秒）
        self.strafe_rate = 0.0  # 平滑后的横移速度（画面每秒移动的度数，往左走为正）
        self.rise_rate = 0.0  # 平滑后的上升速度（画面每秒移动的度数，往上为正）
        self.window: deque = deque()  # 最近 RATE_WINDOW_S 秒的 (时刻, log_scale, dt)
        self.candidate: tuple[str | None, float] = (None, 0.0)  # (想变成的走动状态, 从什么时候开始)

    def _clear_turn(self) -> None:
        self.yaw = 0.0  # 这次转动累计的角度：右为正
        self.pitch = 0.0  # 上为正
        self.side = 0.0  # 这段时间里被当成横移的水平移动（度）
        self.turn_start: float | None = None
        self.last_move = 0.0
        self.peak = (0.0, 0.0, 0.0)  # 转得最远时的 (yaw, pitch, 时刻)，方向反过来时用来拆成两次

    def _check_reverse(self, t: float) -> list[dict]:
        """方向反过来（如抬头后马上低头）：从最远处往回超过 min_turn 时，先把到最远处为止算一次转动，剩下的接着算。"""
        py, pp, pt = self.peak
        for cur, peak in ((self.yaw, py), (self.pitch, pp)):
            if abs(peak) >= self.min_turn and (peak - cur) * math.copysign(1, peak) >= self.min_turn:
                rest_yaw, rest_pitch = self.yaw - py, self.pitch - pp
                self.yaw, self.pitch, self.last_move = py, pp, pt
                out = self._end_turn()
                self.yaw, self.pitch, self.turn_start, self.last_move = rest_yaw, rest_pitch, pt, t
                self.peak = (rest_yaw, rest_pitch, t)
                return out
        if abs(self.yaw) > abs(py) or abs(self.pitch) > abs(pp):
            self.peak = (self.yaw if abs(self.yaw) > abs(py) else py, self.pitch if abs(self.pitch) > abs(pp) else pp, t)
        return []

    def update(self, t: float, motion, dt: float) -> list[dict]:
        """喂一帧：motion 是 estimate() 的结果，dt 是和上一张不同画面隔了几秒。返回要发的事件。"""
        if motion is None:  # 跟丢了：画面整个换了
            return self.reset(t)
        out = []
        dx, dy, logs, spread, vspread = (tuple(motion) + (0.0,))[:5]
        strafe = rise = 0.0
        if abs(dx) >= MIN_DEG and abs(dx) >= abs(dy) and spread > self.parallax:  # 视差：横着走，水平方向不算转视角
            strafe, dx = dx, 0.0
        elif (MIN_DEG <= abs(dy) <= VERT_MAX_DEG and abs(dy) > abs(dx) and abs(logs) < VERT_MAX_SCALE
              and not (abs(self.pitch) >= self.min_turn and (self.pitch > 0) == (dy > 0))  # 快速抬头/低头的尾巴
              and (max(self.parallax, VERT_PARALLAX) < vspread < VERT_MAX_SPREAD
                   or self.moving == ("up" if dy > 0 else "down"))):  # 已经在升/降：同方向的帧都算（视差时大时小）
            rise, dy, logs = dy, 0.0, 0.0  # 视差：在上升/下降（飞、跳、落地），不算抬头低头，也不算前后走
        if abs(dx) >= MIN_DEG or abs(dy) >= MIN_DEG or strafe or rise:
            if self.turn_start is None:
                self.turn_start = t
            self.yaw -= dx  # 镜头向右转，画面内容向左移
            self.pitch += dy  # 镜头抬头，画面内容向下移
            self.side += strafe
            self.last_move = t
            out += self._check_reverse(t)
        out += self.tick(t)
        if dt > 0:  # 扩散速度、横移速度取最近 0.3 秒的平均
            self.window.append((t, logs, strafe, dt, rise))
            while self.window and t - self.window[0][0] >= RATE_WINDOW_S:
                self.window.popleft()
            total = sum(x[3] for x in self.window)
            self.rate = sum(x[1] for x in self.window) / total
            self.strafe_rate = sum(x[2] for x in self.window) / total
            self.rise_rate = sum(x[4] for x in self.window) / total
        want = self._want(1.0)
        if want is None and self.moving:
            want = self._want(0.5)  # 快停但没停：保持（来回跳的缓冲）
            want = self.moving if want == self.moving else None
        before = self.moving
        out += self._move(t, want)
        started = self.moving in ("up", "down") and self.moving != before  # 真的发了「开始往上升/下降」
        if started and self.turn_start is not None and (self.pitch > 0) == (self.moving == "up"):
            self.pitch = 0.0  # 刚认出在升/降：之前算成抬头/低头的那点其实是升降，不报成转视角
            if abs(self.yaw) < MIN_DEG:
                self.turn_start = None
            self.peak = (self.yaw, 0.0, t)
        return out

    def _want(self, k: float) -> str | None:
        """现在像在往哪走：forward / backward（画面扩散/收缩）、left / right（横移），都不像时 None。k 是门槛的倍数。"""
        if abs(self.rise_rate) > STRAFE_RATE * k:
            return "up" if self.rise_rate > 0 else "down"  # 镜头往上升，画面内容向下移
        if abs(self.rate) > self.move_rate * k:
            return "forward" if self.rate > 0 else "backward"
        if abs(self.strafe_rate) > STRAFE_RATE * k:
            return "left" if self.strafe_rate > 0 else "right"  # 往左走，画面内容向右移
        return None

    def tick(self, t: float) -> list[dict]:
        """时间到了没有：画面停住够久就结束这次转动。"""
        if self.turn_start is not None and t - self.last_move >= self.stop_s:
            return self._end_turn()
        return []

    def reset(self, t: float) -> list[dict]:
        """换窗口、跟丢、暂停：结束正在进行的转动和走动。"""
        out = self._end_turn() if self.turn_start is not None else []
        if self.moving:
            out.append(self._move_event(t, "move_stop", self.moving))
            self.moving = None
        self.rate = self.strafe_rate = self.rise_rate = 0.0
        self.window.clear()
        self.candidate = (None, 0.0)
        return out

    def _end_turn(self) -> list[dict]:
        yaw, pitch, dur = self.yaw, self.pitch, self.last_move - (self.turn_start or self.last_move)
        if abs(self.side) > abs(yaw):  # 这一段主要是横着走：个别看起来像转动的帧也算横移
            yaw = 0.0
        self._clear_turn()
        if max(abs(yaw), abs(pitch)) < self.min_turn:
            return []
        return [{"kind": "turn", "yaw_deg": round(yaw, 1), "pitch_deg": round(pitch, 1), "duration_s": round(dur, 2),
                 "text": turn_text(yaw, pitch, self.min_turn)}]

    def _move(self, t: float, want: str | None) -> list[dict]:
        if want == self.moving:
            self.candidate = (None, 0.0)
            return []
        if self.candidate[0] != want or self.candidate[1] == 0.0:
            self.candidate = (want, t)
        wait = self.move_start_s if want else self.move_stop_s
        if t - self.candidate[1] < wait:
            return []
        out = []
        if self.moving:  # 走了多久算到开始停下的那一刻
            out.append(self._move_event(self.candidate[1], "move_stop", self.moving))
        self.moving, self.move_since = want, self.candidate[1]
        self.candidate = (None, 0.0)
        if want:
            out.append(self._move_event(t, "move_start", want))
        return out

    def _move_event(self, t: float, kind: str, direction: str) -> dict:
        zh, en = MOVE_WORDS[direction]
        if kind == "move_start":
            return {"kind": kind, "direction": direction, "duration_s": 0.0,
                    "text": tr("开始" + zh, "Started " + en)}
        dur = max(t - self.move_since, 0.0)
        secs = max(round(dur), 1)
        return {"kind": kind, "direction": direction, "duration_s": round(dur, 2),
                "text": tr("停下了（{w}了约 {s} 秒）", "Stopped ({w} for about {s} s)", w=tr(zh, en), s=secs)}


MOVE_WORDS = {  # 方向 -> (中文, 英文)
    "forward": ("往前走", "moving forward"),
    "backward": ("往后退", "moving backward"),
    "left": ("往左横移", "moving left"),
    "right": ("往右横移", "moving right"),
    "up": ("往上升", "moving up"),
    "down": ("往下降", "moving down"),
}


def _deg(x: float) -> int:
    return max(int(round(abs(x) / 5) * 5), 5)  # 取整到 5°，估计值不装精确


def turn_text(yaw: float, pitch: float, min_turn: float = MIN_TURN) -> str:
    """如「视角向左转约 40°、向上约 15°」。"""
    parts = []
    if abs(yaw) >= min_turn:
        parts.append(tr("向右转约 {d}°", "right about {d}°", d=_deg(yaw)) if yaw > 0 else tr("向左转约 {d}°", "left about {d}°", d=_deg(yaw)))
    if abs(pitch) >= min_turn:
        parts.append(tr("向上约 {d}°", "up about {d}°", d=_deg(pitch)) if pitch > 0 else tr("向下约 {d}°", "down about {d}°", d=_deg(pitch)))
    return tr("视角", "View turned ") + tr("、", ", ").join(parts)


class MotionPlugin:
    """builtin:motion。options 见模块说明和 README。"""

    PLUGIN = {"name": "builtin:motion", "events": ["focus"]}

    def __init__(self, options: dict, start_thread: bool = True):
        self.fps = min(max(float(options.get("fps", FPS)), 1.0), 60.0)
        self.width = max(int(options.get("width", WIDTH)), 64)
        apps = options.get("apps") or []
        self.apps = {str(a).lower() for a in (apps if isinstance(apps, list) else [apps])}
        self.tracker = Tracker(fov=min(max(float(options.get("fov", FOV)), 10.0), 170.0),
                               min_turn=float(options.get("min_turn_deg", MIN_TURN)),
                               stop_s=float(options.get("stop_s", STOP_S)),
                               move_rate=float(options.get("move_rate", MOVE_RATE)),
                               parallax=float(options.get("parallax", PARALLAX)))
        self.start_thread = start_thread
        self.ctx = None
        self.app = ""
        self.screen: int | None = None
        self.prev: np.ndarray | None = None
        self.prev_t = 0.0
        self._app = ""  # prev 是哪个程序的画面
        self.last_motion = None  # 上一帧的 estimate() 结果，转得快时用来猜下一帧
        self.warned_frozen = False
        self.changed_t = 0.0  # 画面上一次变的时刻
        self.runs = 0
        self.total_ms = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def setup(self, ctx) -> None:
        self.ctx = ctx
        ctx.log.info(tr("视角/移动检测：每秒 %g 次，只在本机处理%s", "Motion detection: %g looks/s, processed on this computer only%s"),
                     self.fps, tr("，只看 ", ", only in ") + ", ".join(sorted(self.apps)) if self.apps else "")
        if self.start_thread:
            self._thread = threading.Thread(target=self._loop, name="motion", daemon=True)
            self._thread.start()

    def on_event(self, event: dict) -> None:
        if event.get("type") == "focus":
            with self._lock:
                self.app = event.get("app") or ""
                self.screen = event.get("screen")

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)
        if self.ctx is not None and self.runs:
            self.ctx.log.info(tr("视角/移动检测：看了 %d 次，平均每次 %.1f 毫秒", "Motion detection: %d looks, %.1f ms each on average"),
                              self.runs, self.total_ms / self.runs)

    def _loop(self) -> None:
        every = 1.0 / self.fps
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self.step(started)
            except Exception as e:  # 出错只写一行提示，下一帧接着看
                self.ctx.log.warning(tr("视角/移动检测出错：%s", "Motion detection error: %s"), e)
            self._stop.wait(max(every - (time.monotonic() - started), 0))

    def step(self, t: float) -> None:
        """看一帧（测试里直接调用它）。"""
        with self._lock:
            screen, app = self.screen, self.app
        if self.apps and app.lower() not in self.apps:
            self._restart(t, app)
            return
        img = self.ctx.grab(screen=screen) if screen else self.ctx.grab()
        if img is None:
            return
        started = time.perf_counter()
        small = to_small(img, self.width)
        if self.prev is None or self.prev.shape != small.shape or self._app != app:
            self._restart(t, app)
            self.prev, self.prev_t, self.changed_t = small, t, t
            return
        if not np.any(cv2.absdiff(small, self.prev) > 2):  # 同一张画面（截图还没更新，或画面真的不动）
            self._emit(self.tracker.tick(t), app)
            if t - self.changed_t >= FROZEN_S and not self.warned_frozen:
                self.warned_frozen = True  # 游戏画面一般总有点动静：很久完全不变，多半是截屏方式拿不到游戏画面
                self.ctx.log.warning(tr("视角/移动检测：%s 的画面 %d 秒完全没变，可能是截屏方式拿不到游戏画面，"
                                        "可以试试启动时加 --backend mss、用白名单模式只勾选这个游戏（会用 wgc 截窗口），或把游戏改成窗口模式",
                                        "Motion detection: %s's picture hasn't changed at all for %d s; the capture method may "
                                        "not see the game. Try --backend mss, allow mode with only this game ticked (captures the window with wgc), or run the game windowed"), app, FROZEN_S)
            if t - self.prev_t < 0.2:  # 截图可能只是还没更新：先不算
                return
            self._emit(self.tracker.update(t, ZERO, t - self.prev_t), app)  # 画面真的不动
            self.prev_t, self.last_motion = t, None
            return
        self.changed_t = t
        motion = estimate(self.prev, small, self.tracker.fov, self.last_motion)
        events = self.tracker.update(t, motion, t - self.prev_t)
        self.prev, self.prev_t, self.last_motion = small, t, motion
        self.runs += 1
        self.total_ms += (time.perf_counter() - started) * 1000
        self._emit(events, app)

    def _restart(self, t: float, app: str) -> None:
        """换了程序或不在 apps 里：结束正在进行的转动/走动，从头开始。"""
        self._emit(self.tracker.reset(t), self._app)
        self.prev, self._app, self.last_motion = None, app, None

    def _emit(self, events: list[dict], app: str) -> None:
        for e in events:
            self.ctx.emit("motion", app=app, **e)


def motion_test(argv: list[str]) -> int:
    """python -m glance motion-test 录像.mp4 [--fov 90] ...：用录好的视频试一试。"""
    import argparse

    parser = argparse.ArgumentParser(prog="glance motion-test",
                                     description=tr("用录好的视频试视角/移动检测，打印会发出的事件",
                                                    "Try motion detection on a recorded video and print the events it would send"))
    parser.add_argument("video")
    parser.add_argument("--fov", type=float, default=FOV, help=tr("水平视野角（度）", "horizontal field of view (degrees)"))
    parser.add_argument("--fps", type=float, default=FPS, help=tr("每秒看几次", "looks per second"))
    parser.add_argument("--min-turn", type=float, default=MIN_TURN, help=tr("至少转多少度才报", "smallest turn to report (degrees)"))
    parser.add_argument("--move-rate", type=float, default=MOVE_RATE, help=tr("走动的灵敏度（越小越灵敏）", "walking threshold (smaller = more sensitive)"))
    parser.add_argument("--parallax", type=float, default=PARALLAX,
                        help=tr("离散度超过它算横移、不算转视角", "spread above this = strafing, not turning"))
    parser.add_argument("--verbose", action="store_true", help=tr("打印每一帧的移动", "print the motion of every frame"))
    args = parser.parse_args(argv)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(tr("{p}：打不开这个视频", "{p}: can't open this video", p=args.video))
        return 1
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(int(round(video_fps / args.fps)), 1)  # 视频帧率比 fps 高时跳着看，和实际运行一样
    tracker = Tracker(fov=args.fov, min_turn=args.min_turn, move_rate=args.move_rate, parallax=args.parallax)
    prev, prev_t, n, total_ms, looks, last = None, 0.0, 0, 0.0, 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if (n - 1) % step:
            continue
        t = (n - 1) / video_fps
        started = time.perf_counter()
        small = to_small(frame)
        events = []
        if prev is not None:
            motion = estimate(prev, small, args.fov, last)
            last = motion
            events = tracker.update(t, motion, t - prev_t)
            if args.verbose:
                print(f"{t:7.2f}s  " + ("lost" if motion is None else "dx {:6.2f}° dy {:6.2f}° scale {:+.4f} spread {:.2f}/{:.2f}".format(*motion))
                      + f"  rate {tracker.rate:+.3f} strafe {tracker.strafe_rate:+.2f} rise {tracker.rise_rate:+.2f}")
        prev, prev_t = small, t
        total_ms += (time.perf_counter() - started) * 1000
        looks += 1
        for e in events:
            print(f"{t:7.2f}s  {e['text']}")
    for e in tracker.reset(prev_t):
        print(f"{prev_t:7.2f}s  {e['text']}")
    if looks:
        print(tr("看了 {n} 帧，平均每帧 {ms:.1f} 毫秒", "{n} frames, {ms:.1f} ms each on average", n=looks, ms=total_ms / looks))
    return 0


if __name__ == "__main__":
    sys.exit(motion_test(sys.argv[1:]))
