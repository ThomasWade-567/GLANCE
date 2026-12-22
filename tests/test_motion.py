"""builtin:motion 的测试：用合成画面（一张很宽的随机纹理当「全景」，平移 = 转视角，放大 = 往前走），不需要屏幕。

运行：python -m tests.test_motion
"""

import logging
import math

import cv2
import numpy as np

from glance.motion import ZERO, MotionPlugin, Tracker, estimate, to_small, turn_text
from glance.textout import TextOutput

logging.getLogger("glance").setLevel(logging.CRITICAL)

W, H = 640, 360
FOV = 90.0


def equirect(seed: int, w: int = 2048, h: int = 1024) -> np.ndarray:
    """一张随机纹理的全景图（经纬度展开），当作四周的场景。"""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (h // 8, w // 8, 3), dtype=np.uint8)
    return cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 1.0)


PANO = equirect(1)
_xs, _ys = np.meshgrid(np.arange(W) - W / 2 + 0.5, np.arange(H) - H / 2 + 0.5)


def hud(frame: np.ndarray) -> np.ndarray:
    """画上不动的界面：左下角的血条和字、中间的准星。"""
    cv2.rectangle(frame, (20, H - 60), (260, H - 20), (40, 40, 200), -1)
    cv2.putText(frame, "HP 100", (30, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.line(frame, (W // 2 - 10, H // 2), (W // 2 + 10, H // 2), (255, 255, 255), 2)
    return frame


def view(yaw: float = 0.0, pitch: float = 0.0, zoom: float = 1.0, pano=PANO, fov: float = FOV) -> np.ndarray:
    """真实的针孔镜头站在场景中间看出去：yaw 向右为正、pitch 向上为正（度）；zoom > 1 = 以中心放大（当作往前走）。"""
    f = (W / 2) / math.tan(math.radians(fov) / 2) * zoom
    d = np.stack([_xs, -_ys, np.full_like(_xs, f)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    d = d @ np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]]).T @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]).T
    lon, lat = np.arctan2(d[..., 0], d[..., 2]), np.arcsin(np.clip(d[..., 1], -1, 1))
    mx = ((lon / np.pi + 1) / 2 * pano.shape[1]).astype(np.float32)
    my = ((0.5 - lat / np.pi) * pano.shape[0]).astype(np.float32)
    return hud(cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP))


def run(frames, fps=30.0, fov=FOV):
    """把一串画面喂给 Tracker，返回 [(时间, 事件)]。"""
    tracker = Tracker(fov=fov)
    out, prev, last = [], None, None
    for i, f in enumerate(frames):
        t = i / fps
        small = to_small(f)
        if prev is not None:
            last = estimate(prev, small, fov, last)
            out += [(t, e) for e in tracker.update(t, last, 1 / fps)]
        prev = small
    out += [(len(frames) / fps, e) for e in tracker.reset(len(frames) / fps)]
    return out


def still(yaw=0.0, n=15, **kw):
    return [view(yaw, **kw) for _ in range(n)]


def ramp(total: float, peak: float) -> list[float]:
    """从 0 转到 total 度：加速、匀速（每帧最多 peak 度）、减速，像人用鼠标转。"""
    out, v, pos, acc = [], 0.0, 0.0, peak / 4
    while pos < total - 1e-6:
        v = min(v + acc, peak, max(acc, (2 * acc * (total - pos)) ** 0.5))
        pos = min(pos + v, total)
        out.append(pos)
    return out


def test_estimate_angles_and_zoom():
    a = to_small(view(0))
    dx, dy, logs, _, _ = estimate(a, to_small(view(3)))
    assert abs(dx + 3) < 0.3 and abs(dy) < 0.3 and abs(logs) < 0.01, (dx, dy, logs)  # 向右转 3° = 画面内容左移 3°
    dx, dy, logs, _, _ = estimate(a, to_small(view(0, 2)))
    assert abs(dy - 2) < 0.3 and abs(dx) < 0.3, (dx, dy, logs)  # 抬头 2° = 内容下移 2°
    dx, dy, logs, _, _ = estimate(a, to_small(view(0, zoom=1.03)))
    assert abs(logs - math.log(1.03)) < 0.01 and abs(dx) < 0.3, (dx, dy, logs)
    assert estimate(a, a) == ZERO
    assert estimate(a, to_small(view(0, pano=equirect(2)))) in (None, ZERO)  # 画面整个换了：不算转动


def test_turn_left_40():
    frames = still() + [view(-y) for y in ramp(40, 2)] + still(-40)
    events = run(frames)
    assert len(events) == 1, events
    t, e = events[0]
    assert e["kind"] == "turn" and abs(e["yaw_deg"] + 40) < 3 and abs(e["pitch_deg"]) < 3, e
    assert e["text"] == "视角向左转约 40°", e
    assert e["duration_s"] < t - 0.5 + 0.1, (t, e)  # 停下约 0.3 秒后才报


def test_wide_fov_fast_turn():
    """视野 121°（射击游戏常见的 FOV 90 在 16:9 下）、每秒最快约 360° 的转身：边上的点比中间动得快几倍也要算对。"""
    frames = still(fov=121) + [view(y, fov=121) for y in ramp(90, 12)] + still(90, fov=121)
    (_, e), = run(frames, fov=121)
    assert abs(e["yaw_deg"] - 90) < 4, e


def test_turn_right_and_up():
    yaws, pitches = ramp(90, 4), ramp(20, 4)
    frames = still() + [view(y, pitches[min(i, len(pitches) - 1)]) for i, y in enumerate(yaws)] + still(90, pitch=20)
    (_, e), = run(frames)
    assert abs(e["yaw_deg"] - 90) < 6 and abs(e["pitch_deg"] - 20) < 3, e  # 斜着转时角度换算是近似的
    assert e["text"].startswith("视角向右转约 ") and e["text"].endswith("、向上约 20°"), e


def test_up_then_down_without_pause():
    """抬头后马上低头（中间不停）：要报两次，而不是合成一次互相抵消。"""
    ups = ramp(30, 2)
    frames = still() + [view(0, p) for p in ups] + [view(0, 30 - p) for p in ramp(30, 2)] + still()
    events = run(frames)
    assert [e["text"] for _, e in events] == ["视角向上约 30°", "视角向下约 30°"], events


def test_looking_down_is_not_strafing():
    frames = still() + [view(0, -p) for p in ramp(40, 3)] + still(pitch=-40)
    assert [e["kind"] for _, e in run(frames)] == ["turn"]


def test_small_jitter_is_ignored():
    frames = still() + [view(1.5 * (i % 2)) for i in range(30)] + still()
    assert run(frames) == []


def test_walk_forward_then_stop():
    rate = 0.5  # 每秒放大 e^0.5 倍
    walk = [view(zoom=math.exp(rate * i / 30)) for i in range(1, 46)]
    frames = still() + walk + still(zoom=math.exp(rate * 45 / 30), n=30)
    events = run(frames)
    kinds = [e["kind"] for _, e in events]
    assert kinds == ["move_start", "move_stop"], events
    (t0, start), (t1, stop) = events
    assert start["direction"] == "forward" and start["text"] == "开始往前走"
    assert 0.6 < t0 < 1.3, t0
    assert stop["text"] == "停下了（往前走了约 2 秒）" and 1.2 < stop["duration_s"] < 2.0, stop


def test_walk_backward():
    walk = [view(zoom=math.exp(-0.5 * i / 30) * 2) for i in range(1, 46)]
    kinds = [(e["kind"], e.get("direction")) for _, e in run(still(zoom=2.0) + walk)]
    assert kinds == [("move_start", "backward"), ("move_stop", "backward")], kinds


def test_turn_is_not_walking():
    """宽视野下转身，画面边上被拉伸，不能当成在往前/往后走。"""
    frames = still(fov=121) + [view(-y, fov=121) for y in ramp(180, 8)] + still(-180, fov=121)
    assert [e["kind"] for _, e in run(frames, fov=121)] == ["turn"]


def strafe_view(x: float) -> np.ndarray:
    """往左横着走了 x：远处（全景）几乎不动，近处的箱子（画面下半部分）向右移得快，中间的柱子移得更快（视差）。"""
    frame = view(-0.05 * x)
    near = cv2.warpAffine(NEAR, np.float32([[1, 0, x * 4 - 400], [0, 1, 0]]), (W, H - TOP), borderMode=cv2.BORDER_WRAP)
    frame[TOP:] = near
    pillar = cv2.warpAffine(PILLAR, np.float32([[1, 0, x * 9 - 600], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_WRAP)
    mask = pillar[..., 0] > 0
    frame[mask] = pillar[mask]
    return hud(frame)


TOP = H * 2 // 3  # 下面三分之一是近处的箱子
NEAR = cv2.resize(equirect(5)[:H - TOP], (W, H - TOP))
PILLAR = np.zeros((H, W, 3), np.uint8)
PILLAR[:, 250:330] = cv2.resize(equirect(6)[:H, :80], (80, H)) | 1  # | 1：不会是纯黑，方便做遮罩


def test_strafe_is_not_a_turn():
    frames = [strafe_view(0)] * 15 + [strafe_view(i * 0.8) for i in range(1, 46)] + [strafe_view(36)] * 30
    events = run(frames)
    assert [(e["kind"], e.get("direction")) for _, e in events] == [("move_start", "left"), ("move_stop", "left")], events
    assert events[0][1]["text"] == "开始往左横移" and events[1][1]["text"].startswith("停下了（往左横移了约 "), events


def rise_view(y: float) -> np.ndarray:
    """往上飞了 y：远处几乎不动，近处的地面（下半部分）往下移，越靠下移得越快（透视），柱子移得更快（视差）。"""
    frame = view(0, 0.05 * y)
    h = H - TOP
    rows, cols = np.mgrid[0:h, 0:W].astype(np.float32)
    frame[TOP:] = cv2.remap(NEAR, cols, (rows - y * 3 * (0.3 + rows / h)) % h, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    pillar = cv2.warpAffine(PILLAR, np.float32([[1, 0, 0], [0, 1, y * 8 - 600]]), (W, H), borderMode=cv2.BORDER_WRAP)
    mask = pillar[..., 0] > 0
    frame[mask] = pillar[mask]
    return hud(frame)


def test_rise_is_not_looking_up():
    """方块游戏里飞起来：是往上移动，不是抬头/往后走。"""
    frames = [rise_view(0)] * 15 + [rise_view(i * 0.8) for i in range(1, 31)] + [rise_view(24)] * 30
    events = run(frames)
    assert [(e["kind"], e.get("direction")) for _, e in events] == [("move_start", "up"), ("move_stop", "up")], events
    assert events[0][1]["text"] == "开始往上升", events
    frames = [rise_view(24)] * 15 + [rise_view(24 - i * 0.8) for i in range(1, 31)] + [rise_view(0)] * 30
    assert [(e["kind"], e.get("direction")) for _, e in run(frames)] == [("move_start", "down"), ("move_stop", "down")]


def test_scene_cut_is_not_a_turn():
    frames = still() + still(n=15, pano=equirect(3))
    assert run(frames) == []


def test_turn_text_english():
    from glance import i18n

    old = i18n.LANG if hasattr(i18n, "LANG") else None
    try:
        i18n.set_language("en")
        assert turn_text(-42, 0) == "View turned left about 40°"
        assert turn_text(91, -17) == "View turned right about 90°, down about 15°"
    finally:
        i18n.set_language(old or "zh")


class FakeCtx:
    def __init__(self, frames):
        self.frames = list(frames)
        self.events = []
        self.log = logging.getLogger("glance.test")

    def emit(self, type, **fields):
        self.events.append({"type": type, **fields})

    def grab(self, bbox=None, screen=None, window_at=None):
        return self.frames.pop(0) if self.frames else None


def drive(plugin, ctx, n, fps=30.0, start=0.0):
    for i in range(n):
        plugin.step(start + i / fps)


def test_plugin_emits_events_and_respects_apps():
    frames = still() + [view(-y) for y in ramp(60, 3)] + still(-60)
    p = MotionPlugin({"apps": ["Game.exe"]}, start_thread=False)
    ctx = FakeCtx(frames)
    p.setup(ctx)
    p.on_event({"type": "focus", "app": "chrome.exe", "screen": 1})
    drive(p, ctx, 5)
    assert len(ctx.frames) == len(frames) and ctx.events == []  # 不在 apps 里：不截图、不检测
    p.on_event({"type": "focus", "app": "game.exe", "screen": 1})
    drive(p, ctx, len(frames), start=1.0)
    assert [(e["type"], e["kind"], e["app"]) for e in ctx.events] == [("motion", "turn", "game.exe")], ctx.events
    assert abs(ctx.events[0]["yaw_deg"] + 60) < 6


def test_plugin_duplicate_frames_and_focus_change_end_walk():
    zooms = [math.exp(0.6 * i / 30) for i in range(40)]
    frames = []
    for z in zooms:  # 截图 15fps、插件 30fps：每张画面看到两次
        frames += [view(zoom=z)] * 2
    p = MotionPlugin({}, start_thread=False)
    ctx = FakeCtx(frames)
    p.setup(ctx)
    p.on_event({"type": "focus", "app": "game.exe", "screen": 1})
    drive(p, ctx, len(frames))
    assert [e["kind"] for e in ctx.events] == ["move_start"], ctx.events
    p.on_event({"type": "focus", "app": "explorer.exe", "screen": 1})
    ctx.frames = still()
    drive(p, ctx, 2, start=5.0)
    assert [e["kind"] for e in ctx.events] == ["move_start", "move_stop"] and ctx.events[1]["app"] == "game.exe", ctx.events


def test_frozen_picture_warns_once():
    p = MotionPlugin({}, start_thread=False)
    ctx = FakeCtx([view()] * 400)
    warnings = []
    ctx.log = type("L", (), {"info": lambda *a: None, "warning": lambda self, *a: warnings.append(a)})()
    p.setup(ctx)
    p.on_event({"type": "focus", "app": "game.exe", "screen": 1})
    drive(p, ctx, 400)  # 13 秒完全一样的画面
    assert len(warnings) == 1 and ctx.events == [], warnings


def test_console_line():
    lines = []
    out = TextOutput(console=False)
    out._write = lines.append
    out({"type": "motion", "kind": "turn", "text": "视角向左转约 40°", "app": "game.exe", "ts": 0})
    assert lines and lines[0].endswith("视角向左转约 40°"), lines


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
