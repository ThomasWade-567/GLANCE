"""放大再认（builtin:objects 的 zoom）的测试：用假的模型，不联网、不需要屏幕。

运行：python -m tests.test_zoom
"""

import numpy as np

from glance.objects import ZOOM_SIDE, ObjectsPlugin
from tests.test_track import Ctx, background, with_dot

W, H = 1280, 720
SIDE = round(ZOOM_SIDE * W)


class OnlyClose:
    """只有放大看时才认得出：裁下来的小图里有白点（with_dot）就说是一辆车；整张和分块看什么也没有。"""

    device = "CPU"
    name = "car"

    def __init__(self):
        self.close = 0
        self.people = []

    def detect(self, img, min_score=0.5, classes=None, people=False):
        self.people.append(people)
        if img.shape[1] != SIDE:
            return []
        self.close += 1
        ys, xs = np.nonzero(img.min(axis=2) >= 250)
        if len(xs) == 0:
            return []
        x, y = int(xs.min()), int(ys.min())
        return [{"name": self.name, "score": 0.8, "bbox": [x, y, int(xs.max()) - x + 1, int(ys.max()) - y + 1]}]


def make(**options):
    det = OnlyClose()
    p = ObjectsPlugin({"tiles": 1, "zoom": True, **options}, detector_factory=lambda: det, start_thread=False)
    ctx = Ctx()
    p.setup(ctx)
    p.detector = det
    p.on_event({"type": "focus", "app": "player.exe"})
    return p, ctx, det


def show(p, ctx, frames, step=0.2):
    for f in frames:
        ctx.image, ctx.t = f, ctx.t + step
        p.step()


def dots(n, x=600, dx=4):
    bg = background()
    return [with_dot(bg, x + dx * i, 200) for i in range(n)]


def test_small_moving_thing_is_recognized_in_place():
    p, ctx, det = make()
    show(p, ctx, dots(20))
    assert det.close > 0
    e = ctx.events[0]
    assert e["type"] == "object" and e["names"] == "car"
    x, y, w, h = e["objects"][0]["bbox"]
    assert 600 <= x <= 680 and abs(y - 200) <= 2 and w <= 30 and h <= 30


def test_off_by_default():
    p, ctx, det = make(zoom=False)
    show(p, ctx, dots(20))
    assert det.close == 0 and ctx.events == []
    assert ObjectsPlugin({}, start_thread=False).zoom is None


def test_stopped_thing_stays_without_running_the_model():
    p, ctx, det = make()
    frames = dots(20)
    show(p, ctx, frames)
    show(p, ctx, frames[-1:] * 3)
    before, events = det.close, len(ctx.events)
    show(p, ctx, frames[-1:] * 20)
    assert det.close == before and len(ctx.events) == events  # 还在那里：不报消失
    assert [o["name"] for o in p.last[0]] == ["car"]
    show(p, ctx, [background()] * 10)
    assert ctx.events[-1]["names"] == ""  # 真的没了


def test_still_screen_and_unknown_things_cost_little():
    p, ctx, det = make()
    show(p, ctx, [background()] * 30)
    assert det.close == 0
    bg = background()
    blink = []
    for i in range(50):  # 10 秒里一直在闪、认不出的东西（加载圈、动画）
        img = bg.copy()
        img[200:216, 600:616] = 0 if i % 2 else 200
        blink.append(img)
    show(p, ctx, blink)
    assert det.close <= 6 and ctx.events == []  # 同一个地方 2 秒最多看一次


def test_camera_motion_is_not_zoomed():
    p, ctx, det = make()
    big = background(2 * W, H)
    show(p, ctx, [big[:, 12 * i:12 * i + W].copy() for i in range(20)])
    assert det.close == 0


def test_already_recognized_things_are_not_zoomed():
    p, ctx, det = make()
    frames = dots(20)
    plain = det.detect
    det.detect = lambda img, *a, **k: plain(img, *a, **k) if img.shape[1] == SIDE else [
        {"name": "car", "score": 0.9, "bbox": [590, 190, 110, 40]}]
    show(p, ctx, frames)
    assert det.close == 0


def test_people_only_in_listed_apps():
    p, ctx, det = make()
    show(p, ctx, dots(20))
    assert not any(det.people)
    p, ctx, det = make(people_apps=["player.exe"])
    show(p, ctx, dots(20))
    assert all(det.people)


def test_parked_find_does_not_stop_looking_elsewhere():
    """认出一个、它停着不动时，别处后来动的东西照样看；一个在动时也一样。"""
    for dx in (0, 4):
        p, ctx, det = make()
        show(p, ctx, dots(15))
        frames = [with_dot(f, 200 + 4 * i, 500) for i, f in enumerate(dots(15, x=656, dx=dx))]
        show(p, ctx, frames)
        assert len(p.last[0]) == 2, dx


def test_first_to_move_is_looked_at_first():
    """很多地方同时在动时，等得最久的先看：小的那个不会一直被变得更多的地方插队。"""
    p, ctx, det = make()
    rng = np.random.default_rng(0)
    frames = []
    for i, f in enumerate(dots(25)):
        for k in range(12):  # 十几处认不出的大动静，一处接一处冒出来
            if i >= k:
                f[320 + 100 * (k // 6):380 + 100 * (k // 6), 60 + 200 * (k % 6):120 + 200 * (k % 6)] = rng.integers(0, 200)
        frames.append(f)
    show(p, ctx, frames)
    assert any(o["name"] == "car" for o in p.last[0])


def test_find_that_left_without_a_visible_change_is_dropped():
    """暗画面里东西没了、那一小块却几乎没变：过几秒复查，认不出就不再算它在。"""
    p, ctx, det = make()
    frames = dots(20)
    show(p, ctx, frames)
    assert [o["name"] for o in p.last[0]] == ["car"]
    faint = np.clip(frames[-1].astype(int) - 8, 0, 255).astype(np.uint8)  # 白点暗到 247，检测器认不出，像素差却不到门槛
    show(p, ctx, [faint] * 25)
    assert not p.zoom.found and ctx.events[-1]["names"] == ""


def test_parked_find_survives_the_check():
    p, ctx, det = make()
    frames = dots(20)
    show(p, ctx, frames)
    for i in range(30):  # 别处有一点点变化，东西还在
        img = frames[-1].copy()
        img[700:704, 1000 + i:1004 + i] = 0
        show(p, ctx, [img])
    assert [o["name"] for o in p.last[0]] == ["car"] and ctx.events[-1]["names"] == "car"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
