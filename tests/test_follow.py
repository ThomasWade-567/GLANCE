"""盯住一个东西（follow）的测试：画出来的画面、假的窗口和检测模型，不需要屏幕。"""

import json
import logging
import tempfile
from pathlib import Path

import cv2
import numpy as np

from glance import mcp
from glance.follow import LOST_S, PAUSE_S, Follower, FollowLoop, small
from glance.track import overlap

W, H = 960, 540
FPS = 24


def texture(seed, w, h):
    rng = np.random.default_rng(seed)
    t = sum(cv2.resize(rng.random((h // k + 1, w // k + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) for k in (4, 10, 30))
    return cv2.cvtColor((t / t.max() * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


BACK = texture(1, 2400, 1400)
THING = texture(2, 90, 70) // 2 + np.uint8([90, 20, 0])


def scene(cam=(0, 0), at=(1200, 700), angle=0.0, hide=False):
    """镜头左上角在 (720, 430) + cam 时看到的画面，和东西的框。at：东西中心在背景上的位置。"""
    world = BACK.copy()
    x, y = round(at[0] - 45), round(at[1] - 35)
    if not hide:
        world[y:y + 70, x:x + 90] = THING
    m = cv2.getRotationMatrix2D((720 + cam[0] + W / 2, 430 + cam[1] + H / 2), angle, 1.0)
    m[:, 2] -= (720 + cam[0], 430 + cam[1])
    c = m[:, :2] @ at + m[:, 2]
    return cv2.warpAffine(world, m, (W, H)), [c[0] - 45, c[1] - 35, 90, 70]


def shake(t):
    return 40 * np.sin(9 * t), 30 * np.cos(13 * t), 3 * np.sin(8 * t)


def play(frames, seconds, f=None):
    """frames(t) -> (画面, 真正的框)。返回 (Follower, [(时间, 变化)], 最后真正的框)。"""
    out, box = [], None
    for i in range(round(seconds * FPS)):
        t = i / FPS
        img, box = frames(t)
        if f is None:
            f = Follower(img, box, t)
            continue
        out += [(t, c) for c in f.step(small(img), t)]
        if f.over:
            break
    return f, out, box


def kinds(out):
    return [c["change"] for _, c in out]


def test_shaking_view_keeps_hold_and_says_nothing():
    f, out, box = play(lambda t: scene(shake(t)[:2], angle=shake(t)[2]), 4)
    assert not out and overlap(f.bbox(), box) > 0.75, (out, f.bbox(), box)


def test_moving_by_itself_while_the_view_shakes():
    def frames(t):
        return scene(shake(t)[:2], (1000 + 130 * min(t, 2.5), 700), shake(t)[2])

    f, out, box = play(frames, 5)
    assert kinds(out) == ["moving", "stopped"] and out[0][1]["direction"] == "right", out
    assert out[0][0] < 1.6 and 2.5 < out[1][0] < 4 and overlap(f.bbox(), box) > 0.6


def test_camera_following_the_thing():
    """镜头跟着它走：它在画面里没挪地方，其实在动。"""
    f, out, _ = play(lambda t: scene((-200 + 130 * t, 0), (1000 + 130 * t, 700)), 2.5)
    assert kinds(out) == ["moving"] and out[0][1]["direction"] == "right", out


def test_leaving_the_view_ends_it_but_a_quick_swing_does_not():
    f, out, _ = play(lambda t: scene((250 * t, 0)), 5)
    assert kinds(out) == ["left"] and f.over == "left" and out[0][1]["direction"] == "left", out
    f, out, box = play(lambda t: scene((700 if 1 <= t < 1.6 else 0, 0)), 3.5)
    assert "left" not in kinds(out) and "lost" not in kinds(out) and overlap(f.bbox(), box) > 0.6, (out, f.bbox(), box)


def test_hidden_then_back_or_lost():
    f, out, box = play(lambda t: scene(shake(t)[:2], hide=1 <= t < 2.6), 4.5)
    assert kinds(out) == ["hidden", "back"] and overlap(f.bbox(), box) > 0.6, (out, f.bbox(), box)
    f, out, _ = play(lambda t: scene(shake(t)[:2], hide=t >= 1), 6)
    assert kinds(out) == ["hidden", "lost"] and f.over == "lost" and out[1][0] - 1 >= LOST_S, out


def test_still_interface_on_top_does_not_count_as_background():
    def frames(t):
        img, box = scene(shake(t)[:2])
        img[:90], img[-90:] = BACK[:90, :W], BACK[200:290, :W]  # 上下两条不动的界面
        return img, box

    _, out, _ = play(frames, 4)
    assert not out, out


def test_detector_corrects_the_box():
    img, box = scene()
    f = Follower(img, [box[0] + 20, box[1] + 15, 70, 60], 0.0, "cup")
    f.step(small(img), 0.1)
    car = {"name": "cup", "score": 0.9, "bbox": [round(v) for v in box]}
    assert f.anchor([{**car, "bbox": [5, 5, 80, 80]}, car], 0.1, img) is car
    assert overlap(f.bbox(), box) > 0.95
    assert f.anchor([car], 0.1, img) and not f.step(small(img), 0.2)  # 校正框不算它自己动了


def test_detector_says_it_is_gone():
    img, box = scene()
    cup = {"name": "cup", "score": 0.9, "bbox": [round(v) for v in box]}
    f = Follower(img, box, 0.0, "cup")
    for i in range(1, 12):  # 几次没认出来，样子没变：还是它
        f.step(small(img), i / 10, img)
        f.anchor([cup] if i <= 8 else [], i / 10, img)
        assert f.lost is None, i
    f.anchor([cup], 1.1, img)
    f.box[0] -= 1.5 * f.box[2]  # 一点点跟偏到背景上了
    f.like = f._patch(small(img), f.box)
    for i in range(12, 17):
        f.step(small(img), i / 10, img)
        f.anchor([], i / 10, img)
        assert (f.lost is not None) == (i >= 14), i
    f.step(small(img), 1.7, img)
    assert f.anchor([cup], 1.7, img) and f.lost is None


def test_what_covers_it_is_not_taken_for_it():
    """认出它的那幅画面是挡住之前的，或者挡住它的东西也被认出来了：都不能说明它还在。"""
    img, box = scene()
    covered, _ = scene(hide=True)
    b = [round(v) for v in box]
    f = Follower(img, box, 0.0, "cup")
    for i in range(1, 5):
        f.step(small(img), i / 10, img)
        assert f.anchor([{"name": "cup", "score": 0.9, "bbox": b}], i / 10, img)
    out = f.step(small(covered), 0.5, covered)
    assert f.lost is not None and f.anchor([{"name": "cup", "score": 0.9, "bbox": b}], 0.4, img) is None and f.lost is not None
    for i in range(6, 17):
        out += f.step(small(covered), i / 10, covered)
        assert f.anchor([{"name": "tv", "score": 0.6, "bbox": b}], i / 10, covered) is None and f.lost is not None
    for i in range(17, 20):
        out += f.step(small(img), i / 10, img)
    assert [e["change"] for e in out] == ["hidden"]  # 样子像它，但检测模型平时认得它，等它再认一次才说回来了
    f.anchor([{"name": "cup", "score": 0.9, "bbox": b}], 1.9, img)
    assert [e["change"] for e in f.step(small(img), 2.0, img)] == ["back"]


def test_a_wrong_guess_nearby_does_not_restart_the_clock():
    """跟丢后旁边有个叫法一样的东西，只认出来一次：不算找回来，3 秒还是从跟丢时算起。"""
    img, box = scene()
    covered, _ = scene(hide=True)
    b = [round(v) for v in box]
    beside = {"name": "cup", "score": 0.5, "bbox": [b[0] + 100, b[1], b[2], b[3]]}
    covered[b[1]:b[1] + b[3], b[0] + 100:b[0] + 100 + b[2]] = THING
    f, out = Follower(img, box, 0.0, "cup"), []
    for i in range(1, 60):
        now, shot = i / 10, img if i < 10 else covered
        out += [(now, e["change"]) for e in f.step(small(shot), now, shot)]
        if f.over:
            break
        f.anchor([{"name": "cup", "score": 0.9, "bbox": b}] if i < 10 else [beside] if i == 18 else [], now, shot)
    assert [c for _, c in out] == ["hidden", "lost"] and out[-1][0] <= 4.2, out


def test_partly_out_then_gone_is_left_not_lost():
    """露出一半时检测模型只圈露出来的部分，框总在画面里；这样出去的也是离开。"""
    f, out, w = None, [], None
    for i in range(80):
        t = i / 20
        img, box = scene((-max(t - 1, 0) * 700, 0))
        x0, x1 = max(box[0], 0), min(box[0] + box[2], img.shape[1])
        seen = {"name": "cup", "score": 0.9, "bbox": [round(x0), round(box[1]), round(x1 - x0), round(box[3])]}
        if f is None:
            f = Follower(img, box, t, "cup")
            continue
        out += f.step(small(img), t, img)
        if f.over:
            break
        f.anchor([seen] if x1 - x0 > 8 else [], t, img)
    assert out[-1]["change"] == "left" and out[-1]["direction"] in ("left", "right"), out


# ---- FollowLoop 和 MCP ----


class Detector:
    def __init__(self, found=()):
        self.found = list(found)

    def detect(self, img, min_score, classes=None, people=False):
        assert people
        return [dict(o) for o in self.found]


class Objects:
    people_apps = set()

    def __init__(self, found=(), raw=()):
        self.found, self.detector = list(found), Detector(raw)

    def look_at(self, img):
        return [dict(o) for o in self.found], ""


class Ctx:
    log, bus = logging.getLogger("test"), None

    def __init__(self):
        self.t, self.emitted = 1000.0, []
        self.img, self.box = scene()
        self.wins = [{"id": 1, "app": "player.exe", "title": "v", "rect": (100, 50, 100 + W, 50 + H), "minimized": False, "layered": False, "seen": True}]

    def now(self):
        return self.t

    def windows(self):
        return self.wins

    def grab(self, bbox=None, **_):
        return None if bbox is None else self.img[:bbox[3], :bbox[2]].copy()

    def recent(self, *_):
        return []

    def scene(self):
        return None

    def emit(self, type, **fields):
        self.emitted.append((type, fields))


CUP = {"name": "cup", "score": 0.9, "bbox": [435, 235, 90, 70]}
RAW = {**CUP, "bbox": [115, 125, 90, 70]}  # 检测模型看的是以它为中心、边长 320 的一块
AT = {"x": 100 + 480, "y": 50 + 270}  # 屏幕坐标
SIZE = {"width": 90, "height": 70}


def make(objects=None):
    ctx, told = Ctx(), []
    plugin = objects or Objects([CUP], [RAW])
    return FollowLoop(ctx, lambda: plugin, lambda e, client: told.append((e, client)), threaded=False), ctx, told


def run(loop, ctx, frames, seconds):
    for i in range(round(seconds * FPS)):
        ctx.t += 1 / FPS
        ctx.img, ctx.box = frames(i / FPS)
        loop.step()


def test_start_by_point_name_or_box():
    loop, ctx, _ = make()
    assert "following cup in player.exe, now at (580,320) size 90x70, center" in loop.start(AT)
    assert "following cup" in loop.start({"what": "Cup"})
    assert 'no "car" recognized in player.exe now (recognized: cup)' in loop.start({"what": "car"})
    assert "nothing recognized at that point" in loop.start({"x": 150, "y": 100})
    out = loop.start({"x": 300, "y": 300, "width": 80, "height": 80, "what": "red valve"})
    assert "following red valve" in out and "doesn't know what it is" in out
    assert loop.line().startswith("following: red valve in player.exe")
    assert "stopped as asked" in loop.stop() and "Last: red valve stopped" in loop.status()


def test_not_started_reasons():
    loop, ctx, _ = make()
    assert "no window there" in loop.start({"x": 5, "y": 5})
    ctx.wins[0]["seen"] = False
    assert "hidden from GLANCE" in loop.start(AT)
    loop = FollowLoop(ctx, lambda: None, lambda *a: None, threaded=False)
    assert "object recognition" in loop.start(AT)


def test_people_only_where_allowed():
    person = {"name": "person", "score": 0.9, "bbox": [110, 120, 100, 80]}
    objects = Objects([], [person])
    loop, ctx, _ = make(objects)
    assert "looks like a person" in loop.start({**AT, **SIZE})
    assert "looks like a person" in loop.start({**AT, "width": 40, "height": 30})  # 圈的是人身上的一块
    objects.people_apps = {"player.exe"}
    assert "following" in loop.start({**AT, **SIZE})
    # 开始时没看出来，后来认出是人：结束
    objects = Objects([], [])
    loop, ctx, told = make(objects)
    assert "following" in loop.start({**AT, **SIZE})
    objects.detector.found = [person]
    run(loop, ctx, lambda t: scene(shake(t)[:2]), 2)
    assert loop.f is None and "looks like a person" in told[-1][0]["text"]


def test_messages_follow_the_window():
    loop, ctx, told = make(Objects([CUP], []))
    loop.start(AT, "ai-1")
    ctx.wins[0]["rect"] = (300, 50, 300 + W, 50 + H)  # 窗口被挪走
    run(loop, ctx, lambda t: scene(shake(t)[:2], (1200 + 130 * t, 700)), 2)
    e, client = told[0]
    assert client == "ai-1" and e["change"] == "moving" and e["direction"] == "right" and "cup started moving right" in e["text"]
    x, y, w, h = e["bbox"]
    assert 500 < x + w / 2 < 1260 and e["app"] == "player.exe"


def test_covered_window_pauses_then_ends():
    loop, ctx, told = make()
    loop.start(AT)
    run(loop, ctx, lambda t: scene(), 0.5)
    ctx.wins.insert(0, {"id": 2, "app": "other.exe", "title": "", "rect": (400, 200, 800, 500), "minimized": False, "layered": False, "seen": True})
    run(loop, ctx, lambda t: scene(), 5)
    assert "paused: another window covers it" in loop.status() and not told
    ctx.wins.pop(0)
    run(loop, ctx, lambda t: scene(), 0.5)
    assert "paused" not in loop.status() and not told
    ctx.wins.clear()
    run(loop, ctx, lambda t: scene(), PAUSE_S + 1)
    assert loop.f is None and "the window was closed" in told[-1][0]["text"]


def test_replacing_tells_the_first_one():
    loop, ctx, told = make()
    loop.start(AT, "a")
    loop.start({**AT, "what": "mug"}, "b")
    assert told[0][1] == "a" and "cup replaced by another one" in told[0][0]["text"] and loop.name == "mug"


def test_through_mcp():
    with tempfile.TemporaryDirectory() as tmp:
        plugin = mcp.McpPlugin({}, Path(tmp), start_server=False, objects=lambda: objects)
        objects, ctx = Objects([CUP], [RAW]), Ctx()
        plugin.setup(ctx)
        plugin.follower.threaded = False
        assert plugin.call("follow", {}) == "not following anything"
        assert "following cup" in plugin.call("follow", AT, "ai")
        run(plugin.follower, ctx, lambda t: scene(shake(t)[:2]), 2.5)
        assert "following: cup" in plugin.screen_now()
        out = plugin.call("follow", {"picture": True})
        assert out["image"] and "always kept in the middle" in out["text"]
        run(plugin.follower, ctx, lambda t: scene((300 * t, 0)), 5)
        assert [(t, f["change"]) for t, f in ctx.emitted][-1] == ("follow", "left")
        assert "cup left the view (left side)" in plugin._pushes[-1][1]["text"] and plugin._pushes[-1][1]["client"] == "ai"
        for after in (-1, 0, plugin._push_count):  # 推送真的取得到，取过的不再给
            got = json.loads(plugin.changes(after, 0, "ai"))["changes"]
            assert [e["change"] for e in got] == (["left"] if after < plugin._push_count else []), (after, got)
        assert not json.loads(plugin.changes(0, 0, "another"))["changes"]
        assert "Last: cup left the view" in plugin.call("follow", {})
        plugin.shutdown()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
