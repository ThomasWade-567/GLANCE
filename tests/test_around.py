"""记住离开画面的东西在哪边。画面是算出来的：一个有花纹的房间，镜头在里面走、转，所以知道正确答案。"""

import math
import time
import types

import cv2
import numpy as np
import pytest

from glance import around

from .test_mcp import make

W, H = 640, 480
ROOM = np.array([4.0, 2.0, 5.0])  # 房间一半的大小：右、下、前
_rng = np.random.default_rng(3)
WALLS = [[cv2.resize(_rng.integers(30, 226, (40, 40), np.uint8), (640, 640), interpolation=cv2.INTER_CUBIC) for _ in range(2)] for _ in range(3)]


def facing(degrees: float) -> np.ndarray:
    """镜头向右转了这么多度。"""
    return around.turn([0, -math.radians(degrees), 0])


def room(at, R, fov=80.0) -> np.ndarray:
    f = W / 2 / math.tan(math.radians(fov) / 2)
    x, y = np.meshgrid((np.arange(W) - W / 2) / f, (np.arange(H) - H / 2) / f)
    d = np.stack([x, y, np.ones_like(x)], 2) @ R + 1e-9
    t = (np.sign(d) * ROOM - at) / d
    axis = t.argmin(2)
    hit = at + d * t.min(2)[:, :, None]
    out = np.empty((H, W), np.uint8)
    for k in range(3):
        on = axis == k
        u, v = [((hit[..., m][on] / ROOM[m] + 1) * 319).astype(int).clip(0, 639) for m in range(3) if m != k]
        out[on] = np.where(d[..., k][on] > 0, WALLS[k][0][u, v], WALLS[k][1][u, v])
    return out


def walk(n=70):
    """往右前方走，一边慢慢向右转 100 度。"""
    for i in range(n):
        yield i, np.array([-2 + 0.045 * i, 0.1 * math.sin(i / 9), -3 + 0.05 * i]), facing(max(i - 15, 0) * 100 / (n - 16))


def off(v, at, R, place) -> float:
    """说的方向和真的方向差多少度。"""
    true = R @ (place - at)
    return math.degrees(math.acos(np.clip(v @ true / np.linalg.norm(true), -1, 1)))


def box_of(at, R, place, fov=80.0, size=90):
    f, c = W / 2 / math.tan(math.radians(fov) / 2), R @ (place - at)
    return [c[0] / c[2] * f + W / 2 - size / 2, c[1] / c[2] * f + H / 2 - size / 2, size, size]


@pytest.fixture(scope="module")
def walked():
    """走一遍，第 12 张认出左边墙上的画。右下角一直印着字，中间偏下一直站着自己的角色。"""
    a, place = around.Around(W, H), np.array([-4.0, 0.2, 1.5])
    figure = cv2.resize(_rng.integers(0, 255, (22, 11), np.uint8), (90, 180), interpolation=cv2.INTER_CUBIC)
    for i, at, R in walk():
        img = room(at, R)
        cv2.putText(img, "HP 87 / 100", (440, 460), 0, 0.9, 255, 2)
        x = 275 + round(5 * math.sin(i / 3))
        img[290:470, x:x + 90] = figure
        for view, _ in a.tries:
            view.skip = [(260, 280, 380, 480)]
        a.look(img, i / 20)
        if i == 12:
            for view, memory in a.tries:
                memory.see(view, [{"name": "picture", "score": 0.9}], memory.mark(around.Frozen(view), [box_of(at, R, place)]), i / 20)
    return a, at, R, place


def test_knows_where_a_thing_is_after_walking_away(walked):
    a, at, R, place = walked
    assert a.sure and a.best[0].epoch == 0
    [(thing, v, sure)] = a.things()
    assert thing["name"] == "picture" and sure
    assert off(v, at, R, place) < 10
    assert not a.in_view(v) and around.side(v).startswith("behind")


def test_tells_how_much_farther_one_thing_is(walked):
    """同一次走动里的角点：算出来的远近和真的成比例。"""
    a, at, R, _ = walked
    view = a.best[0]
    p, on = view.p[view.placed()], view.places[view.id[view.placed()]]
    d = np.column_stack([(p - [W / 2, H / 2]) / (W / 2 / math.tan(math.radians(40))), np.ones(len(p))]) @ R
    true = ((np.sign(d) * ROOM - at) / d).min(1) * np.linalg.norm(d, axis=1)
    ratio = np.linalg.norm(on - view.at, axis=1) / true
    assert np.percentile(np.abs(np.log(ratio / np.median(ratio))), 90) < math.log(1.15)


def test_finds_how_wide_the_lens_is(walked):
    view = walked[0].best[0]
    assert abs(math.degrees(2 * math.atan(W / 2 / view.f)) - 80) < 5


def test_only_turning():
    """站着不动、只转头：没有位置，方向照样对。"""
    a, place = around.Around(W, H), np.array([-1.0, 0.0, 5.0])
    at = np.array([0.3, 0.0, 0.0])
    for i in range(45):
        R = facing(i * 2)
        a.look(room(at, R, 75), i / 20)
        if i == 2:
            for view, memory in a.tries:
                memory.see(view, [{"name": "clock", "score": 0.9}], memory.mark(view, [box_of(at, R, place, 75)]), 0.1)
    [(_, v, sure)] = a.things()
    assert not sure and "left" in around.side(v)
    assert off(v, at, R, place) < 25  # 没走动时估不出镜头多广，只能差不多


def test_a_cut_forgets_everything(walked):
    a = around.Around(W, H)
    for i, at, R in list(walk())[:20]:
        a.look(room(at, R), i / 20)
        if i == 17:
            for view, memory in a.tries:
                memory.see(view, [{"name": "lamp", "score": 0.9}], memory.mark(view, [[220, 160, 200, 160]]), 0.2)
    assert [t["name"] for t, _, _ in a.things()] == ["lamp"]
    other = np.random.default_rng(0).integers(0, 255, (H, W), np.uint8)
    for _ in range(10):  # 地图才用了不到 1 秒，也就只找差不多那么久
        a.look(other, 2.0)
        assert a.things() == []  # 还在找老地方：说不准，先不说
    assert a.lost_at is None
    for i in range(20):
        a.look(other, 7 + i / 20)
    assert a.things() == [] and a.lost_at is not None and not any(m.things for v, m in a.tries if v.epoch == 0 and v.started)


def test_a_menu_in_between():
    """打开菜单又关上：认出老地方，接着用原来记的。"""
    a, place = around.Around(W, H), np.array([-4.0, 0.2, 1.5])
    menu = np.full((H, W), 40, np.uint8)
    cv2.putText(menu, "PAUSED", (180, 240), 0, 2, 255, 5)
    for i, at, R in walk():
        if i == 40:
            assert len(a.things()) == 1
            for k in range(30):
                a.look(menu, 2 + k / 20)
            assert a.things() == []
        a.look(room(at, R), i / 20)
        if i == 12:
            for view, memory in a.tries:
                memory.see(view, [{"name": "picture", "score": 0.9}], memory.mark(view, [box_of(at, R, place)]), 0.6)
    [(_, v, far)] = a.things()
    assert far and off(v, at, R, place) < 10 and a.lost_at is None


def remembers(a, i, at, R, place) -> None:
    for view, memory in a.tries:
        memory.see(view, [{"name": "picture", "score": 0.9}], memory.mark(view, [box_of(at, R, place)]), i / 20)


def test_a_long_menu():
    """菜单开了很久，早就从头来了：关掉以后，以前记的接着用。"""
    a, place, steps = around.Around(W, H), np.array([-4.0, 0.2, 1.5]), list(walk())
    menu = np.full((H, W), 40, np.uint8)
    cv2.putText(menu, "PAUSED", (180, 240), 0, 2, 255, 5)
    for i, at, R in steps[:55]:
        a.look(room(at, R), i / 20)
        if i == 12:
            remembers(a, i, at, R, place)
    for k in range(130):
        a.look(menu, 3 + k / 20)
    assert a.things() == [] and a.lost_at is not None
    for i, at, R in steps[55:]:
        a.look(room(at, R), 10 + i / 20)
    [(_, v, far)] = a.things()
    assert far and off(v, at, R, place) < 10 and a.lost_at is None


def test_gives_up_by_the_clock():
    """菜单不动时没有新画面：看过几张不多，也只等 5 秒，关掉后马上接上。"""
    a, place, steps = around.Around(W, H), np.array([-4.0, 0.2, 1.5]), list(walk())
    for i, at, R in steps[:55]:
        a.look(room(at, R), i / 20)
        if i == 12:
            remembers(a, i, at, R, place)
    a.look(np.full((H, W), 40, np.uint8), 3)
    a.look(np.random.default_rng(0).integers(0, 255, (H, W), np.uint8), 12)
    assert a.lost_at == 12 and a.old
    a.look(room(at, R), 13)
    [(_, v, _)] = a.things()
    assert off(v, at, R, place) < 10 and a.lost_at is None


def test_a_late_answer_leaves_the_old_map_alone():
    """认东西时刚好从头来了：迟到的结果不能把留着的旧地图清空。"""
    m, place, steps = around.Mapper(), np.array([-4.0, 0.2, 1.5]), list(walk())
    for i, at, R in steps[:55]:
        m.picture(room(at, R), i / 20, i == 12)
        if i == 12:
            m.see([], [{"name": "picture", "score": 0.9}], [box_of(at, R, place)], i / 20)
    menu = np.random.default_rng(0).integers(0, 255, (H, W), np.uint8)
    m.picture(menu, 3, True)
    m.picture(255 - menu, 12, False)
    assert m.around.old
    m.see([], [], [], 3)
    m.picture(room(at, R), 13, False)
    [(_, v, _)] = m.around.things()
    assert off(v, at, R, place) < 10


def test_back_at_a_place_from_long_ago():
    """关掉菜单以后在更早走过的地方：也认得出来。"""
    a, place, steps = around.Around(W, H), np.array([-4.0, 0.2, 1.5]), list(walk())
    for i, at, R in steps:
        a.look(room(at, R), i / 20)
        if i == 12:
            remembers(a, i, at, R, place)
    for k in range(130):
        a.look(np.full((H, W), 40, np.uint8), 4 + k / 20)
    assert a.things() == [] and a.old
    _, at, R = steps[25]
    for k in range(25 * 20):  # 每秒看一次，每次和几张比
        a.look(room(at, R), 11 + k / 20)
        if a.things():
            break
    [(_, v, _)] = a.things()
    assert off(v, at, R, place) < 10


def test_the_old_map_does_not_stay_forever():
    a, place, steps = around.Around(W, H), np.array([-4.0, 0.2, 1.5]), list(walk())
    for i, at, R in steps[:55]:
        a.look(room(at, R), i / 20)
        if i == 12:
            remembers(a, i, at, R, place)
    for k in range(130):
        a.look(np.full((H, W), 40, np.uint8), 3 + k / 20)
    assert a.old
    a.look(room(*steps[54][1:]), 11 + around.OLD_S)
    assert a.old is None and a.things() == []


def test_old_pictures_are_let_go(monkeypatch):
    monkeypatch.setattr(around, "MARKS", 3)
    view = around.View(W, H, 80)
    for _, at, R in walk():
        view.look(room(at, R))
    kept = [k for k in view.keys if k[4] is not None]
    assert len(view.marks) == 3 and len(kept) <= around.KEYS + 3 and all(m[4] is not None for m in view.marks)


def test_a_figure_nobody_recognizes():
    """自己的角色一直站在中间、手脚在动，物体检测没认出是人；画面上还印着三块字；人边走边转：不拿它们当周围。"""
    v, R0, worst = around.View(W, H, 80.0), facing(0), 0
    poses = [cv2.resize(p, (130, 270), interpolation=cv2.INTER_CUBIC) for p in np.random.default_rng(6).integers(0, 255, (2, 18, 9), np.uint8)]
    for i in range(45):
        at, R = np.array([-2 + 0.02 * i, 0.1 * math.sin(i / 9), -3 + 0.09 * i]), facing(2.5 * i)
        img = room(at, R)
        for x, y in ((10, 10), (10, 300), (430, 410)):
            img[y:y + 60, x:x + 200] = 40
            cv2.putText(img, "HP 87 / 100", (x + 8, y + 40), 0, 0.9, 230, 2)
        x, k = 255 + round(15 * math.sin(i / 4)), (math.sin(i / 5) + 1) / 2
        img[170:440, x:x + 130] = cv2.addWeighted(poses[0], k, poses[1], 1 - k, 0)
        v.look(img)
        worst = max(worst, around.angle(v.R @ (R @ R0.T).T))
    assert v.started and not v.adrift and v.epoch == 0 and worst < 3


def test_the_picture_jumps_ahead(monkeypatch):
    """电脑忙了一阵，少看了十几张：跟着的点多半丢了，靠认得出的点接上，不把剩下的几个当真。"""
    a, place = around.Around(W, H), np.array([-4.0, 0.2, 1.5])
    flow, jumped = around.View._flow, []

    def poor(self, prev, gray, p, guess=None):  # 样子变得太多：自己的角点只跟上十来个
        q, ok = flow(self, prev, gray, p, guess)
        return q, ok & (np.arange(len(q)) < 12) if jumped == [1] else ok

    monkeypatch.setattr(around.View, "_flow", poor)
    for i, at, R in walk():
        if 45 <= i < 53:
            continue
        jumped[:] = [1] if i == 53 else []
        a.look(room(at, R), i / 20)
        if i == 12:
            for view, memory in a.tries:
                memory.see(view, [{"name": "picture", "score": 0.9}], memory.mark(around.Frozen(view), [box_of(at, R, place)]), i / 20)
        if i in (53, 69):
            (_, v, far), = a.things()
            assert not a.best[0].adrift and a.best[0].epoch == 0 and far and off(v, at, R, place) < 6


def test_a_fast_turn_uses_the_pictures_in_between():
    """屏幕每秒换 60 张，边走边很快地转，再转回来：中间的几张也跟上，就不会跟丢；转得慢就不多看。"""
    def run(speed):
        now, grabbed = [100.0], []
        path = [(np.array([-2 + 0.015 * i, 0, -3 + 0.02 * i]), facing(speed * (60 - abs(60 - i)))) for i in range(120)]

        class Ctx:
            log = None

            def now(self):
                return now[0]

            def grab(self, bbox=None):
                grabbed.append(now[0])
                return cv2.cvtColor(room(*path[min(round((now[0] - 100) * 60), 119)]), cv2.COLOR_GRAY2BGR)

        loop = around.AroundLoop(Ctx(), lambda: (0, 0, W, H), lambda *a: ([], ""), lambda img: [], threaded=False)
        loop.start([0, 0, W, H])
        hops = 0
        while now[0] < 102:
            loop.tick()
            fast = loop.fast
            hops += fast
            now[0] += 1 / 60 if fast else 1 / 20
        loop.stop()
        return hops, len(grabbed)

    hops, looks = run(0.2)
    assert hops <= 3 and looks < 50
    hops, looks = run(2.0)
    assert hops > 60 and looks > 90


def test_few_looks_a_second():
    """电脑忙、一秒看不了几次：每次都转了很多，也不该跟丢。"""
    a = around.Around(W, H)
    for i, at, R in walk():
        if i % 4 == 0:
            a.look(room(at, R), i / 20)
    assert a.lost_at is None and a.best[0].epoch == 0 and not a.best[0].adrift
    assert around.angle(a.best[0].R @ R.T) < 10


def test_same_thing_seen_again_is_one_thing(walked):
    view, memory = around.View(W, H, 80, False), around.Memory()
    view.look(room(np.zeros(3), np.eye(3)))
    for when, x in ((1.0, 200), (2.0, 210), (2.0, 500)):
        memory.see(view, [{"name": "chair", "score": 0.8}], memory.mark(view, [[x, 200, 60, 60]]), when)
    assert sorted(t["when"] for t in memory.things) == [2.0, 2.0]  # 两把椅子：挪了一点的是同一把
    memory.see(view, [{"name": "table", "score": 0.8}], memory.mark(view, [[210, 200, 60, 60]]), 3.0)
    assert len(memory.things) == 3


@pytest.mark.parametrize("v, words", [
    ((0, 0, 1), "ahead"), ((1, 0, 1), "ahead to the right (about 40° right)"), ((-1, 0, 0), "to the left (about 90° left)"),
    ((-1, 0, -1), "behind to the left (about 140° left)"), ((0.1, 0, -1), "behind (about 170° right)"), ((0, -1, 0.1), "above"),
    ((1, 0.7, 0), "to the right (about 90° right), lower down")])
def test_side(v, words):
    v = np.array(v, float)
    assert around.side(v / np.linalg.norm(v)).replace("about 50°", "about 40°").replace("about 130°", "about 140°") == words


def test_adjust_mends_small_mistakes():
    rng = np.random.default_rng(0)
    X = rng.uniform([-3, -2, 4], [3, 2, 9], (60, 3))
    Rs, ts = np.stack([facing(3 * k) for k in range(5)]), np.array([[-0.3 * k, 0, -0.1 * k] for k in range(5)])
    look, point = np.repeat(np.arange(5), 60), np.tile(np.arange(60), 5)
    Y = np.einsum("nij,nj->ni", Rs[look], X[point]) + ts[look]
    uv = 400 * Y[:, :2] / Y[:, 2:]
    R1 = np.stack([Rs[0]] + [around.turn(rng.normal(0, 0.01, 3)) @ R for R in Rs[1:]])
    got = around.adjust(R1, ts + 0.02 * (np.arange(5) > 0)[:, None], X + rng.normal(0, 0.05, X.shape), look, point, uv, 360.0, 1, True, 40)
    assert abs(got[3] - 400) < 4 and np.median(got[4]) < 0.1


def test_tool():
    p, ctx, clock = make(rect=(300, 400, 500, 500))
    assert p.call("around", {"stop": True}) == "it was not running"
    assert p.call("around", {}).startswith("not started: this needs object recognition")
    objects = types.SimpleNamespace(detector=types.SimpleNamespace(detect=lambda *a, **k: [{"name": "person", "score": 0.9, "bbox": [90, 40, 20, 50]}]),
                                    look_at=lambda img, background: ([{"name": "lamp", "score": 0.8, "bbox": [10, 10, 60, 60]}, {"name": "dog", "score": 0.8, "bbox": [5, 5, 60, 60]}], ""))  # background=False：天空、地面不用认
    p._objects = lambda: objects
    loop = p.around
    loop.threaded = False
    assert p.call("around", {}).startswith("started: remembering what is in the picture 200x100 at (300,400)")
    at = {"R": np.eye(3)}
    loop.ctx = types.SimpleNamespace(now=ctx.now, log=ctx.log, grab=lambda bbox: cv2.cvtColor(cv2.resize(room(np.zeros(3), at["R"]), (200, 100)), cv2.COLOR_GRAY2BGR))
    assert "nothing seen yet" in p.call("around", {})
    loop.tick()
    assert loop.mapper.around.tries[0][0].skip and [t["name"] for t in loop.mapper.around.best[1].things] == ["lamp"]  # 人只用来盖住，动物不记
    out = p.call("around", {})
    assert "in view: lamp" in out and "out of view: nothing remembered" in out and "person" not in out
    for i in range(1, 40):
        at["R"] = facing(1.5 * i)
        loop.tick()
    loop.next_check = float("inf")
    out = p.call("around", {})
    assert "lamp: " in out and "left" in out and "last seen" in out
    p.foreground_rect = loop.front = lambda: (0, 0, 50, 50)
    loop.tick()
    assert "paused now, another window is in front" in p.call("around", {})
    assert p.call("around", {"x": 700, "y": 500, "width": 200, "height": 100}).startswith("started")  # 换了地方：从头来
    with pytest.raises(ValueError):
        p.call("around", {"x": 5})
    assert p.call("around", {"stop": True}) == "stopped, everything is forgotten"


def test_report_compares_distances():
    mapper = around.Mapper()
    things = [({"name": "chair", "when": 9.0}, np.array([0, 0, 1.0]), 3.0), ({"name": "door", "when": 2.0}, np.array([0, 0, -1.0]), 7.5),
              ({"name": "tree", "when": 1.0}, np.array([-1.0, 0, 0]), 0.0)]
    mapper.around = types.SimpleNamespace(things=lambda: things, best=[types.SimpleNamespace(adrift=0)], in_view=lambda v: v[2] > 0, sure=True, lost_at=4.0, old=None)
    out = "\n".join(mapper.report(10.0))
    assert "in view: chair, distance 1" in out and "last seen 8 s ago, distance 2.5, map (0.0, -2.5)" in out and "tree: to the left (about 90° left), last seen 9 s ago (direction only" in out
    assert "lost its way 6 s ago" in out
    mapper.around.best[0].adrift = 3
    assert "can't tell where the view is now" in "\n".join(mapper.report(10.0)) and "chair" not in "\n".join(mapper.report(10.0))
    mapper.around.best[0].adrift = 0
    things[1] = (things[1][0], things[1][1], 700.0)
    assert "distance 233" in "\n".join(mapper.report(10.0))
    del things[1]
    assert "distance" not in "\n".join(mapper.report(10.0))  # 只有一样时没得比


def test_next_to():
    def thing(name, *at):
        v = np.array(at, float)
        return {"name": name}, v / np.linalg.norm(v), float(np.linalg.norm(v))

    chair, table, lamp = thing("chair", 0, 0, 10), thing("table", 2, 0, 10), thing("lamp", 0, 0, 13.5)
    assert around.next_to([chair, table, lamp]) == [("chair", "table")]
    assert around.next_to([chair, thing("chair", 1, 0, 10)]) == []  # 可能是同一把
    assert around.next_to([chair, ({"name": "tree"}, chair[1], 0.0)]) == []  # 只知道方向的不算
    assert around.next_to([chair, thing("bed", 2, 0, 10), thing("bed", 1, 0, 10)]) == [("chair", "bed")]
    assert around.next_to([chair, thing("door", 0, 0, -10)]) == []
    assert around.next_to([chair, table, thing("chair", 3, 0, 10)]) == [("table", "chair")]  # 反过来的那一对不再说一遍


def test_stopping_while_it_recognizes():
    warned = []
    ctx = types.SimpleNamespace(now=lambda: 0.0, grab=lambda bbox: np.zeros((100, 100, 3), np.uint8), log=types.SimpleNamespace(warning=lambda *a: warned.append(a)))

    def recognize(img, left, top):
        loop.stop()
        return [{"name": "chair", "score": 0.9, "bbox": [10, 10, 20, 20]}], ""

    loop = around.AroundLoop(ctx, lambda: None, recognize, lambda img: loop.stop() and [] or [], threaded=False)
    loop.start([0, 0, 100, 100])
    loop.tick()
    assert loop.box is None and warned == []


def test_works_in_a_process_of_its_own():
    """平时在另一个进程里算；那个进程没了也接着看，停下时把它关掉。"""
    now, warned, before = [0.0], [], cv2.getNumThreads()
    path = [facing(1.0 * i) for i in range(40)]
    img = lambda: cv2.cvtColor(room(np.zeros(3), path[min(int(now[0] * 20), 39)]), cv2.COLOR_GRAY2BGR)
    ctx = types.SimpleNamespace(now=lambda: now[0], grab=lambda bbox: img(), log=types.SimpleNamespace(warning=lambda *a: warned.append(a[0] % a[1:])))
    loop = around.AroundLoop(ctx, lambda: None, lambda *a: ([{"name": "lamp", "score": 0.9, "bbox": [W // 4, H // 4, W // 2, H // 2]}], ""), lambda img: [])
    loop._loop = lambda run: None  # 不让它自己跑，一张一张来
    loop.start([0, 0, W, H])
    proc = loop.mapper.proc
    try:
        for _ in range(40):
            loop.tick()
            while loop.checking:
                time.sleep(0.005)
            now[0] += 0.05
        assert "in view: lamp" in "\n".join(loop.report()) and warned == []
        with pytest.raises(RuntimeError):  # 那边算错了：说得出来，还能接着用
            loop.mapper.picture(None, 0.0, False)
        assert "in view: lamp" in "\n".join(loop.report()) and cv2.getNumThreads() == before  # 明眸自己的线程数不动：别的部分正在用时改会出错
        proc.kill()
        assert loop.report()[-1] == "nothing seen yet" and len(warned) == 1
        loop.tick()
        assert "nothing seen yet" not in loop.report()
        loop.start([0, 0, W, H])
        proc = loop.mapper.proc
    finally:
        loop.stop()
    assert proc.poll() is not None and loop.mapper is None


def test_stops_when_nobody_asks():
    now = [0.0]
    ctx = types.SimpleNamespace(now=lambda: now[0], log=None, grab=lambda bbox: None)
    loop = around.AroundLoop(ctx, lambda: None, None, None, threaded=False)
    loop.start([0, 0, 100, 100])
    now[0] = around.IDLE_S - 1
    loop.tick()
    assert loop.box is not None
    now[0] += 2
    loop.tick()
    assert loop.box is None and around.IDLE_S == 300  # 工具说明里写的是 5 分钟
