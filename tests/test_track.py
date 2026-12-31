"""跟踪和「可疑小变化」的测试（glance/track.py、objects.py 的 SuspectAsker）：合成画面，假的看图模型，不联网。

运行：python -m tests.test_track
"""

import json
import logging
import threading

import cv2
import numpy as np

from glance.objects import ObjectsPlugin, SuspectAsker, parse_suspect, suspect_crop
from glance.track import ObjectTracker, SuspectWatch, camera_moving, direction, fine_gray, look_of, picture_shift

W, H = 1000, 600


def obj(name, x, y=300, size=60):
    return {"name": name, "score": 0.9, "bbox": [x, y, size, size]}


def feed(tracker, *looks):
    return [[(c["change"], c["name"], c["id"]) for c in tracker.update(look, W, H)] for look in looks]


def background(w=1280, h=720, seed=1):
    noise = np.random.default_rng(seed).integers(60, 200, (h // 20, w // 20), np.uint8)
    return cv2.cvtColor(cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)


def with_dot(bg, x, y, size=8):
    img = bg.copy()
    img[y:y + size, x:x + size] = 255
    return img


# ---- 跟踪 ----


def test_appear_move_gone():
    t = ObjectTracker()
    out = feed(t, [obj("car", 100)], [obj("car", 110)], [obj("car", 250)], [], [])
    assert out == [[], [("appear", "car", 1)], [("move", "car", 1)], [], [("gone", "car", 1)]]


def test_one_missed_look_is_not_gone_and_flash_is_silent():
    assert feed(ObjectTracker(), [obj("car", 100)], [obj("car", 100)], [], [obj("car", 105)], [], [obj("car", 105)])[2:] == [[]] * 4
    assert feed(ObjectTracker(), [obj("cup", 100)], [], [obj("cup", 100)], []) == [[]] * 4


def test_two_cars_keep_their_ids():
    t = ObjectTracker()
    feed(t, [obj("car", 100), obj("car", 700)], [obj("car", 700), obj("car", 100)])
    ids = {o["bbox"][0]: o["id"] for o in t.confirmed()}
    feed(t, [obj("car", 640), obj("car", 180)])
    now = {o["bbox"][0]: o["id"] for o in t.confirmed()}
    assert now[180] == ids[100] and now[640] == ids[700]


def test_different_name_or_size_or_far_is_another_thing():
    for other in (obj("dog", 100), obj("car", 100, size=200), obj("car", 600)):
        out = feed(ObjectTracker(), [obj("car", 100)], [obj("car", 100)], [other], [other])
        assert [c[0] for c in out[-1]] == ["gone", "appear"], other


def test_crowds_are_not_reported_one_by_one():
    cars = [obj("car", x) for x in (50, 300, 550, 800)]
    out = feed(ObjectTracker(), cars, cars, cars[:3], cars[:3])
    assert out == [[]] * 4


def test_crowd_follows_the_near_ones_when_looking_fast():
    far = [obj("person", x, 100, 40) for x in (100, 200, 300, 400)]
    near = lambda x: {"name": "person", "score": 0.9, "bbox": [x, 150, 120, 400]}
    t = ObjectTracker(confirm=2, gone=3, fast=True)
    out = feed(t, *[far + [near(500 + 40 * i)] for i in range(6)], far, far, far)
    kinds = [c for look in out for c in look]
    assert [k[0] for k in kinds] == ["appear", "move", "gone"] and len({k[2] for k in kinds}) == 1  # 都是近处那一个


def person(x, y=100, w=100, h=300):
    return {"name": "person", "score": 0.9, "bbox": [x, y, w, h]}


def walk(paths, tracker=None):
    """paths：每个人一串 (x, 颜色)。画出每一帧，连颜色一起喂给跟踪；返回每次看到的 {颜色: 编号}。"""
    t, out = tracker or ObjectTracker(confirm=2, gone=5, fast=True), []
    for i in range(len(paths[0])):
        img = np.full((H, W, 3), 128, np.uint8)
        objs = []
        for path in paths:
            if path[i] is not None:
                x, color = path[i]
                img[100:400, x:x + 100] = color
                objs.append(person(x))
        t.update(objs, W, H, now=i * 0.2, looks=[look_of(img, o["bbox"]) for o in objs])
        ids = {o["bbox"][0]: o["id"] for o in t.confirmed()}
        out.append({p[i][1]: ids.get(p[i][0]) for p in paths if p[i] is not None})
    return out


RED, BLUE, GREEN, WHITE = (0, 0, 220), (220, 60, 0), (0, 200, 0), (250, 250, 250)


def test_people_crossing_keep_their_ids():
    n = 14
    seen = walk([[(100 + 40 * i, RED) for i in range(n)], [(700 - 40 * i, BLUE) for i in range(n)],
                 [(850, GREEN)] * n, [(0, WHITE)] * n])
    assert seen[1][RED] == seen[-1][RED] and seen[1][BLUE] == seen[-1][BLUE]


def test_someone_else_in_the_same_place_is_a_new_person():
    seen = walk([[(300, RED)] * 4 + [None] * 5, [None] * 4 + [(300, BLUE)] * 5, [(600, GREEN)] * 9, [(800, WHITE)] * 9])
    assert seen[-1][BLUE] not in (None, seen[2][RED])


def test_barely_matching_person_is_someone_else():
    looks = [np.float32([1, 0]), np.float32([0.25, 0.75])]  # 颜色只有一半像
    t = ObjectTracker(confirm=2, gone=5, fast=True)
    others = [person(600), person(800)]
    for i, (x, look) in enumerate([(300, 0)] * 3 + [(365, 1)] * 3):
        t.update([person(x), *others], W, H, now=i * 0.2, looks=[looks[look], looks[0], looks[0]])
    ids = {o["bbox"][0]: o["id"] for o in t.confirmed()}
    assert ids[365] != 1 and ids[600] == 2


def test_missed_walker_is_picked_up_ahead():
    path = [(100 + 50 * i, RED) for i in range(12)]
    path[6] = path[7] = None
    seen = walk([path, [(700, BLUE)] * 12, [(820, GREEN)] * 12])
    assert seen[-1][RED] == seen[4][RED]


def test_one_way_walk_is_reported_once_until_it_turns_or_stops():
    def moves(xs):
        t = ObjectTracker(confirm=2, gone=5, fast=True)
        return [c["direction"] for i, x in enumerate(xs) for c in t.update([person(x)], W, H, now=i * 0.2) if c["change"] == "move"]

    there = list(range(100, 700, 30))
    assert moves(there) == ["right"]
    assert moves(there + there[::-1]) == ["right", "left"]
    assert moves(there[:10] + [there[9]] * 12 + there[10:]) == ["right", "right"]  # 停下来，再走


def test_walking_closer_is_not_an_appearance():
    crowd = [obj("person", x, 100, 40) for x in (50, 150, 250)]
    t = ObjectTracker(confirm=2, fast=True)
    grow = [{"name": "person", "score": 0.9, "bbox": [600, 100, s // 3, s]} for s in (100, 100, 100, 130, 170, 220, 260)]
    assert [c for look in feed(t, *[crowd + [g] for g in grow]) for c in look] == []
    assert [o["bbox"][3] for o in t.confirmed() if o["followed"]] == [260]


def bag_story(looks, people=True, every=1.0):
    """looks：每次的 (人的 x 或 None, 包的 x 或 None)。"""
    t, out = ObjectTracker(confirm=2, gone=3, fast=True), []
    for i, (px, bx) in enumerate(looks):
        objs = [] if px is None else [{"name": "person", "score": 0.9, "bbox": [px, 100, 100, 300]}]
        objs += [] if bx is None else [{"name": "handbag", "score": 0.9, "bbox": [bx, 300, 40, 40]}]
        out += [(c["change"], c["name"], i) for c in t.update(objs, W, H, now=i * every, people=people) if c["name"] == "handbag"]
    return out


def test_bag_carried_by_a_person_is_silent():
    assert bag_story([(100 + 60 * i, 180 + 60 * i) for i in range(10)]) == []


def test_bag_left_then_taken():
    walk_off = [(200, 260)] * 3 + [(200 + 130 * i, 260) for i in range(1, 5)] + [(None, 260)] * 3
    assert bag_story(walk_off) == [("left", "handbag", 6)]
    back = [(700, 260), (420, 260), (250, 260), (350, 380), (450, 480)]
    assert [k[0] for k in bag_story(walk_off + back)] == ["left", "taken"]
    assert bag_story(walk_off, every=0.2) == []  # 才离开一小会儿：不报


def test_bag_never_with_anyone_and_people_off():
    assert bag_story([(None, 260)] * 8) == [("appear", "handbag", 1)]  # 当普通东西
    assert bag_story([(None, 100 + 60 * i) for i in range(8)], people=False) == []  # 分不出有没有人带着：不报


def test_big_box_jitter_is_not_a_move():
    out = feed(ObjectTracker(), [obj("tv", 100, 0, 500)], [obj("tv", 100, 0, 500)], [obj("tv", 280, 0, 500)])
    assert out[-1] == []


def test_scrolling_is_not_a_move():
    t = ObjectTracker()
    t.update([obj("cat", 300, 400)], W, H)
    t.update([obj("cat", 300, 400)], W, H)
    assert t.update([obj("cat", 300, 250)], W, H, shift=(0, -150 / H)) == []
    a = background()
    dx, dy = picture_shift(fine_gray(a), fine_gray(np.roll(a, -80, axis=0)))
    assert abs(dy * 720 + 80) < 8 and abs(dx) < 0.01
    assert picture_shift(fine_gray(a), fine_gray(with_dot(a, 600, 300, 60))) == (0.0, 0.0)


def test_big_thing_moving_on_plain_background_is_not_a_scroll():
    thing = background(320, 240, seed=5)
    for back in (np.full((720, 1280, 3), 180, np.uint8), background()):
        a, b = back.copy(), back.copy()
        a[200:440, 150:470] = thing
        b[200:440, 300:620] = thing
        assert picture_shift(fine_gray(a), fine_gray(b)) == (0.0, 0.0)


def test_camera_motion_is_silent():
    a = background()
    zoom = lambda k: cv2.warpAffine(a, np.float32([[k, 0, 640 * (1 - k)], [0, k, 360 * (1 - k)]]), (1280, 720))
    assert camera_moving(fine_gray(a), fine_gray(zoom(1.05)))
    thing = a.copy()
    thing[200:500, 400:700] = background(300, 300, seed=9)  # 一个大东西在动，不是镜头
    assert not camera_moving(fine_gray(a), fine_gray(thing)) and not camera_moving(fine_gray(a), fine_gray(a))
    t = ObjectTracker()
    feed(t, [obj("car", 100)], [obj("car", 100)])
    assert t.update([obj("car", 300)], W, H, camera=True) == []
    assert t.update([obj("car", 320)], W, H) == []  # 从新位置重新算
    assert t.update([obj("car", 450)], W, H)[0]["change"] == "move"


def test_direction():
    assert [direction(*d) for d in ((1, 0), (-5, 1), (0, -3), (3, 3), (-3, -3))] == ["right", "left", "up", "down_right", "up_left"]


# ---- 可疑的小变化 ----


def watch(frames, ignore=()):
    w = SuspectWatch()
    return [s for f in frames for s in w.feed(fine_gray(f), f.shape[1], f.shape[0], ignore)]


def test_small_drifting_thing_is_suspect_once():
    bg = background()
    found = watch([with_dot(bg, 800 + 12 * i, 200) for i in range(9)])
    assert len(found) == 1 and found[0]["direction"] == "right" and found[0]["region"] in ("top", "top_right")
    x, y, w, h = found[0]["bbox"]
    assert 800 <= x <= 900 and 190 <= y <= 205


def test_far_car_next_to_other_traffic():
    """远处一条路：旁边的车道上有更大的车往反方向开，也认得出小的那辆。"""
    bg = background()

    def road(i):
        img = with_dot(bg, 700 + 12 * i, 200)
        img[222:246, 860 - 20 * i:900 - 20 * i] = 20
        return img

    assert "right" in [s["direction"] for s in watch([road(i) for i in range(10)])]


def test_fast_small_thing_is_not_told_twice():
    w, bg, found = SuspectWatch(), background(), []
    for i in range(20):  # 中间有三次看不见（被挡住）
        img = bg if i in (8, 9, 10) else with_dot(bg, 300 + 30 * i, 200)
        found += w.feed(fine_gray(img), W, H)
    assert len(found) == 1


def test_flickering_sign_and_edges_are_not():
    bg = background()
    rng = np.random.default_rng(0)

    def sign(i):  # 滚动灯牌：一排点，每次亮的不一样，看起来在往一边走
        img = bg.copy()
        img[200:240, 780:960] = 20
        for k in range(9):
            if rng.random() < 0.6:
                x = 790 + (k * 20 + 7 * i) % 160
                img[215:223, x:x + 8] = 255
        return img

    assert watch([sign(i) for i in range(12)]) == []

    def edge(i):  # 一条边上，闪的位置一次比一次靠右，但没有东西在挪
        img = bg.copy()
        for k in range(i + 1):
            img[300:308, 600 + 14 * k:608 + 14 * k] = 230
        return img

    assert watch([edge(i) for i in range(10)]) == []


def test_coordinates_are_in_original_pixels():
    bg = background(2560, 1440)
    found = watch([with_dot(bg, 1600 + 24 * i, 400, 16) for i in range(6)])
    assert len(found) == 1 and 1600 <= found[0]["bbox"][0] <= 1760 and 380 <= found[0]["bbox"][1] <= 420


def test_blinking_jitter_scroll_and_known_places_are_not():
    bg = background()
    assert watch([with_dot(bg, 800, 200) if i % 2 else bg for i in range(10)]) == []  # 光标、时钟
    rng = np.random.default_rng(3)
    assert watch([with_dot(bg, 800 + int(rng.integers(-15, 15)), 200 + int(rng.integers(-15, 15))) for _ in range(12)]) == []
    assert watch([np.roll(bg, -40 * i, axis=0) for i in range(8)]) == []  # 滚动
    assert watch([with_dot(bg, 800 + 12 * i, 200) for i in range(9)], ignore=[[780, 180, 200, 60]]) == []
    assert watch([background(seed=i) for i in range(8)]) == []  # 整个画面都在变


def test_suspect_crop_at_edges():
    img = background()
    for box in ([0, 0, 8, 8], [1270, 710, 8, 8], [600, 300, 90, 20]):
        assert suspect_crop(img, box).shape == (640, 640, 3)


def test_parse_suspect_drops_people_ui_and_bad_answers():
    assert parse_suspect('```json\n{"real": true, "what": "一辆白色的车"}\n```') == "一辆白色的车"
    for bad in ('{"real": true, "what": "一个人在走路"}', '{"real": true, "what": "an enemy player"}', '{"real": false, "what": "鼠标"}',
                '{"real": true, "what": ""}', '{"real": "yes", "what": "car"}', "一辆车", '{"real": tr'):
        assert parse_suspect(bad) == "", bad
    assert parse_suspect('{"real": true, "what": "一个人在走路"}', people=True) == "一个人在走路"
    assert parse_suspect('{"real": false, "what": "一个人"}', people=True) == ""


class Ctx:
    def __init__(self):
        self.events, self.t = [], 1000.0
        self.log = logging.getLogger("glance.test")

    def slower(self):
        return 1

    def emit(self, type, **fields):
        self.events.append({"type": type, **fields})

    def now(self):
        return self.t

    def recent(self, kind, seconds):
        return []

    def grab(self, bbox=None, screen=None, window_at=None):
        return self.image.copy()


def test_needs_apps():
    for bad in ({"model": "m"}, {"apps": []}, True):
        try:
            SuspectAsker(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_plugin_asks_only_in_listed_apps_and_rate_limited():
    prompts = []

    def post(url, body, headers, timeout):
        prompts.append(body)
        return {"message": {"content": json.dumps({"real": True, "what": "一辆车"})}, "prompt_eval_count": 1, "eval_count": 1}

    class Nothing:
        device = "CPU"

        def detect(self, *a):
            return []

    p = ObjectsPlugin({"tiles": 1, "suspect": {"apps": ["Player.exe"], "every_s": 30}}, detector_factory=Nothing, start_thread=False, post=post)
    ctx = Ctx()
    p.setup(ctx)
    p.detector = Nothing()
    bg = background()

    def play(app):
        p.on_event({"type": "focus", "app": app})
        for i in range(8):
            ctx.image, ctx.t = with_dot(bg, 800 + 12 * i, 200), ctx.t + 1
            p.step()

    play("game.exe")
    assert not prompts and ctx.events == []
    play("player.exe")
    assert len(prompts) == 1 and len(ctx.events) == 1
    e = ctx.events[0]
    assert e["type"] == "model" and e["trigger"] == "suspect" and "一辆车" in e["text"] and "右" in e["text"]
    ctx.t += 5
    p.suspect.watch.reset()
    play("player.exe")
    assert len(prompts) == 1  # 不到 30 秒：等着
    ctx.t += 25
    p.step()
    assert len(prompts) == 2  # 到时间了，问等着的那个


def test_stopped_plugin_says_nothing():
    a = SuspectAsker({"apps": ["a.exe"]}, post=lambda *x: {"message": {"content": '{"real": true, "what": "车"}'}}, threaded=False)
    ctx, stop = Ctx(), threading.Event()
    stop.set()
    a._ask(ctx, {"image": np.zeros((64, 64, 3), np.uint8), "direction": "left", "region": "top", "people": False}, stop)
    assert ctx.events == [] and not a.busy


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
