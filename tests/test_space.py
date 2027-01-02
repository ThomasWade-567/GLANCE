"""测试远近和位置（glance/space.py）和 MCP 工具 depth：不下载模型。"""

import threading

import cv2
import numpy as np
import pytest

from glance import space
from glance.mcp import TOOLS
from tests.test_mcp import FakeObjects, make


def ramp(h=100, w=100):
    """上面最远（0），下面最近（100）。"""
    return np.repeat(np.linspace(0, 100, h, dtype=np.float32)[:, None], w, axis=1)


def test_scaled_is_0_to_100_and_knows_flat_pictures():
    raw = np.linspace(0.0, 6.0, 10000).reshape(100, 100)
    raw[0, 0] = 500  # 一个怪点不影响
    near, flat = space.scaled(raw)
    assert near.min() == 0 and near.max() == 100 and not flat and 48 < near[50, 50] < 53
    assert space.scaled(np.linspace(2.0, 4.0, 10000).reshape(100, 100))[1]  # 网页那样：最远的也不远
    near, flat = space.scaled(np.full((10, 10), 3.0))  # 全一样：不除以 0
    assert flat and np.isfinite(near).all()


def test_box_ignores_background_at_its_edges():
    near = np.zeros((100, 100), np.float32)
    near[30:70, 30:70] = 80
    assert space.of_box(near, [200, 200, 600, 600], 1000, 1000) == 80  # 框比东西大一圈
    assert space.of_box(near, [998, 998, 40, 40], 1000, 1000) == 0  # 伸出画面也不出错
    assert space.of_point(near, 500, 500, 1000, 1000) == 80 and space.of_point(near, 0, 0, 1000, 1000) == 0


def test_place_sorts_and_areas_get_a_range():
    mask = np.zeros((10, 10), bool)
    mask[5:] = True
    placed = space.place(ramp(), [
        {"name": "lamp", "score": 0.9, "bbox": [0, 0, 20, 20]},
        {"name": "road", "score": 0.9, "bbox": [0, 50, 100, 50], "background": True, "mask": mask},
        {"name": "car", "score": 0.9, "bbox": [40, 80, 20, 20]}], 100, 100)
    assert [o["name"] for o in placed] == ["car", "road", "lamp"] and all("mask" not in o for o in placed)
    far, close = placed[1]["near"]
    assert 53 <= far <= 57 and 93 <= close <= 97


def test_in_front_needs_overlap_and_a_clear_difference():
    def thing(name, near, bbox):
        return {"name": name, "near": near, "bbox": bbox}

    chair, table = thing("chair", 70, [0, 0, 50, 50]), thing("table", 40, [20, 20, 60, 60])
    assert space.in_front([chair, table]) == [(chair, table)]
    assert not space.in_front([chair, {**table, "near": 70 - space.GAP + 1}])  # 差得太少：不说
    assert not space.in_front([chair, {**table, "bbox": [200, 200, 60, 60]}])  # 不挨着
    assert not space.in_front([chair, {**table, "near": [10, 40]}])  # 背景


class Crops:
    """每次看都按画面最亮、最暗拉开（真模型也是这样），记下看过多大。"""

    def __init__(self):
        self.sizes = []

    def look(self, img):
        self.sizes.append(img.shape[:2])
        gray = img[..., 0].astype(np.float32)
        return (gray - gray.min()) / max(gray.max() - gray.min(), 1) * 100, False


def test_closer_look_settles_far_things():
    img = np.zeros((600, 800, 3), np.uint8)
    img[400:] = 255  # 眼前的一大片，把远处的都压到一起
    img[100:130, 100:130], img[100:130, 160:190], img[100:130, 700:730] = 4, 8, 8
    a, b, c = ({"name": n, "bbox": [x, 100, 30, 30], "near": v} for n, x, v in (("a", 100, 2), ("b", 160, 3), ("c", 700, 3)))
    model = Crops()
    assert space.closer_look(model, img, [a, b]) == [(b, a)] and len(model.sizes) == 1 and max(model.sizes[0]) < 200
    assert space.closer_look(model, img, [{**a, "near": 3}, {**b, "bbox": [100, 100, 30, 30]}]) == []  # 放大了还是一样近
    assert space.closer_look(model, img, [a, {**b, "near": 60}]) == []  # 本来就分得清
    model.sizes.clear()
    space.closer_look(model, img, [a, c])
    assert not model.sizes  # 隔得太远，裁下来差不多就是整张
    points = [{"point": (115, 115), "near": 2}, {"point": (175, 115), "near": 3}]
    assert space.closer_look(model, img, points) == [(points[1], points[0])]
    many = [{"name": "x", "bbox": [20 * i, 200, 10, 10], "near": 0} for i in range(20)]
    model.sizes.clear()
    space.closer_look(model, img, many)
    assert len(model.sizes) == space.LOOKS


def test_grid():
    rows = space.grid(ramp(90, 90))
    assert rows[0][0] < rows[1][0] < rows[2][0] and rows[0][0] == rows[0][2]


def test_loader_waits_reports_and_rests(monkeypatch, tmp_path):
    now, gate = [0.0], threading.Event()
    monkeypatch.setattr(space, "download", lambda *a, **k: gate.wait(5))
    made = []
    loader = space.DepthLoader(tmp_path, factory=lambda: made.append(1) or "model", clock=lambda: now[0])
    model, why = loader.get(wait_s=0.01)
    assert model is None and "downloaded" in why
    gate.set()
    assert loader.get(5) == ("model", "") and loader.get(5) == ("model", "") and made == [1]
    loader.rest()
    assert loader.model == "model"
    now[0] = space.IDLE_S + 1
    loader.rest()
    assert loader.model is None and loader.get(5) == ("model", "") and made == [1, 1]

    def broken():
        raise OSError("disk full")

    bad = space.DepthLoader(tmp_path, factory=broken)
    assert bad.get(5) == (None, "the model can't be used: disk full")


class FakeDepth:
    def __init__(self, flat=False):
        self.flat = flat

    def get(self):
        return self, ""

    def look(self, img):
        return ramp(), self.flat


class MaskObjects(FakeObjects):
    def look_at(self, img, masks=False):
        assert masks
        return super().look_at(img)


def test_depth_tool():
    p, ctx, _ = make(rect=(300, 400, 500, 500))  # 前台窗口 200×100，和假画面一样大
    p.depth_model = FakeDepth()
    p._objects = lambda: MaskObjects([{"name": "lamp", "score": 0.8, "bbox": [0, 0, 60, 60]}, {"name": "car", "score": 0.9, "bbox": [20, 30, 60, 60]}])
    out = p.call("depth", {"points": [[400, 499], [5, 5]]}).splitlines()
    assert ctx.grabs[-1] == [300, 400, 200, 100] and "picture 200x100 at (300,400)" in out[0]
    assert out[1].endswith("car 90% at (350,460), left of the picture") and out[2].endswith("lamp 80% at (330,430), top-left of the picture")
    assert int(out[1].split(":")[0]) > int(out[2].split(":")[0])
    assert out[3] == "in front: car 90% at (350,460) is in front of lamp 80% at (330,430)"
    assert out[4].startswith("point (400,499): 9") and out[5] == "point (5,5): outside the picture"
    p.call("depth", {"x": 1000, "y": 500, "width": 200, "height": 100})
    assert ctx.grabs[-1] == [900, 450, 200, 100]


def zoomed(scale, shift=0, side=300):
    """有纹理的一块，按 scale 放大，背景不动。"""
    rng = np.random.default_rng(3)
    back = cv2.GaussianBlur(cv2.resize(rng.integers(0, 255, (60, 80), np.uint8), (800, 600)), (0, 0), 1)
    tex = cv2.resize(rng.integers(0, 255, (30, 30), np.uint8), (side, side), interpolation=cv2.INTER_CUBIC)
    n = round(side * scale)
    x, y = 400 + shift - n // 2, 300 - n // 2
    back[y:y + n, x:x + n] = cv2.resize(tex, (n, n), interpolation=cv2.INTER_AREA)
    return back, [x, y, n, n]


def test_growth_tells_closer_farther_and_still():
    times = [i * 0.05 for i in range(16)]
    for step, word in ((0.02, "coming closer"), (-0.02, "moving away"), (0.0, "about the same")):
        shots = [zoomed(1 + step * i, shift=4 * i) for i in range(16)]  # 一边挪一边变大
        change = space.growth([g for g, _ in shots], times, [shots[-1][1]])[0]
        assert abs(change[0] - (1 + step * 15)) < 0.04 and abs(change[1] - 0.75) < 1e-6
        assert word in space.coming(change)


def test_growth_says_it_cannot_tell():
    a, box = zoomed(1.0)
    noise = [np.random.default_rng(i).integers(0, 255, a.shape, np.uint8) for i in range(15)]
    times = [i * 0.05 for i in range(16)]
    assert space.growth([*noise, a], times, [box]) == [None]  # 每张都是别的画面
    flat = np.full(a.shape, 90, np.uint8)
    assert space.growth([flat] * 16, times, [box]) == [None]  # 没有纹理
    assert space.growth([a, a], [0.0, 0.05], [box]) == [None]  # 看得太短
    assert space.growth([a], [0.0], [box, [0, 0, 3, 3]]) == [None, None]
    assert "can't tell" in space.coming(None)


def test_depth_tool_with_seconds():
    p, ctx, _ = make(rect=(0, 0, 800, 600))
    p.depth_model = FakeDepth()
    count = [0]

    def grab(bbox=None, **k):
        count[0] += 1
        gray, box = zoomed(1 + 0.02 * count[0])
        p._objects = lambda: MaskObjects([{"name": "car", "score": 0.9, "bbox": box}])
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    ctx.grab = grab
    assert "coming closer (1." in p.call("depth", {"seconds": 1}) and count[0] > 4
    count[0] = 0
    out = p.call("depth", {})
    assert count[0] == 1 and "closer" not in out  # 不写 seconds：只看一张


def test_zooming_the_whole_picture_is_not_coming_closer():
    whole = cv2.GaussianBlur(cv2.resize(np.random.default_rng(5).integers(0, 255, (60, 80), np.uint8), (800, 600)), (0, 0), 1)

    def zoom(times):
        w, h = 800 / times, 600 / times
        return cv2.resize(whole[round(300 - h / 2):round(300 + h / 2), round(400 - w / 2):round(400 + w / 2)], (800, 600))

    shots = [zoom(1 + 0.02 * i) for i in range(16)]
    assert abs(space.zoomed(shots) - 1.3) < 0.03 and abs(space.zoomed(shots[::-1]) - 1 / 1.3) < 0.03
    assert space.zoomed(shots[:3]) is None  # 几乎没变
    assert space.zoomed([zoomed(1 + 0.02 * i)[0] for i in range(16)]) is None  # 只有一样东西变大
    p, ctx, _ = make(rect=(0, 0, 800, 600))
    p.depth_model = FakeDepth()
    p._objects = lambda: MaskObjects([{"name": "car", "score": 0.9, "bbox": [250, 150, 300, 300]}])
    left = iter(range(1000))
    ctx.grab = lambda bbox=None, **k: cv2.cvtColor(zoom(1 + 0.02 * next(left)), cv2.COLOR_GRAY2BGR)
    out = p.call("depth", {"seconds": 1})
    assert "the whole picture grew evenly (1." in out and "coming closer" not in out and "car" in out


def test_depth_tool_says_what_it_does_not_know():
    p, ctx, _ = make()
    p.depth_model = FakeDepth(flat=True)
    out = p.call("depth", {})
    assert "looks flat" in out and "builtin:objects is off" in out
    p._objects = lambda: MaskObjects()
    assert "recognized nothing" in p.call("depth", {})
    for bad in ({"x": 1, "y": 1}, {"points": [1, 2]}, {"points": "here"}):
        with pytest.raises(ValueError):
            p.call("depth", bad)
    ctx.grab = lambda **k: None
    assert "nothing to see" in p.call("depth", {})
    p.depth_model.get = lambda: (None, "no network")
    assert p.call("depth", {}) == "can't tell near from far: no network"


def test_depth_leaves_people_out_like_look_at():
    p, _, _ = make(rect=None)
    p.depth_model = FakeDepth()
    p._objects = lambda: MaskObjects([{"name": "person", "score": 0.9, "bbox": [90, 40, 20, 40]}])
    assert "person" not in p.call("depth", {"x": 600, "y": 600, "width": 200, "height": 100})


def test_description_names_the_same_limit():
    text = next(t for t in TOOLS if t["name"] == "depth")["description"]
    assert f"under {space.GAP} " in text and "online" in text
