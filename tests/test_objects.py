"""builtin:objects 的测试：用假的模型，不联网、不需要屏幕。

设置环境变量 GLANCE_OBJECTS_MODEL=模型文件夹 时，另外用真的 RF-DETR 模型跑一次（需要先下载，见 objects.py）。

运行：python -m tests.test_objects
"""

import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from glance import background, pictures
from glance.events import ObjectEvent
from glance.mcp import event_line
from glance.objects import (EXCLUDED, UI, Namer, ObjectsPlugin, detect_tiled, dfine_fix, merge, parse_names, parse_replaces, postprocess,
                            preprocess, summary, tile_boxes)
from glance.state import source_tag, state_line
from glance.textout import TextOutput

logging.getLogger("glance").setLevel(logging.CRITICAL)


def obj(name, score=0.9, bbox=(10, 20, 30, 40)):
    return {"name": name, "score": score, "bbox": list(bbox)}


class FakeDetector:
    device = "CPU"

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def detect(self, img, min_score=0.5, classes=None):
        self.calls += 1
        found = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return [dict(o, bbox=list(o["bbox"])) for o in found]


class FakeCtx:
    def __init__(self):
        self.events = []
        self.image = np.zeros((90, 160, 3), np.uint8)
        self.grabs = []
        self.log = logging.getLogger("glance.test")

    def now(self):
        return 0.0

    def slower(self):
        return 1

    def emit(self, type, **fields):
        self.events.append({"type": type, **fields})

    def grab(self, bbox=None, screen=None, window_at=None):
        self.grabs.append(screen)
        return None if self.image is None else self.image.copy()


def make(answers, **options):
    det = FakeDetector(answers)
    p = ObjectsPlugin({"model": "nano", "tiles": 1, "min_gap_s": 0, **options}, detector_factory=lambda: det, start_thread=False)
    ctx = FakeCtx()
    p.setup(ctx)
    p.detector = det
    return p, ctx, det


def run(p, ctx, n, start=0):
    for v in range(start, start + n):
        ctx.image = np.full((90, 160, 3), v * 30 % 256, np.uint8)
        p.step()


def test_preprocess():
    x = preprocess(np.full((40, 70, 3), 255, np.uint8), 384)
    assert x.shape == (1, 3, 384, 384) and x.dtype == np.float32
    assert abs(x[0, 0].max() - (1 - 0.485) / 0.229) < 1e-4  # 白色的 R 通道
    assert preprocess(np.zeros((10, 10), np.uint8), 64).shape == (1, 3, 64, 64)


def test_postprocess_threshold_person_and_classes():
    names = {1: "person", 17: "cat", 75: "remote"}
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.25, 0.5, 0.5, 1.0], [0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.4, 0.4]], np.float32)
    logits = np.full((4, 91), -10.0, np.float32)
    logits[0, 1] = 5  # person：把握很高也丢掉
    logits[1, 17] = 3  # cat 0.95
    logits[2, 75] = -1  # remote 0.27：太低
    logits[3, 75] = 1  # remote 0.73，框超出画面要截掉
    found = postprocess(boxes, logits, names, 200, 100, 0.5)
    assert [o["name"] for o in found] == ["cat", "remote"]
    assert found[0]["bbox"] == [0, 0, 100, 100] and found[0]["score"] == 0.953
    assert found[1]["bbox"] == [140, 70, 60, 30]
    assert [o["name"] for o in postprocess(boxes, logits, names, 200, 100, 0.5, {"remote"})] == ["remote"]
    assert postprocess(boxes, logits, names, 200, 100, 0.5, {"person"}) == []  # classes 打不开 person，要用 people_apps
    assert [o["name"] for o in postprocess(boxes, logits, names, 200, 100, 0.5, people=True)] == ["person", "cat", "remote"]
    assert "person" in EXCLUDED


def test_tile_boxes_cover_and_overlap():
    assert tile_boxes(1000, 500, 1) == []
    boxes = tile_boxes(1000, 500, 2)
    assert len(boxes) == 4 and boxes[0][:2] == (0, 0)
    assert all(x + w <= 1000 and y + h <= 500 for x, y, w, h in boxes)
    assert max(x + w for x, y, w, h in boxes) >= 999 and max(y + h for x, y, w, h in boxes) >= 499
    assert boxes[1][0] < boxes[0][2]  # 左右两块有重叠


def test_merge_keeps_best_of_same_class():
    a, b = obj("cat", 0.9, (0, 0, 100, 100)), obj("cat", 0.95, (5, 5, 100, 100))
    c, d = obj("dog", 0.8, (0, 0, 100, 100)), obj("cat", 0.7, (300, 300, 50, 50))
    e = obj("bed", 0.6, (0, 0, 300, 300))
    assert merge([a, b, c, d, e]) == [b, d, e]  # dog 和猫的框几乎重合：同一个东西，留把握高的
    whole, half = obj("cat", 0.9, (100, 100, 300, 400)), {**obj("cat", 0.95, (250, 100, 150, 180)), "tile": True}  # 块里切出的半只猫把握更高
    assert len(merge([whole, obj("cat", 0.95, (250, 100, 150, 180))])) == 2  # 整张里大框套小框：可能是两样东西，都留
    assert merge([whole, half]) == [obj("cat", 0.95, (100, 100, 300, 400))]  # 算一只，框用整只的
    two = obj("cat", 0.9, (400, 100, 300, 400))  # 挨着的另一只猫照样留着
    assert len(merge([whole, two])) == 2


class TileDetector:
    """整张图里看不到；只有在块里（图小于 300 宽）才看到一只猫，位置在块的 (10,10)。"""

    def __init__(self):
        self.sizes = []

    def detect(self, img, min_score=0.5, classes=None):
        h, w = img.shape[:2]
        self.sizes.append((w, h))
        if w < 300:
            return [obj("cat", 0.9, (10, 10, 20, 20)), obj("cup", 0.8, (w - 20, 10, 20, 20))]  # cup 碰到块的右边
        return []


def test_detect_tiled_maps_back_and_drops_cut_boxes():
    det = TileDetector()
    found = detect_tiled(det, np.zeros((200, 400, 3), np.uint8), 2)
    assert len(det.sizes) == 5
    cats = [o["bbox"] for o in found if o["name"] == "cat"]
    assert [10, 10, 20, 20] in cats and all(b[0] >= 10 and b[1] >= 10 for b in cats)
    cups = [o["bbox"] for o in found if o["name"] == "cup"]
    assert all(b[0] + b[2] >= 398 for b in cups) and cups  # 只留碰到画面右边的（右列的块），被切开的丢掉
    det = TileDetector()
    assert detect_tiled(det, np.zeros((200, 400, 3), np.uint8), 1) == [] and len(det.sizes) == 1


class FakeLabeler:
    """SigLIP 的替身：每个标签一个方向（单位向量）；embed 按顺序返回给定的「看起来像哪个标签」。"""

    def __init__(self, labels, looks):
        self.names = [n for n, _ in labels]
        self.text_embs = np.eye(len(labels), dtype=np.float32) * 3  # 放大，让 softmax 分得开
        self.looks = list(looks)

    def embed(self, images):
        out = np.zeros((len(images), len(self.names)), np.float32)
        for i in range(len(images)):
            out[i, self.names.index(self.looks.pop(0))] = 1
        return out


def make_namer(looks, names=(("杯子", ["a coffee mug"]),), replaces=None):
    coco = ["cat", "tv", "couch", "remote", "car", "truck"]
    labels = [(c, [c]) for c in coco] + list(names) + [(UI, ["ui"])]
    return Namer(coco, list(names), Path("."), labeler=FakeLabeler(labels, looks), replaces=replaces)


def test_namer_renames_drops_ui_and_keeps_detector_name():
    img = np.zeros((500, 800, 3), np.uint8)
    boxes = [obj("cat", 0.9, (10, 10, 100, 100)), obj("tv", 0.8, (0, 0, 800, 500)),
             obj("couch", 0.35, (300, 300, 50, 50)), obj("couch", 0.4, (500, 300, 50, 50))]
    out = make_namer(["cat", UI, "杯子", "couch"]).name(img, boxes, min_score=0.5)
    assert [o["name"] for o in out] == ["cat", "杯子"]  # tv 其实是界面：丢；低把握的 couch 没被改名：丢
    assert out[1]["detector_name"] == "couch" and out[1]["named_by"] == "siglip" and out[1]["name_score"] > 0.5
    assert "named_by" not in out[0] and out[0]["name_score"] > 0.5


def test_namer_reverts_renamed_container_of_same_name():
    img = np.zeros((500, 800, 3), np.uint8)
    boxes = [obj("cat", 0.9, (100, 100, 100, 100)), obj("couch", 0.6, (50, 50, 400, 300))]
    out = make_namer(["cat", "猫"], names=(("猫", ["a tabby cat"]),)).name(img, boxes, min_score=0.5)
    out2 = make_namer(["猫", "猫"], names=(("猫", ["a tabby cat"]),)).name(img, boxes, min_score=0.5)
    assert [o["name"] for o in out] == ["cat", "猫"]  # 名字不同：都留
    # 沙发被改成「猫」，但它套着那只猫：SigLIP 看到的是里面的猫 -> 改回 couch
    assert [o["name"] for o in out2] == ["猫", "couch"] and "named_by" not in out2[1]


def test_namer_replaces_keeps_names_consistent():
    img = np.zeros((500, 800, 3), np.uint8)
    names = (("遥控器", ["a TV remote control"]), ("杯子", ["a coffee mug"]))
    boxes = [obj("remote", 0.9, (10, 10, 90, 40)), obj("remote", 0.8, (100, 10, 40, 90)), obj("remote", 0.7, (300, 10, 40, 90)),
             obj("cat", 0.9, (400, 100, 100, 100))]
    out = make_namer(["remote", "遥控器", UI, "cat"], names=names, replaces={"remote": "遥控器"}).name(img, boxes, min_score=0.5)
    assert [o["name"] for o in out] == ["遥控器", "cat", "遥控器"]  # 按检测器把握排；不管 SigLIP 更像哪个都叫遥控器；像界面的照样丢
    assert out[0]["named_by"] == "replaces" and out[0]["detector_name"] == "remote"
    try:
        make_namer([], replaces={"sofa": "x"})
    except ValueError:
        pass
    else:
        raise AssertionError


def test_parse_replaces():
    items = [{"name": "遥控器", "text": "a TV remote control", "replaces": "remote"},
             {"name": "坐的", "text": "a seat", "replaces": ["Chair", "couch"]}, "a mug"]
    assert parse_replaces(items) == {"remote": "遥控器", "chair": "坐的", "couch": "坐的"}
    for bad in ([{"name": "x", "replaces": "person"}], [{"name": "a", "replaces": "cat"}, {"name": "b", "replaces": "cat"}]):
        try:
            parse_replaces(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_parse_names_refuses_people():
    assert parse_names(["a coffee mug"]) == [("a coffee mug", ["a coffee mug"])]
    for bad in (["enemy"], [{"name": "敌人", "text": "a red thing"}], [{"name": "x", "text": ["a soldier with a gun"]}],
                [{"name": "boss", "text": "a player character"}], [UI], []):
        try:
            parse_names(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_plugin_uses_namer_with_proposals():
    det = FakeDetector([[obj("cat", 0.9), obj("couch", 0.35, (200, 20, 30, 40))]])
    seen = {}

    class FakeNamer:
        def name(self, img, objects, min_score, name_score=0.5):
            seen["n"] = len(objects)
            return [dict(objects[1], name="杯子", named_by="siglip", detector_name="couch", name_score=0.8)]

    p = ObjectsPlugin({"tiles": 1, "confirm": 1, "names": ["a coffee mug"]}, detector_factory=lambda: det,
                      namer_factory=lambda d: FakeNamer(), start_thread=False)
    assert p.recheck and p.propose_score == 0.3
    ctx = FakeCtx()
    p.setup(ctx)
    p.detector, p.namer = det, p.namer_factory(det)
    run(p, ctx, 1)
    assert seen["n"] == 2 and ctx.events[0]["names"] == "杯子"
    assert ctx.events[0]["objects"][0]["named_by"] == "siglip"


def test_counts_changing_in_traffic_still_confirm():
    cars = lambda n: [obj("car", 0.9, (i * 50, 0, 40, 40)) for i in range(n)]
    p, ctx, det = make([cars(11), cars(8), cars(9), [obj("cat")] + cars(1), [obj("cat")] + cars(1)])
    run(p, ctx, 5)
    assert [e["names"] for e in ctx.events] == ["car ×8", "car, cat"]  # 车数一直变也能确认；发的是确切数目
    assert ctx.events[1]["previous"] == "car ×8"


def test_small_boxes_skip_siglip():
    img = np.zeros((500, 800, 3), np.uint8)
    boxes = [obj("car", 0.9, (10, 10, 120, 80)), obj("truck", 0.8, (300, 10, 30, 20)), obj("truck", 0.4, (400, 10, 20, 20)),
             obj("cat", 0.7, (500, 10, 30, 30))]
    looks = ["car"]  # 只有大框过 SigLIP
    out = make_namer(looks, replaces={"cat": "猫"}, names=(("猫", ["a cat"]), ("杯子", ["a mug"]))).name(img, boxes, min_score=0.5)
    assert [o["name"] for o in out] == ["car", "truck", "猫"]  # 小卡车不改名、不剔除；低把握的小框丢；replaces 照样换
    assert "name_score" not in out[1]
    e = {"type": "object", "objects": out, "names": "x", "app": "a.exe", "ts": 99}
    assert "猫 70%" in state_line(StateCtx([e]), {"app": "a.exe"}, None) and "猫 70%" in event_line(e)


def test_summary():
    assert summary([obj("remote"), obj("cat"), obj("cat")]) == "cat ×2, remote"
    assert summary([]) == ""


def test_confirm_then_emit_once_and_gone():
    p, ctx, det = make([[obj("cat")], [obj("cat")], [obj("cat")], [], []])
    run(p, ctx, 5)
    assert [(e["names"], e["previous"]) for e in ctx.events] == [("cat", None), ("", "cat")]
    e = ctx.events[0]
    assert e["text"] == "看到：cat" and e["model"] == "rfdetr-nano" and e["objects"][0]["bbox"] == [10, 20, 30, 40]
    assert ctx.events[1]["text"] == "看不到认识的东西了 | cat 消失（原来在左侧）" and ctx.events[1]["objects"] == []


def test_moving_thing_is_one_event_with_id_and_virtual_coords():
    at = lambda x: [obj("cat", bbox=(x, 40, 10, 10))]
    p, ctx, det = make([at(5), at(5), at(35), at(60), at(35)])
    p.on_event({"type": "lifecycle", "screens": [{"screen": 1, "left": 1000, "top": 0}]})
    p.on_event({"type": "focus", "app": "a.exe", "screen": 1})
    run(p, ctx, 5)
    assert [e["text"] for e in ctx.events] == ["看到：cat", "cat 向右移动（左侧）", "cat 向左移动（中间 → 左侧）"]
    e = ctx.events[-1]
    c = e["changes"][0]
    assert c["change"] == "move" and c["direction"] == "left" and c["id"] == e["objects"][0]["id"] == ctx.events[0]["objects"][0]["id"]
    assert c["bbox"] == e["objects"][0]["bbox"] == [1035, 40, 10, 10]
    assert e["names"] == e["previous"] == "cat"
    assert "cat moved left" in event_line({**e, "type": "object", "ts": 0})


def test_people_only_in_listed_apps():
    class Street:
        device = "CPU"
        names = {1: "person", 3: "car"}

        def detect(self, img, min_score=0.5, classes=None, people=False):
            return [obj("car", bbox=(100, 40, 10, 10))] + ([obj("person", bbox=(5, 40, 10, 20))] if people else [])

    p = ObjectsPlugin({"tiles": 1, "people_apps": ["Player.exe"]}, detector_factory=Street, start_thread=False)
    ctx = FakeCtx()
    p.setup(ctx)
    p.detector = Street()
    for i, app in enumerate(("game.exe", "player.exe", "game.exe")):
        p.on_event({"type": "focus", "app": app})
        run(p, ctx, 3, i * 3)
    assert [(e["app"], e["names"]) for e in ctx.events] == [("game.exe", "car"), ("player.exe", "car, person"), ("game.exe", "car")]
    assert not any(c["name"] == "person" for c in ctx.events[2]["changes"])  # 不把上一个程序里的人带过来


def test_gpu_looks_more_often_unless_configured():
    import tempfile

    from glance.objects import MODEL_FILES

    def loaded(device, full=True, **options):
        with tempfile.TemporaryDirectory() as d:
            for name in MODEL_FILES:
                (Path(d) / name).touch()
            det = FakeDetector([[]])
            det.device = device
            p = ObjectsPlugin({"model_dir": d, **options}, detector_factory=lambda: det, start_thread=False, full=full)
            p.setup(FakeCtx())
            assert p.load()
            return p.every, p.tracker.confirm, p.tracker.gone, p.tracker.fast

    assert loaded("CPU") == (1.0, 2, 2, False)
    assert loaded("Dml") == (0.2, 5, 8, True)
    assert loaded("Dml", full=False) == (1.0, 2, 2, False)  # 日常档：显卡上也每秒一次
    assert loaded("Dml", every_s=2, confirm=1) == (2.0, 1, 1, False)


def test_recheck_turns_itself_on_only_on_the_gpu_at_daily_power():
    import tempfile
    from pathlib import Path

    from glance.labels import MODEL_FILES as SIGLIP_FILES
    from glance.objects import MODEL_FILES

    def namer_on(device, full=False, files=True, broken=False, **options):
        with tempfile.TemporaryDirectory() as d:
            for name in [*MODEL_FILES, *(SIGLIP_FILES if files else [])]:
                (Path(d) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / name).touch()
            det = FakeDetector([[]])
            det.device = device
            made = []

            def namer(_):
                made.append(1)
                if broken:
                    raise RuntimeError("no")
                return object()

            p = ObjectsPlugin({"model": "nano", "model_dir": d, "siglip_dir": d, "download": False, **options}, detector_factory=lambda: det,
                              namer_factory=namer, start_thread=False, full=full)
            p.setup(FakeCtx())
            assert p.load() and len(made) <= 1  # 复查用不了也照常认东西
            return p.namer is not None

    assert namer_on("Dml")
    assert not namer_on("CPU") and not namer_on("Dml", full=True) and not namer_on("Dml", recheck=False)
    assert namer_on("CPU", recheck=True)
    assert not namer_on("Dml", files=False) and not namer_on("Dml", broken=True)


def test_track_off_only_reports_the_set():
    p, ctx, det = make([[obj("cat", bbox=(5, 40, 10, 10))]] * 2 + [[obj("cat", bbox=(60, 40, 10, 10))]], track=False)
    run(p, ctx, 4)
    assert len(ctx.events) == 1 and "changes" not in ctx.events[0] and "id" not in ctx.events[0]["objects"][0]


def test_small_thing_leaving_reruns_the_model():
    p, ctx, det = make([[obj("cat", bbox=(1000, 500, 40, 40))], [obj("cat", bbox=(1000, 500, 40, 40))], []])
    ctx.image = np.zeros((1440, 2560, 3), np.uint8)
    ctx.image[500:540, 1000:1040] = 200  # 占整个画面不到 0.1%
    for _ in range(3):
        p.step()
    assert det.calls == 1 and len(ctx.events) == 1
    ctx.image[:] = 0
    p.step()
    assert det.calls == 2  # 它待的地方变了：重新看


def test_nothing_at_start_is_silent_and_flicker_ignored():
    p, ctx, det = make([[], [], [obj("cup")], [], [obj("cup")], []])
    run(p, ctx, 6)
    assert ctx.events == []


def test_still_screen_confirms_without_running():
    p, ctx, det = make([[obj("dog")]])
    run(p, ctx, 1)
    p.step()  # 画面没变：不跑模型，但照样确认
    assert det.calls == 1 and [e["names"] for e in ctx.events] == ["dog"]
    p.step()
    assert len(ctx.events) == 1
    ctx.image = None
    p.step()
    assert det.calls == 1


def test_screen_origin_and_apps():
    p, ctx, det = make([[obj("car", bbox=(5, 6, 7, 8))]], confirm=1, apps=["game.exe"])
    p.on_event({"type": "lifecycle", "state": "start", "screens": [
        {"screen": 1, "left": 0, "top": 0, "width": 100, "height": 100},
        {"screen": 2, "left": 2560, "top": -100, "width": 100, "height": 100}]})
    p.on_event({"type": "focus", "app": "other.exe", "screen": 2})
    run(p, ctx, 1)
    assert det.calls == 0 and ctx.grabs == []  # 不在 apps 里：不看
    p.on_event({"type": "focus", "app": "game.exe", "screen": 2})
    run(p, ctx, 1, 3)
    assert ctx.grabs == [2] and ctx.events[0]["objects"][0]["bbox"] == [2565, -94, 7, 8]
    assert ctx.events[0]["screen"] == 2 and ctx.events[0]["app"] == "game.exe"


def test_dfine_model_folder_score_and_names():
    p = ObjectsPlugin({"model": "dfine-l"}, start_thread=False)
    assert p.model_dir.name == "dfine-l" and p.min_score == 0.6
    assert ObjectsPlugin({"model": "dfine-l", "min_score": 0.4}, start_thread=False).min_score == 0.4
    p = ObjectsPlugin({"model": "nano"}, start_thread=False)
    assert p.model_dir.name == "rfdetr-nano" and p.min_score == 0.5


def test_default_model_depends_on_the_gpu(monkeypatch):
    from glance import gpu

    model = lambda **o: ObjectsPlugin(o, start_thread=False).model
    monkeypatch.setattr(gpu, "available", lambda: True)
    assert model() == "dfine-l" and model(device="cpu") == "nano" and model(model="nano") == "nano"
    monkeypatch.setattr(gpu, "available", lambda: False)
    assert model() == "nano"


def test_dfine_input_is_not_normalized():
    x = preprocess(np.full((40, 70, 3), 255, np.uint8), 640, normalize=False)
    assert x.shape == (1, 3, 640, 640) and x.max() == 1.0


def test_dfine_fix_adds_a_dimension_and_keeps_the_rest():
    name = b"/model/decoder/integral/Identity_output_0"
    numbers = np.linspace(-4, 4, 33, dtype=np.float32).tobytes()
    tensor = b"\x08\x21\x10\x01\x42\x29" + name + b"J\x84\x01" + numbers
    graph = b"\x0a\x04" + b"node" + b"\x2a\xb6\x01" + tensor + b"\x12\x01g"
    data = b"\x08\x08" + b"\x12\x02ab" + b"\x3a" + bytes([len(graph) & 127 | 128, len(graph) >> 7]) + graph + b"\x42\x00"
    fixed = tensor.replace(b"\x08\x21", b"\x08\x21\x08\x01", 1)
    new = graph.replace(b"\x2a\xb6\x01" + tensor, b"\x2a\xb8\x01" + fixed)
    assert dfine_fix(data) == b"\x08\x08" + b"\x12\x02ab" + b"\x3a" + bytes([len(new) & 127 | 128, len(new) >> 7]) + new + b"\x42\x00"


def test_namer_top_drops_names_siglip_does_not_think_of():
    class FakeEmbs:
        text_embs = np.array([[0.5, 0], [0.49, 0], [0.48, 0], [0.47, 0], [0, 1.0]], np.float32)  # cat dog cup car (ui)

        def embed(self, images):
            return [np.array([1.0, 0.0], np.float32)] * len(images)

    img = np.zeros((300, 300, 3), np.uint8)
    found = [obj(n, 0.9, (i * 100, 10, 90, 90)) for i, n in enumerate(("cat", "cup", "car"))]
    names = lambda top: [o["name"] for o in Namer(["cat", "dog", "cup", "car"], [], Path("x"), labeler=FakeEmbs(), top=top).name(img, found, 0.5)]
    assert names(3) == ["cat", "cup"] and names(0) == ["cat", "cup", "car"]


def test_namer_top_lets_both_models_decide_the_name():
    class Embs:
        # bench couch cup | gate | (ui)
        text_embs = np.eye(5, dtype=np.float32)

        def __init__(self, looks):
            self.looks = looks

        def embed(self, images):
            return [np.array(v, np.float32) for v in self.looks]

    def name(o, look, words=("gate",)):
        look = look if words else [*look[:3], look[4], 0]
        out = Namer(["bench", "couch", "cup"], [], Path("x"), labeler=Embs([look]), top=2, words=words).name(np.zeros((300, 300, 3), np.uint8), [o], 0.6)
        assert all("also" not in k for k in out)
        return [k["name"] for k in out]

    likes_couch = [0.38, 0.4, 0.1, 0, 0]
    box = (10, 10, 100, 100)
    assert name(obj("couch", 0.55, box), likes_couch) == ["couch"]  # 把握不够 0.6，但 SigLIP 也说是沙发
    assert name(obj("couch", 0.45, box), likes_couch) == []
    assert name(obj("bench", 0.7, box), likes_couch) == ["bench"]  # 长椅排第二，把握够
    assert name(obj("bench", 0.55, box), likes_couch) == []
    assert name({**obj("bench", 0.55, box), "also": {"couch": 0.3}}, likes_couch) == ["couch"]  # 检测器的第二选择正好是 SigLIP 的第一名
    assert name({**obj("bench", 0.45, box), "also": {"couch": 0.3}}, likes_couch) == []  # 太没把握，不改名
    assert name(obj("cup", 0.9, box), likes_couch) == []  # 排第三
    assert name(obj("cup", 0.9, box), [0.4, 0.39, 0.385, 0, 0]) == ["cup"]  # 排第三，但差得很少，检测器又很有把握
    assert name(obj("cup", 0.75, box), [0.4, 0.39, 0.385, 0, 0]) == []
    assert name(obj("bench", 0.9, box), [0.3, 0.4, 0.1, 0, 0]) == []  # 排第二，但差得远
    assert name(obj("couch", 0.55, box), [0.03, 0.05, 0, 0, 0]) == []  # 排第一，但不怎么像
    assert name(obj("bench", 0.55, box), [0.3, 0.2, 0.1, 0.4, 0]) == ["gate"]  # 检测器没有的名字，明显更像
    assert name(obj("bench", 0.9, box), [0.3, 0.2, 0.1, 0.32, 0]) == ["bench"]  # 只像一点点：不改
    assert name(obj("bench", 0.9, box), [0.3, 0.2, 0.1, 0.4, 0.5]) == []  # 其实是界面


def test_siglip_chooses_among_animals():
    """框里是动物，但检测器没有这一种（山羊常叫成鹿）：SigLIP 说更像另一种动物就改；不是动物的不受影响。"""
    class Embs:
        text_embs = np.eye(5, dtype=np.float32)  # deer car | goat door | (ui)

        def __init__(self, look):
            self.look = look

        def embed(self, images):
            return [np.array(self.look, np.float32)] * len(images)

    def name(o, look):
        namer = Namer(["deer", "car"], [], Path("x"), labeler=Embs(look), top=2, words=("goat", "door"))
        return [k["name"] for k in namer.name(np.zeros((300, 300, 3), np.uint8), [o], 0.6)]

    box = (10, 10, 100, 100)
    assert name(obj("deer", 0.8, box), [0.1, 0, 0.125, 0, 0]) == ["goat"]
    assert name(obj("deer", 0.8, box), [0.11, 0, 0.125, 0, 0]) == ["deer"]  # 差得不多：不改
    assert name(obj("deer", 0.8, box), [0.05, 0, 0.09, 0, 0]) == ["deer"]  # 山羊也不怎么像：不改
    assert name(obj("deer", 0.8, box), [0.1, 0, 0.125, 0, 0.2]) == []  # 其实是界面
    assert name(obj("deer", 0.8, box), [0.1, 0.02, 0, 0.125, 0]) == ["deer"]  # 门不是动物，要领先更多才改


def test_a_vehicle_stays_when_the_models_only_disagree_on_the_kind():
    """两个模型都说是车，只是哪一种不一样：照检测器的报，不丢掉。"""
    class Embs:
        text_embs = np.eye(6, dtype=np.float32)  # car truck bus work-vehicle chair | (ui)

        def __init__(self, look):
            self.look = look

        def embed(self, images):
            return [np.array(self.look, np.float32)] * len(images)

    def name(o, look):
        namer = Namer(["car", "truck", "bus", "work vehicle", "chair"], [], Path("x"), labeler=Embs(look), top=2)
        return [k["name"] for k in namer.name(np.zeros((300, 300, 3), np.uint8), [o], 0.6)]

    box = (10, 10, 150, 150)
    assert name(obj("car", 0.6, box), [0.08, 0.1, 0.09, 0.12, 0, 0]) == ["car"]
    assert name(obj("car", 0.6, box), [0.08, 0.1, 0.09, 0.12, 0.125, 0]) == []  # 最像椅子
    assert name(obj("car", 0.6, box), [0.08, 0.1, 0.09, 0.12, 0, 0.2]) == []  # 其实是界面
    assert name(obj("chair", 0.6, box), [0.08, 0.1, 0.09, 0.12, 0, 0]) == []  # 检测器没说是车


def test_small_boxes_are_looked_at_with_more_around_them():
    from glance.objects import crop

    img = np.zeros((1000, 1000, 3), np.uint8)
    assert crop(img, [400, 400, 100, 50], small=True).shape[:2] == (150, 200)
    assert crop(img, [400, 400, 100, 50]).shape[:2] == (60, 120)
    assert crop(img, [400, 400, 200, 200], small=True).shape[:2] == (240, 240)

    class Embs:
        text_embs = np.eye(3, dtype=np.float32)  # cup desk | (ui)

        def embed(self, images):  # 连着周围看像桌子，只看框里像杯子
            return [np.array([0, 0.3, 0] if im.shape[0] > 60 else [0.3, 0, 0], np.float32) for im in images]

    namer = Namer(["cup", "desk"], [], Path("x"), labeler=Embs(), top=2)
    found = [obj("cup", 0.7, (400, 400, 50, 50)), obj("person", 0.9, (100, 100, 50, 50))]
    assert [o["name"] for o in namer.name(img, found, 0.6)] == ["person", "cup"]


def test_small_drawn_icons_are_not_objects():
    """网页上的小按钮常被叫成交通标志：小框里大半是同一个颜色就不报，拍到的小东西照样报。"""
    class NoLook:
        text_embs = np.eye(3, dtype=np.float32)

        def embed(self, images):
            raise AssertionError("small boxes are not looked at")

    img = np.full((300, 300, 3), 255, np.uint8)
    img[30:40, 20:60] = 0  # 白底黑字的按钮
    img[100:130, 10:110] = np.random.default_rng(0).integers(0, 256, (30, 100, 3))
    found = [obj("cat", 0.9, (10, 20, 100, 30)), obj("dog", 0.9, (10, 100, 100, 30))]
    names = lambda top: [o["name"] for o in Namer(["cat", "dog"], [], Path("x"), labeler=NoLook(), top=top).name(img, found, 0.5)]
    assert names(2) == ["dog"] and names(0) == ["cat", "dog"]


def test_no_word_for_people_or_what_they_wear():
    from glance.objects import PEOPLE, WORDS, WORN

    assert not [w for w in WORDS if PEOPLE.search(w) or w in WORN] and len(set(WORDS)) == len(WORDS)


def test_postprocess_second_names_leave_people_out():
    names = {1: "person", 17: "cat", 18: "dog", 75: "remote"}
    logits = np.full((1, 91), -10.0, np.float32)
    logits[0, [1, 17, 18, 75]] = [0.5, 1, 0, -3]
    boxes = np.array([[0.5, 0.5, 0.2, 0.4]], np.float32)
    assert "also" not in postprocess(boxes, logits, names, 200, 100, 0.5)[0]
    assert list(postprocess(boxes, logits, names, 200, 100, 0.5, second=0.25)[0]["also"]) == ["dog"]


def test_dfine_names_hide_what_people_wear(tmp_path, monkeypatch):
    from glance import objects

    class Session:
        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_outputs(self):
            return []

    labels = {"0": "None", "1": "Person", "2": "Sneakers", "3": "SUV", "4": "Lantern"}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "d_fine", "id2label": labels}), encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text('{"size": {"height": 640, "width": 640}}', encoding="utf-8")
    (tmp_path / "model.onnx").write_bytes(b"")
    monkeypatch.setattr(objects, "dfine_fix", lambda data: data)
    monkeypatch.setattr(objects, "open_session", lambda *a, **kw: Session())
    det = objects.Detector(tmp_path)
    assert det.names == {1: "person", 3: "car", 4: "lantern"} and not det.normalize and det.size == 640


def test_bad_model_name():
    try:
        ObjectsPlugin({"model": "huge"}, start_thread=False)
    except ValueError:
        return
    raise AssertionError


class StateCtx:
    def __init__(self, events):
        self.events = events

    def now(self):
        return 100.0

    def recent(self, kind, seconds):
        return [e for e in self.events if e.get("type") == kind]


def test_event_class_text_state_line_and_mcp():
    e = ObjectEvent(objects=[obj("cat", 0.96, (0, 0, 100, 50))], names="cat", app="game.exe", model="rfdetr-nano",
                    latency_ms=60, text="看到：cat").to_dict()
    assert e["type"] == "object" and e["source"] == "builtin:objects"
    assert source_tag(e) == " (detector guess)"
    lines = []
    out = TextOutput(console=False)
    out._write = lines.append
    out({**e, "ts": 0})
    assert lines and lines[0].endswith("看到：cat")
    line = state_line(StateCtx([{**e, "ts": 99}]), {"app": "game.exe", "title": "G"}, None)
    assert "objects on the screen, any window (detector guess, 1 s ago): cat 96% at (50,25)" in line
    line = state_line(StateCtx([{**e, "ts": 99}]), {"app": "other.exe"}, None)
    assert "objects" not in line  # 别的程序时看到的：已经过时
    assert "cat 96% at (50,25) (detector guess)" in event_line({**e, "ts": 99})


def test_real_model_if_available():
    folder = os.environ.get("GLANCE_OBJECTS_MODEL")
    if not folder:
        return
    from glance.objects import Detector

    det = Detector(Path(folder))
    assert det.detect(np.zeros((300, 400, 3), np.uint8)) == []  # 全黑：什么都没有
    img = os.environ.get("GLANCE_OBJECTS_IMAGE")  # 可选：一张有猫的照片
    if img:
        import cv2

        found = det.detect(cv2.imread(img))
        assert "cat" in summary(found), found


def test_look_at_uses_the_running_detector_without_touching_state():
    from glance.objects import LOOK_TILES

    class Det:
        def __init__(self):
            self.calls = []

        def detect(self, img, min_score=0.5, classes=None, people=False):
            self.calls.append((img.shape[:2], people))
            return []

    det = Det()
    p = ObjectsPlugin({"people_apps": ["player.exe"], "apps": ["player.exe", "photos.exe"]}, detector_factory=lambda: det, start_thread=False)
    small, large = np.zeros((300, 400, 3), np.uint8), np.zeros((600, LOOK_TILES + 100, 3), np.uint8)
    assert "loading" in p.look_at(small)[1]
    p.detector = det
    assert "other apps" in p.look_at(small)[1] and not det.calls
    p.on_event({"type": "focus", "app": "photos.exe"})
    assert p.look_at(small) == ([], "") and det.calls == [((300, 400), False)]  # 小块只看一次，不看人
    p.on_event({"type": "focus", "app": "Player.exe"})
    p.look_at(large)
    assert len(det.calls) == 1 + 5 and det.calls[-1][1] is True  # 大块再分 2×2 看
    assert p.runs == 0 and p.last is None


def test_mcp_plugin_gets_the_objects_plugin():
    import tempfile
    from datetime import datetime
    from pathlib import Path

    from glance.builtin_plugins import factories

    make = factories(Path(tempfile.mkdtemp()), datetime.now())
    m = make["builtin:mcp"]({})  # 配置里谁写在前面都行
    assert m._objects() is None
    objects = make["builtin:objects"]({})
    assert m._objects() is objects


def test_changes_within_the_gap_are_merged():
    p, ctx, _ = make([[]], min_gap_s=5, confirm=1)
    p.named_at = {"dog": 99.0, "cup": 100.0}  # 刚报过的：照样等
    clock = [100.0]
    ctx.now = lambda: clock[0]
    seq = [["cat"], ["cat", "dog"], ["cat"], ["cat"], ["cat", "cup"], ["cat", "cup"], ["cat", "cup"], ["cat", "cup"]]
    where = {"cat": (0, 0, 20, 20), "dog": (60, 0, 20, 20), "cup": (100, 50, 20, 20)}
    for i, names in enumerate(seq):
        clock[0] = 100.0 + i
        ctx.image = np.full((90, 160, 3), i * 30, np.uint8)
        p.detector.answers = [[obj(n, 0.9, where[n]) for n in names]]
        p.detector.calls = 0
        p.step()
    assert [e["names"] for e in ctx.events] == ["cat", "cat, cup"], ctx.events  # 狗闪了一下：不说
    assert [c["change"] for c in ctx.events[1]["changes"]] == ["appear"]


def test_new_kind_does_not_wait_for_the_gap():
    p, ctx, _ = make([[]], min_gap_s=5, confirm=2, track=False)
    clock = [100.0]
    ctx.now = lambda: clock[0]
    told = []
    # 猫走了、领带露面两秒：领带马上报。之后领带每两秒闪一次：同一类东西还是至少隔 5 秒
    seq = [["cat"]] * 2 + [[]] * 2 + [["tie"]] * 2 + [[], [], ["tie"], ["tie"]] * 6
    for i, names in enumerate(seq):
        clock[0] = 100.0 + i
        ctx.image = np.full((90, 160, 3), i * 30 % 256, np.uint8)
        p.detector.answers = [[obj(n, 0.9, (0, 0, 20, 20)) for n in names]]
        before = len(ctx.events)
        p.step()
        if len(ctx.events) > before:
            told.append((i, ctx.events[-1]["names"]))
    assert told[:2] == [(1, "cat"), (5, "tie")], told
    later = [i for i, _ in told[1:]]
    assert all(b - a >= 5 for a, b in zip(later, later[1:])), told


def test_kind_seen_before_comes_back_between_events():
    p, ctx, _ = make([[]], min_gap_s=5, confirm=2)
    clock = [100.0]
    ctx.now = lambda: clock[0]
    # 杯子报过又没了；笔记本刚报完，杯子回来露面三秒：不用等下一个 5 秒，否则它走了就再也不提
    seq = [["cup"]] * 2 + [[]] * 8 + [["laptop"]] * 2 + [["laptop", "cup"]] * 3 + [["laptop"]] * 6
    where = {"cup": (0, 0, 20, 20), "laptop": (60, 0, 40, 40)}
    for i, names in enumerate(seq):
        clock[0] = 100.0 + i
        ctx.image = np.full((90, 160, 3), i * 30 % 256, np.uint8)
        p.detector.answers = [[obj(n, 0.9, where[n]) for n in names]]
        p.step()
    assert "cup, laptop" in [e["names"] for e in ctx.events], [e["names"] for e in ctx.events]


def test_net_changes():
    from glance.objects import net_changes

    def c(id, change, region="left", from_region=None):
        return {"id": id, "change": change, "name": "car", "region": region, "bbox": [0, 0, 1, 1],
                **({"from_region": from_region, "direction": "right"} if from_region else {})}

    out = net_changes([c(1, "appear"), c(2, "move", "center", "left"), c(1, "gone"), c(2, "move", "right", "center"),
                       c(3, "move", "center", "left"), c(3, "gone", "center"), c(4, "appear"), c(4, "move", "right", "left"),
                       c(5, "move", "center", "left"), c(5, "move", "left", "center")])
    assert [(x["id"], x["change"], x["region"], x.get("from_region")) for x in out] == [
        (2, "move", "right", "left"), (3, "gone", "center", None), (4, "appear", "right", None)], out


def test_whole_windows_called_tv_or_laptop_are_dropped():
    found = [obj("tv", 0.9, (0, 0, 120, 80)), obj("laptop", 0.8, (0, 0, 20, 20)), obj("bus", 0.8, (0, 0, 160, 30))]
    p, ctx, _ = make([found], confirm=1)
    run(p, ctx, 1)
    assert ctx.events[0]["names"] == "bus, laptop"


def test_event_line_is_english_when_nothing_is_left():
    out = event_line({"type": "object", "ts": 0, "objects": [], "text": "看不到认识的东西了",
                      "changes": [{"id": 1, "change": "gone", "name": "dog", "region": "center", "bbox": [0, 0, 1, 1]}]})
    assert "none recognized any more | dog gone (was center)" in out and out.isascii(), out



def test_power_setting():
    from glance.__main__ import power

    assert power({}) == "daily" and power({"power": "full"}) == "full"
    assert power({"power": "full"}, "daily") == "daily"  # 命令行优先
    try:
        power({"power": "max"})
    except ValueError as e:
        assert "power" in str(e)
    else:
        raise AssertionError("max")


def test_model_is_let_go_when_turned_off():
    import gc
    import weakref

    class Model:
        device = "CPU"
        names = {}

    made = []

    def factory():
        m = Model()
        made.append(weakref.ref(m))
        return m

    gc.disable()  # 不能靠垃圾回收：什么时候来说不准
    try:
        p = ObjectsPlugin({}, detector_factory=factory)
        p.load = lambda: setattr(p, "detector", p.factory()) or True
        p.step = lambda: None
        p.setup(type("Ctx", (), {"log": logging.getLogger("glance.test"), "slower": lambda self: 1})())
        while not made:
            time.sleep(0.01)
        p.shutdown()
        assert p.detector is None and made[0]() is None
    finally:
        gc.enable()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)


class FakeBackground:
    def __init__(self, answers):
        self.answers = list(answers)

    def look(self, img):
        names = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return [{**obj(n, 0.95, (0, 0, 160, 50)), "background": True} for n in names]


def test_background_is_reported_last_without_tracking():
    p, ctx, _ = make([[obj("cat", 0.7)]], background=True)
    p.background = FakeBackground([["tree", "cat"]])  # 检测器已经认出的名字不重复说
    run(p, ctx, 4)
    assert [e["names"] for e in ctx.events] == ["cat, tree"]
    e = ctx.events[0]
    assert [o["name"] for o in e["objects"]] == ["cat", "tree"]  # 把握更高也排在后面
    assert e["objects"][1]["background"] and "id" not in e["objects"][1]
    assert [c["name"] for c in e["changes"]] == ["cat"]


def test_background_missed_once_is_kept_and_leaving_is_reported():
    p, ctx, _ = make([[]], background=True)
    p.background = FakeBackground([["sky"], ["sky"], [], ["sky"], [], [], []])
    run(p, ctx, 4)
    assert [e["names"] for e in ctx.events] == ["sky"]
    run(p, ctx, 3, start=4)
    assert [e["names"] for e in ctx.events] == ["sky", ""]


def test_background_unavailable_keeps_objects_working(tmp_path):
    p, ctx, _ = make([[obj("cat")]], background=True, background_dir=str(tmp_path), download=False, model_dir=str(tmp_path))
    p._load_background()  # 没有模型文件
    assert p.background is None
    run(p, ctx, 2)
    assert [e["names"] for e in ctx.events] == ["cat"]


def test_background_is_on_by_default_only_on_the_gpu(tmp_path, monkeypatch):
    from glance.objects import MODEL_FILES

    monkeypatch.setattr(background, "Background", lambda *a, **k: FakeBackground([[]]))
    for name in MODEL_FILES:
        (tmp_path / name).touch()

    def on(device, **options):
        det = FakeDetector([[]])
        det.device = device
        p = ObjectsPlugin({"model": "nano", "model_dir": str(tmp_path), "download": False, "recheck": False, **options},
                          detector_factory=lambda: det, start_thread=False)
        p.setup(FakeCtx())
        assert p.load()
        return p.background is not None

    assert on("Dml") and not on("CPU")
    assert not on("Dml", background=False) and on("CPU", background=True)


def test_background_regions():
    scores = np.zeros((133, 40, 40), np.float32)
    scores[0] = 0.9  # 人：不取
    scores[119, :20] = 1.4  # 天空
    scores[116, 20:30] = 0.95  # 树
    scores[103, 30:36], scores[99, 36:39] = 0.95, 0.95  # 一半叫海一半叫河：合成一片
    scores[106, 39, :5] = 0.95  # 太小
    gray = np.random.default_rng(0).integers(0, 256, (40, 40)).astype(np.uint8)
    found = [o for o, _ in background.regions(scores, gray, 1600, 800)]
    assert [o["name"] for o in found] == ["sky", "tree", "sea"]
    assert found[0]["score"] == 0.95 and found[1]["bbox"] == [0, 400, 1600, 200]
    gray[:20] = 250  # 一整块同一个颜色：网页底色，不是天空
    assert [o["name"] for o, _ in background.regions(scores, gray, 1600, 800)] == ["tree", "sea"]


def test_background_regions_skip_cells_that_look_like_nothing():
    """黑边和空白处哪一类都不像，硬挑出来的最像的常常是树：不能让它们把旁边真的树拉低到不报。"""
    scores = np.zeros((133, 40, 40), np.float32)
    scores[116] = 0.01
    scores[116, 10:20, 10:20] = 0.95
    gray = np.zeros((40, 40), np.uint8)
    gray[10:20, 10:20] = np.arange(100).reshape(10, 10)
    (tree, _), = background.regions(scores, gray, 400, 400)
    assert tree["name"] == "tree" and tree["score"] == 0.95 and tree["bbox"] == [100, 100, 100, 100]
    scores[116] = 0.01
    assert background.regions(scores, gray, 400, 400) == []


def test_pictures_find_photos_on_a_page():
    page = np.full((900, 1600, 3), 255, np.uint8)
    page[100:110, 100:800:7] = 0  # 一行字：不是图片
    page[300:700, 200:800] = np.random.default_rng(0).integers(0, 256, (400, 600, 3))
    page[300:700, 1000:1400] = (200, 80, 20)  # 单色的图（海报）
    found = pictures.find(page)
    assert found[-1] == [0, 0, 1600, 900] and len(found) == 3
    for box, want in zip(found, ([200, 300, 600, 400], [1000, 300, 400, 400])):
        assert max(abs(a - b) for a, b in zip(box, want)) <= 40  # 小格大约 27 像素


def test_pictures_name_only_what_is_clearly_most_alike(tmp_path):
    own = sum(len(ts) for ts in pictures.NAMES.values())
    size = own + len(pictures.RIVALS) + 2

    class Embs:
        text_embs = np.eye(size, dtype=np.float32)[:-2]
        like: dict = {}
        asked = 0

        def embed(self, images):
            self.asked += 1
            emb = np.zeros(size, np.float32)
            for i, v in self.like.items():
                emb[i] = v
            return [emb for _ in images]

    e = Embs()
    p = pictures.Pictures(tmp_path, {"bed": np.eye(size, dtype=np.float32)[-2], "car": np.eye(size, dtype=np.float32)[-1]}, labeler=e)
    img = np.full((90, 160, 3), 30, np.uint8)

    def names(like):
        p.last, e.like = [], like
        return [o["name"] for o in p.look(img)]

    assert names({0: 0.11, 1: 0.12, own: 0.10}) == ["statue"]  # 同一个名字的两种说法不算对手
    assert names({0: 0.09}) == []  # 都不像
    assert names({0: 0.11, own: 0.12}) == []  # 更像真人
    assert names({size - 2: 0.15, size - 1: 0.12}) == ["bed"]
    assert names({size - 2: 0.15, size - 1: 0.14}) == []  # 检测模型的名字要领先一截
    names({0: 0.12})
    asked = e.asked
    assert p.look(img)[0]["bbox"] == [0, 0, 160, 90] and e.asked == asked  # 没变：不再问
    p.look(255 - img)
    assert e.asked == asked + 1


def test_pictures_do_not_repeat_other_names():
    p, ctx, _ = make([[obj("cat", 0.7)]], background=True)
    p.background, p.pictures = FakeBackground([["tree"]]), FakeBackground([["tree", "cat", "statue"]])
    run(p, ctx, 4)
    assert [e["names"] for e in ctx.events] == ["cat, statue, tree"]


def test_background_recheck_drops_what_looks_like_something_else(tmp_path, monkeypatch):
    class Session:
        def run(self, _, inputs):
            scores = np.zeros((1, 133, 40, 40), np.float32)
            scores[0, 119, :22], scores[0, 85, 22:] = 0.9, 0.9  # 上面天空（大一点，排前面），下面窗帘
            return [scores]

        def get_providers(self):
            return ["CPUExecutionProvider"]

    class Embs:
        text_embs = np.eye(len(set(background.NAMES.values())) + len(background.OTHER), dtype=np.float32)

        def embed(self, images):
            sky, curtain = images
            asked.append(len(images))
            assert (sky != 128).any()
            names = sorted(set(background.NAMES.values()))
            a, b = np.zeros((2, len(self.text_embs)), np.float32)
            a[names.index("sky")], a[-1] = 0.10, 0.11  # 差一点点：留下
            b[names.index("curtain")], b[-1] = 0.06, 0.10  # 其实更像别的
            return [a, b]

    asked = []
    monkeypatch.setattr(background, "open_session", lambda *a, **k: Session())
    b = background.Background(tmp_path, tmp_path, labeler=Embs())
    img = np.random.default_rng(0).integers(0, 256, (120, 160, 3)).astype(np.uint8)
    assert [o["name"] for o in b.look(img)] == ["sky"]
    assert [o["name"] for o in b.look(img)] == ["sky"] and asked == [2]  # 同一块地方刚查过，不再问
    assert "mask" not in b.look(img)[0] and b.look(img, masks=True)[0]["mask"].any()
    grid = np.zeros((40, 40), bool)
    grid[:20] = True
    part = background.only(np.full((120, 160, 3), 9, np.uint8), [0, 30, 160, 60], grid)  # 框的上半是这一块，下半不是
    assert (part[:112] == 9).all() and (part[112:] == 128).all()
