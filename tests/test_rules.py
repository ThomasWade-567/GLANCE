"""规则识别器的测试：用画出来的假画面，不需要 Windows，也不需要屏幕。

运行：python -m tests.test_rules
"""

import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from glance import icons, rules
from glance.backends import Frame
from glance.events import Emitter
from glance.pipeline import Pipeline, RateControl, WinApi
from glance.rule_tools import add_rule, main_color, make_rule, to_base
from glance.selection import DENY, Selection
from glance.windows import Window, app_at

GREEN = (60, 200, 60)  # BGR
RED = (40, 40, 220)


def write_pack(folder: Path, meta: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "pack.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def pack_from(meta: dict, files: dict | None = None):
    tmp = tempfile.TemporaryDirectory()
    folder = write_pack(Path(tmp.name) / "game", meta)
    for name, img in (files or {}).items():
        icons.imwrite(folder / name, img)
    pack, notes = rules.load_pack(folder)
    return pack, notes, tmp


def bar_image(fill: float, w=200, h=100) -> np.ndarray:
    """一张 w×h 的图，(10,10) 起有一根 100×10 的横条，填满 fill（0~1）的部分是绿色。"""
    img = np.zeros((h, w, 3), np.uint8)
    img[10:20, 10:10 + round(100 * fill)] = (60, 200, 60)
    return img


def crop_of(img):
    h, w = img.shape[:2]

    def crop(x, y, cw, ch):
        if x < 0 or y < 0 or x + cw > w or y + ch > h:
            return None
        return img[y:y + ch, x:x + cw]
    return crop


GAUGE = {"name": "hp", "kind": "gauge", "roi": [10, 10, 100, 10], "color": "#3cc83c", "direction": "right", "text": "血 {value}%"}


def test_scale_roi():
    # 窗口内容区 2560x1440，从 (100, 50) 开始：坐标都乘 2
    assert rules.scale_roi((10, 20, 30, 40), (1280, 720), (100, 50, 2660, 1490)) == (120, 90, 60, 80)
    assert rules.scale_roi((0, 0, 1280, 720), (1280, 720), (0, 0, 640, 360)) == (0, 0, 640, 360)


def test_color_and_gauge():
    pack, _, tmp = pack_from({"apps": ["g.exe"], "base": [200, 100], "rules": [
        GAUGE,
        {"name": "red", "kind": "color", "roi": [150, 50, 20, 20], "color": [220, 40, 40], "min_ratio": 0.5},
        {"name": "low", "all": ["hp < 30"]},
        {"name": "ok", "not": ["low"]},
    ]})
    img = bar_image(0.25)
    img[50:70, 150:170] = RED
    r = rules.read_rules(pack, crop_of(img), (0, 0, 200, 100), rules.TemplateCache())
    assert r["hp"].value == 25 and r["hp"].bbox == (10, 10, 100, 10)
    assert r["red"].hit and r["red"].value == 100.0
    assert r["low"].hit and not r["ok"].hit
    assert r["low"].bbox == (10, 10, 100, 10)  # 组合规则的位置 = 用到的规则合起来
    r = rules.read_rules(pack, crop_of(bar_image(0.8)), (0, 0, 200, 100), rules.TemplateCache())
    assert r["hp"].value == 80 and not r["red"].hit and not r["low"].hit and r["ok"].hit
    tmp.cleanup()


def test_gauge_vertical():
    pack, _, tmp = pack_from({"apps": ["g.exe"], "base": [50, 100], "rules": [
        {"name": "e", "kind": "gauge", "roi": [10, 0, 10, 100], "color": "#3cc83c", "direction": "up"}]})
    img = np.zeros((100, 50, 3), np.uint8)
    img[60:100, 10:20] = GREEN  # 下面 40% 是绿的
    assert rules.read_rules(pack, crop_of(img), (0, 0, 50, 100), rules.TemplateCache())["e"].value == 40
    tmp.cleanup()


def test_template_rule_scales_with_window():
    rng = np.random.default_rng(1)
    mark = rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)
    pack, _, tmp = pack_from({"apps": ["g.exe"], "base": [200, 100], "rules": [
        {"name": "mark", "kind": "template", "roi": [100, 20, 60, 60], "template": "mark.png"}]}, {"mark.png": mark})
    # 窗口是基准的 2 倍大：图标也是 2 倍
    img = np.zeros((200, 400, 3), np.uint8)
    img[60:92, 220:252] = cv2.resize(mark, (32, 32), interpolation=cv2.INTER_NEAREST)
    r = rules.read_rules(pack, crop_of(img), (0, 0, 400, 200), rules.TemplateCache())
    assert r["mark"].hit and r["mark"].score > 0.9, r["mark"]
    r = rules.read_rules(pack, crop_of(np.zeros((200, 400, 3), np.uint8)), (0, 0, 400, 200), rules.TemplateCache())
    assert not r["mark"].hit
    tmp.cleanup()


def test_bad_packs():
    cases = [
        ({"rules": [GAUGE]}, "apps"),
        ({"apps": ["g.exe"], "rules": []}, "rules"),
        ({"apps": ["g.exe"], "rules": [{**GAUGE, "kind": "blob"}]}, "kind"),
        ({"apps": ["g.exe"], "rules": [{**GAUGE, "color": "green"}]}, "color"),
        ({"apps": ["g.exe"], "rules": [{**GAUGE, "roi": [1, 2, 0, 4]}]}, "roi"),
        ({"apps": ["g.exe"], "rules": [GAUGE, GAUGE]}, "hp"),
        ({"apps": ["g.exe"], "rules": [{"name": "a", "all": ["b"]}]}, "b"),
        ({"apps": ["g.exe"], "rules": [{"name": "a", "all": ["b"]}, {"name": "b", "any": ["a"]}]}, "→"),
        ({"apps": ["g.exe"], "rules": [{"name": "a", "all": ["hp <"]}, GAUGE]}, "hp <"),
        ({"apps": ["g.exe"], "rules": [{**GAUGE, "priority": "urgent"}]}, "priority"),
    ]
    for meta, word in cases:
        try:
            pack_from(meta)
        except rules.RuleError as e:
            assert word in str(e), (word, str(e))
        else:
            raise AssertionError(f"应该报错：{meta}")


class FakeRoiOCR:
    """假的 OCR：按 ROI 左上角像素的颜色返回不同的字；记下调用次数。"""

    def __init__(self, texts):
        self.texts = texts  # BGR 元组 -> 文字
        self.calls = []

    def read_roi(self, img, lines=1):
        self.calls.append((img.shape, lines))
        text = self.texts.get(tuple(int(v) for v in img[0, 0]), "")
        return text, (0.9 if text else None)


def label_image(color, w=200, h=100):
    img = np.zeros((h, w, 3), np.uint8)
    img[50:70, 20:120] = color
    return img


OCR_RULE = {"name": "banner", "kind": "ocr", "roi": [20, 50, 100, 20]}


def test_ocr_rule_parse():
    pack, notes, tmp = pack_from({"apps": ["g.exe"], "rules": [
        OCR_RULE,
        {"name": "win", "kind": "ocr", "roi": [0, 0, 10, 10], "lines": 2, "expect": ["胜利", "Victory"], "report": "hit"},
        {"name": "num", "kind": "ocr", "roi": [0, 0, 10, 10], "expect": {"regex": r"\d+"}},
        {"name": "x", "any": ["banner"]}]})
    by = {r.name: r for r in pack.rules}
    assert notes == [] and set(by) == {"banner", "win", "num", "x"}
    assert by["banner"].lines == 1 and by["banner"].report == "change" and by["banner"].expect == []
    assert by["win"].lines == 2 and by["win"].report == "hit" and by["win"].expect == ["胜利", "Victory"]
    assert by["num"].expect_re.search("abc 12")
    tmp.cleanup()
    cases = [
        ({**OCR_RULE, "lines": 0}, "lines"),
        ({**OCR_RULE, "report": "step"}, "report"),
        ({**OCR_RULE, "expect": "胜利"}, "expect"),
        ({**OCR_RULE, "expect": {"regex": "("}}, "expect"),
        ({"name": "t", "kind": "ocr"}, "roi"),
    ]
    for raw, word in cases:
        try:
            pack_from({"apps": ["g.exe"], "rules": [raw]})
        except rules.RuleError as e:
            assert word in str(e), (word, str(e))
        else:
            raise AssertionError(f"应该报错：{raw}")


def test_ocr_rule_reading_and_cache():
    pack, _, tmp = pack_from({"apps": ["g.exe"], "base": [200, 100], "rules": [
        OCR_RULE, {**OCR_RULE, "name": "won", "expect": ["Victory"], "report": "hit"}, {"name": "x", "all": ["won"]}]})
    reader = FakeRoiOCR({(255, 255, 255): "Victory!", (0, 0, 255): "Defeat"})
    cache = {}
    img = label_image((255, 255, 255))
    r = rules.read_rules(pack, crop_of(img), (0, 0, 200, 100), rules.TemplateCache(), cache, ocr=reader)
    assert r["banner"].text == "Victory!" and r["banner"].hit and r["won"].hit and r["x"].hit
    assert r["banner"].bbox == (20, 50, 100, 20) and reader.calls[0] == ((20, 100, 3), 1)
    n = len(reader.calls)
    rules.read_rules(pack, crop_of(img), (0, 0, 200, 100), rules.TemplateCache(), cache, ocr=reader)
    assert len(reader.calls) == n, "画面没变，不应该再识别"
    r = rules.read_rules(pack, crop_of(label_image((0, 0, 255))), (0, 0, 200, 100), rules.TemplateCache(), cache, ocr=reader)
    assert r["banner"].text == "Defeat" and r["banner"].hit and not r["won"].hit and not r["x"].hit
    # 没有 OCR：ocr 规则不看，用到它的组合也不算
    r = rules.read_rules(pack, crop_of(img), (0, 0, 200, 100), rules.TemplateCache())
    assert r == {"x": rules.Reading()}
    tmp.cleanup()


def test_ocr_rule_tracker():
    pack, _, tmp = pack_from({"apps": ["g.exe"], "base": [200, 100], "rules": [
        {**OCR_RULE, "stable_ms": 0, "text": "横幅：{text}"},
        {**OCR_RULE, "name": "won", "expect": ["Victory"], "report": "hit", "stable_ms": 0, "text": "赢了"}]})
    reader = FakeRoiOCR({(255, 255, 255): "Victory!", (0, 0, 255): "Defeat"})
    tracker = rules.Tracker()

    def at(color, t):
        readings = rules.read_rules(pack, crop_of(label_image(color)), (0, 0, 200, 100), rules.TemplateCache(), ocr=reader)
        return [(c.rule.name, c.text) for c in tracker.update(pack, readings, t)]

    assert at((0, 0, 0), 0.0) == []  # 一开始没字：不说话
    assert at((0, 0, 255), 0.1) == [("banner", "横幅：Defeat")]
    assert at((0, 0, 255), 0.2) == []
    assert at((255, 255, 255), 0.3) == [("banner", "横幅：Victory!"), ("won", "赢了")]
    assert at((0, 0, 0), 0.4) == [("banner", "banner：没有字了"), ("won", "不再：赢了")]
    tmp.cleanup()


def test_engine_has_ocr():
    pack, _, tmp = pack_from({"apps": ["g.exe"], "rules": [OCR_RULE]})
    assert rules.RuleEngine([pack]).has_ocr
    pack2, _, tmp2 = pack_from({"apps": ["g.exe"], "rules": [GAUGE]})
    assert not rules.RuleEngine([pack2]).has_ocr
    tmp.cleanup(), tmp2.cleanup()


def test_tracker_stable_and_steps():
    pack, _, tmp = pack_from({"apps": ["g.exe"], "base": [200, 100], "rules": [
        {**GAUGE, "stable_ms": 100}, {"name": "low", "all": ["hp < 30"], "stable_ms": 100, "text": "血少", "text_off": "血回来了"}]})
    tracker = rules.Tracker()

    def at(fill, t):
        readings = rules.read_rules(pack, crop_of(bar_image(fill)), (0, 0, 200, 100), rules.TemplateCache())
        return [(c.rule.name, c.text) for c in tracker.update(pack, readings, t)]

    assert at(0.85, 0.0) == []  # 还没稳定
    assert at(0.85, 0.15) == [("hp", "血 85%")]  # 一开始报告一次数值；low 不成立，不说话
    assert at(0.82, 0.3) == []  # 还在同一格（80~89）
    assert at(0.2, 0.4) == []
    assert at(0.85, 0.45) == []  # 只闪了一下：不报
    assert at(0.2, 0.5) == []
    assert at(0.2, 0.65) == [("hp", "血 20%"), ("low", "血少")]
    assert at(0.5, 0.7) == []
    assert at(0.5, 0.85) == [("hp", "血 50%"), ("low", "血回来了")]
    tmp.cleanup()


class FakeBackend:
    name = "fake"
    signals_change = False

    def __init__(self, img):
        self.img = img

    def start(self):
        pass

    def latest(self):
        return Frame(self.img.copy(), time.monotonic())

    def stop(self):
        pass


class NoOCR:
    def read(self, img):
        return []


def run_with_rules(meta, img, windows, fg, sel, seconds=0.6):
    tmp = tempfile.TemporaryDirectory()
    pack, _ = rules.load_pack(write_pack(Path(tmp.name) / "game", meta))
    events = []
    win = WinApi(lambda: list(windows), lambda: fg, app_at, lambda h: None, list,
                 lambda h: next((w.rect for w in windows if w.hwnd == h), None))
    monitor = {"left": 0, "top": 0, "width": img.shape[1], "height": img.shape[0]}
    pipe = Pipeline(sel, [FakeBackend(img)], monitor, [(1, monitor)], NoOCR, Emitter(events.append), win=win,
                    rate=RateControl(fixed=0.01), rules=rules.RuleEngine([pack]))
    pipe.start()
    time.sleep(seconds)
    stats = pipe.stats()
    pipe.stop()
    pipe.check()
    tmp.cleanup()
    return [e for e in events if e["type"] == "rule"], stats


GAME = Window("Game", "g.exe", (0, 0, 200, 100), hwnd=7)


def test_pipeline_emits_rule_events():
    meta = {"apps": ["g.exe"], "base": [200, 100], "fps": 20, "rules": [{**GAUGE, "stable_ms": 0, "priority": "high"}]}
    got, stats = run_with_rules(meta, bar_image(0.4), [GAME], 7, Selection(DENY, []))
    assert len(got) == 1, got
    e = got[0]
    assert e["name"] == "hp" and e["pack"] == "game" and e["value"] == 40 and e["text"] == "血 40%"
    assert e["source"] == "rule:game.hp" and e["priority"] == "high" and e["app"] == "g.exe"
    assert e["bbox"] == [10, 10, 100, 10] and e["location"]["bbox"] == e["bbox"]
    assert stats.rule_ms is not None


def test_pipeline_rules_respect_hiding_and_foreground():
    meta = {"apps": ["g.exe"], "base": [200, 100], "fps": 20, "rules": [{**GAUGE, "stable_ms": 0}]}
    got, _ = run_with_rules(meta, bar_image(0.4), [GAME], 7, Selection(DENY, ["g.exe"]))
    assert got == []  # 用户屏蔽了这个程序：不看
    got, _ = run_with_rules(meta, bar_image(0.4), [GAME], 99, Selection(DENY, []))
    assert got == []  # 不在最前面
    got, _ = run_with_rules({**meta, "foreground_only": False}, bar_image(0.4), [GAME], 99, Selection(DENY, []))
    assert len(got) == 1


def test_capture_helpers():
    patch = np.zeros((10, 10, 3), np.uint8)
    patch[:, :7] = GREEN
    assert main_color(patch) == "#3cc83c"
    # 内容区 (100,50)-(740,410) 是 640x360，基准 1280x720：坐标乘 2
    assert to_base((110, 60, 130, 70), (100, 50, 740, 410), (1280, 720)) == [20, 20, 40, 20]
    rule = make_rule("hp", "gauge", [1, 2, 3, 4], patch, "up")
    assert rule["direction"] == "up" and rule["color"] == "#3cc83c"
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / "game"
        add_rule(folder, "g.exe", rule)
        add_rule(folder, "g.exe", {**rule, "roi": [5, 6, 7, 8]})  # 同名：替换
        meta = json.loads((folder / "pack.json").read_text(encoding="utf-8"))
        assert meta["apps"] == ["g.exe"] and len(meta["rules"]) == 1 and meta["rules"][0]["roi"] == [5, 6, 7, 8]
        rules.load_pack(folder)  # 写出来的包能直接用


def test_example_pack_loads():
    pack, notes = rules.load_pack(Path(__file__).resolve().parent.parent / "examples" / "rules" / "farm")
    assert pack.apps == ["farm.exe"] and not notes


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
