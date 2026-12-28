"""eval 的录像（clip.py）、录制（record.py）和打分（run.py）的测试。不需要真屏幕，也不跑 OCR。"""

import json
import time

import numpy as np
import pytest

from eval.clip import ClipReader, ClipWriter, changed_boxes
from eval.record import PAGES, SCENES, page_answers, record, shift
from eval.run import eval_config, grade, summary, text_accuracy, totals
from glance.backends import Backend, Frame
from glance.pipeline import WinApi
from glance.selection import Selection
from glance.windows import Window, app_at

MON = {"left": 0, "top": 0, "width": 200, "height": 150}
SCREENS = [(1, MON)]


def picture(seed=0):
    return np.random.default_rng(seed).integers(0, 255, (150, 200, 3), dtype=np.uint8)


def test_changed_boxes():
    a = picture()
    assert changed_boxes(a, a.copy()) == []
    b = a.copy()
    b[5, 5] ^= 1  # 一个像素
    b[149, 199] ^= 1  # 右下角，不满一格
    assert sorted(changed_boxes(a, b)) == [(0, 0, 64, 64), (192, 128, 8, 22)]


def test_clip_round_trip(tmp_path):
    a = picture()
    b = a.copy()
    b[10:20, 10:20] = 0
    w = Window("标题", "a.exe", (0, 0, 100, 100), hwnd=7)
    clip = ClipWriter(tmp_path, {"seconds": 2})
    clip.windows(0, 7, [w])
    clip.frame(0, a)
    clip.windows(0.5, 7, [w])  # 没变，不写
    clip.frame(1, b)
    clip.close()
    assert len((tmp_path / "clip.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    r = ClipReader(tmp_path)
    assert r.go(0.5) and np.array_equal(r.pixels, a) and r.windows == [w] and r.fg == 7
    assert not r.go(0.9)
    assert r.go(5) and np.array_equal(r.pixels, b)  # 小块是无损的
    r.close()


class FakeScreen(Backend):
    name = "fake"

    def latest(self):
        return Frame(np.full((150, 200, 3), 200, np.uint8), time.monotonic())


def test_record_blacks_out_hidden_apps(tmp_path):
    wins = [Window("私人聊天", "chat.exe", (0, 0, 50, 50), hwnd=1), Window("计算器", "calc.exe", (0, 0, 200, 150), hwnd=2)]
    api = WinApi(lambda: list(wins), lambda: 2, app_at, lambda h: next(w.rect for w in wins if w.hwnd == h))
    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "old").write_text("上一次录的", encoding="utf-8")
    record(folder, 0.5, Selection("deny", ["chat.exe"]), [FakeScreen()], MON, SCREENS, ({"marks": [{"at": 9}]}, time.time() - 2), win=api)
    assert 6 < json.loads((folder / "answers.json").read_text(encoding="utf-8"))["marks"][0]["at"] <= 7
    assert not (folder / "old").exists()
    assert "私人聊天" not in (folder / "clip.jsonl").read_text(encoding="utf-8")
    r = ClipReader(folder)
    r.go(1)
    assert r.pixels[:50, :50].max() == 0 and r.pixels[100, 100].min() == 200
    assert [w.title for w in r.windows] == ["", "计算器"]
    r.close()


def test_failed_recording_keeps_the_old_one(tmp_path):
    class Broken(FakeScreen):
        def start(self):
            raise OSError("no screen")

    folder = tmp_path / "x"
    folder.mkdir()
    (folder / "old").write_text("上一次录的", encoding="utf-8")
    api = WinApi(list, lambda: 0, app_at, lambda h: None)
    with pytest.raises(RuntimeError):
        record(folder, 0.3, Selection(), [Broken()], MON, SCREENS, win=api)
    assert (folder / "old").exists()


def test_text_accuracy():
    assert text_accuracy("你好 世界", "前面的字你好世界后面的字") == 1
    assert text_accuracy("abcd", "abxd") == 0.75
    assert text_accuracy("abcd", "") == 0


def test_grade_and_totals():
    def e(t, type_, **kw):
        return {"schema": 1, "ts": 100 + t, "type": type_, **kw}

    events = [e(0, "lifecycle"), e(1, "text", text="音量 设置"), e(2, "object", objects=[{"name": "cat"}]),
              e(12, "object", objects=[{"name": "cat"}, {"name": "kite"}, {"name": "cup"}])]
    r = grade(events, {"text": [{"from": 0, "to": 5, "has": ["音量设置", "亮度"]}],
                       "objects": [{"from": 5, "to": 9, "has": ["cat"]},  # 没有新事件：沿用之前的
                                   {"from": 11, "to": 15, "has": ["cat", "dog"], "maybe": ["cup"]}],
                       "marks": []})
    assert [t["ok"] for t in r["text"]] == [True, False]
    assert r["objects"][0] == {"from": 5, "found": ["cat"], "missed": [], "wrong": []}
    assert r["objects"][1] == {"from": 11, "found": ["cat"], "missed": ["dog"], "wrong": ["kite"]}
    # 之前报过的字，后面还在屏幕上：算读到；过后才报的不算
    later = grade(events, {"text": [{"from": 8, "to": 9, "has": ["音量设置"]}]})["text"]
    assert later[0]["ok"]
    assert not grade([e(0, "lifecycle"), e(20, "text", text="音量设置")], {"text": [{"from": 0, "to": 9, "has": ["音量设置"]}]})["text"][0]["ok"]
    t = totals({"x": r})
    assert (t["text_ok"], t["text"], t["objects_found"], t["objects"], t["objects_wrong"], t["push_false"]) == (1, 2, 2, 3, 1, 0)
    assert "(last time 1/2)" in summary(t, t)


def test_eval_config_never_reaches_outside(tmp_path):
    cfg = {"uia": {"enabled": True}, "ocr_workers": 2,
           "plugins": [{"name": n} for n in ("builtin:mcp", "builtin:memory", "builtin:scene", "builtin:objects", "my_plugin")]}
    out = eval_config(cfg, ["chat.exe"], tmp_path / "events.jsonl")
    assert [p["name"] for p in out["plugins"]] == ["builtin:objects", "builtin:logfile"]
    assert out["uia"] == {"enabled": False} and out["ocr_workers"] == 2 and out["apps"] == ["chat.exe"]
    json.dumps(out)


def test_scene_names_are_unique():
    assert len({s[0] for s in SCENES}) == len(SCENES)


@pytest.mark.parametrize("page", sorted(PAGES.glob("*.html")), ids=lambda p: p.stem)
def test_page_answers_fit_the_scene(page):
    seconds = {s[0]: s[2] for s in SCENES}[page.stem]
    answers = page_answers(page)
    assert set(answers) <= {"text", "objects", "marks", "things", "happened"}
    for a in (a for part in answers.values() for a in part):
        assert 0 <= a["at"] < seconds if "at" in a else 0 <= a["from"] < a["to"] <= seconds


def test_shift_to_clip_time():
    moved = shift({"text": [{"from": 0, "to": 8, "has": ["a"]}], "happened": [{"at": 5, "what": "b"}]}, 0.5)
    assert moved == {"text": [{"from": 0, "to": 7.5, "has": ["a"]}], "happened": [{"at": 4.5, "what": "b"}]}


def test_queue_score(tmp_path):
    front, back = Window("a", "front.exe", (0, 0, 50, 50), hwnd=1), Window("b", "back.exe", (0, 0, 200, 150), hwnd=2)
    clip = ClipWriter(tmp_path, {"seconds": 9})
    clip.windows(0, 1, [front, back])
    clip.windows(5, 2, [front, back])
    clip.close()

    def e(t, type_, **kw):
        return {"ts": 100 + t, "type": type_, **kw}

    events = [e(0, "lifecycle"), e(1, "text", text="x", app="front.exe", delay=0.2), e(2, "text", text="y", app="back.exe", delay=3.0),
              e(6, "text", text="z", app="back.exe", delay=0.4), e(3, "text", text="old event without a delay", app="back.exe"),
              e(7, "stats", ocr_regions=10, dropped_regions=2, replaced_regions=1, ocr_queue=5), e(9, "stats", ocr_regions=4, dropped_regions=1, ocr_queue=0)]
    r = grade(events, {}, ClipReader(tmp_path).front_app)
    assert r["queue"] == {"regions": 14, "dropped": 3, "replaced": 1, "left": 0, "late": [0.2, 3.0, 0.4], "late_front": [0.2, 0.4], "late_back": [3.0]}
    t = totals({"x": r})
    assert (t["regions"], t["regions_dropped"], t["text_late_s"], t["text_late_max_s"]) == (14, 3, 0.4, 3.0)
    assert "regions dropped" in summary(t, {"text_ok": 0, "text": 0, "objects_found": 0, "objects": 0, "objects_wrong": 0,
                                            "push_ok": 0, "push": 0, "push_false": 0}), "和加这几项之前的结果也能比"
