"""eval/score.py（准确率打分）的测试：命中、延迟、漏报、多余推送、must_not、合成样例的基线。"""

import contextlib
import io
import json
from pathlib import Path

import pytest

from eval.score import main, run, score
from glance.state import StateWatch

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "eval" / "cases"
T0 = 1000.0


def focus(dt, app, title="", **extra):
    return {"schema": 1, "type": "focus", "ts": T0 + dt, "app": app, "title": title, **extra}


def toggle(dt, name, state, app="SystemSettings.exe"):
    return {"schema": 1, "type": "uia", "ts": T0 + dt, "app": app, "role": "toggle", "name": name, "state": state}


def test_run_ticks_on_step_grid():
    # settle 2 s：0 s 切过去，第一个 >= 2 s 的 tick 在 2.0 s
    pushes = run([focus(0, "a.exe")], StateWatch(), end=T0 + 5, step=0.25)
    assert pushes == [(T0 + 2.0, "now: a.exe")]


def test_hit_and_latency():
    r = score([focus(0, "a.exe"), focus(10, "b.exe")],
              {"marks": [{"at": 0, "expect": "now: a.exe"}, {"at": 10, "expect": "B.EXE"}]})
    assert [m["hit"] for m in r["marks"]] == [True, True]
    assert [m["latency_s"] for m in r["marks"]] == [2.0, 2.0]
    s = r["summary"]
    assert (s["recall"], s["missed"], s["false_positives"], s["pushes"], s["latency_median_s"]) == (1.0, 0, 0, 2, 2.0)


def test_miss_and_extra_push():
    # b.exe 只待了 2 s 就切到 c.exe：b 没推出来 = 漏报；c 的推送没有标注 = 多余推送
    r = score([focus(0, "a.exe"), focus(10, "b.exe"), focus(12, "c.exe")],
              {"marks": [{"at": 0, "expect": "a.exe"}, {"at": 10, "expect": "now: b.exe"}]})
    assert [m["hit"] for m in r["marks"]] == [True, False]
    assert r["marks"][1]["latency_s"] is None
    s = r["summary"]
    assert (s["hits"], s["expected"], s["missed"], s["false_positives"], s["recall"]) == (1, 2, 1, 1, 0.5)
    assert r["pushes"][1] == {"t": 14.0, "text": "now: c.exe (was a.exe)", "bad": ["not expected by any mark"]}


def test_one_push_matches_only_one_mark():
    r = score([focus(0, "a.exe")], {"marks": [{"at": 0, "expect": "a.exe"}, {"at": 0, "expect": "a.exe"}]})
    assert [m["hit"] for m in r["marks"]] == [True, False]
    assert r["summary"]["recall"] == 0.5


def test_must_not_counts_wrong_push_once():
    events = [focus(0, "SystemSettings.exe"), toggle(0.5, "蓝牙", "on"), toggle(10, "蓝牙", "off")]
    r = score(events, {"marks": [{"at": 0, "expect": "SystemSettings"},
                                 {"at": 10, "expect": "蓝牙", "must_not": ["off", "蓝牙"]}]})
    assert r["marks"][1]["hit"] is True  # 匹配上了，但内容推错了
    assert len(r["marks"][1]["violations"]) == 2
    assert r["summary"]["false_positives"] == 1  # 同一条推送只算一次


def test_no_marks_every_push_is_extra():
    r = score([focus(0, "a.exe")], {"marks": []})
    assert r["summary"]["recall"] is None and r["summary"]["false_positives"] == 1


def test_bad_mark_rejected():
    with pytest.raises(ValueError):
        score([focus(0, "a.exe")], {"marks": [{"at": 0}]})


@pytest.mark.parametrize("case", ["calculator", "settings_toggle", "flicker"])
def test_cases_baseline(case):
    """合成样例：现在的 Glance 应该全中、没有误报。改了 StateWatch 后这里失败 = 准确率变了，看看是不是想要的。"""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main([str(CASES / f"{case}.jsonl"), str(CASES / f"{case}.json"), "--json"])
    s = json.loads(out.getvalue())["summary"]
    assert s["recall"] == 1.0 and s["false_positives"] == 0
    assert s["latency_median_s"] <= 3.0


def test_text_report():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main([str(CASES / "flicker.jsonl"), str(CASES / "flicker.json")])
    text = out.getvalue()
    assert "HIT" in text and "OK" in text and "summary: recall 100% (1/1)" in text
