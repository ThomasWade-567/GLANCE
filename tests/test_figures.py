"""没有文字的一行里，哪些数字要报（figures.py）。"""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from glance.events import Emitter
from glance.figures import Hold, worth
from glance.layout import Line
from glance.pipeline import Region
from glance.selection import DENY, Selection
from tests.test_pipeline import EDITOR, FakeBackend, fake_win, make


@pytest.mark.parametrize("text", ["53,376", "¥128", "$ 4.99", "3.14159", "15%", "2026/12/23 1:06", "2026-12-23", "1,280元", "= 1,250.5", "12 × 1,024",
                                  "120 辆", "5个", "18°C", "25 ℃", "72°F", "36.5度", "35 kg", "512 MB"])
def test_reported(text):
    assert worth(text, 0.95)


@pytest.mark.parametrize("text", ["482913", "482 913", "6222 0212 3456 7890", "138-1234-5678", "123", "00", ":47", "12:34", "03:12 / 10:45",
                                  "1:06:33", "482913 15%", "...", "", "192.168.1.10",
                                  "482913 个", "482 913 个", "4829 1376 个", "59 秒", "144 fps", "5m30", "12 口"])
def test_not_reported(text):
    assert not worth(text, 0.95)


def test_low_confidence_is_not_reported():
    assert not worth("15%", 0.6) and worth("15%", None)


def event(text, x=10, w=40):
    return SimpleNamespace(text=text, bbox=[x, 10, w, 20])


def test_only_the_number_that_stays_is_reported():
    h = Hold()
    for i in range(5):  # 每 0.5 秒跳一次
        h.add(event(f"{i}.5%", w=40 + i), i * 0.5)
        assert h.due(i * 0.5) == []
    h.add(event("9.9%", x=200), 2.0)  # 别的地方，互不影响
    assert [e.text for e in h.due(3.0)] == ["4.5%", "9.9%"]
    assert h.due(9.0) == []


def test_bare_numbers_only_in_a_calculator():
    for app in ("calculatorapp.exe", "calc.exe"):
        assert worth("1250", 0.95, app) and worth("= 482913", 0.95, app)
    assert not worth("1250", 0.95, "chrome.exe") and not worth("1250", 0.6, "calc.exe") and not worth("5", 0.95, "calc.exe")


def test_pipeline_reports_a_result_but_not_a_code():
    events = []
    lines = [Line("53,376", 10, 10, 60, 20, score=0.99), Line("482913", 10, 30, 60, 40, score=0.99), Line("Total", 10, 50, 60, 60, score=0.99)]
    ocr = SimpleNamespace(read=lambda img: lines)
    pipe = make([FakeBackend()], Selection(DENY, []), lambda: ocr, Emitter(events.append), fake_win([EDITOR]))
    pipe.regions.put(Region(1, np.zeros((80, 80, 3), np.uint8), 0, 0, [EDITOR], None, time.time(), still=True))
    t = threading.Thread(target=pipe._ocr_loop, args=(ocr,), daemon=True)
    t.start()
    time.sleep(0.5)
    first = [e["text"] for e in events]
    time.sleep(1.0)
    pipe._stop.set()
    t.join(1)
    assert first == ["Total"] and [e["text"] for e in events] == ["Total", "53,376"]
