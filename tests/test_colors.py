"""只变颜色的变化（colors.py）：状态灯、血条、人形图变色要报一次；出现、消失、悬停、选中、换页、一直闪都不报。"""

import cv2
import numpy as np
import pytest

from glance.colors import NAMES, Colors, name_of
from glance.events import TrendEvent
from glance.trend import english

PAGE = (245, 245, 245)
GREEN, YELLOW, RED, BLUE, GRAY = (70, 190, 60), (40, 200, 235), (45, 45, 215), (220, 110, 0), (175, 175, 175)


def page(*shapes, back=PAGE):
    """shapes：(圆 / 方, 左, 上, 右, 下, 颜色)。"""
    img = np.full((720, 1280, 3), back, np.uint8) if isinstance(back, tuple) else back.copy()
    for kind, l, t, r, b, colour in shapes:
        if kind == "dot":
            cv2.ellipse(img, ((l + r) // 2, (t + b) // 2), ((r - l) // 2, (b - t) // 2), 0, 0, 360, colour, -1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (l, t), (r - 1, b - 1), colour, -1)
    return img


def run(frame, seconds=12):
    colors, out = Colors(), []
    for i in range(int(seconds * 4)):
        out += [(r.start, r.end) for r in colors.look(frame(i / 4), 1000 + i / 4)]
    return out


def test_names():
    img = np.array([[GREEN, YELLOW, RED, BLUE, GRAY, (255, 255, 255), (10, 30, 10)]], np.uint8)
    assert [NAMES[n] for n in name_of(img)[0]] == ["green", "yellow", "red", "blue", "gray", "white", "black"]


@pytest.mark.parametrize("size", [12, 40])
def test_status_light(size):
    assert run(lambda t: page(("dot", 200, 200, 200 + size, 200 + size, GREEN if t < 5 else RED))) == [("green", "red")]


def test_light_goes_on_and_off():
    assert run(lambda t: page(("dot", 200, 200, 224, 224, GREEN if 4 < t < 12 else GRAY)), 18) == [("gray", "green"), ("green", "gray")]


def test_bar_that_only_changes_color():
    assert run(lambda t: page(("box", 200, 200, 500, 218, GREEN if t < 5 else RED))) == [("green", "red")]


def test_slow_change_over_a_moving_background():
    """人形图慢慢由绿到黄再到黑，后面的画面一直在动。"""
    r = np.random.default_rng(0)
    noise = [cv2.resize(r.integers(30, 200, (72, 128, 3), np.uint8), (1280, 720)) for _ in range(8)]

    def colour(t):
        k = min(max((t - 5) / 3, 0), 1)
        return (15, 15, 15) if t > 14 else tuple(int(a + (b - a) * k) for a, b in zip(GREEN, YELLOW))

    assert run(lambda t: page(("box", 600, 200, 700, 360, colour(t)), back=noise[int(t * 4) % 8]), 20) == [("green", "yellow"), ("yellow", "black")]


def test_flashing_is_said_once_it_stops():
    def frame(t):
        return page(("dot", 200, 200, 224, 224, RED if t > 16 or t > 4 and int(t / 2) % 2 else GRAY))
    said = run(frame, 26)
    assert len(said) <= 3 and said[-1][1] == "red"


@pytest.mark.parametrize("frame", [
    lambda t: page(*[("dot", 200, 200, 230, 230, RED)] * (4 < t < 9)),  # 小红点出现又消失
    lambda t: page(("box", 200, 200, 350, 240, BLUE if t > 4 else (225, 225, 225))),  # 鼠标划过按钮
    lambda t: page(("box", 200, 200, 350, 240, (180, 80, 0) if t > 4 else BLUE)),  # 只变深了一点
    lambda t: page(*[("dot", 200 + 40 * i, 200, 224 + 40 * i, 224, BLUE if int(t / 4) % 4 == i else GRAY) for i in range(4)]),  # 轮播图下面的小点
    lambda t: page(*[("box", 200 + 160 * i, 200, 350 + 160 * i, 240, RED if int(t / 4) % 3 == i else GREEN) for i in range(3)]),  # 换标签页
    lambda t: page(*[("dot", 200 + 60 * i, 200, 230 + 60 * i, 230, GREEN if t < 5 else RED) for i in range(5)]),  # 换主题
    lambda t: page(("dot", 200, 200, 230, 230, GREEN if t < 5 else RED), back=PAGE if t < 5 else (90, 60, 30)),  # 换了一页
    lambda t: page(("dot", 200, 200, 230, 230, RED if 5 <= t < 5.75 else GREEN)),  # 只闪了一下
], ids=["badge", "hover", "shade", "carousel", "tabs", "theme", "page", "blink"])
def test_quiet(frame):
    assert run(frame) == []


def test_a_line_of_text_changing_color_is_quiet():
    def frame(t):
        img = page()
        cv2.putText(img, "will fill all", (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, GREEN if t < 5 else RED, 7)
        return img
    assert run(frame) == []


def test_the_words_next_to_it():
    colors, light = Colors(), (200, 200, 214, 214)
    colors.read((0, 0, 1280, 720), [((226, 196, 330, 220), "Server 2"), ((226, 240, 330, 264), "Server 3"), ((60, 196, 190, 220), "Status")])
    assert colors.label(light) == "Server 2"
    colors.read((0, 180, 1280, 230), [((226, 196, 330, 220), "●●●●●●")])  # 重读以后换成了遮掉的字
    assert colors.label(light) == ""


def test_one_short_sentence():
    e = TrendEvent(what="color", change="color", from_color="green", to_color="red", label="Server 2", bbox=[0, 0, 10, 10], screen=1, region="top_left").to_dict()
    assert english(e) == 'A spot at the top-left (next to "Server 2") changed color: green → red'
    assert "start" not in e and "seconds" not in e


def test_a_small_camera_move_is_quiet():
    """镜头动一下又停住：草地上碰巧有一块由绿变黄，别处也一起变了。"""
    r = np.random.default_rng(3)
    world = cv2.resize(r.integers(0, 255, (60, 100, 3), np.uint8), (2000, 1200), interpolation=cv2.INTER_NEAREST)
    assert run(lambda t: world[100:820, 100 + 20 * int(t > 5):1380 + 20 * int(t > 5)]) == []


def test_big_subtitle_words_are_quiet():
    def frame(t):
        img = page(back=(30, 30, 30))
        cv2.putText(img, "MOON" if t < 5 else "WOOD", (200, 400), cv2.FONT_HERSHEY_SIMPLEX, 2, GREEN if t < 5 else YELLOW, 14)
        return img
    assert run(frame) == []


def test_pipeline_reports_it_only_when_turned_on():
    import time

    from glance.backends import Frame
    from glance.selection import DENY, Selection
    from tests.test_pipeline import EDITOR, FakeBackend, fake_win, make

    def go(**options):
        began, got = time.monotonic(), []

        class Screen(FakeBackend):
            def latest(self):
                img = np.full((100, 200, 3), 245, np.uint8)
                cv2.circle(img, (100, 50), 12, GREEN if time.monotonic() - began < 6 else RED, -1)
                return Frame(img, time.monotonic())

        class Reader:
            def read(self, img):
                return []

            def read_roi(self, img):
                return "", 0.0

        pipe = make([Screen()], Selection(DENY, []), Reader, got.append, fake_win([EDITOR]), trends=True, **options)
        pipe.start()
        time.sleep(9)
        pipe.stop()
        pipe.check()
        return [(e.what, e.from_color, e.to_color, e.source) for e in got if e.type == "trend"]

    assert go(color_changes=True) == [("color", "green", "red", "core:colors")]
    assert go() == []
