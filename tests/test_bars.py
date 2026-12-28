"""横着的进度条、血条（bars.py）：画一张假的屏幕，看它变长变短。"""

import cv2
import numpy as np

from glance.bars import Bars, find

GREEN, RED, TRACK, PAGE = (60, 200, 60), (50, 40, 200), (215, 215, 215), (245, 245, 245)


def screen(fills, colour=GREEN, track=TRACK, noise=None, over=None):
    """fills：每条填了百分之几；条宽 400、高 20。"""
    img = np.full((720, 1280, 3), PAGE, np.uint8) if noise is None else noise.copy()
    for i, p in enumerate(fills):
        y = 100 + 60 * i
        if track is not None:
            cv2.rectangle(img, (200, y), (599, y + 19), track, -1)
        cv2.rectangle(img, (200, y), (200 + max(4 * p, 1) - 1, y + 19), colour if not callable(colour) else colour(p), -1)
    if over is not None:
        cv2.rectangle(img, (over, 60), (over + 600, 500), (120, 90, 60), -1)
    return img


def run(frame, seconds=12):
    bars, out = Bars(), []
    for i in range(seconds * 4):
        out += bars.look(frame(i / 4), 1000 + i / 4)
    return out


def test_finds_the_bar():
    assert (200, 100, 440, 120) in find(screen([60]))


def test_filling_up_is_reported_once():
    [(bar, move)] = run(lambda t: screen([10 + int(t * 7)]))
    assert move.change == "rise" and move.start < 20
    assert abs(bar.box[0] - 200) <= 3 and abs(bar.box[2] - 600) <= 4  # 空的那一段也算进总长


def test_round_ends():
    def frame(t):
        img, w = screen([], track=None), 30 + int(t * 30)
        for colour, right in ((TRACK, 700), (GREEN, 200 + w)):
            cv2.line(img, (200, 116), (right, 116), colour, 32, cv2.LINE_AA)
        return img
    found = run(frame)
    assert [m.change for _, m in found] == ["rise"]


def test_losing_health_over_a_moving_background():
    r = np.random.default_rng(0)
    noises = [cv2.resize(r.integers(0, 255, (72, 128, 3), np.uint8), (1280, 720)) for _ in range(8)]
    hp = lambda t: 100 if t < 6 else 80 if t < 7 else 55 if t < 8 else 25
    found = run(lambda t: screen([hp(t)], lambda p: GREEN if p > 50 else RED, (15, 15, 15), noises[int(t * 4) % 8]))
    assert len(found) == 1 and found[0][1].change in ("drop", "fall")
    assert found[0][1].start == 100 and found[0][1].end < 30


def test_one_missed_look_does_not_silence_it():
    hp = lambda t: 100 if t < 6 else 80 if t < 7 else 55 if t < 8 else 25
    found = run(lambda t: screen([] if 7.5 <= t < 8 else [hp(t)]))  # 刚好有两次没量到
    assert [m.change for _, m in found] == ["drop"]


def test_a_window_sliding_over_it_is_not_a_trend():
    assert run(lambda t: screen([100], over=int(max(620 - 60 * t, 150)))) == []


def test_still_or_scrolling_bars_are_quiet():
    assert run(lambda t: screen([40])) == []
    assert run(lambda t: screen([10 + int(t * 7)] * 4)) == []  # 好几条一起变


def test_a_sign_flashing_by_is_quiet():
    assert run(lambda t: screen([100 if t < 6.5 else 79 if t < 7 else 5] if 5 < t < 7.5 else [])) == []


def test_page_change_is_quiet():
    assert run(lambda t: screen([80] if t < 6 else [30], GREEN if t < 6 else RED)) == []
