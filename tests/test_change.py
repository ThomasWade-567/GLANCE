"""变化检测的测试（不需要 Windows，也不需要屏幕）。

运行：python -m tests.test_change
"""

import time

import cv2
import numpy as np

from glance.change import ChangeTracker

H, W = 256, 512


def blank():
    return np.full((H, W, 3), 30, dtype=np.uint8)


def with_text(text, x=40, y=80, scale=0.6):
    img = blank()
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (230, 230, 230), 1, cv2.LINE_AA)
    return img


def test_first_frame_is_read_at_once():
    t = ChangeTracker()
    assert t.update(blank(), 0.0) == [(0, 0, W, H)]
    assert t.update(blank(), 0.1) == []


def test_waits_until_settled_by_time():
    t = ChangeTracker(settle=0.15)
    t.update(blank(), 0.0)
    t.update(blank(), 0.1)
    assert t.update(with_text("Hello"), 1.0) == []  # 刚出现，还没停稳
    assert t.changed and t.pending
    assert t.update(with_text("Hello"), 1.1) == []  # 停了 0.1 秒，还不够
    boxes = t.update(with_text("Hello"), 1.16)  # 停了 0.16 秒：可以识别了
    assert len(boxes) == 1
    left, top, right, bottom = boxes[0]
    assert left <= 40 and right >= 100 and top <= 70 and bottom >= 80
    assert not t.pending


def test_poll_settles_without_new_frames():
    """dxgi 在画面不变时不给新帧：poll() 也要能让区域停稳。"""
    t = ChangeTracker(settle=0.15)
    t.update(blank(), 0.0)
    t.update(with_text("Hello"), 1.0)
    assert t.poll(1.05) == []
    assert len(t.poll(1.2)) == 1
    assert t.poll(1.3) == []


def test_keeps_moving_read_every_max_wait():
    t = ChangeTracker(settle=0.15, max_wait=2.0)
    t.update(blank(), 0.0)
    now, got = 1.0, []
    for i in range(30):  # 一直在变（像视频：每 0.1 秒换一次亮度）
        img = blank()
        img[64:128, 64:192] = 60 + (i % 2) * 120
        got += t.update(img, now)
        now += 0.1
    assert len(got) == 1  # 3 秒里只强制识别一次（2 秒时）


def test_small_text_change_detected():
    """缩小后再比较：小字里数字变了也要能发现（和 v0.2 灵敏度差不多）。"""
    t = ChangeTracker()
    t.update(with_text("Score 120", scale=0.8), 0.0)
    t.update(with_text("Score 120", scale=0.8), 0.1)
    t.update(with_text("Score 980", scale=0.8), 0.2)
    assert t.changed


def test_dirty_limits_where_to_look():
    t = ChangeTracker()
    t.update(blank(), 0.0)
    t.update(blank(), 0.1)
    # 字出现在左边，但后端说只有右半边变了：不看左边
    t.update(with_text("Hello", x=40), 0.2, dirty=[(256, 0, 512, 256)])
    assert not t.changed
    # 后端说左半边变了：发现
    t.update(with_text("Hello", x=40), 0.3, dirty=[(0, 0, 256, 256)])
    assert t.changed


def test_settled_looks_only_at_that_place():
    t = ChangeTracker(settle=0.15)
    t.update(blank(), 0.0)
    t.update(with_text("Hello", x=40), 1.0)
    text, elsewhere = (0, 32, 128, 128), (256, 0, 512, 256)
    assert not t.settled(text, 1.1) and t.settled(elsewhere, 1.1)
    assert not t.settled(text, 1.2), "停住了，但还没交给 OCR"
    assert t.poll(1.2) and t.settled(text, 1.2)


def test_speed_4k():
    """4K 画面一帧的变化检测要够快（目标 ≤ 3 毫秒；云端测试机器慢，这里放宽到 30）。"""
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (2160, 3840, 3), dtype=np.uint8)
    t = ChangeTracker()
    t.update(frame, 0.0)
    start = time.perf_counter()
    for i in range(10):
        t.update(frame, 0.01 * i)
    ms = (time.perf_counter() - start) / 10 * 1000
    assert ms < 30, ms


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
