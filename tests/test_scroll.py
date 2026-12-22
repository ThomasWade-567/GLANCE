"""滚动时不重复报字的测试。

运行：python -m tests.test_scroll
"""

from types import SimpleNamespace

from glance.scroll import KEEP_S, ScrollFilter


def line(text, x, y, app="chrome.exe"):
    return SimpleNamespace(app=app, text=text, bbox=[x, y, 100, 20])


def texts(events):
    return [e.text for e in events]


def page(dy, n=5):
    return [line(f"line {i}", 50 + i % 2, 100 + 30 * i + dy) for i in range(n)]


def test_scrolled_lines_are_not_told_again_but_new_ones_are():
    f = ScrollFilter()
    assert len(f.fresh(page(0), 0)) == 5
    assert texts(f.fresh([*page(-60), line("new at the bottom", 50, 300)], 1)) == ["new at the bottom"]
    assert f.fresh(page(-90), 2) == []  # 接着滚：和上一次的位置比


def test_repeats_that_are_not_scrolling_are_told():
    f = ScrollFilter()
    f.fresh(page(0), 0)
    assert len(f.fresh(page(0), 1)) == 5  # 原地又出现（关掉又打开）：照样报
    assert len(f.fresh(page(40, n=2), 2)) == 2  # 只有两行挪了：聊天里又发了一遍
    f = ScrollFilter()
    f.fresh(page(0), 0)
    assert len(f.fresh([line(f"line {i}", 50, 100 + 70 * i) for i in range(1, 5)], 1)) == 4  # 各挪各的，不是滚动
    f = ScrollFilter()
    f.fresh(page(0), 0)
    assert len(f.fresh(page(-60), KEEP_S + 1)) == 5  # 太久以前的不算


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
