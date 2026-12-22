"""截屏方式选择、WGC 画面对齐、涂黑的测试（不需要 Windows）。

运行：python -m tests.test_backends
"""

import numpy as np

from glance import backends
from glance.backends.wgc_backend import fit
from glance.selection import DENY, Selection, black_out, hidden_mask
from glance.windows import Window


def test_chains():
    assert backends.screen_chain("auto") == ["dxgi", "mss"]
    assert backends.screen_chain("mss") == ["mss"]
    assert backends.window_chain("auto") == ["wgc", "printwindow"]
    assert backends.window_chain("printwindow") == ["printwindow"]
    assert backends.screen_chain("wgc") == ["dxgi", "mss"]  # 选错模式：自动选择


def test_make_sources_skips_unavailable():
    # 这里不是 Windows（或没装 dxcam）：dxgi 创建失败，留下 mss（mss 在没有屏幕的机器上也可能失败）
    sources, notes = backends.make_sources(False, "auto")
    names = [s.name for s in sources]
    assert "dxgi" not in names or len(names) == 2
    _, notes = backends.make_sources(True, "dxgi")
    assert "白名单模式" in notes[0]


def test_wgc_fit():
    img = np.arange(120 * 214 * 3, dtype=np.uint32).reshape(120, 214, 3).astype(np.uint8)
    # 画面比窗口宽 14、高 7：左右各 7 像素看不见的边框，下面 7 像素
    out = fit(img, (100, 50, 300, 163))
    assert out.shape == (113, 200, 3) and (out == img[:113, 7:207]).all()
    assert fit(img, (0, 0, 300, 300)) is None  # 画面比窗口小：还没跟上
    same = fit(img, (0, 0, 214, 120))
    assert same.shape == img.shape


def test_black_out_same_as_mask():
    screen = {"left": 0, "top": 0, "width": 100, "height": 100}
    wins = [Window("聊天", "chat.exe", (60, 60, 140, 90)), Window("游戏", "game.exe", (0, 0, 80, 80)),
            Window("隐藏", "chat.exe", (-50, -50, 10, 10), minimized=True)]
    sel = Selection(DENY, ["chat.exe"])
    a = np.full((100, 100, 3), 9, dtype=np.uint8)
    black_out(a, wins, sel, screen)
    b = np.full((100, 100, 3), 9, dtype=np.uint8) * hidden_mask(wins, sel, screen)[:, :, None]
    assert (a == b).all() and (a[60:90, 60:] == 0).all() and a[0, 0, 0] == 9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
