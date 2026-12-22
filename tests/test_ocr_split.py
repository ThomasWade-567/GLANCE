"""一行里挨着的两个图标名要拆开。数据是真实 OCR 的字/词框。

运行：python -m tests.test_ocr_split
"""

from glance.ocr import _split_line


def box(x0, x1, y0=63, y1=78):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def texts(text, words):
    full = box(min(w[1] for w in words), max(w[2] for w in words))
    return [l.text for l in _split_line(text, full, [(t, 0.9, box(a, b)) for t, a, b in words])]


def test_big_gap_splits():
    assert texts("Riot Client GRYPHLINK", [("Riot", 179, 206), ("Client", 209, 249), ("GRYPHLINK", 262, 334)]) == [
        "Riot Client", "GRYPHLINK"]


def test_ellipsis_splits():
    assert texts("Counter-Str... No Man's", [("Counter-Str...", 254, 346), ("No", 350, 367), ("Man's", 374, 415)]) == [
        "Counter-Str...", "No Man's"]


def test_ellipsis_splits_char_boxes():
    # 中英混排时 OCR 逐字给框
    chars = [(ch, 560 + i * 6, 565 + i * 6) for i, ch in enumerate("Sievert...")]
    assert texts("Sievert... Sky", chars + [("S", 627, 633), ("k", 633, 639), ("y", 639, 645)]) == [
        "Sievert...", "Sky"]


def test_normal_spaces_kept():
    assert texts("Google Play", [("Google", 90, 139), ("Play", 140, 169)]) == ["Google Play"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
