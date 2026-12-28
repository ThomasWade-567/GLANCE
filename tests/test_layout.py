"""折行合并的测试。数据是真实 OCR 在模拟画面上给出的文字框。

运行：python -m tests.test_layout
"""

from glance.layout import Line, merge_lines


def texts(lines):
    return [l.text for l in merge_lines([Line(*x) for x in lines])]


def test_desktop_icons_merge():
    assert texts([
        ("Climb the", 28, 76, 93, 98), ("Tower", 37, 96, 81, 117),
        ("Green", 288, 77, 351, 96), ("Valley", 295, 94, 344, 118),
        ("GPU", 304, 248, 335, 265), ("Monitor", 278, 267, 361, 285),
        ("山海", 415, 245, 472, 268), ("奇谈", 429, 263, 470, 288),
    ]) == ["Climb the Tower", "Green Valley", "山海奇谈", "GPU Monitor"]


def test_paragraph_merges():
    assert texts([
        ("Glance持续观察你的电脑屏幕，用小模型和传统算法在本", 19, 21, 425, 40),
        ("地检测发生了什么变化，只在需要时才请大模型介入。", 18, 43, 394, 62),
        ("这是第二段，单独一行。", 18, 65, 187, 84),
    ]) == [
        "Glance持续观察你的电脑屏幕，用小模型和传统算法在本地检测发生了什么变化，只在需要时才请大模型介入。",
        "这是第二段，单独一行。",
    ]


def test_split_words_rejoin():
    # 整屏截图时 OCR 把「Climb the」拆成了两个词
    assert texts([
        ("Climb", 228, 178, 265, 200), ("the", 268, 178, 290, 200),
        ("Tower", 237, 198, 281, 219), ("回收站", 364, 178, 416, 199),
    ]) == ["Climb the Tower", "回收站"]


def test_menu_items_stay_separate():
    assert texts([
        ("新建窗口", 17, 14, 85, 37), ("打开文件", 17, 46, 87, 70),
        ("另存为", 17, 77, 71, 103), ("打印", 16, 110, 54, 135),
    ]) == ["新建窗口", "打开文件", "另存为", "打印"]


def test_code_lines_stay_separate():
    assert texts([
        ("def main():", 10, 10, 100, 28), ("print(1)", 42, 30, 110, 48),
        ("return value", 42, 50, 140, 68),
    ]) == ["def main():", "print(1)", "return value"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)


def test_wide_spaces_in_code_rejoin():
    """等宽字体的空格和字母一样宽（每个字 18 像素），OCR 会从空格那里拆开。"""
    def mono(text, left, top):
        out, x = [], left
        for word in text.split(" "):
            out.append((word, x + 2, top, x + len(word) * 18 - 2, top + 40))
            x += (len(word) + 1) * 18
        return out

    code = ["def total(prices, discount):", "result = 0", "return result - discount"]
    got = texts([w for i, line in enumerate(code) for w in mono(line, 48 + (i > 0) * 72, 100 + i * 50)])
    assert got == code
    assert texts(mono("python -m pytest basket.py", 48, 100)) == ["python -m pytest basket.py"]


def test_neighbours_in_an_ordinary_font_stay_apart():
    # 隔得和上面一样开，但宽窄随字母变：不是等宽字体，是菜单或图标名
    assert texts([("Window", 0, 0, 92, 32), ("Tools", 106, 0, 164, 32), ("Filter", 178, 0, 230, 32),
                  ("Format", 244, 0, 330, 32)]) == ["Window", "Tools", "Filter", "Format"]


def test_short_mixed_lines_stay_separate():
    assert texts([("README 更新", 0, 0, 143, 29), ("Python 写了", 0, 25, 143, 62)]) == ["README 更新", "Python 写了"]
    assert texts([("把 README 更新", 3, 0, 175, 28), ("用 Python 写了", 3, 28, 175, 60)]) == ["把 README 更新", "用 Python 写了"]


def test_terminal_lines_stay_separate():
    assert texts([
        ("[29/60]", 18, 70, 112, 102), ("packed", 130, 70, 208, 102), ("box-063 for shelf F, 87 items", 226, 70, 630, 102),
        ("checked", 648, 70, 743, 102), ("[30/60] packed", 14, 98, 209, 130), ("box-100", 227, 98, 321, 130),
        ("for shelf A, 90", 340, 98, 546, 130), ("items checked", 564, 98, 743, 130),
        ("[31/60] packed box-036 for shelf B, 93 items checked", 11, 123, 746, 160),
    ]) == ["[29/60] packed box-063 for shelf F, 87 items checked", "[30/60] packed box-100 for shelf A, 90 items checked",
           "[31/60] packed box-036 for shelf B, 93 items checked"]
    assert texts([
        ("FAILED test_cart.py::test_discount_is_applied", 28, 197, 657, 229), ("- assert 30 == 27.0", 674, 197, 940, 229),
        ("1 failed, 2", 29, 226, 182, 257), ("passed", 200, 226, 280, 257), ("in", 298, 226, 322, 257), ("0.15s", 340, 226, 404, 257),
    ]) == ["FAILED test_cart.py::test_discount_is_applied - assert 30 == 27.0", "1 failed, 2 passed in 0.15s"]


def test_terminal_rows_with_loose_boxes_rejoin():
    # OCR 的框比字宽出一圈，短词尤其明显，左右还会叠在一起
    assert texts([
        ("[38/60]", 14, 322, 128, 354), ("packed box-093 for shelf C, 114 items checked", 115, 321, 760, 356),
        ("[39/60]", 14, 350, 132, 381), ("packed box-029 for shelf D, 117 items checked", 115, 348, 761, 383),
        ("packed box-002 for shelf F, 123", 127, 404, 561, 438), ("items checked", 580, 404, 760, 437), ("[41/60]", 14, 406, 132, 437),
    ]) == ["[38/60] packed box-093 for shelf C, 114 items checked", "[39/60] packed box-029 for shelf D, 117 items checked",
           "[41/60] packed box-002 for shelf F, 123 items checked"]
