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
