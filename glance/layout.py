"""排版：把被折成多行的同一段文字合并回一句。

OCR 是一行一行识别的。桌面图标名、网页段落、聊天气泡太长时会折行，
比如「Climb the」+「Tower」，本来是一个名字却变成两条。

第一步，同一行里被拆开的单词（如「Climb」「the」）先拼回去：
高度重叠、左右间距不超过一个空格宽（行高的 1/4）。

第二步，只有同时满足下面所有条件，上下两行才会合并（宁可不合，也不乱合）：
1. 字差不多大：两行文字框高度相差不超过 60%（OCR 的框高度本身有误差）。
2. 挨得很近：上下间距不超过行高的 35%。菜单、列表的行距一般更大，不会被合并。
3. 对齐：明显居中（图标名、居中标题），或者左边对齐（段落）。
4. 除非明显是居中排版，否则还要像段落折行：
   - 上一行至少 8 个字（菜单项、按钮这类短词不会折行）；
   - 上一行不比下一行窄（折行时上一行总是先写满）；
   - 上一行不能以句号、冒号、括号等结尾。
   这样代码、命令行输出这类「一行一句」的内容不会被连成一大段。
"""

from dataclasses import dataclass

MAX_HEIGHT_RATIO = 1.6
MAX_GAP = 0.35  # 行高的倍数
MAX_LEFT_OFFSET = 0.5  # 左对齐：左边缘相差不超过行高的这么多倍
MAX_CENTER_OFFSET = 0.5  # 居中：中心点相差不超过行高的这么多倍……
MIN_CENTER_LEFT_OFFSET = 0.2  # ……而且左边缘明显不齐（否则分不清是不是居中）
MIN_WIDTH_RATIO = 0.9  # 上一行宽度至少是下一行的 90%
MIN_WRAP_CHARS = 8  # 段落折行时，上一行至少这么多字
MAX_WORD_GAP = 0.25  # 同一行单词之间的最大间距（行高的倍数），约一个空格宽
LINE_END = tuple("。！？；：.!?;:)）]】}\"”'’")


@dataclass
class Line:
    text: str
    left: int
    top: int
    right: int
    bottom: int
    score: float | None = None  # OCR 置信度 0~1，没有时为 None

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def center_x(self) -> float:
        return (self.left + self.right) / 2


def should_merge(upper: Line, lower: Line) -> bool:
    h_small, h_big = sorted((upper.height, lower.height))
    if h_small <= 0 or h_big / h_small > MAX_HEIGHT_RATIO:
        return False
    h = (upper.height + lower.height) / 2
    gap = lower.top - upper.bottom
    if not (-0.3 * h <= gap <= MAX_GAP * h):
        return False
    left_offset = abs(upper.left - lower.left)
    if (
        abs(upper.center_x - lower.center_x) <= MAX_CENTER_OFFSET * h
        and left_offset >= MIN_CENTER_LEFT_OFFSET * h
    ):
        return True  # 明显是居中排版（图标名、标题）
    if left_offset > MAX_LEFT_OFFSET * h:
        return False
    # 左对齐：要像段落折行
    if len(upper.text) < MIN_WRAP_CHARS or upper.text.endswith(LINE_END):
        return False
    return upper.width >= MIN_WIDTH_RATIO * lower.width


def same_row(a: Line, b: Line) -> bool:
    """b 是不是紧跟在 a 右边、同一行的下一个词。"""
    if a.text.endswith(("...", "…")):
        return False  # 被截断的名字后面是另一段
    overlap = min(a.bottom, b.bottom) - max(a.top, b.top)
    h = min(a.height, b.height)
    gap = b.left - a.right
    return h > 0 and overlap >= 0.6 * h and -0.3 * h <= gap <= MAX_WORD_GAP * h


def merge_lines(lines: list[Line]) -> list[Line]:
    """把属于同一段的行合并，返回合并后的列表（按从上到下排序）。"""
    # 第一步：同一行的词拼起来
    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda l: l.left):
        for row in rows:
            if same_row(row[-1], line):
                row.append(line)
                break
        else:
            rows.append([line])
    lines = [_join(r, sep=" ") for r in rows]

    # 第二步：上下折行的行拼起来
    groups: list[list[Line]] = []
    for line in sorted(lines, key=lambda l: (l.top, l.left)):
        # 找一个「最后一行」正好在它上面、且符合合并条件的组，选最近的那个
        candidates = [g for g in groups if should_merge(g[-1], line)]
        if candidates:
            best = min(candidates, key=lambda g: line.top - g[-1].bottom)
            best.append(line)
        else:
            groups.append([line])
    return [_join(g) for g in groups]


def _join(group: list[Line], sep: str = "") -> Line:
    text = group[0].text
    for line in group[1:]:
        # 英文单词之间补空格，中文直接连起来
        if text[-1:].isascii() and text[-1:].isalnum() and line.text[:1].isascii() and line.text[:1].isalnum():
            text += " "
        else:
            text += sep if sep and not _is_cjk(text[-1:]) else ""
        text += line.text
    return Line(
        text,
        min(l.left for l in group),
        min(l.top for l in group),
        max(l.right for l in group),
        max(l.bottom for l in group),
        # 合并后的置信度取最低的那一行，宁可保守
        min((l.score for l in group if l.score is not None), default=None),
    )


def _is_cjk(ch: str) -> bool:
    return bool(ch) and "\u4e00" <= ch <= "\u9fff"
