"""排版：把被折成多行的同一段文字合并回一句。

OCR 是一行一行识别的。桌面图标名、网页段落、聊天气泡太长时会折行，
比如「Climb the」+「Tower」，本来是一个名字却变成两条。

第一步，同一行里被拆开的单词（如「Climb」「the」）先拼回去：
高度重叠、左右间距不超过一个空格宽（行高的 1/4）。
代码和命令行用的等宽字体，空格和字母一样宽，会超过这个数：看得出是等宽字体时（mono_pitch），隔一个字宽也算。

第二步，只有同时满足下面所有条件，上下两行才会合并（宁可不合，也不乱合）：
1. 字差不多大：两行文字框高度相差不超过 60%（OCR 的框高度本身有误差）。
2. 挨得很近：上下间距不超过行高的 35%。菜单、列表的行距一般更大，不会被合并。
3. 对齐：明显居中（图标名、居中标题），或者左边对齐（段落）。
4. 除非明显是居中排版，否则还要像段落折行：
   - 上一行至少 8 个字那么宽，英文字母算半个（菜单项、按钮这类短词不会折行）；
   - 上一行不比下一行窄（折行时上一行总是先写满）；
   - 上一行不能以句号、冒号、括号等结尾。
   这样代码、命令行输出这类「一行一句」的内容不会被连成一大段。看得出是等宽字体的英文，一律不合并。

表格、文件列表里的格子，单看两行和折行的段落一样，要整列一起看（table_cells）：上下对齐、行距一样的几行是一列，
列里长短不一、没写满就换行的，是一格一格的，左右、上下都不拼。table_rows 再把同一行的格子放在一起给 AI 看。
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

MAX_HEIGHT_RATIO = 1.6
MAX_GAP = 0.35  # 行高的倍数
MAX_LEFT_OFFSET = 0.5  # 左对齐：左边缘相差不超过行高的这么多倍
MAX_CENTER_OFFSET = 0.5  # 居中：中心点相差不超过行高的这么多倍……
MIN_CENTER_LEFT_OFFSET = 0.2  # ……而且左边缘明显不齐（否则分不清是不是居中）
MIN_WIDTH_RATIO = 0.9  # 上一行宽度至少是下一行的 90%
MIN_WRAP_CHARS = 8  # 段落折行时，上一行至少这么多字
MAX_WORD_GAP = 0.25  # 同一行单词之间的最大间距（行高的倍数），约一个空格宽
MONO_OFF, MONO_OFF_EACH = 0.45, 0.015  # 等宽字体里，一段字的宽度和「字数 × 字宽」最多差这么多个字宽，每多一个字再加一点
MONO_PADS = (0.0, 0.35)  # OCR 的框有的贴着字，有的左右多出一圈（行高的倍数），短词受影响最大
MONO_CHARS = 14  # 至少这么多个字，才看得出是不是等宽字体
MONO_SHARE = 0.8  # 这么多的字都对得上才算
MONO_BETTER = 0.7  # 而且误差不到「按普通字体算」的这么多倍（i 窄 m 宽）：菜单、图标名碰巧也对得上时，不会被拼起来
MIN_BROKEN = 6  # 至少这么多段字，才去找没拼成整行的
DENSE = 1.0  # 行距不超过框高的这么多倍，算挨得很紧（网页、菜单一般在 1.2 倍以上）
SPARSE = 0.55  # 比框高的这么多倍还小，是左右几栏的行错开了，不是真的行距
EVEN_ROWS = 0.5  # 至少这么多行的行距一样；网页、整个桌面上的行距有大有小
MAX_HOLE = 3  # 一行里两段之间最多隔行距的这么多倍（约 6 个字宽，中间常漏掉一两个字），再远的是另一栏
TALL = 1.4  # 比平常的框高出这么多倍，是上下两行读到一起了
BROKEN_SHARE = 0.15  # 至少这么多行被切成几段，才整片按行重读
LOWER = 0.05  # OCR 的框偏上这么多行距：不往下挪一点，下划线会被切掉
MIN_ROWS = 3  # 至少这么多行上下对齐、行距一样，才算一列
COLUMN_OFF = 0.4  # 一列里上下两行的左边（右边、中间）最多差行高的这么多倍
ROW_STEP = 3.0  # 上下两行的中间最多隔行高的这么多倍
STEP_OFF = 0.2  # 一列里的行距最多差行高的这么多倍
SAME_ROW = 0.35  # 两列里的两格，中间的高度最多差行高的这么多倍，算同一行
FULL = 0.93  # 上一行加上下一行的第一个词，还不到最宽那行的这么多倍：明明放得下，不是折行
BESIDE = 1.5  # 左右两段隔不到行高的这么多倍：是同一行字被切开的
RAGGED = 0.3  # 一列里这么多行都没写满就换了行：是一格一格的，不是段落
LINE_END = tuple("。！？；：.!?;:)）]】}\"”'’")


@dataclass
class Line:
    text: str
    left: int
    top: int
    right: int
    bottom: int
    score: float | None = None  # OCR 置信度 0~1，没有时为 None
    secret: bool = False  # 完整模式：这行里有验证码、卡号这些（见 mask.mask_lines）
    pitch: float = 0.0  # 整行重读过、确定是等宽字体的一整行（见 ocr.OCR._whole_rows）：每个字多宽。不和上下行合并

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def center_x(self) -> float:
        return (self.left + self.right) / 2


def should_merge(upper: Line, lower: Line, pitch: float = 0.0, whole: bool = True) -> bool:
    """whole：上一行到头了、下一行从头开始（一行字没有被切成几段）。"""
    h_small, h_big = sorted((upper.height, lower.height))
    if h_small <= 0 or h_big / h_small > MAX_HEIGHT_RATIO:
        return False
    h = (upper.height + lower.height) / 2
    gap = lower.top - upper.bottom
    if not (-0.3 * h <= gap <= MAX_GAP * h):
        return False
    if upper.pitch or lower.pitch or pitch and upper.text.isascii() and lower.text.isascii():
        return False  # 代码、命令行
    left_offset = abs(upper.left - lower.left)
    if (
        abs(upper.center_x - lower.center_x) <= MAX_CENTER_OFFSET * h
        and left_offset >= MIN_CENTER_LEFT_OFFSET * h
    ):
        return True  # 明显是居中排版（图标名、标题）
    if left_offset > MAX_LEFT_OFFSET * h or not whole:
        return False
    # 左对齐：要像段落折行
    if sum(0.5 if c.isascii() else 1 for c in upper.text) < MIN_WRAP_CHARS or upper.text.endswith(LINE_END):
        return False
    return upper.width >= MIN_WIDTH_RATIO * lower.width


def _fits(line: Line, pitch: float) -> bool:
    n = len(line.text)
    return line.text.isascii() and any(abs(line.width - pad * line.height - n * pitch) <= (MONO_OFF + MONO_OFF_EACH * n) * pitch for pad in MONO_PADS)


def _usual_width(text: str) -> float:
    """普通字体里大约多宽，以小写字母 a 为 1。"""
    return sum(0.55 if c in "iljtfrI.,:;'|![]()/ " else 1.6 if c in "mwMW@" else 1.3 if c.isupper() else 1.0 for c in text)


def _misfit(words: list[Line], width, pads=MONO_PADS) -> float:
    """按 width 估宽度，一共差多少个字宽。"""
    chars = sum(width(l.text) for l in words)
    sizes = [max(sum(l.width - pad * l.height for l in words) / chars, 0.1) for pad in pads]
    return min(sum(min(abs((l.width - pad * l.height) / each - width(l.text)) for pad in pads) for l in words) for each in sizes)


def mono_pitch(lines: list[Line]) -> float:
    """这些字如果是等宽字体，每个字多宽；不是或看不出来返回 0。只看英文、数字：汉字本来就一样宽。"""
    words = [l for l in lines if l.text.isascii() and len(l.text) >= 3]
    if len(words) < 2:
        return 0.0
    # 越长的字，框多出来的那点影响越小：对得上的一样多时用长的估
    pitch = max((((l.width - pad * l.height) / len(l.text), len(l.text)) for l in words for pad in MONO_PADS),
                key=lambda p: (sum(len(l.text) for l in words if _fits(l, p[0])), p[1]))[0]
    fit = [len(l.text) for l in words if _fits(l, pitch)]
    enough = len(fit) >= 2 and sum(fit) >= MONO_CHARS and sum(fit) >= MONO_SHARE * sum(len(l.text) for l in words)
    # 框贴着字时不用管那一圈，直接比更分得开；所以两种比法有一种像就算
    better = any(_misfit(words, len, pads) < MONO_BETTER * _misfit(words, _usual_width, pads) for pads in (MONO_PADS[:1], MONO_PADS))
    return pitch if enough and better else 0.0


def same_row(a: Line, b: Line, pitch: float = 0.0) -> bool:
    """b 是不是紧跟在 a 右边、同一行的下一个词。pitch：等宽字体每个字多宽。"""
    if a.text.endswith(("...", "…")):
        return False  # 被截断的名字后面是另一段
    overlap = min(a.bottom, b.bottom) - max(a.top, b.top)
    h = min(a.height, b.height)
    gap = b.left - a.right
    if h <= 0 or overlap < 0.6 * h:
        return False
    mono = pitch > 0 and _fits(a, pitch) and _fits(b, pitch)
    return -(0.6 if mono else 0.3) * h <= gap <= max(MAX_WORD_GAP * h, (1 + MONO_OFF) * pitch if mono else 0)


def broken_rows(lines: list[Line]) -> list[tuple[int, int, int, int, str]]:
    """行挨得很紧（终端、代码）、又有不少行被切成几段的：返回每一行的 (左, 上, 右, 下, 这一行读到的碎片)。

    这时 OCR 的框比字高，上下两行的框会叠在一起，甚至两行读成一段，所以行的上下边按行距算，不用框的。"""
    if len(lines) < MIN_BROKEN:
        return []
    usual = sorted(l.height for l in lines)[len(lines) // 2]

    def middle(l):
        return (l.top + l.bottom) / 2

    rows: list[list[Line]] = []
    for line in sorted((l for l in lines if 0.6 * usual <= l.height <= TALL * usual), key=middle):
        if rows and middle(line) - sum(map(middle, rows[-1])) / len(rows[-1]) <= 0.3 * usual:
            rows[-1].append(line)
        else:
            rows.append([line])
    centers = [sum(map(middle, r)) / len(r) for r in rows]
    steps = sorted(b - a for a, b in zip(centers, centers[1:]))
    if len(steps) < 2 or sum(len(r) > 1 for r in rows) < BROKEN_SHARE * len(rows):
        return []
    step = steps[len(steps) // 2]
    if not SPARSE * usual <= step <= DENSE * usual or sum(abs(s - step) <= 0.15 * step for s in steps) < EVEN_ROWS * len(steps):
        return []
    missing = []  # 整行都和上下行读到一起去了：按行距补上
    for a, b in zip(centers, centers[1:]):
        n = round((b - a) / step)
        if 2 <= n <= 5 and abs((b - a) / n - step) <= 0.2 * step:
            missing += [a + (b - a) * i / n for i in range(1, n)]
    out = []
    for center, own in [*zip(centers, rows), *((c, []) for c in missing)]:
        center += LOWER * step
        top, bottom = center - step / 2, center + step / 2
        tall = [l for l in lines if l.height > TALL * usual and min(l.bottom, bottom) - max(l.top, top) >= 0.5 * step]
        parts: list[list[Line]] = []
        for line in sorted(own + tall, key=lambda l: l.left):
            if parts and line.left - max(l.right for l in parts[-1]) <= MAX_HOLE * step:
                parts[-1].append(line)
            else:
                parts.append([line])
        out += [(min(l.left for l in p), round(top), max(l.right for l in p), round(bottom),
                 "".join(l.text for l in p if not any(l is t for t in tall))) for p in parts]
    return sorted(out, key=lambda r: r[1])


def _middle(line: Line) -> float:
    return (line.top + line.bottom) / 2


def _first_word(line: Line) -> float:
    """这一行的第一个词大约多宽（中文是一个字）。"""
    def size(text):
        return sum(1 if _is_cjk(c) else 0.5 for c in text)

    n = 1
    while not _is_cjk(line.text[:1]) and n < len(line.text) and not line.text[n].isspace() and not _is_cjk(line.text[n]):
        n += 1
    return line.width * size(line.text[:n]) / max(size(line.text), 0.5)


def _columns(lines: list[Line]) -> list[list[Line]]:
    """左边（或右边、中间）对齐、行距一样的几行：一列。段落、列表、表格里的一列都算。"""
    out = []
    order = sorted(lines, key=_middle)
    for side in ("left", "right", "center_x"):
        growing: list[list] = []  # [对齐的位置, 最后一行的中间, 最后一行的高, 第一行的中间, 各行]
        for line in order:
            at, mid, h = getattr(line, side), _middle(line), line.height
            growing = [c for c in growing if mid - c[1] <= ROW_STEP * c[2]]
            for col in growing:
                if abs(at - col[0]) > COLUMN_OFF * h:
                    continue
                step, n = mid - col[1], len(col[4])
                usual = (col[1] - col[3]) / (n - 1) if n > 1 else step
                if abs(step - usual) <= STEP_OFF * h and step > 0.5 * h and max(h, col[2]) <= MAX_HEIGHT_RATIO * min(h, col[2]):
                    col[0], col[1], col[2] = at, mid, h
                    col[4].append(line)
                    if n + 1 == MIN_ROWS:
                        out.append(col[4])
                    break
            else:
                growing.append([at, mid, h, mid, [line]])
    return out


def _is_cells(col: list[Line]) -> bool:
    """长短不一、没写满就换行，或者多半是数字：是一格一格的。折行的段落不会这样。"""
    widest = max(l.width for l in col)
    early = sum(a.width + _first_word(b) < FULL * widest for a, b in zip(col, col[1:]))
    return early >= RAGGED * (len(col) - 1) or sum(2 * sum(c.isdigit() for c in l.text) >= sum(c.isalnum() for c in l.text) for l in col) > len(col) / 2


def table_cells(lines: list[Line]) -> tuple[set, set]:
    """表格、文件列表里的格子：返回 (左右两格, 上下两格)，都是 (id, id)，不能拼成一句。只看位置和长短，不看有没有画线。"""
    beside, above = set(), set()
    row_of, row, start = {}, 0, None  # 每行字在第几行：中间的高度差不多的是同一行
    for line in sorted(lines, key=_middle):
        if start is None or _middle(line) - start > SAME_ROW * line.height:
            row, start = row + 1, _middle(line)
        row_of[id(line)] = row
    columns = [({row_of[id(l)]: id(l) for l in c}, _is_cells(c)) for c in _columns(lines)]
    for i, (a, a_cells) in enumerate(columns):
        if a_cells:
            above.update(zip(a.values(), list(a.values())[1:]))
        for b, b_cells in columns[i + 1:]:
            if not (a_cells or b_cells):
                continue
            both = [r for r in a if r in b and a[r] != b[r]]
            if len(both) < MIN_ROWS:
                continue
            beside.update((a[r], b[r]) for r in both)
            beside.update((b[r], a[r]) for r in both)
            for col in (a, b):  # 中间有的行里另一列是空的，也算
                cells = [col[r] for r in col if both[0] <= r <= both[-1]]
                above.update(zip(cells, cells[1:]))
    return beside, above


def table_rows(lines: list[Line]) -> list[list[Line]]:
    """给 AI 看时：表格里同一行的格子放在一起（从左到右），别的字各自一行；从上到下，顺序照 lines。"""
    links: dict[int, list[int]] = {}
    for a, b in table_cells(lines)[0]:
        links.setdefault(a, []).append(b)
    row_of: dict[int, list[Line]] = {}
    out: list[list[Line]] = []
    for line in lines:
        row = next((row_of[k] for k in links.get(id(line), ()) if k in row_of), None)
        if row is None:
            out.append(row := [])
        row.append(line)
        row_of[id(line)] = row
    # 没对齐的格子（别的行里那一列是空的）：高度一样、又在表格的宽度里，也放进那一行
    spans = [(min(l.left for l in r), max(l.right for l in r)) for r in out if len(r) > 1]
    whole: list[list[Line]] = []
    for row in out:
        home = next((o for o in whole if len(o) + len(row) > 2 and _fits_in(row, o, spans)), None)
        if home is None:
            whole.append(row)
        else:
            home += row
    return [sorted(r, key=lambda l: l.left) for r in whole]


def _fits_in(row: list[Line], other: list[Line], spans: list[tuple[int, int]]) -> bool:
    a = row[0]
    if not any(abs(_middle(x) - _middle(y)) <= SAME_ROW * min(x.height, y.height) for x in row for y in other):
        return False
    left, right = min(l.left for l in row + other), max(l.right for l in row + other)
    room = SAME_ROW * a.height
    return (any(l - room <= left and right <= r + room for l, r in spans)
            and all(x.right <= y.left + room or x.left >= y.right - room for x in row for y in other))


def _row_ends(lines: list[Line]) -> tuple[set, set]:
    """(右边没有紧跟着字的行, 左边没有紧跟着字的行) 的 id。一行字被切成几段时，中间那几段不是折行的地方。"""
    ends, starts = {id(l) for l in lines}, {id(l) for l in lines}
    order = sorted(lines, key=lambda l: l.left)
    lefts = [l.left for l in order]
    for a in lines:
        for b in order[bisect_left(lefts, a.right):bisect_right(lefts, a.right + BESIDE * a.height)]:
            if b.left - a.right <= BESIDE * b.height and abs(_middle(a) - _middle(b)) <= SAME_ROW * min(a.height, b.height):
                ends.discard(id(a))
                starts.discard(id(b))
    return ends, starts


def merge_lines(lines: list[Line]) -> list[Line]:
    """把属于同一段的行合并，返回合并后的列表（按从上到下排序）。"""
    # 第一步：同一行的词拼起来
    rows: list[list[Line]] = []
    sure = sorted(l.pitch for l in lines if l.pitch)  # 整行重读时已经看清是等宽字体
    pitch = sure[len(sure) // 2] if sure else mono_pitch(lines)
    beside = set() if pitch else table_cells(lines)[0]  # 代码、命令行里空格对齐的，照旧拼成整行
    for line in sorted(lines, key=lambda l: l.left):
        for row in rows:
            if (id(row[-1]), id(line)) not in beside and same_row(row[-1], line, pitch):
                row.append(line)
                break
        else:
            rows.append([line])
    lines = [_join(r, sep=" ") for r in rows]

    # 第二步：上下折行的行拼起来
    above = table_cells(lines)[1]
    ends, starts = _row_ends(lines)
    groups: list[list[Line]] = []
    for line in sorted(lines, key=lambda l: (l.top, l.left)):
        # 找一个「最后一行」正好在它上面、且符合合并条件的组，选最近的那个
        candidates = [g for g in groups if (id(g[-1]), id(line)) not in above and should_merge(g[-1], line, pitch, id(g[-1]) in ends and id(line) in starts)]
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
        pitch=max(l.pitch for l in group),
    )


def _is_cjk(ch: str) -> bool:
    return bool(ch) and "\u4e00" <= ch <= "\u9fff"
