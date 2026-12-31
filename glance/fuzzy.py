"""在屏幕上读到的字里找一个词，认错一两个字也找得到（search_history 用，见 memory.py）。

一个词在一段字里有三种对上：
- EXACT：一样。大小写和空格不算（OCR 常多认或少认空格）；
- ALIKE：只差在长得像的字上（「己」和「已」、0 和 O，见 GROUPS），多短的词都算；
- CLOSE：错、多、少一两个字。词要够长才算（_errors），不然「错误」和「错过」也算对上了。带数字的词不算：差一位就是另一个数。
"""

import re

EXACT, ALIKE, CLOSE = 3, 2, 1

# 每组里的字长得像，OCR 容易认混。只收字形，不收同音字
GROUPS = """
0oO〇 1lIi|丨 5sS 2zZ 8bB 9gq
别別 没沒 己已巳 未末 土士 日曰目 人入八 大太犬 天夭 千干于 戊戌戍 王玉主 午牛 刀力 几儿九 又叉 工土 木本术 田由甲申 白自 石右 问间 鸟乌 免兔 贝见
住往佳 侯候 历厉 账帐 折拆析 遣遗 拔拨 辨辩辫 侍待 晴睛 清请情 未朱 失矢 令今 斤斥 处外 令冷 沉沈 冶治 洒酒 竞竟 暖暧 崇祟 徒徙 刺剌 汨汩 券卷 幕暮墓 密蜜
班斑 燥躁噪 渴喝 辑缉 输愉 稿搞 项顶 须顺 设没 说脱 读续 技枝 抢枪 扰拢 扬杨 抓爪 性姓 低底 抵底 诋低 坏环 块快 决快 场扬 坛坟 微徵 载栽裁 幻幼 旱早 亨享 壶壸
刻刽 刷剧 副幅 复夏 冲沖 减咸 准淮 凉谅 网冈 贷货 货贸 赏尝 赚嫌 闪闭 闲闹 阴阳 陪赔 除徐 院陕 隐稳 雪雷 需霜 顾颁 预顶 颜额 验险 检捡 栏拦 模摸 楼搂 欧欢 歌歇
孤弧狐 孩该 宣宜 官宫 客容 寒塞 导异 层屋 岁罗 岗岚 师帅 席度 库厍 应庆 延廷 建健 弦炫 徽微 忧优 怀坏 恨很 悔侮 慢漫 截载 戴载 户尸 折拆 拥佣 招诏 按桉 挡档 损捐 据锯
,， .。． :： ;； !！ ?？ (（ )） [【 ]】 "“” '‘’ -—－ ~～
"""


def _alike() -> dict[str, str]:
    out: dict[str, set[str]] = {}
    for group in GROUPS.split():
        for c in group.lower():
            out.setdefault(c, set()).update(group.lower())
    return {c: "".join(sorted(g)) for c, g in out.items()}


ALIKE_CHARS = _alike()  # 字（小写）-> 和它长得像的字，包括它自己


def _one(c: str, alike: bool) -> str:
    """匹配一个字的正则。"""
    chars = {v for a in (ALIKE_CHARS.get(c, c) if alike else c) for v in (a, a.upper()) if len(v) == 1}
    return f"[{''.join(re.escape(v) for v in sorted(chars))}]" if len(chars) > 1 else re.escape(c)


def _pattern(word: str, alike: bool) -> str:
    return " *".join(_one(c, alike) for c in word)


def _errors(word: str) -> int:
    """这个词最多可以错几个字。"""
    if any(c.isdigit() for c in word):
        return 0
    first, second = (6, 12) if word.isascii() else (4, 8)
    return (len(word) >= first) + (len(word) >= second)


class Word:
    """要找的一个词。"""

    def __init__(self, word: str):
        self.word = "".join(word.lower().split())
        self._exact = re.compile(_pattern(self.word, False))
        self._alike = re.compile(_pattern(self.word, True))
        self._bits: dict[str, int] = {}  # 字 -> 它能对上词里的哪几个位置
        for i, c in enumerate(self.word):
            for v in ALIKE_CHARS.get(c, c):
                self._bits[v] = self._bits.get(v, 0) | 1 << i
        self.allow(_errors(self.word))

    def allow(self, errors: int) -> None:
        """最多可以错几个字。"""
        self.errors = errors
        # 错 k 个字的词切成 k + 1 段，至少有一段一个字没错：先找段，绝大多数行一下子就能排除
        n, parts = len(self.word), errors + 1
        self.quick = "|".join(_pattern(self.word[n * i // parts:n * (i + 1) // parts], True) for i in range(parts))

    def find(self, text: str) -> tuple[int, int]:
        """(怎么对上的, 大概在第几个字)；没有是 (0, 0)。"""
        if m := self._exact.search(text):
            return EXACT, m.start()
        if m := self._alike.search(text):
            return ALIKE, m.start()
        end = self._close(text) if self.errors else -1
        return (CLOSE, max(end - len(self.word), 0)) if end >= 0 else (0, 0)

    def _close(self, text: str) -> int:
        """错几个字以内的一段到哪个字为止；没有是 -1。Myers 的位并行编辑距离：一个字只要十来次整数运算。"""
        full = (1 << len(self.word)) - 1
        top = 1 << (len(self.word) - 1)
        plus, minus, score = full, 0, len(self.word)
        for i, c in enumerate(text):
            if c == " ":
                continue
            eq = self._bits.get(c.lower(), 0)
            xv = eq | minus
            xh = (((eq & plus) + plus) ^ plus) | eq
            up, down = (minus | ~(xh | plus)) & full, plus & xh
            score += bool(up & top) - bool(down & top)
            if score <= self.errors:
                return i
            up, down = up << 1 & full, down << 1 & full
            plus, minus = (down | ~(xv | up)) & full, up & xv
        return -1


def quick(words: list[Word]) -> re.Pattern:
    """一次排除什么词都对不上的行；剩下的再用 Word.find 细看。"""
    return re.compile("|".join(w.quick for w in words))
