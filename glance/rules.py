"""规则识别器：用 JSON 描述「看窗口里的哪一小块（ROI）、怎么看」，状态变了就发 rule 事件。

规则包是一个文件夹：

    rules/
      <包名>/
        pack.json      # 必须有
        *.png          # 模板图（template 规则用），可选

pack.json：

    {
      "apps": ["farm.exe"],              # 必填：看哪个程序的窗口
      "base": [1280, 720],              # 规则里的坐标按这个窗口大小写，默认 1280x720
      "fps": 10,                        # 每秒检查几次，默认 10，最多 30
      "foreground_only": true,          # 只在这个窗口在最前面时检查，默认 true
      "threshold": 0.9,                 # template 规则的默认相似度阈值
      "rules": [
        {"name": "energy", "kind": "gauge", "roi": [1236, 520, 20, 170], "color": "#3cc83c",
         "direction": "up", "step": 10, "text": "体力 {value}%"},
        {"name": "energy_low", "all": ["energy < 20"], "priority": "high", "text": "体力不到 20%"}
      ]
    }

规则种类（kind）：
- color：ROI 里接近某个颜色的像素占多少。占比 ≥ min_ratio（默认 0.5）算命中
- gauge：条形量表。沿 direction（up / down / left / right，默认 right）数有多少行/列是这个颜色，得到 0~100
- template：在 ROI 里找一张 PNG（和图标识别同一套匹配）
- 组合：all（并且）/ any（或者）/ not（不是），里面写别的规则名，或者「规则名 < 数值」这样的比较
- ocr：读 ROI 里的字。lines 默认 1（这块就是一行字：只做识别，跳过找文字，快很多）；
  expect 可选：字符串列表（读到的字包含其中任何一个就算命中）或 {"regex": "..."}；没写 expect 时读到字就算命中。
  report：change（默认，读到的字变了就报）/ hit（只在命中翻转时报）。text 里可以写 {text}（读到的字）

坐标：ROI 是 [x, y, 宽, 高]，按 base 大小的窗口内容区（不含标题栏）来写；运行时按实际大小等比例换算。
只看已经涂黑的画面；被屏蔽的软件不会被检查。不读内存、不注入、不动鼠标键盘。
"""

import json
import operator
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import icons
from .events import PRIORITIES
from .i18n import tr

KINDS = ("color", "gauge", "template", "ocr")
COMBOS = ("all", "any", "not")
DIRECTIONS = ("up", "down", "left", "right")
DEFAULT_BASE = (1280, 720)
DEFAULT_FPS = 10.0
MAX_FPS = 30.0
DEFAULT_TOLERANCE = 40.0  # 颜色距离（RGB 三个通道差的平方和开根号，0~441）
DEFAULT_MIN_RATIO = 0.5
DEFAULT_STEP = 10.0
DEFAULT_STABLE_MS = 200.0
FILLED_LINE = 0.5  # gauge：一行/一列里至少这么多像素是这个颜色，才算「填满」
NAME_RE = re.compile(r"^[^\s<>=!]+$")
TERM_RE = re.compile(r"^\s*([^\s<>=!]+)\s*(?:(<=|>=|==|!=|<|>)\s*(-?\d+(?:\.\d+)?)\s*)?$")
OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq, "!=": operator.ne}


class RuleError(ValueError):
    """规则包写得不对。信息是给人看的。"""


@dataclass
class Term:
    """组合规则里的一项：「energy」或「energy < 20」。"""

    name: str
    op: str | None = None
    number: float | None = None


@dataclass
class Rule:
    name: str
    kind: str  # color / gauge / template / all / any / not
    roi: tuple[float, float, float, float] | None = None
    text: str = ""  # 状态成立（或数值变化）时的人话，{value} 会换成数值
    text_off: str = ""  # 状态不再成立时的人话
    priority: str = "normal"
    stable_ms: float = DEFAULT_STABLE_MS
    color: np.ndarray | None = None  # BGR
    tolerance: float = DEFAULT_TOLERANCE
    min_ratio: float = DEFAULT_MIN_RATIO
    direction: str = "right"
    report: str = "step"  # gauge：step（跨过一格才报）/ change（数值一变就报）；ocr：change（字变了就报）/ hit（命中翻转才报）
    step: float = DEFAULT_STEP
    template: np.ndarray | None = None  # BGRA
    threshold: float = icons.DEFAULT_THRESHOLD
    terms: list[Term] = field(default_factory=list)
    lines: int = 1  # ocr：这块区域有几行字
    expect: list[str] = field(default_factory=list)  # ocr：包含其中任何一个就算命中
    expect_re: re.Pattern | None = None  # ocr：或者用正则

    @property
    def combo(self) -> bool:
        return self.kind in COMBOS


@dataclass
class RulePack:
    name: str
    path: Path
    apps: list[str]
    base: tuple[int, int] = DEFAULT_BASE
    fps: float = DEFAULT_FPS
    foreground_only: bool = True
    rules: list[Rule] = field(default_factory=list)  # 按计算顺序排好：组合规则排在它用到的规则后面


@dataclass
class Reading:
    """一条规则这一次看到的结果。"""

    hit: bool | None = None  # color / template / 组合
    value: float | None = None  # gauge（0~100）；color 时是颜色占比（%）
    score: float | None = None  # template 的相似度
    bbox: tuple[int, int, int, int] | None = None  # 虚拟桌面坐标 [x, y, w, h]
    text: str | None = None  # ocr 读到的字


# ---- 读规则包 ----

def parse_color(value, where: str) -> np.ndarray:
    """"#3cc83c" 或 [60, 200, 60]（RGB）→ BGR 数组。"""
    rgb = None
    if isinstance(value, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", value.strip()):
        h = value.strip().lstrip("#")
        rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    elif isinstance(value, list) and len(value) == 3 and all(isinstance(v, (int, float)) and 0 <= v <= 255 for v in value):
        rgb = [float(v) for v in value]
    if rgb is None:
        raise RuleError(tr('{w}：color 要写成 "#3cc83c" 或 [60, 200, 60]（红、绿、蓝），现在是 {v!r}',
                           '{w}: color must look like "#3cc83c" or [60, 200, 60] (red, green, blue), not {v!r}', w=where, v=value))
    return np.array(rgb[::-1], dtype=np.float32)


def _number(rule: dict, key: str, default: float, where: str, low: float | None = None, high: float | None = None) -> float:
    v = rule.get(key, default)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (low is not None and v < low) or (high is not None and v > high):
        span = f"{low:g}~{high:g}" if low is not None and high is not None else (f"≥ {low:g}" if low is not None else "")
        raise RuleError(tr("{w}：{k} 必须是数字 {s}，现在是 {v!r}", "{w}: {k} must be a number {s}, not {v!r}", w=where, k=key, s=span, v=v))
    return float(v)


def parse_term(text, where: str) -> Term:
    m = TERM_RE.match(str(text)) if isinstance(text, str) else None
    if not m:
        raise RuleError(tr('{w}：看不懂 {t!r}。写规则名（如 "menu_open"）或比较（如 "energy < 20"）',
                           '{w}: can\'t read {t!r}. Write a rule name (e.g. "menu_open") or a comparison (e.g. "energy < 20")', w=where, t=text))
    name, op, num = m.groups()
    return Term(name, op, float(num) if num is not None else None)


def parse_rule(raw, index: int, pack_dir: Path, default_threshold: float) -> Rule | None:
    """读一条规则。"""
    if not isinstance(raw, dict):
        raise RuleError(tr("第 {i} 条规则必须是一个 {{...}} 对象", "Rule {i} must be a {{...}} object", i=index))
    name = raw.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise RuleError(tr("第 {i} 条规则要有 name（不含空格和 < > = !）", "Rule {i} needs a name (no spaces or < > = !)", i=index))
    where = tr("规则 {n}", "Rule {n}", n=name)
    combos = [k for k in COMBOS if k in raw]
    kind = raw.get("kind")
    if combos:
        if len(combos) > 1 or kind:
            raise RuleError(tr("{w}：all / any / not 只能写一个，也不能再写 kind", "{w}: use only one of all / any / not, and no kind", w=where))
        kind = combos[0]
    if kind not in KINDS and kind not in COMBOS:
        raise RuleError(tr("{w}：kind 只能是 {all}（或者用 all / any / not 组合），现在是 {k!r}",
                           "{w}: kind must be one of {all} (or combine with all / any / not), not {k!r}", w=where, all=", ".join(KINDS), k=kind))
    priority = raw.get("priority", "normal")
    if priority not in PRIORITIES:
        raise RuleError(tr("{w}：priority 只能是 {all}，现在是 {p!r}", "{w}: priority must be one of {all}, not {p!r}",
                           w=where, all=", ".join(PRIORITIES), p=priority))
    rule = Rule(name=name, kind=kind, text=str(raw.get("text") or ""), text_off=str(raw.get("text_off") or ""),
                priority=priority, stable_ms=_number(raw, "stable_ms", DEFAULT_STABLE_MS, where, 0))
    if kind in COMBOS:
        items = raw[kind]
        items = items if isinstance(items, list) else [items]
        if not items:
            raise RuleError(tr("{w}：{k} 里至少要写一项", "{w}: {k} needs at least one item", w=where, k=kind))
        rule.terms = [parse_term(t, where) for t in items]
        return rule

    roi = raw.get("roi")
    if not (isinstance(roi, list) and len(roi) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in roi)
            and roi[2] > 0 and roi[3] > 0):
        raise RuleError(tr("{w}：roi 要写成 [x, y, 宽, 高]，宽和高大于 0", "{w}: roi must be [x, y, width, height] with width and height above 0", w=where))
    rule.roi = tuple(float(v) for v in roi)
    if kind in ("color", "gauge"):
        if "color" not in raw:
            raise RuleError(tr("{w}：{k} 规则要写 color", "{w}: a {k} rule needs color", w=where, k=kind))
        rule.color = parse_color(raw["color"], where)
        rule.tolerance = _number(raw, "tolerance", DEFAULT_TOLERANCE, where, 0, 442)
    if kind == "color":
        rule.min_ratio = _number(raw, "min_ratio", DEFAULT_MIN_RATIO, where, 0, 1)
    if kind == "gauge":
        rule.direction = raw.get("direction", "right")
        if rule.direction not in DIRECTIONS:
            raise RuleError(tr("{w}：direction 只能是 {all}", "{w}: direction must be one of {all}", w=where, all=", ".join(DIRECTIONS)))
        rule.report = raw.get("report", "step")
        if rule.report not in ("step", "change"):
            raise RuleError(tr("{w}：report 只能是 step 或 change", "{w}: report must be step or change", w=where))
        rule.step = _number(raw, "step", DEFAULT_STEP, where, 1, 100)
    if kind == "template":
        file = raw.get("template")
        img = icons.imread(pack_dir / file) if isinstance(file, str) else None
        if img is None:
            raise RuleError(tr("{w}：读不了模板图 {f!r}（放在规则包文件夹里，写文件名）",
                               "{w}: can't read template image {f!r} (put it in the pack folder and write its file name)", w=where, f=file))
        if img.ndim == 2:
            img = np.dstack([img, img, img, np.full_like(img, 255)])
        elif img.shape[2] == 3:
            img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
        rule.template = img
        rule.threshold = _number(raw, "threshold", default_threshold, where, 0, 1)
    if kind == "ocr":
        lines = raw.get("lines", 1)
        if not isinstance(lines, int) or isinstance(lines, bool) or lines < 1:
            raise RuleError(tr("{w}：lines 必须是 1 或更大的整数", "{w}: lines must be a whole number of 1 or more", w=where))
        rule.lines = lines
        rule.report = raw.get("report", "change")
        if rule.report not in ("change", "hit"):
            raise RuleError(tr("{w}：ocr 规则的 report 只能是 change 或 hit", "{w}: report of an ocr rule must be change or hit", w=where))
        expect = raw.get("expect")
        if isinstance(expect, dict) and set(expect) == {"regex"} and isinstance(expect["regex"], str):
            try:
                rule.expect_re = re.compile(expect["regex"])
            except re.error as e:
                raise RuleError(tr("{w}：expect 里的正则写错了：{e}", "{w}: the regex in expect is wrong: {e}", w=where, e=e)) from None
        elif isinstance(expect, list) and expect and all(isinstance(x, str) and x for x in expect):
            rule.expect = list(expect)
        elif expect is not None:
            raise RuleError(tr('{w}：expect 要写成文字列表（如 ["胜利", "Victory"]）或 {{"regex": "..."}}',
                               '{w}: expect must be a list of words (e.g. ["Victory"]) or {{"regex": "..."}}', w=where))
    return rule


def _order(rules: list[Rule], pack: str) -> list[Rule]:
    """组合规则排到它用到的规则后面；检查名字重复、引用不存在、互相引用。"""
    by_name: dict[str, Rule] = {}
    for r in rules:
        if r.name in by_name:
            raise RuleError(tr("规则包 {p}：规则名 {n} 重复了", "Rule pack {p}: rule name {n} is used twice", p=pack, n=r.name))
        by_name[r.name] = r
    out: list[Rule] = []
    state: dict[str, int] = {}  # 1 = 正在排，2 = 排好了

    def visit(r: Rule, path: list[str]) -> None:
        if state.get(r.name) == 2:
            return
        if state.get(r.name) == 1:
            raise RuleError(tr("规则包 {p}：规则互相引用了：{c}", "Rule pack {p}: rules refer to each other in a loop: {c}",
                               p=pack, c=" → ".join(path + [r.name])))
        state[r.name] = 1
        for t in r.terms:
            if t.name not in by_name:
                raise RuleError(tr("规则包 {p}：规则 {r} 用到了不存在的规则 {n}", "Rule pack {p}: rule {r} uses a rule that doesn't exist: {n}",
                                   p=pack, r=r.name, n=t.name))
            visit(by_name[t.name], path + [r.name])
        state[r.name] = 2
        out.append(r)

    for r in rules:
        visit(r, [])
    return out


def load_pack(path: Path) -> tuple[RulePack, list[str]]:
    """读一个规则包文件夹。返回 (规则包, 提示)。写错了抛 RuleError。"""
    meta_file = path / "pack.json"
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RuleError(tr("规则包 {p} 里没有 pack.json", "Rule pack {p} has no pack.json", p=path.name)) from None
    except json.JSONDecodeError as e:
        raise RuleError(tr("{f} 不是正确的 JSON：{e}", "{f} is not valid JSON: {e}", f=meta_file, e=e)) from None
    if not isinstance(meta, dict):
        raise RuleError(tr("{f} 里必须是一个 {{...}} 对象", "{f} must contain a {{...}} object", f=meta_file))
    where = tr("规则包 {p}", "Rule pack {p}", p=path.name)
    apps = meta.get("apps")
    if not (isinstance(apps, list) and apps and all(isinstance(a, str) and a for a in apps)):
        raise RuleError(tr('{w}：apps 必填，写程序名列表，如 ["game.exe"]', '{w}: apps is required, a list of program names like ["game.exe"]', w=where))
    base = meta.get("base", list(DEFAULT_BASE))
    if not (isinstance(base, list) and len(base) == 2 and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in base)):
        raise RuleError(tr("{w}：base 要写成 [宽, 高]，如 [1280, 720]", "{w}: base must be [width, height], e.g. [1280, 720]", w=where))
    fps = _number(meta, "fps", DEFAULT_FPS, where, 0.5, MAX_FPS)
    threshold = _number(meta, "threshold", icons.DEFAULT_THRESHOLD, where, 0, 1)
    raw_rules = meta.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise RuleError(tr("{w}：rules 至少要有一条规则", "{w}: rules needs at least one rule", w=where))
    notes: list[str] = []
    rules = [parse_rule(raw, i, path, threshold) for i, raw in enumerate(raw_rules, 1)]
    pack = RulePack(name=path.name, path=path, apps=[a.lower() for a in apps], base=(base[0], base[1]), fps=fps,
                    foreground_only=bool(meta.get("foreground_only", True)), rules=_order(rules, path.name))
    if not pack.rules:
        raise RuleError(tr("{w}：没有能用的规则", "{w}: no usable rules", w=where))
    return pack, notes


def find_pack(name: str, dirs: list[Path]) -> Path | None:
    for d in dirs:
        if (d / name).is_dir():
            return d / name
    return None


def parse_config(config: dict, config_dir: Path) -> tuple[list[Path], list[str]]:
    """配置里的 rule_dirs（默认 ["rules"]，相对配置文件所在文件夹）和 rule_packs（默认不启用）。"""
    dirs = [(config_dir / d).resolve() for d in config.get("rule_dirs", ["rules"])]
    packs = config.get("rule_packs", [])
    if not isinstance(packs, list) or not all(isinstance(p, str) for p in packs):
        raise ValueError(tr('glance-config.json 里的 rule_packs 必须是规则包名字的列表，如 ["my-game"]',
                            'rule_packs in glance-config.json must be a list of pack names, e.g. ["my-game"]'))
    return dirs, packs


# ---- 看一块画面 ----

def scale_roi(roi, base: tuple[int, int], client: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """把按 base 大小写的 ROI 换成虚拟桌面坐标 [x, y, w, h]。client = 窗口内容区 (左, 上, 右, 下)。"""
    left, top, right, bottom = client
    sx, sy = (right - left) / base[0], (bottom - top) / base[1]
    x, y, w, h = roi
    x0, y0 = left + round(x * sx), top + round(y * sy)
    x1, y1 = left + round((x + w) * sx), top + round((y + h) * sy)
    return x0, y0, max(x1 - x0, 1), max(y1 - y0, 1)


def color_mask(patch: np.ndarray, color: np.ndarray, tolerance: float) -> np.ndarray:
    """patch（BGR）里每个像素和 color 的距离是否 ≤ tolerance。"""
    diff = patch.astype(np.float32) - color
    return np.einsum("...c,...c->...", diff, diff) <= tolerance * tolerance


def read_color(patch: np.ndarray, rule: Rule) -> Reading:
    ratio = float(color_mask(patch, rule.color, rule.tolerance).mean()) if patch.size else 0.0
    return Reading(hit=ratio >= rule.min_ratio, value=round(ratio * 100, 1))


def read_gauge(patch: np.ndarray, rule: Rule) -> Reading:
    """条形量表：有多少行（上下方向）或多少列（左右方向）是「填满」的，0~100。"""
    if not patch.size:
        return Reading(value=0.0)
    mask = color_mask(patch, rule.color, rule.tolerance)
    lines = mask.mean(axis=1) if rule.direction in ("up", "down") else mask.mean(axis=0)
    filled = int((lines >= FILLED_LINE).sum())
    return Reading(value=round(100.0 * filled / len(lines)))


class TemplateCache:
    """template 规则的模板，按窗口缩放倍数准备好（缓存）。"""

    def __init__(self):
        self._cache: dict[tuple[int, float], list[icons.Template]] = {}

    def get(self, rule: Rule, factor: float) -> list[icons.Template]:
        key = (id(rule), round(factor, 2))
        if key not in self._cache:
            pack = icons.Pack(rule.name, Path("."), icons={rule.name: rule.template}, scale=100.0)
            self._cache[key] = pack.templates(round(factor, 2) * 100)
        return self._cache[key]


def read_template(patch: np.ndarray, rule: Rule, templates: list[icons.Template]) -> Reading:
    found, _ = icons.find(patch, templates, rule.threshold, budget=None)
    best = max((f.score for f in found), default=None)
    return Reading(hit=bool(found), score=best)


def read_ocr(patch: np.ndarray, rule: Rule, ocr) -> Reading:
    text, score = ocr.read_roi(patch, rule.lines)
    if rule.expect_re is not None:
        hit = bool(rule.expect_re.search(text))
    elif rule.expect:
        hit = any(word in text for word in rule.expect)
    else:
        hit = bool(text)
    return Reading(hit=hit, score=score, text=text)


def read_combo(rule: Rule, readings: dict[str, Reading]) -> Reading:
    results = []
    boxes = []
    for t in rule.terms:
        r = readings.get(t.name)
        if r is None:
            return Reading()  # 用到的规则这次没看（比如 ROI 在窗口外）：这条也不算
        if r.bbox:
            boxes.append(r.bbox)
        if t.op is not None:
            num = r.value if r.value is not None else (100.0 if r.hit else 0.0)
            results.append(OPS[t.op](num, t.number))
        elif r.hit is not None:
            results.append(r.hit)
        else:
            results.append((r.value or 0) > 0)
    if rule.kind == "all":
        hit = all(results)
    elif rule.kind == "any":
        hit = any(results)
    else:
        hit = not any(results)
    bbox = None
    if boxes:
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[0] + b[2] for b in boxes)
        y1 = max(b[1] + b[3] for b in boxes)
        bbox = (x0, y0, x1 - x0, y1 - y0)
    return Reading(hit=hit, bbox=bbox)


def read_rules(pack: RulePack, crop, client: tuple[int, int, int, int], templates: TemplateCache,
               cache: dict | None = None, ocr=None) -> dict[str, Reading]:
    """看一个规则包的所有规则。crop(x, y, w, h) 返回这块画面（BGR，虚拟桌面坐标），出了画面返回 None。

    cache：规则名 -> (位置, 画面, 结果)。这块画面和上次一模一样时直接用上次的结果（ocr 规则不重新识别）。
    ocr：有 read_roi(img, lines) 的 OCR 对象；None = 不看 ocr 规则（用到它们的组合规则也不算）。
    """
    readings: dict[str, Reading] = {}
    factor = (client[3] - client[1]) / pack.base[1]
    for rule in pack.rules:
        if rule.combo:
            readings[rule.name] = read_combo(rule, readings)
            continue
        if rule.kind == "ocr" and ocr is None:
            continue
        box = scale_roi(rule.roi, pack.base, client)
        patch = crop(*box)
        if patch is None or not patch.size:
            continue
        if cache is not None:
            old = cache.get(rule.name)
            if old is not None and old[0] == box and old[1].shape == patch.shape and np.array_equal(old[1], patch):
                readings[rule.name] = old[2]
                continue
        if rule.kind == "color":
            r = read_color(patch, rule)
        elif rule.kind == "gauge":
            r = read_gauge(patch, rule)
        elif rule.kind == "ocr":
            r = read_ocr(patch, rule, ocr)
        else:
            r = read_template(patch, rule, templates.get(rule, factor))
        r.bbox = box
        readings[rule.name] = r
        if cache is not None:
            cache[rule.name] = (box, patch.copy(), r)
    return readings


# ---- 什么时候报告 ----

def state_key(rule: Rule, r: Reading):
    """比较「状态有没有变」用的值。"""
    if rule.kind == "gauge":
        if r.value is None:
            return None
        return int(r.value // rule.step) if rule.report == "step" else round(r.value)
    if rule.kind == "ocr" and rule.report == "change":
        return r.text
    return r.hit


@dataclass
class _Track:
    reported: object = None  # 上次报告的状态；None = 还没定下来
    known: bool = False
    pending: object = None
    since: float = 0.0


@dataclass
class Change:
    """一条规则状态变了（已经稳定 stable_ms）。"""

    pack: RulePack
    rule: Rule
    reading: Reading
    since: float  # 新状态开始的时刻（time.monotonic()）
    app: str = ""

    @property
    def text(self) -> str:
        r, rule = self.reading, self.rule
        value = "" if r.value is None else f"{r.value:g}"

        def fill(t: str) -> str:
            return t.replace("{value}", value).replace("{text}", r.text or "")

        if rule.kind == "ocr" and rule.report == "change":
            if rule.text and r.text:
                return fill(rule.text)
            if r.text:
                return tr("{n}：{t}", "{n}: {t}", n=rule.name, t=r.text)
            return fill(rule.text_off) if rule.text_off else tr("{n}：没有字了", "{n}: no text now", n=rule.name)
        if rule.kind == "gauge" or r.hit:
            if rule.text:
                return fill(rule.text)
            if rule.kind == "gauge":
                return tr("{n} {v}%", "{n} {v}%", n=rule.name, v=value)
            if rule.kind == "ocr":
                return tr("{n}：{t}", "{n}: {t}", n=rule.name, t=r.text)
            return tr("{n}：是", "{n}: yes", n=rule.name)
        if rule.text_off:
            return fill(rule.text_off)
        if rule.text:
            return tr("不再：{t}", "No longer: {t}", t=fill(rule.text))
        return tr("{n}：否", "{n}: no", n=rule.name)


def _quiet_at_start(rule: Rule, r: Reading) -> bool:
    if rule.kind == "gauge":
        return False
    if rule.kind == "ocr" and rule.report == "change":
        return not r.text
    return not r.hit


class Tracker:
    """记住每条规则报告过的状态；新状态稳定 stable_ms 才报告。

    一开始：gauge 报告一次当前数值；report 为 change 的 ocr 规则读到字就报告；
    其他规则只有在命中时才报告（不命中不说话）。
    """

    def __init__(self):
        self._tracks: dict[tuple[str, str], _Track] = {}

    def update(self, pack: RulePack, readings: dict[str, Reading], now: float, app: str = "") -> list[Change]:
        out = []
        for rule in pack.rules:
            r = readings.get(rule.name)
            if r is None:
                continue
            key = state_key(rule, r)
            if key is None:
                continue
            tr_ = self._tracks.setdefault((pack.name, rule.name), _Track())
            if tr_.known and key == tr_.reported:
                tr_.pending = None
                continue
            if tr_.pending is None or tr_.pending != key:
                tr_.pending, tr_.since = key, now
            if now - tr_.since >= rule.stable_ms / 1000:
                first = not tr_.known
                tr_.reported, tr_.known, tr_.pending = key, True, None
                if first and _quiet_at_start(rule, r):
                    continue  # 一开始就不命中（或没读到字）：不用报告
                out.append(Change(pack, rule, r, tr_.since, app))
        return out


# ---- 运行时 ----

@dataclass
class Target:
    """一个规则包这次要看的窗口。"""

    app: str
    client: tuple[int, int, int, int]  # 内容区 (左, 上, 右, 下)，虚拟桌面坐标


def find_target(pack: RulePack, windows: list, foreground: int, keeps, client_rect) -> Target | None:
    """找规则包要看的窗口：程序名在 apps 里、没最小化、用户没屏蔽。

    foreground_only 时必须是最前面的窗口。windows 是从最上层到最下层的顺序。
    """
    for w in windows:
        if w.minimized or w.app not in pack.apps or not keeps(w.app):
            continue
        if pack.foreground_only and w.hwnd != foreground:
            continue
        rect = client_rect(w.hwnd) if client_rect is not None else None
        rect = rect or w.rect
        if rect[2] - rect[0] < 8 or rect[3] - rect[1] < 8:
            continue
        return Target(w.app, tuple(rect))
    return None


class RuleEngine:
    """管线里用：每一轮对每个规则包找窗口、看规则、报告变化。"""

    def __init__(self, packs: list[RulePack], ocr=None):
        """ocr：给 ocr 规则用的 OCR 对象（有 read_roi）；None = 不看 ocr 规则。"""
        self.packs = packs
        self.ocr = ocr
        self.tracker = Tracker()
        self.templates = TemplateCache()
        self._caches: dict[str, dict] = {p.name: {} for p in packs}
        self._due: dict[str, float] = {}  # 包名 -> 下次该看的时刻（每个包按自己的 fps）

    @property
    def fps(self) -> float:
        return max(p.fps for p in self.packs)

    @property
    def has_ocr(self) -> bool:
        return any(r.kind == "ocr" for p in self.packs for r in p.rules)

    @property
    def count(self) -> int:
        return sum(len(p.rules) for p in self.packs)

    def step(self, pixels: np.ndarray, origin: tuple[int, int], windows: list, foreground: int, keeps,
             client_rect=None, now: float | None = None) -> list[Change]:
        """pixels：整张截图（已涂黑，BGR）；origin：截图左上角的虚拟桌面坐标。"""
        now = time.monotonic() if now is None else now
        ox, oy = origin
        height, width = pixels.shape[:2]

        def crop(x, y, w, h):
            l, t = x - ox, y - oy
            r, b = l + w, t + h
            if l < 0 or t < 0 or r > width or b > height:
                return None  # ROI 有一部分在截图外面（窗口被拖出屏幕）：这次不看
            return pixels[t:b, l:r]

        out = []
        for pack in self.packs:
            if now < self._due.get(pack.name, 0.0):
                continue
            self._due[pack.name] = now + 1 / pack.fps - 0.002
            target = find_target(pack, windows, foreground, keeps, client_rect)
            if target is None:
                continue
            readings = read_rules(pack, crop, target.client, self.templates, self._caches[pack.name], self.ocr)
            out += self.tracker.update(pack, readings, now, target.app)
        return out
