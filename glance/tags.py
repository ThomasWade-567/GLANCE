"""内容标签：给读到的字标上它是什么（字幕、弹幕、标题……），每个软件可以用不同的一套。

    "tag_apps": [{"app": "player.exe", "set": "video"},
                 {"app": "chrome.exe", "title": "视频", "set": "video"},   标题里有这几个字时才用
                 {"app": "chrome.exe", "set": "web"}],
    "tag_sets": {"video": {"labels": [{"name": "字幕", "where": "bottom"}, ...]}}   自己改过的或新加的

不用模型，只看字在窗口里的位置、大小、会不会横着飘、是不是控件（WHERE 里的几种）。一套里从上往下，
先符合哪个就标哪个；都不符合就不标：标错了会误导 AI，不如不标。没有写进 tag_apps 的软件完全不受影响。

"moving": true 的一套（视频、游戏）另外按 READ_S 的间隔主动读整个窗口：画面一直在动时，变化检测等不到
它停稳，字幕常常来不及读，弹幕永远读不到。"playing": true 的一套只在画面在动时才标：播放器停在列表页时不标。
"""

import re
import statistics
from dataclasses import dataclass, field

from .i18n import tr

READ_S = 0.7  # 动态画面隔这么久读一次
READ_W = 1280  # 读之前把窗口缩到这么宽：视频里的字都不小，这样大屏幕也不会更慢
HOLD_S = 10.0  # 画面停下来这么久以后才算没在播放
START_S = 3.0  # 连续动了这么久才算在播放：翻一下列表不算
SHARE = 0.02  # 窗口里至少这么多地方在变才算在动

WHERE = ("sliding", "control", "link", "bottom", "top", "left", "right", "center", "large", "long", "any")
CONTROL_ROLES = {"button", "toggle", "check_box", "radio_button", "slider", "tab_item", "menu_item", "combo_box", "edit", "split_button"}
PLAYER = re.compile(r"\d{1,2}[:：]\d{2}|\d{3,4}[pP]\b|\d(\.\d+)?\s?[xX×]$|^(倍速|清晰度|画质|选集|全屏|音量|下一集|弹幕设置|Speed|Quality|Fullscreen)$")

Rect = tuple[int, int, int, int]  # (左, 上, 右, 下)


@dataclass
class TagSet:
    name: str
    labels: list[tuple[str, str]]  # (标签, WHERE 里的一种)
    moving: bool = False
    playing: bool = False

    @property
    def sliding(self) -> str | None:
        return next((n for n, where in self.labels if where == "sliding"), None)


@dataclass
class Item:
    """一行字：box 是屏幕坐标；role 是控件种类，OCR 读到的没有。"""

    text: str
    box: Rect
    role: str | None = None


def builtin_sets() -> dict[str, dict]:
    """自带的几套，格式和配置里的 tag_sets 一样。"""
    def labels(*pairs):
        return [{"name": n, "where": w} for n, w in pairs]

    return {
        "video": {"title": tr("视频", "Video"), "moving": True, "playing": True, "labels": labels(
            (tr("弹幕", "live comment"), "sliding"), (tr("播放器界面", "player controls"), "control"),
            (tr("字幕", "subtitle"), "bottom"), (tr("画面内文字", "text in the picture"), "any"))},
        "web": {"title": tr("网页", "Web page"), "labels": labels(
            (tr("链接", "link"), "link"), (tr("按钮", "button"), "control"), (tr("标题", "heading"), "large"), (tr("正文", "body text"), "long"))},
        "game": {"title": tr("游戏", "Game"), "moving": True, "labels": labels(
            (tr("对话", "dialogue"), "bottom"), (tr("界面文字", "on-screen display"), "top"),
            (tr("界面文字", "on-screen display"), "left"), (tr("界面文字", "on-screen display"), "right"))},
    }


def all_sets(config: dict) -> dict[str, dict]:
    """自带的加上配置里的；同名的用配置里的。"""
    own = config.get("tag_sets") or {}
    base = builtin_sets()
    if not isinstance(own, dict) or not all(isinstance(v, dict) for v in own.values()):
        raise ValueError(tr("glance-config.json 里的 tag_sets 格式不对", "tag_sets in glance-config.json has the wrong format"))
    return {**base, **{k: {**base.get(k, {}), **v} for k, v in own.items()}}


@dataclass
class Tagger:
    apps: list[tuple[str, str, TagSet]] = field(default_factory=list)  # (程序名, 标题里要有的字, 哪一套)；写了标题的在前

    @classmethod
    def from_config(cls, config: dict) -> "Tagger | None":
        """没有给任何软件选标签时返回 None。写错了抛 ValueError（信息给人看）。"""
        sets = {}
        for key, s in all_sets(config).items():
            rows = s.get("labels")
            if not isinstance(rows, list) or not all(isinstance(r, dict) and r.get("name") and r.get("where") in WHERE for r in rows):
                raise ValueError(tr("glance-config.json 里标签「{k}」的 labels 不对：每个都要有 name，where 只能是 {w}",
                                    "labels of tag set {k!r} in glance-config.json are wrong: each needs a name, and where must be one of {w}",
                                    k=key, w=", ".join(WHERE)))
            sets[key] = TagSet(key, [(str(r["name"]), r["where"]) for r in rows], bool(s.get("moving")), bool(s.get("playing")))
        apps = []
        rows = config.get("tag_apps") or []
        if not isinstance(rows, list):
            rows = [None]
        for r in rows:
            if not isinstance(r, dict) or not r.get("app") or r.get("set") not in sets:
                raise ValueError(tr("glance-config.json 里的 tag_apps 不对：每项要有 app，set 只能是 {s}",
                                    "tag_apps in glance-config.json is wrong: each needs an app, and set must be one of {s}", s=", ".join(sets)))
            apps.append((str(r["app"]).lower(), str(r.get("title") or "").lower(), sets[r["set"]]))
        apps.sort(key=lambda a: not a[1])
        return cls(apps) if apps else None

    def find(self, app: str, title: str) -> TagSet | None:
        return next((s for a, t, s in self.apps if a == app.lower() and t in title.lower()), None)


def tag(tags: TagSet, window: Rect, items: list[Item], playing: bool = True) -> list[str | None]:
    """每行字的标签，和 items 一一对应；拿不准的是 None。「横着飘」要看两次才知道，不在这里判断。"""
    if tags.playing and not playing:
        return [None] * len(items)
    tall = statistics.median([i.box[3] - i.box[1] for i in items]) if len(items) >= 4 else None
    return [next((name for name, where in tags.labels if _fits(where, i, window, tall)), None) for i in items]


def _fits(where: str, item: Item, window: Rect, tall: float | None) -> bool:
    l, t, r, b = item.box
    wl, wt, wr, wb = window
    x, y = ((l + r) / 2 - wl) / max(wr - wl, 1), ((t + b) / 2 - wt) / max(wb - wt, 1)
    if not (0 <= x <= 1 and 0 <= y <= 1):
        return False
    if where == "any":
        return True
    if where == "control":
        return item.role in CONTROL_ROLES if item.role else bool(PLAYER.search(item.text.strip()))
    if where == "link":
        return item.role == "hyperlink"
    if where == "large":
        return tall is not None and b - t >= 1.5 * tall
    if where == "long":
        return len(item.text) >= 20
    return {"bottom": 0.7 <= y <= 0.97 and abs(x - 0.5) <= 0.06, "top": y <= 0.15, "left": x <= 0.25, "right": x >= 0.75,
            "center": abs(x - 0.5) <= 0.15 and abs(y - 0.5) <= 0.2}.get(where, False)


class Playing:
    """哪些窗口的画面在动。"""

    def __init__(self):
        self._since: dict[int, float] = {}  # 窗口编号 -> 从什么时候开始一直在动
        self._until: dict[int, float] = {}  # 窗口编号 -> 到什么时候为止都算在播放

    def update(self, hwnd: int, share: float, now: float) -> bool:
        """share：窗口里最近 1 秒变过的地方占多少（0~1）。"""
        if share < SHARE:
            self._since.pop(hwnd, None)
        elif self.now(hwnd, now) or now - self._since.setdefault(hwnd, now) >= START_S:
            self._until[hwnd] = now + HOLD_S
        return self.now(hwnd, now)

    def now(self, hwnd: int, now: float) -> bool:
        return self._until.get(hwnd, -1.0) > now
