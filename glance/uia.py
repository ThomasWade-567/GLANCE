"""UIA 读取（v0.4）：用 Windows 自带的「UI Automation」接口直接读普通软件里的文字。

读屏软件就是靠这个接口读按钮、输入框里的字的。比 OCR 准，而且几乎不占 CPU。
游戏画面读不到（游戏自己画字，不告诉系统），那种窗口照常 OCR。
只是「问系统这个窗口里有哪些控件、写着什么」，不读程序内存，不注入，不点任何东西。

配置（glance-config.json，默认关闭）：
    "uia": {"enabled": true, "replace_ocr": false, "max_depth": 12, "max_nodes": 500, "max_ms": 150}

保护隐私的规矩（都在这里和 pipeline 里保证）：
- 只读前台窗口，而且必须是当前选择允许观察的软件；
- 只读屏幕上看得见的控件：不在屏幕上的（IsOffscreen）不读，中心点被别的窗口挡住的不读；
- 密码框（IsPassword）永远不读，连控件名也不读。

判断「读不读、往不往下找」、遍历上限、去重都是纯函数，在没有屏幕的 Linux 上也能测；
真正调用 Windows 接口的只有 Reader，用的是 uiautomation 库（Apache-2.0，只在 Windows 上安装）。
"""

import collections
import importlib.util
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterable

from .i18n import tr

DEFAULT_DEPTH = 12
DEFAULT_NODES = 500
DEFAULT_MS = 150
MAX_TEXT = 500  # 名字和值各自最多保留这么多个字（记事本的整篇文字也是一个值）
ENOUGH_CHARS = 50  # replace_ocr：一个窗口读到的字加起来至少这么多，才算「UIA 读得到」，不再 OCR
REREAD_S = 1.0  # 窗口里画面变了，最多每隔这么多秒再读一次
FOLLOW_UP_S = 0.3  # 切到窗口后这么多秒再补读一次：刚切换时窗口的上下顺序可能还没更新，第一次会当成被挡住
REMEMBER_WINDOWS = 32  # 记住最近这么多个窗口上次读到了什么（切回来时没变的不重复报）

# 这些控件整块跳过：滚动条、标题栏里只有「最小化 / 关闭」这类按钮，没有用处
# 状态栏（「行 1，列 5」「48 个字符」）每打一个字就变，也跳过
SKIP_ROLES = {"scroll_bar", "title_bar", "thumb", "separator", "status_bar"}
# 这些控件才读「值」（输入框里的字、文档内容、下拉框选中的项）；别的只读名字
VALUE_ROLES = {"edit", "document", "combo_box"}

ROLE_ZH = {
    "button": "按钮", "edit": "输入框", "text": "文字", "list_item": "列表项", "menu_item": "菜单项",
    "tab_item": "标签页", "hyperlink": "链接", "document": "文档", "check_box": "复选框",
    "radio_button": "单选框", "combo_box": "下拉框", "tree_item": "树节点", "data_item": "数据项",
    "header_item": "表头", "group": "分组", "list": "列表", "menu_bar": "菜单栏", "tool_bar": "工具栏",
    "status_bar": "状态栏", "image": "图片", "split_button": "按钮", "pane": "面板", "custom": "控件",
    "toggle": "开关",
}

# 读「状态」（v0.5）：开关、勾选框是开还是关，单选框选没选中，按钮能不能按。
# 这些都是控件自己告诉系统的（读屏软件也是这么念出「已选中」的），不看像素。
# Win11 设置里的开关、Word 的「加粗」这类按下去会保持的按钮，系统里是「带 Toggle 的按钮」，这里叫 toggle。
SWITCH_ROLES = {"toggle", "check_box", "radio_button"}  # 「拨一下就变」的控件：状态行列出来，变了推送
STATE_ROLES = {"button", "split_button", "check_box", "radio_button"}
STATE_ZH = {"on": "开", "off": "关", "mixed": "部分选中", "selected": "已选中", "not selected": "没选中", "disabled": "不能点"}
TOGGLE_STATES = {0: "off", 1: "on", 2: "mixed"}  # UIA 的 ToggleState


@dataclass
class Settings:
    enabled: bool = False
    replace_ocr: bool = False
    max_depth: int = DEFAULT_DEPTH
    max_nodes: int = DEFAULT_NODES
    max_ms: int = DEFAULT_MS


def settings(config: dict) -> Settings:
    """读 glance-config.json 里的 "uia"。写错了抛 ValueError（信息给人看）。"""
    raw = config.get("uia", {})
    if not isinstance(raw, dict):
        raise ValueError(tr('glance-config.json 里的 uia 要写成 {{"enabled": true}} 这样，现在是 {v!r}',
                            'uia in glance-config.json must look like {{"enabled": true}}, not {v!r}', v=raw))
    s = Settings()
    for key in ("enabled", "replace_ocr"):
        v = raw.get(key, getattr(s, key))
        if not isinstance(v, bool):
            raise ValueError(tr("glance-config.json 里的 uia.{k} 必须是 true 或 false，现在是 {v!r}",
                                "uia.{k} in glance-config.json must be true or false, not {v!r}", k=key, v=v))
        setattr(s, key, v)
    for key in ("max_depth", "max_nodes", "max_ms"):
        v = raw.get(key, getattr(s, key))
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(tr("glance-config.json 里的 uia.{k} 必须是 1 或更大的整数，现在是 {v!r}",
                                "uia.{k} in glance-config.json must be a whole number of 1 or more, not {v!r}", k=key, v=v))
        setattr(s, key, v)
    return s


def available() -> bool:
    """装了 uiautomation 库没有（只查，不导入：导入时它会改进程的 DPI 设置）。"""
    return importlib.util.find_spec("uiautomation") is not None


@dataclass
class Node:
    """读到的一个控件。rect 是 (左, 上, 右, 下)，物理像素。"""

    role: str
    name: str
    rect: tuple[int, int, int, int]
    value: str | None = None
    state: str | None = None  # 如 "on"、"off"、"selected"、"off, disabled"；普通控件没有

    @property
    def key(self) -> tuple:
        """同一窗口里用来判断「这个控件变没变」：位置变了不算变（窗口拖动时不重复报）；
        种类也不算（设置里同一项常常既是 list_item 又是 group，只报一次）。状态变了（开关拨了）算变。"""
        return self.name, self.value, self.state


def role_name(control_type_name: str) -> str:
    """uiautomation 的控件类型名换成事件里的 role："ListItemControl" -> "list_item"。"""
    base = control_type_name.removesuffix("Control")
    return re.sub(r"(?<!^)(?=[A-Z])", "_", base).lower() or "unknown"


def role_label(role: str) -> str:
    return tr(ROLE_ZH.get(role, role), role.replace("_", " "))


def state_text(toggle: int | None, selected: bool | None, enabled: bool) -> str | None:
    """控件的状态写成短文字。toggle：UIA 的 ToggleState（没有 Toggle 时 None）；selected：单选框选没选中（没有时 None）。
    例：(1, None, True) -> "on"；(None, True, True) -> "selected"；(0, None, False) -> "off, disabled"；(None, None, True) -> None。"""
    parts = []
    if toggle is not None:
        parts.append(TOGGLE_STATES.get(toggle, "mixed"))
    if selected is not None:
        parts.append("selected" if selected else "not selected")
    if not enabled:
        parts.append("disabled")
    return ", ".join(parts) or None


def state_label(state: str) -> str:
    """"off, disabled" -> 「关，不能点」（英文界面原样）。"""
    return tr("，".join(STATE_ZH.get(p, p) for p in state.split(", ")), state)


# 看不见的文字方向记号（资源管理器的日期里就有），去掉
INVISIBLE = dict.fromkeys(map(ord, "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"))


def clip_text(s: str | None) -> str:
    s = (s or "").translate(INVISIBLE).strip()
    return s if len(s) <= MAX_TEXT else s[:MAX_TEXT] + "…"


def inside(x: int, y: int, rects) -> bool:
    return any(l <= x < r and t <= y < b for l, t, r, b in rects)


def judge(role: str, offscreen: bool, password: bool, rect, visible) -> tuple[bool, bool]:
    """一个控件：(要不要读它的字, 要不要接着看它里面的控件)。

    密码框什么都不读；不在屏幕上的控件和它里面的都不看；
    中心点不在窗口露出来的部分（visible，一组 (左, 上, 右, 下)）里的不读，但里面的控件还要看
    （大的容器可能一半被挡住，里面露出来的按钮照样能读）。
    """
    if password:
        return False, False
    if offscreen or role in SKIP_ROLES:
        return False, False
    l, t, r, b = rect
    if r <= l or b <= t:
        return False, True
    return inside((l + r) // 2, (t + b) // 2, visible), True


def walk(root, children: Callable[[object], Iterable], read: Callable[[object], tuple], *, max_depth: int = DEFAULT_DEPTH,
         max_nodes: int = DEFAULT_NODES, max_s: float = DEFAULT_MS / 1000, clock=time.monotonic) -> tuple[list, bool]:
    """从 root（窗口本身，不算在结果里）往下一层层看控件，返回 (读到的 Node, 有没有碰到上限)。

    read(控件) 返回 (Node 或 None, 要不要往里看)。个数、时间超了就停；超过深度的控件不往里看。
    """
    deadline = clock() + max_s
    out: list = []
    seen = 0
    limited = False  # 太深的控件没往里看
    stack = [(iter(children(root)), 1)]
    while stack:
        it, depth = stack[-1]
        el = next(it, None)
        if el is None:
            stack.pop()
            continue
        if seen >= max_nodes or clock() > deadline:
            return out, True
        seen += 1
        node, descend = read(el)
        if node is not None:
            out.append(node)
        if descend:
            if depth < max_depth:
                stack.append((iter(children(el)), depth + 1))
            elif not limited and next(iter(children(el)), None) is not None:
                limited = True  # 更深的不看，同一层的接着看
    return out, limited


def text_chars(nodes: list) -> int:
    return sum(len(n.name) + len(n.value or "") for n in nodes)


class Tracker:
    """记住每个窗口上次读到的控件，只报新出现或变了的。"""

    def __init__(self, remember: int = REMEMBER_WINDOWS):
        self._last: collections.OrderedDict[int, set] = collections.OrderedDict()
        self._remember = remember

    def diff(self, hwnd: int, nodes: list) -> list:
        old = self._last.get(hwnd, set())
        new, keys = [], set()
        for n in nodes:
            if n.key not in old and n.key not in keys:
                new.append(n)
            keys.add(n.key)
        self._last[hwnd] = keys
        self._last.move_to_end(hwnd)
        while len(self._last) > self._remember:
            self._last.popitem(last=False)
        return new


class Reader:
    """真的去读 Windows 窗口（只在 Windows 上能用）。

    COM 接口要在用它的线程里初始化：在 UIA 线程里 `with reader.thread():` 包住所有 read()。
    """

    def __init__(self, s: Settings):
        self.s = s
        self._auto = None

    @contextmanager
    def thread(self):
        import uiautomation as auto  # 第一次导入放在 UIA 线程里：这时窗口模块已经设好 DPI，它改不动了

        auto.Logger.SetLogFile("")  # 不让库在当前文件夹里写 @AutomationLog.txt
        self._auto = auto
        with auto.UIAutomationInitializerInThread():  # 先在这个线程里初始化 COM，才能创建 UIA 对象
            from uiautomation.uiautomation import _AutomationClient

            self._client = _AutomationClient.instance().IUIAutomation
            self._walker = self._client.ControlViewWalker  # 「控件视图」：跳过纯装饰的节点，比 RawView 少得多
            yield

    def read(self, hwnd: int, visible: list) -> tuple[list, bool]:
        """读窗口 hwnd 里看得见的控件。visible：窗口露出来的部分。出错（窗口刚关掉等）返回 ([], False)。"""
        auto, walker = self._auto, self._walker

        def children(el):
            e = walker.GetFirstChildElement(el)
            while e:
                yield e
                e = walker.GetNextSiblingElement(e)

        def read(el):
            try:
                role = role_name(auto.ControlTypeNames.get(el.CurrentControlType, ""))
                if el.CurrentIsOffscreen:
                    return None, False
                r = el.CurrentBoundingRectangle
                rect = (r.left, r.top, r.right, r.bottom)
                ok, descend = judge(role, False, bool(el.CurrentIsPassword), rect, visible)
                if not ok:
                    return None, descend
                name, value = clip_text(el.CurrentName), None
                if role in VALUE_ROLES:
                    p = el.GetCurrentPattern(auto.PatternId.ValuePattern)
                    if p:
                        value = clip_text(auto.CreatePattern(auto.PatternId.ValuePattern, p).Value) or None
                if value == name:
                    value = None
                if not name and not value:
                    return None, True
                state = None
                if role in STATE_ROLES:
                    toggle = selected = None
                    if role != "radio_button":
                        p = el.GetCurrentPattern(auto.PatternId.TogglePattern)
                        if p:
                            toggle = auto.CreatePattern(auto.PatternId.TogglePattern, p).ToggleState
                            if role != "check_box":
                                role = "toggle"
                    else:
                        p = el.GetCurrentPattern(auto.PatternId.SelectionItemPattern)
                        if p:
                            selected = bool(auto.CreatePattern(auto.PatternId.SelectionItemPattern, p).IsSelected)
                    state = state_text(toggle, selected, bool(el.CurrentIsEnabled))
                return Node(role, name, rect, value, state), True
            except Exception:  # 控件在读的过程中没了：跳过它
                return None, False

        try:
            root = self._client.ElementFromHandle(hwnd)
            return walk(root, children, read, max_depth=self.s.max_depth, max_nodes=self.s.max_nodes,
                        max_s=self.s.max_ms / 1000)
        except Exception:
            return [], False


if __name__ == "__main__":
    # 排查用：python -m glance.uia [秒数]
    # 等几秒（这期间切到要试的窗口），然后读一次前台窗口，打印读到的控件和用了多少毫秒。
    # 和正式运行一样：只读选择允许观察的软件、只读看得见的控件、密码框不读。
    import sys
    import threading

    from . import selection, windows
    from .i18n import setup

    setup(selection.read_config())
    wait = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
    print(tr("{n:g} 秒后读前台窗口……", "Reading the foreground window in {n:g} s...", n=wait), flush=True)
    time.sleep(wait)
    wins = windows.list_windows()
    fg = windows.foreground_hwnd()
    w = next((w for w in wins if w.hwnd == fg), None)
    sel = selection.load() or selection.Selection()
    if w is None or not sel.keeps(w.app):
        print(tr("前台窗口 {a} 不在允许观察的范围里，不读", "Foreground window {a} is not allowed by the selection; not read",
                 a=w.app if w else "?"))
        sys.exit()
    reader = Reader(settings(selection.read_config()))

    def run():
        with reader.thread():
            t0 = time.monotonic()
            nodes, limited = reader.read(fg, selection.visible_parts(wins, fg))
            ms = (time.monotonic() - t0) * 1000
        for n in nodes:
            line = (f"  {n.role:<12} {n.name[:60]!r}" + (f" = {n.value[:60]!r}" if n.value else "")
                    + (f" [{n.state}]" if n.state else ""))
            print(line)
        print(tr("{app}：{n} 个控件，{c} 个字，{ms:.0f} 毫秒{lim}", "{app}: {n} controls, {c} chars, {ms:.0f} ms{lim}",
                 app=w.app, n=len(nodes), c=text_chars(nodes), ms=ms, lim=tr("（碰到上限）", " (hit a limit)") if limited else ""))

    t = threading.Thread(target=run)  # 和正式运行一样在单独的线程里读
    t.start()
    t.join()
