"""窗口选择：记住要观察/要屏蔽哪些软件，并算出屏幕上哪些像素可以看。

选择保存在 glance-config.json（一个普通文本文件，可以用记事本打开）。
"""

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .windows import OWN_CONSOLE, Window
from .i18n import tr

CONFIG_PATH = Path("glance-config.json")

ALLOW = "allow"  # 白名单：只观察勾选的软件
DENY = "deny"  # 黑名单：观察全部，但屏蔽勾选的软件


@dataclass
class Selection:
    mode: str = DENY
    apps: list[str] = field(default_factory=list)  # 程序名，小写，如 "chat.exe"
    monitor: int = 0  # 看哪块显示器：0 = 全部，1 = 主屏幕，2 = 第二块……（命令行 --monitor 优先）

    def keeps(self, app: str) -> bool:
        """这个软件的画面能不能看。Glance 自己的黑窗口永远不看，不然会把自己打印的字再读一遍。"""
        if app == OWN_CONSOLE:
            return False
        return (app in self.apps) == (self.mode == ALLOW)


def load(path: Path = CONFIG_PATH) -> Selection | None:
    """读取保存的选择；还没保存过就返回 None。"""
    data = read_config(path)
    if not data and not path.exists():
        return None
    mode = data.get("mode", DENY)
    if mode not in (ALLOW, DENY):
        raise ValueError(tr("{path} 里的 mode 只能是 allow 或 deny，现在是 {mode!r}", "mode in {path} must be allow or deny, not {mode!r}",
                            path=path, mode=mode))
    monitor = data.get("monitor", 0)
    if not isinstance(monitor, int) or isinstance(monitor, bool) or monitor < 0:
        raise ValueError(tr("{path} 里的 monitor 必须是 0 或更大的整数，现在是 {m!r}", "monitor in {path} must be a whole number of 0 or more, not {m!r}",
                            path=path, m=monitor))
    return Selection(mode, [a.lower() for a in data.get("apps", [])], monitor)


def read_config(path: Path = CONFIG_PATH) -> dict:
    """整个配置文件的内容（dict）；文件不存在时返回空 dict。"""
    try:  # 不先问 exists()：文件暂时打不开时它也说「没有」，设置就会被当成空的
        return json.loads(file_retry(lambda: path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return {}


_file_lock = threading.Lock()


def file_retry(action):
    """读写配置文件都从这里过。Windows 上，别的程序（杀毒、同步盘、编辑器）正开着它时会报「拒绝访问」，等一下再试，
    最多约 1 秒；同一个进程里的读和写轮流来。"""
    for left in range(20, -1, -1):
        try:
            with _file_lock:
                return action()
        except PermissionError:
            if not left:
                raise
            time.sleep(0.05)


def save(sel: Selection, path: Path = CONFIG_PATH) -> None:
    """只更新 mode、apps 和 monitor，配置文件里的其他设置原样保留。"""
    from . import logstore

    data = read_config(path)
    before = dict(data)
    if data.get("mode", DENY) != sel.mode:  # 换了模式：原来那个模式的名单记到旁边，屏蔽名单不会丢（见 gui.app_lists）
        data["other_apps"] = data.get("apps", [])
    data.update(mode=sel.mode, apps=sorted({a.lower() for a in sel.apps}), monitor=sel.monitor)
    logstore.first_setup(before, data)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# 不透明窗口的四边各往里缩这么多像素再算「挡住」：Win11 窗口是圆角，角上会露出下面的一点点
CORNER = 8
OVERLAY_COVER = 0.9  # 屏蔽软件的透明层盖住前台窗口这么多，才当作浮层


def hidden_rects(windows: list[Window], sel: Selection) -> list[tuple[int, int, int, int]]:
    """黑名单用：要涂黑的范围（真实屏幕坐标 (左, 上, 右, 下)）。

    屏蔽的窗口只涂「露出来」的部分：被它上面的不透明窗口挡住的地方，屏幕上本来就看不到。
    半透明（layered）、鼠标能穿透的窗口和最小化的窗口不算挡住。
    windows 要按从上到下的顺序（list_windows() 的结果就是）。
    """
    out = []
    above = []  # 已经看过的（在上面的）不透明窗口，缩掉圆角后的范围
    for win in windows:
        if win.minimized:
            continue
        if not sel.keeps(win.app):
            parts = [win.rect]
            for cover in above:
                parts = [p for part in parts for p in _subtract(part, cover)]
            out += parts
        if not win.layered and not win.click_through:
            l, t, r, b = win.rect
            if r - l > 2 * CORNER and b - t > 2 * CORNER:
                above.append((l + CORNER, t + CORNER, r - CORNER, b - CORNER))
    return out


def see_through_overlays(windows: list[Window], sel: Selection, fg: int) -> tuple[Window | None, list[Window]]:
    """黑名单用：屏蔽的软件盖在前台窗口上的透明层（如聊天软件的游戏内浮层）。返回 (前台窗口, 盖着它的透明层)。

    这种层几乎盖满整个窗口，照常涂黑就什么都看不到了；改成直接截前台窗口自己的画面，浮层根本不在里面。
    只认：在前台窗口上面、透明（layered 或鼠标能穿透）、盖住它至少 OVERLAY_COVER 的。别的照常涂黑。
    前台就是屏蔽的软件（比如正在操作浮层）时返回 (None, [])。
    """
    above = []
    for win in windows:
        if win.minimized:
            continue
        if win.hwnd == fg:
            l, t, r, b = win.rect
            area = (r - l) * (b - t)
            if not sel.keeps(win.app) or area <= 0:
                break
            over = [w for w in above if max(min(w.rect[2], r) - max(w.rect[0], l), 0)
                    * max(min(w.rect[3], b) - max(w.rect[1], t), 0) >= OVERLAY_COVER * area]
            return (win, over) if over else (None, [])
        if (win.layered or win.click_through) and not sel.keeps(win.app):
            above.append(win)
    return None, []


def paste_window(pixels: np.ndarray, win: Window, img: np.ndarray, monitor: dict) -> None:
    """把窗口 win 自己的画面 img（大小和 win.rect 一致）贴到截图上它的位置。超出屏幕的部分不贴。"""
    t, b, l, r = _clip(win.rect, monitor)
    if t < b and l < r:
        dt, dl = t - (win.rect[1] - monitor["top"]), l - (win.rect[0] - monitor["left"])
        part = img[dt : dt + b - t, dl : dl + r - l]
        pixels[t : t + part.shape[0], l : l + part.shape[1]] = part


def visible_parts(windows: list[Window], hwnd: int) -> list[tuple[int, int, int, int]]:
    """窗口 hwnd 在屏幕上露出来的部分（真实屏幕坐标 (左, 上, 右, 下)），算法和 hidden_rects 一样。

    UIA 读取用：被上面的不透明窗口挡住的地方不读。窗口不在列表里或最小化了返回 []。
    """
    above = []
    for win in windows:
        if win.hwnd == hwnd:
            if win.minimized:
                return []
            parts = [win.rect]
            for cover in above:
                parts = [p for part in parts for p in _subtract(part, cover)]
            return parts
        if not win.minimized and not win.layered and not win.click_through:
            l, t, r, b = win.rect
            if r - l > 2 * CORNER and b - t > 2 * CORNER:
                above.append((l + CORNER, t + CORNER, r - CORNER, b - CORNER))
    return []


def _subtract(rect, cut):
    """rect 去掉和 cut 重叠的部分，剩下的切成最多 4 块矩形。"""
    l, t, r, b = rect
    cl, ct, cr, cb = max(cut[0], l), max(cut[1], t), min(cut[2], r), min(cut[3], b)
    if cl >= cr or ct >= cb:
        return [rect]
    parts = [(l, t, r, ct), (l, cb, r, b), (l, ct, cl, cb), (cr, ct, r, cb)]
    return [p for p in parts if p[0] < p[2] and p[1] < p[3]]


def hidden_mask(windows: list[Window], sel: Selection, monitor: dict) -> np.ndarray:
    """黑名单用：返回和截屏一样大的布尔图，True = 这个像素可以看，False = 要涂黑。"""
    mask = np.ones((monitor["height"], monitor["width"]), dtype=bool)
    for rect in hidden_rects(windows, sel):
        t, b, l, r = _clip(rect, monitor)
        mask[t:b, l:r] = False
    return mask


def black_out(pixels: np.ndarray, windows: list[Window], sel: Selection, monitor: dict) -> None:
    """黑名单用：直接在截图上把屏蔽窗口露出来的部分涂黑（和 hidden_mask 一样，但快得多）。"""
    black_rects(pixels, hidden_rects(windows, sel), monitor)


def black_out_saved(pixels: np.ndarray, windows: list[Window], monitor: dict, overlays=(), path: Path | None = None) -> None:
    """按保存的选择把截图涂黑（给 icon-capture / rule-capture 的定格画面用）。还没选过就不涂。

    overlays：Alt+Tab 等会显示别的窗口预览的范围；有屏蔽的软件时也涂黑。
    """
    sel = load(path or CONFIG_PATH)
    if sel is None:
        return
    black_out(pixels, windows, sel, monitor)
    if sel.apps:
        black_rects(pixels, overlays, monitor)


def black_rects(pixels: np.ndarray, rects, monitor: dict) -> None:
    """把这些范围（真实屏幕坐标 (左, 上, 右, 下)）涂黑。"""
    for rect in rects:
        t, b, l, r = _clip(rect, monitor)
        if t < b and l < r:
            pixels[t:b, l:r] = 0


def compose(windows: list[Window], sel: Selection, monitor: dict, grab) -> np.ndarray:
    """白名单用：只截勾选软件的窗口自己的画面，贴到一张黑色的「屏幕」上。

    盖在它们上面的东西（开始菜单、聊天软件浮层、弹窗）根本不在画面里；
    窗口被挡住时也能看到完整内容。坐标仍然和真实屏幕一致。
    grab(win) 返回这个窗口的 BGR 图（大小和 win.rect 一致），失败返回 None。
    """
    frame = np.zeros((monitor["height"], monitor["width"], 3), dtype=np.uint8)
    for win in reversed(windows):  # 从下往上贴，上层的窗口盖住下层的
        if win.minimized or win.click_through or not sel.keeps(win.app):
            continue
        t, b, l, r = _clip(win.rect, monitor)
        if t >= b or l >= r:
            continue
        img = grab(win)
        if img is None:
            continue
        paste_window(frame, win, img, monitor)
    return frame


def _clip(rect, monitor):
    """窗口范围换成这块屏幕上的 (上, 下, 左, 右)，超出屏幕的部分裁掉。"""
    l, t, r, b = rect
    ox, oy = monitor["left"], monitor["top"]
    return max(t - oy, 0), min(b - oy, monitor["height"]), max(l - ox, 0), min(r - ox, monitor["width"])
