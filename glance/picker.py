"""选择要观察什么的界面（v0.4，仿照常见的屏幕共享选择框）。

三个页面：
- 「应用」：每个打开的软件一张缩略图，点选要观察的 → 白名单模式（只截这些软件自己的窗口）；
- 「整个屏幕」：每块显示器一张缩略图，点选一块或「全部显示器」 → 黑名单模式，设置 monitor；
- 「屏蔽」：整个屏幕模式下要涂黑的软件（就是黑名单）。
点「保存并开始」时，在「应用」页就保存白名单，在另外两页就保存黑名单。

缩略图只在这台电脑上显示，不保存。屏蔽的软件的缩略图是黑的：它的窗口根本不截，
整个屏幕的缩略图里也先把它涂黑再缩小。
界面用 Python 自带的 tkinter，不需要另外安装。
"""

import base64
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .i18n import tr
from .selection import ALLOW, DENY, Selection
from .windows import OWN_CONSOLE, UWP_FRAME

FONT = ("Microsoft YaHei UI", 11)
SMALL = ("Microsoft YaHei UI", 9)
BOLD = ("Microsoft YaHei UI", 10, "bold")
TITLE = "Glance 明眸"
OWN = Path(sys.executable).name.lower()  # 正在运行这个界面的程序，如 pythonw.exe
THUMB_W, THUMB_H = 240, 135  # 缩略图最大的宽、高（16:9）
COLUMNS = 3
TITLE_CHARS = 30  # 卡片上的窗口标题最多显示这么多个字
APPS, SCREEN, HIDE = "apps", "screen", "hide"  # 三个页面

SELECTED_BG, NORMAL_BG = "#dbe8ff", "#f3f3f3"
SELECTED_EDGE, NORMAL_EDGE = "#3b6fe0", "#d0d0d0"


# ---- 不依赖屏幕的部分（在 Linux 上也能测） ----

def open_apps(windows, own: str = OWN) -> dict[str, list]:
    """程序名 -> 它的普通窗口（从上到下）。不含 Glance 自己的窗口（程序名是 own，标题以 TITLE 开头；别的软件的标题也可能这样开头）。"""
    apps: dict[str, list] = defaultdict(list)
    for win in windows:
        if win.listed and win.app and win.app != OWN_CONSOLE and not (win.app == own and win.title.startswith(TITLE)):
            apps[win.app].append(win)
    return dict(sorted(apps.items()))


def main_window(wins):
    """拿哪个窗口做这个软件的缩略图：没最小化的里面最大的；全都最小化了返回 None。"""
    shown = [w for w in wins if not w.minimized]
    if not shown:
        return None
    return max(shown, key=lambda w: (w.rect[2] - w.rect[0]) * (w.rect[3] - w.rect[1]))


def shorten(title: str, n: int = TITLE_CHARS) -> str:
    return title if len(title) <= n else title[: n - 1] + "…"


def thumbnail(img: np.ndarray, max_w: int = THUMB_W, max_h: int = THUMB_H) -> np.ndarray:
    """按比例缩小到 max_w × max_h 以内（不放大）。"""
    h, w = img.shape[:2]
    k = min(max_w / max(w, 1), max_h / max(h, 1), 1.0)
    size = (max(int(w * k), 1), max(int(h * k), 1))
    if size == (w, h):
        return img
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def png_base64(img: np.ndarray) -> str:
    """BGR 图 -> tkinter.PhotoImage(data=...) 能直接用的 PNG（base64）。"""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("PNG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def blank(gray: int = 200, w: int = THUMB_W, h: int = THUMB_H) -> np.ndarray:
    """没有画面时的灰色占位图。"""
    return np.full((h, w, 3), gray, dtype=np.uint8)


@dataclass
class Choice:
    """界面上现在选了什么。三个页面共用一份，切换页面不会丢。"""
    watch: set  # 「应用」页选中的软件
    hide: set  # 「屏蔽」页选中的软件
    monitor: int = 0  # 「整个屏幕」页选中的显示器，0 = 全部

    @classmethod
    def from_selection(cls, sel: Selection) -> "Choice":
        if sel.mode == ALLOW:
            return cls(set(sel.apps), set(), sel.monitor)
        return cls(set(), set(sel.apps), sel.monitor)

    def result(self, tab: str) -> Selection | None:
        """在 tab 页点「保存」时要保存的选择；还不能保存（应用页一个都没选）返回 None。"""
        if tab == APPS:
            return Selection(ALLOW, sorted(self.watch), 0) if self.watch else None
        return Selection(DENY, sorted(self.hide), self.monitor)

    def summary(self, tab: str) -> str:
        """底部那行「将保存：……」。"""
        join = tr("、", ", ").join
        if tab == APPS:
            if not self.watch:
                return tr("还没选软件：点一张或几张缩略图", "No app chosen yet: click one or more thumbnails")
            return tr("将保存：只观察 {a}（白名单）", "Will save: watch only {a} (allow list)", a=join(sorted(self.watch)))
        where = monitor_name(self.monitor)
        hidden = join(sorted(self.hide)) or tr("无", "none")
        return tr("将保存：看{w}，屏蔽 {h}（黑名单）", "Will save: watch {w}, hide {h} (deny list)", w=where, h=hidden)


def monitor_name(n: int) -> str:
    if n == 0:
        return tr("全部显示器", "all monitors")
    if n == 1:
        return tr("显示器 1（主屏幕）", "monitor 1 (main)")
    return tr("显示器 {n}", "monitor {n}", n=n)


def card_text(app: str, wins: list, hidden: bool) -> str:
    """卡片上程序名下面那行小字。"""
    if not wins:
        return tr("（现在没打开）", "(not open right now)")
    main = main_window(wins)
    if main is None:
        if app == UWP_FRAME:  # 应用商店应用最小化后查不到真正的程序名
            return tr("（最小化了；恢复窗口后点「刷新」才显示真正的程序名）", "(minimized; restore it and press Refresh to see its real program name)")
        return tr("（最小化了）", "(minimized)")
    text = shorten(main.title) + (tr("（共 {n} 个窗口）", " ({n} windows)", n=len(wins)) if len(wins) > 1 else "")
    if hidden:
        text += tr("\n（在屏蔽名单里，不显示画面）", "\n(on the Hide list, picture not shown)")
    return text


# ---- 界面 ----

def pick(current: Selection | None) -> Selection | None:
    """弹出选择窗口。点「保存并开始」返回新的选择；直接关掉窗口返回 None。"""
    import tkinter as tk
    from tkinter import ttk

    import mss

    from . import selection
    from .backends.mss_backend import in_order
    from .windows import grab_window, list_windows

    current = current or Selection()
    choice = Choice.from_selection(current)
    result: list[Selection] = []
    state = {"windows": [], "apps": {}, "thumbs": {}}  # thumbs：程序名 -> 缩小后的窗口画面（只缓存没屏蔽的）
    images = []  # tkinter 的图片要一直留着引用，不然会被回收、显示成空白

    root = tk.Tk()
    root.title(tr("{t} - 选择要观察什么", "{t} - Choose what to watch", t=TITLE))
    root.geometry(f"{COLUMNS * (THUMB_W + 34) + 40}x680")

    style = ttk.Style()
    style.configure("TNotebook.Tab", font=FONT, padding=(14, 6))
    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True, padx=10, pady=(10, 0))

    hints = {
        APPS: tr("点选要观察的软件（可以选几个）。只截这些软件自己的窗口，盖在上面的东西和别的软件都看不到。",
                 "Click the apps to watch (one or more). Only their own windows are captured; nothing on top of them and no other app is seen."),
        SCREEN: tr("选一块显示器或「全部显示器」。会看整个屏幕，「屏蔽」页里选的软件涂黑。",
                   "Choose one monitor or \"all monitors\". The whole screen is watched; apps chosen on the Hide page are blacked out."),
        HIDE: tr("选要涂黑的软件（可以选几个），用于「整个屏幕」。选中的缩略图会变黑。",
                 "Choose the apps to black out (one or more), used with \"Entire screen\". Chosen thumbnails turn black."),
    }
    grids = {}
    for tab, label in ((APPS, tr("应用", "Applications")), (SCREEN, tr("整个屏幕", "Entire screen")), (HIDE, tr("屏蔽", "Hide"))):
        page = tk.Frame(notebook)
        notebook.add(page, text=label)
        tk.Label(page, text=hints[tab], font=SMALL, fg="gray", justify="left",
                 wraplength=COLUMNS * (THUMB_W + 34)).pack(anchor="w", padx=6, pady=(8, 4))
        canvas = tk.Canvas(page, highlightthickness=0)
        bar = tk.Scrollbar(page, command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        grid = tk.Frame(canvas)
        canvas.create_window((0, 0), window=grid, anchor="nw")
        grid.bind("<Configure>", lambda e, c=canvas: c.configure(scrollregion=c.bbox("all")))
        grids[tab] = (canvas, grid)
    tabs = [APPS, SCREEN, HIDE]

    def current_tab() -> str:
        return tabs[notebook.index(notebook.select())]

    def on_wheel(event):
        canvas = grids[current_tab()][0]
        canvas.yview_scroll(int(-event.delta / 120) or (-1 if event.delta > 0 else 1), "units")

    root.bind_all("<MouseWheel>", on_wheel)

    # ---- 缩略图 ----

    def app_thumb(app: str) -> np.ndarray:
        if app in choice.hide:  # 屏蔽的软件：不截它的窗口，直接给黑图
            return np.zeros((THUMB_H, THUMB_W, 3), dtype=np.uint8)
        if app not in state["thumbs"]:
            win = main_window(state["apps"].get(app, []))
            img = grab_window(win) if win is not None else None
            state["thumbs"][app] = thumbnail(img) if img is not None and img.size else None
        return state["thumbs"][app] if state["thumbs"][app] is not None else blank()

    def screen_thumbs() -> list[tuple[int, dict, np.ndarray]]:
        """[(显示器编号, 位置, 缩略图)]，0 = 全部显示器。截到后先涂黑屏蔽的软件，再缩小。"""
        hide = Selection(DENY, sorted(choice.hide))
        out = []
        with mss.mss() as sct:
            mons = list(enumerate(in_order(sct)))
            if len(mons) == 2:  # 只有一块显示器：「全部」和「显示器 1」一样，只留一个
                mons = mons[1:]
            for i, mon in mons:
                try:
                    pixels = np.ascontiguousarray(np.asarray(sct.grab(mon))[:, :, :3])
                    selection.black_out(pixels, state["windows"], hide, mon)
                    img = thumbnail(pixels)
                except Exception:  # 截不到也让人能选
                    img = blank()
                out.append((i, mon, img))
        return out

    # ---- 卡片 ----

    def card(grid, index: int, img: np.ndarray, name: str, sub: str, selected: bool, on_click):
        bg = SELECTED_BG if selected else NORMAL_BG
        frame = tk.Frame(grid, bg=bg, highlightthickness=2, cursor="hand2",
                         highlightbackground=SELECTED_EDGE if selected else NORMAL_EDGE)
        frame.grid(row=index // COLUMNS, column=index % COLUMNS, padx=6, pady=6, sticky="n")
        photo = tk.PhotoImage(data=png_base64(img))
        images.append(photo)
        parts = [tk.Label(frame, image=photo, bg=bg, width=THUMB_W, height=THUMB_H),
                 tk.Label(frame, text=name, font=BOLD, bg=bg),
                 tk.Label(frame, text=sub, font=SMALL, fg="gray", bg=bg, wraplength=THUMB_W)]
        for p in parts:
            p.pack(padx=6, pady=(4, 0) if p is not parts[-1] else (0, 6))
        for w in [frame, *parts]:
            w.bind("<Button-1>", lambda e: on_click())

    def app_cards(tab: str, chosen: set):
        grid = grids[tab][1]
        names = sorted(set(state["apps"]) | chosen)  # 之前选过、但现在没打开的软件也列出来，免得丢掉
        if not names:
            tk.Label(grid, text=tr("没找到打开着的软件，点「刷新」再试", "No open apps found; click Refresh"), font=FONT).grid(padx=10, pady=20)
        for i, app in enumerate(names):
            sub = card_text(app, state["apps"].get(app, []), app in choice.hide)

            def toggle(app=app):
                chosen.symmetric_difference_update({app})
                render()

            card(grid, i, app_thumb(app), app, sub, app in chosen, toggle)

    def render():
        tab = current_tab()
        grid = grids[tab][1]
        for child in grid.winfo_children():
            child.destroy()
        images.clear()
        if tab == APPS:
            app_cards(APPS, choice.watch)
        elif tab == HIDE:
            app_cards(HIDE, choice.hide)
        else:
            shots = screen_thumbs()
            single = len(shots) == 1  # 只有一块显示器时，0（全部）和 1 是一回事
            for k, (i, mon, img) in enumerate(shots):
                def choose(i=i):
                    choice.monitor = i
                    render()

                name = monitor_name(i)
                card(grid, k, img, name[:1].upper() + name[1:], f"{mon['width']}×{mon['height']}",
                     choice.monitor == i or (single and choice.monitor == 0), choose)
        status.config(text=choice.summary(tab), fg="black")

    def refresh():
        state["windows"] = list_windows()
        state["apps"] = open_apps(state["windows"])
        state["thumbs"].clear()
        render()

    def done():
        sel = choice.result(current_tab())
        if sel is None:
            status.config(text=tr("请先在「应用」页选至少一个软件", "Choose at least one app on the Applications page first"), fg="red")
            return
        result.append(sel)
        root.destroy()

    status = tk.Label(root, font=SMALL, anchor="w", justify="left", wraplength=COLUMNS * (THUMB_W + 34) + 20)
    status.pack(fill="x", padx=10, pady=(8, 0))
    bottom = tk.Frame(root)
    bottom.pack(fill="x", padx=10, pady=(4, 10))
    tk.Button(bottom, text=tr("保存并开始", "Save and start"), font=FONT, command=done).pack(side="right")
    tk.Button(bottom, text=tr("刷新", "Refresh"), font=FONT, command=refresh).pack(side="right", padx=8)

    notebook.select(0 if current.mode == ALLOW else 1)
    notebook.bind("<<NotebookTabChanged>>", lambda e: render())
    refresh()
    root.mainloop()
    return result[0] if result else None
