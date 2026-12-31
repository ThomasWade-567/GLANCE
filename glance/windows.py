"""读取当前打开的窗口：标题、属于哪个软件、在屏幕上的位置。

只用 Windows 系统自带的接口查询「有哪些窗口、在哪里」，不读任何程序的内存，
不向任何程序注入东西。只在 Windows 上能用。
"""

import ctypes
import os
import sys
from ctypes import wintypes
from dataclasses import dataclass

import numpy as np

Rect = tuple[int, int, int, int]  # (左, 上, 右, 下)，物理像素，和截屏坐标一致


@dataclass
class Window:
    title: str
    app: str  # 软件的程序名，小写，如 "chrome.exe"；查不到时为 ""
    rect: Rect
    minimized: bool = False
    listed: bool = True  # 是不是「普通窗口」（应该出现在选择列表里）
    click_through: bool = False  # 鼠标能穿透的透明层（如显卡的游戏浮层）
    layered: bool = False  # 可能是半透明的窗口（WS_EX_LAYERED）：挡不住下面的东西
    hwnd: int = 0  # Windows 给窗口的编号，截单个窗口时用


# Glance 自己的黑窗口在窗口列表里用这个名字，不用原来的程序名（WindowsTerminal.exe 等）：
# 这样只排除这一个窗口，同一个程序的其他窗口照常看。Selection.keeps() 永远不认它。
OWN_CONSOLE = "glance-console"


# ---- Windows 接口声明（只在 Windows 上加载） ----

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x20
WS_EX_LAYERED = 0x80000
WS_EX_TOOLWINDOW = 0x80
GW_OWNER = 4
GA_ROOTOWNER = 3
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PW_RENDERFULLCONTENT = 2  # 让 PrintWindow 也能截到用显卡画的内容（浏览器、部分游戏）

_api = None
_EnumProc = _MonitorProc = None


def _load():
    global _api
    if _api is not None:
        return _api
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    dwmapi = ctypes.WinDLL("dwmapi")
    gdi32 = ctypes.WinDLL("gdi32")

    # 让坐标按物理像素算（和 mss 截屏一致），4K + 缩放 150% 时也不会错位
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # 每个显示器单独感知
    except (AttributeError, OSError):
        pass

    global _EnumProc, _MonitorProc
    H = wintypes.HWND
    _EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, H, wintypes.LPARAM)
    _MonitorProc = ctypes.WINFUNCTYPE(wintypes.BOOL, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
    user32.EnumWindows.argtypes = [_EnumProc, wintypes.LPARAM]
    for name in ("IsWindow", "IsWindowVisible", "IsIconic", "GetWindowTextLengthW"):
        getattr(user32, name).argtypes = [H]
    user32.GetWindowTextW.argtypes = [H, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowLongW.argtypes = [H, ctypes.c_int]
    user32.GetWindow.argtypes = [H, wintypes.UINT]
    user32.GetWindow.restype = H
    user32.GetWindowRect.argtypes = [H, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowThreadProcessId.argtypes = [H, ctypes.POINTER(wintypes.DWORD)]
    user32.GetAncestor.argtypes = [H, wintypes.UINT]
    user32.GetAncestor.restype = H
    kernel32.GetConsoleWindow.restype = H
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    dwmapi.DwmGetWindowAttribute.argtypes = [H, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    # 截单个窗口用的画图接口；句柄都按指针大小声明，避免 64 位下被截断
    P = ctypes.c_void_p
    user32.GetWindowDC.argtypes = [H]
    user32.GetWindowDC.restype = P
    user32.ReleaseDC.argtypes = [H, P]
    user32.PrintWindow.argtypes = [H, P, wintypes.UINT]
    gdi32.CreateCompatibleDC.argtypes = [P]
    gdi32.CreateCompatibleDC.restype = P
    gdi32.CreateCompatibleBitmap.argtypes = [P, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = P
    gdi32.SelectObject.argtypes = [P, P]
    gdi32.SelectObject.restype = P
    gdi32.GetDIBits.argtypes = [P, P, wintypes.UINT, wintypes.UINT, P, P, wintypes.UINT]
    gdi32.DeleteObject.argtypes = [P]
    gdi32.DeleteDC.argtypes = [P]
    user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
    user32.MonitorFromPoint.restype = P
    user32.GetForegroundWindow.restype = H
    user32.FindWindowExW.argtypes = [H, H, wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowExW.restype = H
    user32.GetClassNameW.argtypes = [H, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClientRect.argtypes = [H, ctypes.POINTER(wintypes.RECT)]
    user32.ClientToScreen.argtypes = [H, ctypes.POINTER(wintypes.POINT)]
    user32.EnumDisplayMonitors.argtypes = [P, P, _MonitorProc, wintypes.LPARAM]
    user32.OpenInputDesktop.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    user32.OpenInputDesktop.restype = P
    user32.CloseDesktop.argtypes = [P]
    _api = (user32, kernel32, dwmapi, gdi32)
    return _api


def _app_name(kernel32, pid: int) -> str:
    """进程号 -> 程序名（如 "chat.exe"）。管理员权限运行的程序可能查不到。"""
    return os.path.basename(_exe_path(kernel32, pid)).lower()


def _exe_path(kernel32, pid: int) -> str:
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value
        return ""
    finally:
        kernel32.CloseHandle(handle)


def app_title(win: Window) -> str:
    """软件给人看的名字（exe 文件自己写的说明，如「Windows 资源管理器」「Google Chrome」）；没写或查不到返回 ""。"""
    user32, kernel32, _, _ = _load()
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(win.hwnd, ctypes.byref(pid))
    path = _exe_path(kernel32, pid.value)
    if os.path.basename(path).lower() != win.app:  # 应用商店应用：窗口外框是系统的，不是它自己的
        return ""
    version = ctypes.WinDLL("version")
    size = version.GetFileVersionInfoSizeW(path, None)
    if not size:
        return ""
    data, value, n = ctypes.create_string_buffer(size), ctypes.c_void_p(), wintypes.UINT()
    if not version.GetFileVersionInfoW(path, 0, size, data):
        return ""
    # 先问它有哪种语言的说明，再取那一种
    if not version.VerQueryValueW(data, "\\VarFileInfo\\Translation", ctypes.byref(value), ctypes.byref(n)) or n.value < 4:
        return ""
    lang, page = ctypes.cast(value, ctypes.POINTER(wintypes.WORD))[:2]
    key = f"\\StringFileInfo\\{lang:04x}{page:04x}\\FileDescription"
    if not version.VerQueryValueW(data, key, ctypes.byref(value), ctypes.byref(n)) or not n.value:
        return ""
    return ctypes.wstring_at(value).strip()


# Win10/11 的「应用商店应用」（系统设置、计算器、照片……）的窗口外框属于 applicationframehost.exe，
# 真正的程序（如 systemsettings.exe）是外框里一个类名为 Windows.UI.Core.CoreWindow 的子窗口。
UWP_FRAME = "applicationframehost.exe"
UWP_CHILD_CLASS = "Windows.UI.Core.CoreWindow"


def _uwp_app(user32, kernel32, hwnd, frame_pid: int, names: dict) -> str:
    """外框窗口 hwnd 里真正的程序名；找不到（比如应用最小化后被系统挂起）返回 ""。"""
    child = None
    while True:
        child = user32.FindWindowExW(hwnd, child, UWP_CHILD_CLASS, None)
        if not child:
            return ""
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(child, ctypes.byref(pid))
        if pid.value and pid.value != frame_pid:
            if pid.value not in names:
                names[pid.value] = _app_name(kernel32, pid.value)
            if names[pid.value]:
                return names[pid.value]


def _rect(user32, dwmapi, hwnd) -> wintypes.RECT:
    rect = wintypes.RECT()
    # 用 DWM 给的边框（不含阴影），失败再退回普通的窗口范围
    if dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)) != 0:
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
    return rect


def window_rect(hwnd: int) -> Rect | None:
    """只查一个窗口现在的位置（比 list_windows() 快得多）；窗口没了返回 None。"""
    user32, _, dwmapi, _ = _load()
    if not user32.IsWindow(hwnd):
        return None
    r = _rect(user32, dwmapi, hwnd)
    return (r.left, r.top, r.right, r.bottom)


def client_rect(hwnd: int) -> Rect | None:
    """窗口的「内容区」（不含标题栏和边框）在屏幕上的位置，物理像素；窗口没了返回 None。

    规则包的坐标按内容区换算：窗口化的游戏有标题栏，全屏 / 无边框时内容区就是整个窗口。
    """
    user32, _, _, _ = _load()
    if not user32.IsWindow(hwnd):
        return None
    r = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(r)):
        return None
    pt = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return (pt.x, pt.y, pt.x + r.right, pt.y + r.bottom)


# Windows 自己画的「别的窗口的预览」：Alt+Tab、任务视图（Win+Tab）、任务栏缩略图。
# 它们属于 explorer.exe，却会显示每个窗口的标题和缩略图（包括被屏蔽的软件）。
#
# Alt+Tab 和任务视图打开时会成为前台窗口：前台窗口是这些类名时，整个屏幕都当作屏蔽。
# （只看「有没有这种窗口」不行：Win11 上有的这种窗口平时一直开着，而且是透明的。）
SWITCHER_CLASSES = {
    "XamlExplorerHostIslandWindow",  # Win11 的 Alt+Tab、任务视图
    "MultitaskingViewFrame",  # Win10 的 Alt+Tab、任务视图
    "TaskSwitcherWnd",  # 老式 Alt+Tab
    "TaskSwitcherOverlayWnd",
    "ForegroundStaging",
}
# 任务栏缩略图：不会成为前台窗口，只在鼠标停在任务栏图标上时出现
THUMBNAIL_CLASSES = ("TaskListThumbnailWnd",)
EVERYTHING = (-(1 << 30), -(1 << 30), 1 << 30, 1 << 30)  # 比任何屏幕都大的范围


def _class_name(user32, hwnd) -> str:
    buf = ctypes.create_unicode_buffer(256)
    user32.GetClassNameW(hwnd, buf, 256)
    return buf.value


def overlay_rects() -> list[Rect]:
    """现在要额外涂黑的范围：Alt+Tab / 任务视图打开时是整个屏幕，任务栏缩略图是它自己。

    只查前台窗口的类名和一种缩略图窗口，很快，可以每帧调用。
    """
    user32, _, dwmapi, _ = _load()
    fg = user32.GetForegroundWindow()
    if fg and _class_name(user32, fg) in SWITCHER_CLASSES:
        return [EVERYTHING]
    out = []
    for cls in THUMBNAIL_CLASSES:
        hwnd = None
        while True:
            hwnd = user32.FindWindowExW(None, hwnd, cls, None)
            if not hwnd:
                break
            if not user32.IsWindowVisible(hwnd):
                continue
            cloaked = wintypes.DWORD()
            dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(cloaked), 4)
            if cloaked.value:
                continue
            r = _rect(user32, dwmapi, hwnd)
            if r.right > r.left and r.bottom > r.top:
                out.append((r.left, r.top, r.right, r.bottom))
    return out


def own_console() -> int:
    """Glance 正往哪个黑窗口里打印：返回它的编号；没有黑窗口，或输出转到了别处（文件、图形界面）时返回 0。

    老式黑窗口：GetConsoleWindow 就是它。Windows Terminal：拿到的是一个替身，替身的主人才是真正的窗口。
    标签页可以拖到另一个窗口，主人会跟着变，所以每次都重新查。
    有的终端（如 VS Code 里的）不设主人，只能找到藏着的替身：也返回 0。
    """
    if sys.stdout is None or not sys.stdout.isatty():
        return 0
    user32, kernel32, _, _ = _load()
    hwnd = kernel32.GetConsoleWindow()
    top = user32.GetAncestor(hwnd, GA_ROOTOWNER) if hwnd else None
    return top if top and user32.IsWindowVisible(top) else 0


def list_windows() -> list[Window]:
    """返回所有看得见的窗口，顺序是从最上层到最下层。"""
    user32, kernel32, dwmapi, _ = _load()
    hwnds = []

    @_EnumProc
    def collect(hwnd, _):
        hwnds.append(hwnd)
        return True

    user32.EnumWindows(collect, 0)  # 系统按从上到下的层叠顺序给出

    names: dict[int, str] = {}
    own = own_console()
    out = []
    for hwnd in hwnds:
        if not user32.IsWindowVisible(hwnd):
            continue
        # 「隐身」的窗口（在别的虚拟桌面、或后台的系统应用）不画在屏幕上
        cloaked = wintypes.DWORD()
        dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(cloaked), 4)
        if cloaked.value:
            continue

        rect = _rect(user32, dwmapi, hwnd)

        length = user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)

        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value not in names:
            names[pid.value] = _app_name(kernel32, pid.value)

        app = names[pid.value]
        if app == UWP_FRAME:  # 应用商店应用：换成外框里真正的程序名，黑名单里写 systemsettings.exe 才屏蔽得掉
            app = _uwp_app(user32, kernel32, hwnd, pid.value, names) or app
        if own and hwnd == own:
            app = OWN_CONSOLE

        exstyle = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        out.append(Window(
            title=buf.value,
            app=app,
            rect=(rect.left, rect.top, rect.right, rect.bottom),
            minimized=bool(user32.IsIconic(hwnd)),
            # 有标题、不是小工具条、不从属于别的窗口 = 任务栏上能看到的那种普通窗口
            listed=bool(buf.value.strip()) and not exstyle & WS_EX_TOOLWINDOW
            and not user32.GetWindow(hwnd, GW_OWNER),
            click_through=bool(exstyle & WS_EX_TRANSPARENT),
            layered=bool(exstyle & WS_EX_LAYERED),
            hwnd=hwnd or 0,
        ))
    return out


class _BitmapInfo(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD), ("bmiColors", wintypes.DWORD * 3),
    ]


def _drawn_scale(win: Window) -> float:
    """窗口自己画的大小 ÷ 屏幕上看到的大小。不管屏幕缩放的老程序由 Windows 代为放大，在 150% 的屏幕上是 1/1.5；其他窗口是 1。"""
    screen = screen_scale({"left": win.rect[0], "top": win.rect[1], "width": win.rect[2] - win.rect[0], "height": win.rect[3] - win.rect[1]})
    try:
        own = _load()[0].GetDpiForWindow(win.hwnd)
    except AttributeError:  # Windows 10 1607 以前没有这个功能
        return 1.0
    return own * 100 / 96 / screen if own and screen else 1.0


def grab_window(win: Window) -> np.ndarray | None:
    """只截这一个窗口自己的画面（BGR），大小和 win.rect 一致。

    就算窗口被别的东西盖住（开始菜单、聊天软件浮层、弹窗），截到的也是窗口自己的内容。
    这是 Windows 自带的「请窗口把自己画一份」的功能（PrintWindow），不读程序内存。
    失败时返回 None。
    """
    user32, _, _, gdi32 = _load()
    outer = wintypes.RECT()  # PrintWindow 画的是这个范围（比 win.rect 多一圈看不见的边框）
    if not user32.GetWindowRect(win.hwnd, ctypes.byref(outer)):
        return None
    w, h = outer.right - outer.left, outer.bottom - outer.top
    if w <= 0 or h <= 0:
        return None
    full, scale = (w, h), _drawn_scale(win)
    if abs(scale - 1) > 0.01:
        w, h = max(round(w * scale), 1), max(round(h * scale), 1)

    win_dc = user32.GetWindowDC(win.hwnd)
    mem_dc = gdi32.CreateCompatibleDC(win_dc)
    bmp = gdi32.CreateCompatibleBitmap(win_dc, w, h)
    old = gdi32.SelectObject(mem_dc, bmp)
    try:
        if not user32.PrintWindow(win.hwnd, mem_dc, PW_RENDERFULLCONTENT):
            return None
        info = _BitmapInfo()
        info.biSize = 40
        info.biWidth, info.biHeight = w, -h  # 负数 = 从上往下存
        info.biPlanes, info.biBitCount = 1, 32
        buf = ctypes.create_string_buffer(w * h * 4)
        if not gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ctypes.byref(info), 0):
            return None
    finally:
        gdi32.SelectObject(mem_dc, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(win.hwnd, win_dc)

    bgra = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
    if (w, h) != full:
        import cv2  # 很少用到，用到再加载

        bgra = cv2.resize(bgra, full, interpolation=cv2.INTER_LINEAR)
    l, t, r, b = win.rect
    crop = bgra[max(t - outer.top, 0) : b - outer.top, max(l - outer.left, 0) : r - outer.left]
    return np.ascontiguousarray(crop[:, :, :3])  # BGRA -> BGR


def window_gone(hwnd: int) -> bool:
    """窗口关掉了（或藏起来了，比如缩到托盘）。在别的虚拟桌面上的不算。"""
    user32 = _load()[0]
    return not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd)


def foreground_hwnd() -> int:
    """当前前台窗口（正在用的那个）的编号，没有时返回 0。"""
    return _load()[0].GetForegroundWindow() or 0


def screen_layout() -> list[Rect]:
    """现在接着的每块屏幕的位置和大小，不管顺序。很快，可以经常问。"""
    user32, out = _load()[0], []

    def add(_handle, _dc, rect, _data):
        r = rect.contents
        out.append((r.left, r.top, r.right, r.bottom))
        return True

    user32.EnumDisplayMonitors(None, None, _MonitorProc(add), 0)
    return sorted(out)


class _SessionInfo(ctypes.Structure):
    """WTSINFOEXW 的开头几项，后面的用不到。"""

    _fields_ = [("level", wintypes.DWORD), ("pad", wintypes.DWORD), ("session", wintypes.ULONG), ("state", ctypes.c_int),
                ("flags", wintypes.LONG)]


def session_locked() -> bool:
    """Windows 自己记的「锁着没有」。查不到算没锁。"""
    try:
        wts = ctypes.WinDLL("wtsapi32")
        query, free = wts.WTSQuerySessionInformationW, wts.WTSFreeMemory
        query.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.DWORD)]
        free.argtypes, free.restype = [ctypes.c_void_p], None
        data, size = ctypes.c_void_p(), wintypes.DWORD()
        if not query(None, 0xFFFFFFFF, 25, ctypes.byref(data), ctypes.byref(size)):  # 这台电脑、自己的会话、WTSSessionInfoEx
            return False
        try:
            if size.value < ctypes.sizeof(_SessionInfo):
                return False
            return ctypes.cast(data, ctypes.POINTER(_SessionInfo))[0].flags == 0  # 0 = 锁着，1 = 没锁，-1 = 不知道
        finally:
            free(data)
    except (AttributeError, OSError):
        return False


def desktop_locked() -> bool:
    """锁屏、权限确认框等：这时截不了屏。

    两样都要查：锁屏最外面那一层（显示时间的那张图）还在普通桌面上，只看桌面查不出来；权限确认框则不算锁屏。
    """
    if session_locked():
        return True
    user32 = _load()[0]
    desktop = user32.OpenInputDesktop(0, False, 1)  # 1 = DESKTOP_READOBJECTS
    if not desktop:
        return True
    user32.CloseDesktop(desktop)
    return False


def app_at(windows: list[Window], x: int, y: int, keeps=None) -> str:
    """真实屏幕坐标 (x,y) 处最上层窗口的程序名；查不到返回 ""。

    keeps(app) 给出时只考虑它认可的软件（白名单模式下画面里只有这些窗口）。
    windows 要按从上到下的顺序（list_windows() 的结果就是）。
    """
    win = window_at(windows, x, y, keeps)
    return win.app if win is not None else ""


def window_at(windows: list[Window], x: int, y: int, keeps=None) -> Window | None:
    """和 app_at 一样，但返回窗口本身；查不到返回 None。"""
    for win in windows:
        if win.minimized or win.click_through or (keeps and not keeps(win.app)):
            continue
        l, t, r, b = win.rect
        if l <= x < r and t <= y < b:
            return win
    return None


def screen_scale(screen: dict) -> int | None:
    """这块屏幕在 Windows 设置里的缩放比例（如 150 表示 150%）。查不到返回 None。"""
    user32 = _load()[0]
    center = wintypes.POINT(screen["left"] + screen["width"] // 2, screen["top"] + screen["height"] // 2)
    handle = user32.MonitorFromPoint(center, 2)  # 2 = 找离这个点最近的屏幕
    dpi_x, dpi_y = wintypes.UINT(), wintypes.UINT()
    try:
        shcore = ctypes.WinDLL("shcore")
        shcore.GetDpiForMonitor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        if shcore.GetDpiForMonitor(handle, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y)) != 0:
            return None
    except OSError:
        return None
    return round(dpi_x.value * 100 / 96)  # 96 DPI = 100%


if __name__ == "__main__":
    # 排查用：python -m glance.windows
    # 先列出现在会被涂黑的窗口，然后 15 秒内每秒打印一次前台窗口的类名和要额外涂黑的范围
    # （这期间可以点一下浏览器、试试 Alt+Tab、把鼠标停在任务栏图标上）
    import time

    from .i18n import setup, tr
    from .selection import DENY, hidden_rects, load, read_config

    setup(read_config())
    user32 = _load()[0]
    sel = load()
    if sel is not None:
        print(tr("模式：{m}  软件：{a}", "Mode: {m}  apps: {a}", m=sel.mode, a=sel.apps))
        wins = list_windows()
        for w in wins:
            if not w.minimized and not sel.keeps(w.app):
                print(tr("  屏蔽的窗口：{a}  {r}  类名 {c}  标题 {t!r}", "  Hidden window: {a}  {r}  class {c}  title {t!r}",
                         a=w.app, r=w.rect, c=_class_name(user32, w.hwnd), t=w.title[:30]))
        if sel.mode == DENY:
            print(tr("  实际涂黑的范围：{r}", "  Areas actually blacked out: {r}", r=hidden_rects(wins, sel)))
    for _ in range(15):
        fg = user32.GetForegroundWindow()
        cls = _class_name(user32, fg) if fg else tr("（无）", "(none)")
        print(tr("前台窗口类名：{c}  额外涂黑：{o}", "Foreground window class: {c}  extra blackout: {o}", c=cls, o=overlay_rects()), flush=True)
        time.sleep(1)
