"""管线：截屏、分析、识别分别在自己的线程里跑，互不等待。

    截屏线程 ──► 最新帧槽 ──► 分析线程 ──► 识别队列 ──► 识别线程 ──► 事件
   （截完立刻涂黑） （只留 1 帧） （变化检测）   （有上限）     （OCR）

- 截屏线程只管截图。屏蔽的窗口在帧放进帧槽之前就涂黑了，下游谁都看不到。
  截屏快慢自适应：画面在变时最高 60 帧，静止 1 秒后慢慢降回每秒 2 帧（见 RateControl）。
- 最新帧槽只放最新的一帧：分析线程来不及看，旧帧就被新帧盖掉（计数），截屏从不等。
- 分析线程做变化检测，把停稳的区域（拷贝一份）放进识别队列。
- 识别队列里，同一个地方有了新画面就换掉还没认的旧画面（计数）；前台窗口的先认；有上限，
  满了先丢背景里一直在变的地方（计数）。识别线程做 OCR、发 text 事件。
- 窗口列表不再每帧都查：每 200 毫秒刷新一次，前台窗口换了也立刻刷新。
  但有屏蔽的软件时，每帧都重新查一下各窗口的位置（很快），拖动窗口时屏蔽的内容也不会露出来。
  屏蔽的窗口只涂露出来的部分：被不透明窗口挡住的地方屏幕上本来就看不到。
  Alt+Tab、任务视图、任务栏缩略图会显示被屏蔽窗口的标题和缩略图，黑名单不为空时每帧都把它们涂黑。

和 Windows 打交道的函数（列窗口、截单个窗口等）都是从外面传进来的，
所以测试里可以换成假的，在没有屏幕的 Linux 上也能跑。
"""

import collections
import dataclasses
import hashlib
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from . import figures, selection, tags as tags_mod, trend as trend_mod, typed as typed_mod, uia as uia_mod
from .backends import Frame
from . import bars as bars_mod, colors as colors_mod
from .change import ChangeTracker
from .repeats import Painted
from .scroll import ScrollFilter
from .confirm import NEED as CONFIRM_NEED, Confirmer
from .events import ControlsEvent, FocusEvent, FrameChangeEvent, IconEvent, LifecycleEvent, RuleEvent, StatsEvent, TextEvent, TrendEvent, UiaEvent, WindowEvent, region_of
from .layout import merge_lines
from .pace import Pace
from .mask import HIDDEN, Places, mask_lines, mask_nodes
from .i18n import tr

# 自己打印的行长这样：[12:34:56] 文字。如果 Glance 的窗口也在屏幕上，
# 会把自己的输出又识别一遍，这里把它们过滤掉，避免越刷越多。
OWN_OUTPUT = re.compile(r"^\[?\d{1,2}[:：]\d{2}[:：]\d{2}\]?")

MIN_CHARS = 2  # 少于 2 个字母/汉字的碎片（如「00」「:47」）不报告，价格、计算结果这类数字除外（见 figures.py）
CUT = 3  # 字离变化区域的左右边不到这么多像素，算被切断
SLICED = 1  # 离上下边不到这么多像素，算上下被切掉了
SMALL = 112  # 变化区域不高于这么多像素，算只有一两行字（3 个格子加上下多留的边）
MIN_REGION = 16  # 宽或高小于这么多像素的区域（比如鼠标光标闪动）不做 OCR
WINDOW_REFRESH = 0.2  # 窗口列表每隔这么多秒刷新一次
MOVE_SETTLE = 0.5  # 前台窗口到了另一块屏幕，待住这么多秒才报
TITLE_SETTLE = 1.0  # 同一个窗口的标题变了，新标题要保持这么多秒才报（有的程序标题一直在变）
COVER_AFTER = 0.5  # 窗口刚出现、刚还原或刚变大小时有动画，是半透明的：过这么多秒才算挡得住下面屏蔽的窗口
FOCUS_WAIT = 1.0  # 新的前台窗口最多等这么多秒出现在窗口列表里（之后不再找，也不发 focus）
OCR_QUEUE_SIZE = 64  # 识别队列最多放这么多区域，满了丢最旧的
FRONT_RUN = 3  # 前台窗口的区域先认；连着认了这么多个，就轮一个背景里的
RECENT = 512  # 队列满了要丢时，看最近来过的这么多个区域，决定丢哪个
ROWS_FAILS = 3  # 同一个窗口连着这么多次整行重读都没成（比如弹幕），就先不试了
ROWS_WAIT = 10.0  # 过这么多秒再试一次
OCR_CACHE_SIZE = 64  # 记住最近这么多个区域的识别结果：一模一样的区域再出现时不重新识别
LOOK_ON_S = 8.0  # 画面不动了，进度条和颜色再看这么多秒：闪完停住的灯要等几秒才说
POLL = 0.1  # 线程等新数据时，最多等这么多秒就看一眼是否该退出
SETTLE_POLL = 0.02  # 有区域等着停稳时，没有新帧也每隔这么多秒检查一次
IDLE_FPS = 2.0  # 画面不动时每秒截几帧（和 v0.2 一样）
MAX_FPS = 60.0  # 画面在动时最多每秒截几帧（--max-fps）
HOLD = 1.0  # 最后一次变化后，保持最高帧率这么多秒
RETRIES = 4  # 一个线程 RETRY_WINDOW 秒内出错不超过这么多次，就接着重开它；再多就整个停下，由外面重开 Glance
RETRY_WINDOW = 300.0
RETRY_S = 1.0  # 第 n 次出错后等 n × RETRY_S 秒再重开
STUCK_S = 180.0  # 一个线程这么久没转完一圈，算卡死了（显卡驱动出错时，调用可能永远不返回）
UNLOCK_S = 20.0  # 解锁后截屏线程这么久还没动静，也算卡死：等锁屏时它可能已经卡在里面了
ASLEEP_S = 5.0  # 主线程两次检查隔了这么久：电脑刚睡醒，之前的时间都不算
HALF_LIFE = 0.5  # 之后帧率每过这么多秒减半，直到降回 IDLE_FPS


def _fingerprint(pixels: np.ndarray) -> bytes:
    """区域像素的指纹（大小 + 全部像素的哈希）。只有一模一样的像素才会得到同样的指纹。"""
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(pixels.shape).encode())
    h.update(np.ascontiguousarray(pixels).data)
    return h.digest()


def _has_words(line: str) -> bool:
    return sum(ch.isalpha() for ch in line) >= MIN_CHARS


def _ltrb(bbox) -> tuple[int, int, int, int]:
    x, y, w, h = bbox
    return x, y, x + w, y + h


def find_screen(screens, x: int, y: int):
    """真实屏幕坐标 (x,y) 在哪块屏幕上，返回 (编号, 屏幕)。哪块都不在（大半拖出了屏幕、两块屏之间的空当）时是离得最近的那块。"""
    def away(item):
        s = item[1]
        dx = max(s["left"] - x, x - s["left"] - s["width"] + 1, 0)
        dy = max(s["top"] - y, y - s["top"] - s["height"] + 1, 0)
        return dx * dx + dy * dy

    return min(screens, key=away)


class RateControl:
    """自适应帧率：画面在变就快截，不变就慢慢降下来。

    fixed 给出时（--interval）帧率固定，不自适应。
    """

    def __init__(self, idle_fps: float = IDLE_FPS, max_fps: float = MAX_FPS, fixed: float | None = None,
                 pace: Pace | None = None):
        self._idle_fps = idle_fps
        self._max_fps = max_fps
        self.pace = pace or Pace("full")  # 电脑忙时放慢（见 pace.py）
        self.fixed = fixed
        self._last_change = -1e9

    @property
    def max_fps(self) -> float:
        return self._max_fps / self.pace.slower

    @property
    def idle_fps(self) -> float:
        return min(self._idle_fps, self.max_fps)

    def note_change(self, now: float) -> None:
        """变化检测发现画面变了。"""
        self._last_change = now

    def fps(self, now: float) -> float:
        if self.fixed is not None:
            return 1.0 / self.fixed if self.fixed > 0 else float("inf")
        since = now - self._last_change
        if since < HOLD:
            return self.max_fps
        return max(self.max_fps * 0.5 ** ((since - HOLD) / HALF_LIFE), self.idle_fps)

    def interval(self, now: float) -> float:
        """现在两次截屏之间该隔多少秒。"""
        return 1.0 / self.fps(now)

    def poll_interval(self) -> float:
        """能告诉我们「画面没变」的后端（dxgi）：问一次几乎不花时间，就一直按最高帧率问。"""
        if self.fixed is not None:
            return self.fixed
        return 1.0 / self.max_fps


class LatestSlot:
    """只放一样东西的「槽」：新的直接盖掉旧的，放的人从不等。"""

    def __init__(self):
        self._item = None
        self._cond = threading.Condition()
        self.dropped = 0  # 还没被取走就被盖掉的次数

    def put(self, item) -> None:
        with self._cond:
            if self._item is not None:
                self.dropped += 1
            self._item = item
            self._cond.notify()

    def take(self, timeout: float) -> Any:
        """取走槽里的东西；等 timeout 秒还没有就返回 None。"""
        with self._cond:
            if self._item is None:
                self._cond.wait(timeout)
            item, self._item = self._item, None
            return item


class DropOldestQueue:
    """有上限的队列：满了就丢最旧的一个（计数），放的人从不等。"""

    def __init__(self, maxlen: int):
        self._items: collections.deque = collections.deque()
        self._maxlen = maxlen
        self._cond = threading.Condition()
        self.added = 0  # 一共放进来多少个
        self.dropped = 0

    def put(self, item) -> None:
        with self._cond:
            self.added += 1
            if len(self._items) >= self._maxlen:
                self._items.popleft()
                self.dropped += 1
            self._items.append(item)
            self._cond.notify()

    def get(self, timeout: float) -> Any:
        with self._cond:
            if not self._items:
                self._cond.wait(timeout)
            return self._items.popleft() if self._items else None

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)


def _area(box) -> int:
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


class OcrQueue:
    """等 OCR 的区域。放的人从不等。

    同一个地方有了新画面，就换掉还没认的旧画面，新的接着用旧的位置排队（不然一直在变的地方永远排不到）：
    - 旧的整块在新的里面：直接换掉；
    - 重叠的部分占了较小那块的一半以上：从最新一帧里把两块一起重新裁成一块，旧的那块多出来的地方不会漏。
      只在那一片都停稳了时这么做，不然会读到动画中间的样子。

    前台窗口的先认，但每认 FRONT_RUN 个就轮一个背景里的，背景里的字不会永远轮不到。
    满了先丢背景里最近来得最勤的地方（动态壁纸，很快还会再来），只出现一次的字留着（计数）。
    front(区域)：它现在在不在前台窗口里。
    """

    def __init__(self, maxlen: int, front: Callable[["Region"], bool] = lambda region: False):
        self._items: list[Region] = []
        self._maxlen = maxlen
        self._front = front
        self._run = 0  # 背景里有东西等着时，已经连着认了几个前台的
        self._recent: collections.deque = collections.deque(maxlen=RECENT)  # 最近来过的区域的范围
        self._cond = threading.Condition()
        self.added = 0  # 一共放进来多少个
        self.replaced = 0  # 被同一个地方的新画面换掉的
        self.dropped = 0  # 队列满了丢掉的

    def put(self, new: "Region", frame: np.ndarray | None = None, settled: Callable[[tuple], bool] | None = None) -> None:
        """frame：new 所在的那一帧；settled(范围)：那一片现在停稳了没有。不给就只换整块在里面的。"""
        with self._cond:
            self.added += 1
            self._recent.append(new.box)
            at = None  # 换掉的里面最靠前的那个排在哪
            keep = []
            for old in self._items:
                merged = self._merge(old, new, frame, settled)
                if merged is None:
                    keep.append(old)
                    continue
                new = merged
                self.replaced += 1
                at = len(keep) if at is None else at
            keep.insert(len(keep) if at is None else at, new)
            if len(keep) > self._maxlen:
                self._drop_one(keep)
                self.dropped += 1
            self._items = keep
            self._cond.notify()

    def _drop_one(self, items: list) -> None:
        if len(items) == 1:
            return items.clear()
        able = [i for i in items if not i.whole]
        able = [i for i in able if not self._front(i)] or able
        boxes = np.array([i.box for i in able])[:, None]
        recent = np.array(self._recent)[None]
        shared = (np.minimum(boxes[..., 2:], recent[..., 2:]) - np.maximum(boxes[..., :2], recent[..., :2])).clip(0).prod(axis=2)
        again = shared.sum(axis=1) / (boxes[..., 2:] - boxes[..., :2]).prod(axis=2)[:, 0]  # 平均每个像素最近来过几次
        items.remove(able[int(again.argmax())])  # 一样多时丢最旧的

    @staticmethod
    def _merge(old: "Region", new: "Region", frame, settled) -> "Region | None":
        """换掉 old 之后的 new；不是同一个地方返回 None。"""
        if old.whole or new.whole or old.frame > new.frame:
            return None
        a, b = old.box, new.box
        shared = _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
        since = min(old.since, new.since)
        if shared == _area(a):
            return dataclasses.replace(new, since=since)
        if frame is None or not new.still or shared * 2 < min(_area(a), _area(b)):
            return None
        l, t, r, b = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
        if not settled((l, t, r, b)):
            return None
        return dataclasses.replace(new, pixels=frame[t:b, l:r].copy(), left=l, top=t, since=since)

    def get(self, timeout: float) -> "Region | None":
        with self._cond:
            if not self._items:
                self._cond.wait(timeout)
            if not self._items:
                return None
            front = [self._front(i) for i in self._items]
            if all(front) or not any(front):
                self._run = 0
                return self._items.pop(0)
            want = self._run < FRONT_RUN
            self._run = self._run + 1 if want else 0
            return self._items.pop(front.index(want))

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)


class Timer:
    """记录某个环节的总耗时和次数，算平均值。可以被多个线程同时用。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.count = 0
        self.total = 0.0  # 秒

    def add(self, seconds: float) -> None:
        with self._lock:
            self.count += 1
            self.total += seconds

    def snapshot(self) -> tuple[int, float]:
        with self._lock:
            return self.count, self.total


@dataclass
class Captured:
    """截屏线程放进帧槽的东西。pixels 已经涂黑过。"""

    frame: int  # 帧编号
    pixels: np.ndarray
    ts: float  # time.monotonic()
    windows: list  # 截这一帧时的窗口列表
    keeps: Callable[[str], bool] | None  # 白名单模式：哪些软件能看（算文字属于哪个程序用）
    dirty: list | None = None  # 后端说哪些地方可能变了；None = 不知道
    wall: float = 0.0  # 截到这一帧的 Unix 时间（秒）。由这一帧产生的事件，ts 都用它


@dataclass(eq=False)
class Region:
    """分析线程放进识别队列的一块区域。pixels 是拷贝，和帧本身无关。"""

    frame: int
    pixels: np.ndarray
    left: int  # 区域左上角在截图里的位置
    top: int
    windows: list
    keeps: Callable[[str], bool] | None
    wall: float = 0.0  # 这块区域所在那一帧截到的 Unix 时间（秒）
    still: bool = False  # 停稳了才来的：像素已经连着几帧没变，读到的字直接算确认过
    again: np.ndarray | None = None  # 没停稳的：过一小会儿同一个地方的样子，用来再读一遍（见 confirm.py）
    whole: bool = False  # 主动读的整个窗口（动态画面，见 tags.py），不是变化检测给的
    since: float | None = None  # 这个地方从什么时候起有还没读的新画面（Unix 秒）；换掉旧画面时沿用旧的，不写 = wall

    def __post_init__(self) -> None:
        if self.since is None:
            self.since = self.wall

    @property
    def box(self) -> tuple[int, int, int, int]:
        h, w = self.pixels.shape[:2]
        return self.left, self.top, self.left + w, self.top + h


def wall_time(mono: float) -> float:
    """把 time.monotonic() 的时刻换成 Unix 时间（秒）。"""
    return time.time() - (time.monotonic() - mono)


class ScreensChanged(RuntimeError):
    """显示器接上、拔掉、换了分辨率或位置。坐标全变了，涂黑也会涂错地方，所以马上停下，整个重开。"""

    def __init__(self):
        super().__init__(tr("显示器或分辨率变了，需要重新开始", "The monitors or the resolution changed, starting over"))


@dataclass
class WinApi:
    """管线用到的 Windows 函数。默认用 glance.windows 里真的；测试里换成假的。"""

    list_windows: Callable[[], list]
    foreground_hwnd: Callable[[], int]
    app_at: Callable[..., str]
    window_rect: Callable[[int], Any]  # 只查一个窗口现在的位置
    overlay_rects: Callable[[], list] = list  # Alt+Tab、任务视图、任务栏缩略图的范围
    client_rect: Callable[[int], Any] | None = None  # 窗口内容区（不含标题栏）的位置；None = 用 window_rect
    window_gone: Callable[[int], bool] | None = None  # 窗口关掉了没有；None = 看它还在不在窗口列表里
    layout: Callable[[], Any] | None = None  # 每块屏幕的位置和大小；None = 不看它变没变
    locked: Callable[[], bool] = bool  # 锁屏、权限确认框：这时截不了屏是正常的

    @classmethod
    def real(cls) -> "WinApi":
        from . import windows

        return cls(windows.list_windows, windows.foreground_hwnd, windows.app_at, windows.window_rect,
                   windows.overlay_rects, windows.client_rect, windows.window_gone,
                   windows.screen_layout, windows.desktop_locked)


class Pipeline:
    """把截屏、分析、识别三个线程组装起来。

    sel:         窗口选择（白名单/黑名单）
    sources:     依次尝试的截屏方式（见 glance/backends）：黑名单模式是 Backend，
                 白名单模式是 WindowGrabber。截屏线程用第一个能启动的。
    monitor:     这次截的范围 {"left", "top", "width", "height"}
    screens:     包含的每块屏幕 [(编号, 位置和大小), ...]
    make_ocr:    创建 OCR 对象的函数，每个识别线程一个
    emit:        发事件的函数（通常是 events.Emitter，它负责统一编 seq）
    rate:        帧率控制（默认自适应，空闲 2 帧、最高 60 帧）
    ocr_workers: 识别线程个数，默认 1
    icons:       图标识别（icons.IconMatcher）；None = 不找图标，也不开图标线程
    rules:       规则识别（rules.RuleEngine）；None = 不看规则包，也不开规则线程
    full_ocr:    False = 不对变化区域做 OCR（配置 "ocr": "rules" / "off"），也不开识别线程
    frame_changes: True = 每个停稳的变化区域发一个 frame_change 事件（有插件订阅时才开）
    uia:         UIA 读取（uia.Reader）；None = 不读（默认），也不开 UIA 线程
    ocr_confirm: 一行字连续几轮识别都看到才发 text 事件（见 confirm.py），默认 2；1 = 读到就发
    overlay_grabbers: 黑名单模式下，屏蔽软件的透明浮层盖住前台窗口时，用来截前台窗口自己的 WindowGrabber，
                 依次尝试；没有就照常把浮层的范围涂黑
    tagger:      内容标签（tags.Tagger）；None = 不标
    trends:      True = 看数字和进度条在升还是在降（trend.py、bars.py），发 trend 事件
    color_changes: True = 也看哪里只变了颜色（colors.py，要开着 trends）。默认关：真实录像里一半以上报错了
    """

    def __init__(self, sel: selection.Selection, sources: list, monitor: dict, screens: list,
                 make_ocr: Callable[[], Any], emit: Callable, *, rate: RateControl | None = None,
                 focus_title: bool = True, ocr_workers: int = 1, win: WinApi | None = None,
                 tracker: ChangeTracker | None = None, icons=None, frame_changes: bool = False, rules=None,
                 full_ocr: bool = True, uia=None, ocr_confirm: int = CONFIRM_NEED, overlay_grabbers: list | None = None,
                 tagger: tags_mod.Tagger | None = None, trends: bool = False, color_changes: bool = False):
        if not sources:
            raise RuntimeError(tr("没有可用的截屏方式", "No capture method available"))
        self.sel = sel
        self.sources = sources
        self.source = sources[0]  # 实际在用的截屏方式，启动后确定
        self.overlay_grabbers = list(overlay_grabbers or [])
        self._grabber = None  # 正在用的那个；没有浮层时是 None
        self._sizes: dict[int, tuple[tuple[int, int], float]] | None = None  # 窗口编号 -> (大小, 从什么时候起是这个大小)
        self._settled_at = -1e9  # 到这个时刻，现在的窗口就都不在动画里了
        self._raw: np.ndarray | None = None  # 还没涂黑的最新一帧，只在有窗口处于动画中时留着，只有截屏线程用
        self.failed: list[str] = []  # 启动失败的截屏方式和原因
        self.monitor = monitor
        self.screens = screens
        self.emit = emit
        self.rate = rate or RateControl()
        self.pace = self.rate.pace
        self.focus_title = focus_title
        self.win = win or WinApi.real()
        self._layout = self.win.layout() if self.win.layout else None  # 每块屏幕的位置和大小；加载模型之前就记下，和 monitor 是同一时刻的
        self.tracker = tracker or ChangeTracker()
        self.slot = LatestSlot()
        self.regions = OcrQueue(OCR_QUEUE_SIZE, self._in_front)
        self.capture_time = Timer()
        self.detect_time = Timer()
        self.ocr_time = Timer()
        self.full_ocr = full_ocr
        self.tagger = tagger
        self.playing = tags_mod.Playing()
        self._window_reads: dict[int, float] = {}  # 窗口编号 -> 上次主动读它的时刻
        self._window_busy = False  # 主动读的那块还没识别完：先不放下一块，免得越积越多
        self._ocrs = [make_ocr() for _ in range(max(1, ocr_workers))] if full_ocr else []
        # 最近识别过的区域：像素的指纹 -> 识别结果。像素一模一样（比如来回切换窗口、鼠标移开又移回）就不再识别
        self._make_ocr = make_ocr  # 盯数字的线程另用一个，不等整屏的识别；真有数字在变时才加载
        self._ocr_cache: collections.OrderedDict[bytes, list] = collections.OrderedDict()
        self._ocr_cache_lock = threading.Lock()
        self.ocr_reused = 0
        self._rows_fails: dict[Any, tuple[int, float]] = {}  # 窗口 -> (连着几次整行重读没成, 最近一次的时间)
        self.scrolled = ScrollFilter()  # 网页滚动时，只是换了位置的字不再报
        self.figures = figures.Hold()  # 数字停住了才报
        self.updates = figures.Updates()  # 一行字里只有数字在变：停住了再读完整的一行
        self.typed = typed_mod.Typed()  # 刚打出来的字：停住了再读完整的一行
        self.trends = trend_mod.Trends() if trends and full_ocr else None
        self._trend_ocr = None
        self.bars = bars_mod.Bars() if trends else None
        self.colors = colors_mod.Colors() if trends and color_changes else None
        self._updates_next = 0.0  # 到这个时刻才再重读下一批停住的数字和字
        self.painted = Painted()  # 像素没变、字却读得不一样：不是字变了
        self.masked = Places()  # 遮过验证码的地方
        self.confirmer = Confirmer(ocr_confirm)  # 两次确认：只闪过一轮的字不报
        self._reused_mark = 0
        self._regions_mark = (0, 0)
        self.frame_changes = frame_changes
        self._fg = 0  # 现在的前台窗口（编号）
        self._latest: Captured | None = None  # 最新一帧（给插件的 ctx.grab 用）
        self.icons = icons
        self.icon_regions = DropOldestQueue(OCR_QUEUE_SIZE) if icons else None
        self.icon_time = Timer()
        if icons:
            from .icons import IconTracker

            self.icon_tracker = IconTracker()
        self.rules = rules
        self.rule_time = Timer()
        self._rule_mark = (0, 0.0)
        self.uia = uia
        self.uia_on = uia is not None  # 「AI 自动」可以中途开关（见 features.py）；关着时 UIA 线程空等
        self.uia_time = Timer()
        self.uia_limits = 0  # UIA 读的时候碰到上限的次数
        self._uia_mark = ((0, 0.0), 0)
        self._uia_boxes: list = []  # 分析线程发现的停稳的变化区域（虚拟桌面坐标），UIA 线程看前台窗口里有没有变
        self._uia_lock = threading.Lock()
        self.uia_error: BaseException | None = None  # UIA 线程出错时的错误（出错后不再读，别的照常）
        self._uia_cover: int | None = None  # replace_ocr：UIA 读得到字的窗口，整屏 OCR 跳过它
        self._frames = 0  # 截屏线程一共截了多少帧
        self._stop = threading.Event()
        self._started = threading.Event()  # 截屏方式已经启动（或者全都失败了）
        self._go = threading.Event()  # 主线程说可以开始截了
        self._error: BaseException | None = None
        self._beats: dict[str, float] = {}  # 线程名 -> 上次转完一圈的时刻，发现卡死用
        self._checked = time.monotonic()
        self.recovered = 0  # 出错后自己重开了多少次线程
        self._threads = [threading.Thread(target=self._guard, args=(self._capture_loop,), name="capture", daemon=True),
                         threading.Thread(target=self._guard, args=(self._analyze_loop,), name="analyze", daemon=True)]
        self._threads += [threading.Thread(target=self._guard, args=(self._ocr_loop, ocr), name=f"ocr-{i}", daemon=True)
                          for i, ocr in enumerate(self._ocrs, 1)]
        if icons:
            self._threads.append(threading.Thread(target=self._guard, args=(self._icon_loop,), name="icons", daemon=True))
        if rules:
            self._threads.append(threading.Thread(target=self._guard, args=(self._rule_loop,), name="rules", daemon=True))
        if trends:
            self._threads.append(threading.Thread(target=self._guard, args=(self._trend_loop,), name="trends", daemon=True))
        if uia:
            self._threads.append(threading.Thread(target=self._guard, args=(self._uia_loop,), name="uia", daemon=True))
        self._stats_mark = (time.monotonic(), time.process_time(), 0, 0, 0, (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), 0)

    @property
    def backend_name(self) -> str:
        return self.source.name

    # ---- 启动、停止 ----

    def start(self, on_ready: Callable[[], None] | None = None, timeout: float = 15.0) -> None:
        """启动所有线程。等截屏方式启动好（这时 backend_name 才准），先调用 on_ready()
        （主程序在这里发 lifecycle start 事件），然后才开始截屏、发别的事件。"""
        for t in self._threads:
            t.start()
        self._started.wait(timeout)
        self.check()
        if on_ready is not None:
            on_ready()
        self._stats_mark = (time.monotonic(), time.process_time(), 0, 0, 0, (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), 0)
        self._go.set()

    def stop(self, timeout: float = 5.0, ocr_timeout: float = 0.5) -> None:
        """让所有线程停下来。识别队列里剩下的区域不再处理。

        正在做的 OCR 可能要好几秒，不等它（最多等 ocr_timeout 秒）：识别线程是后台线程，
        程序退出时会跟着结束；它停下后也不会再发事件。
        """
        self._stop.set()
        for t in self._threads:
            if t.is_alive():
                t.join(ocr_timeout if t.name.startswith("ocr-") else timeout)

    def check(self) -> None:
        """主线程每隔一会儿调用：哪个线程救不回来了、或者卡死了，就在这里把错误抛出来。"""
        if self._error is not None:
            raise self._error
        now = time.monotonic()
        asleep, self._checked = now - self._checked > ASLEEP_S, now
        for name, at in list(self._beats.items()):
            if asleep:
                self._beats[name] = now
            elif name == "capture" and now - at > ASLEEP_S and self.win.locked():
                self._beats[name] = now - max(STUCK_S - UNLOCK_S, 0)
            elif now - at > STUCK_S:
                raise RuntimeError(tr("{name} 线程 {s:.0f} 秒没有动静，卡住了", "Thread {name} has been stuck for {s:.0f} s", name=name, s=now - at))

    def _beat(self) -> None:
        self._beats[threading.current_thread().name] = time.monotonic()

    def _guard(self, loop, *args) -> None:
        """跑一个线程的循环。出错了只重开这一个，别的线程照常；一直出错才整个停下，由主线程报告。"""
        try:
            self._keep(loop, *args)
        except BaseException as e:
            if self._error is None:
                self._error = e
            self._stop.set()
            self._started.set()
        finally:
            self._beats.pop(threading.current_thread().name, None)

    def _keep(self, loop, *args) -> None:
        name, fails = threading.current_thread().name, []
        while True:
            try:
                return loop(*args)
            except Exception as e:
                now = time.monotonic()
                fails = [t for t in fails if now - t < RETRY_WINDOW] + [now]
                if not self._go.is_set() or self._stop.is_set() or isinstance(e, ScreensChanged) or len(fails) > RETRIES:
                    raise
                error = e
            self.recovered += 1
            what = f"{name}: {type(error).__name__}: {error}"
            print(tr("{w}。只重开这一部分，其他照常", "{w}. Restarting only this part, everything else continues", w=what), flush=True)
            self.emit(LifecycleEvent(state="recovered", detail=what))
            self._beats.pop(name, None)
            self._stop.wait(RETRY_S * len(fails))

    # ---- 统计 ----

    def stats(self) -> StatsEvent:
        """从上一次调用 stats()（或 start()）到现在的统计。"""
        now, cpu_now = time.monotonic(), time.process_time()
        frames, dropped_f, dropped_r = self._frames, self.slot.dropped, self.regions.dropped
        cap, det, ocr = self.capture_time.snapshot(), self.detect_time.snapshot(), self.ocr_time.snapshot()
        icn, timeouts = self.icon_time.snapshot(), (self.icons.timeouts if self.icons else 0)
        rul, rul0 = self.rule_time.snapshot(), self._rule_mark
        self._rule_mark = rul
        reused, reused0 = self.ocr_reused, self._reused_mark
        self._reused_mark = reused
        (added, replaced), (added0, replaced0) = (self.regions.added, self.regions.replaced), self._regions_mark
        self._regions_mark = (added, replaced)
        (uia_t, uia_lim), (uia_t0, uia_lim0) = (self.uia_time.snapshot(), self.uia_limits), self._uia_mark
        self._uia_mark = (uia_t, uia_lim)
        t0, cpu0, frames0, df0, dr0, cap0, det0, ocr0, icn0, to0 = self._stats_mark
        self._stats_mark = (now, cpu_now, frames, dropped_f, dropped_r, cap, det, ocr, icn, timeouts)

        def avg_ms(cur, old):
            n = cur[0] - old[0]
            return round((cur[1] - old[1]) / n * 1000, 2) if n else 0.0

        return StatsEvent(
            fps=round((frames - frames0) / max(now - t0, 1e-9), 2),
            dropped_frames=dropped_f - df0, dropped_regions=dropped_r - dr0,
            ocr_queue=len(self.regions), capture_ms=avg_ms(cap, cap0),
            detect_ms=avg_ms(det, det0), ocr_ms=avg_ms(ocr, ocr0), backend=self.backend_name,
            # 整个 Glance 进程用的 CPU，占整台电脑的百分比（和任务管理器「进程」里的数字一样算法）
            cpu=round((cpu_now - cpu0) / max(now - t0, 1e-9) / (os.cpu_count() or 1) * 100, 1),
            icon_ms=avg_ms(icn, icn0) if self.icons else None,
            icon_timeouts=self.icons.timeouts - to0 if self.icons else None,
            rule_ms=avg_ms(rul, rul0) if self.rules else None,
            ocr_reused=reused - reused0 if self.full_ocr else None,
            ocr_regions=added - added0 if self.full_ocr else None,
            replaced_regions=replaced - replaced0 if self.full_ocr else None,
            uia_ms=avg_ms(uia_t, uia_t0) if self.uia_on else None,
            uia_limits=uia_lim - uia_lim0 if self.uia_on else None,
            slower=self.pace.slower if self.pace.level else None,
        )

    # ---- 截屏线程 ----

    def _start_source(self):
        """依次尝试 sources，用第一个能启动的。截到一半出错重来时只用原来那个：
        悄悄换成慢的，就会一直慢下去；它真的起不来，就整个重开，那时再从头挑。"""
        for src in [self.source] if self._go.is_set() else self.sources:
            try:
                src.start()
            except Exception as e:
                self.failed.append(f"{src.name}{tr('：', ': ')}{e}")
                continue
            self.source = src
            return src
        raise RuntimeError(tr("所有截屏方式都启动失败：", "All capture methods failed to start: ") + tr("；", "; ").join(self.failed))

    def _capture_loop(self) -> None:
        win, sel, screens, monitor = self.win, self.sel, self.screens, self.monitor
        allow = sel.mode == selection.ALLOW
        src = self._start_source()
        self._started.set()
        try:
            while not self._go.wait(POLL):
                if self._stop.is_set():
                    return
            windows: list = []
            listed_at = -1e9
            last_focus = None  # 上一次的前台窗口编号
            last_title, new_title = None, None  # 前台窗口上次报的标题；(变成的新标题, 第一次看到它的时刻)
            last_win = None  # 上一个前台窗口（报 focus 时的样子），用来发现它被关掉了
            closed: str | None = None  # 关掉了的前台窗口，还没随 focus 报出去
            focus_wait: tuple[int, float] | None = None  # (新的前台窗口, 第一次看到它的时刻)：它还不在窗口列表里
            on_screen, new_screen = 0, None  # 前台窗口上次报的是哪块屏幕；(拖到的新屏幕, 第一次看到它在那里的时刻)
            where_is: dict[int, int] = {}  # 白名单窗口编号 -> 它在第几块屏幕上
            frame_no = 0
            while not self._stop.is_set():
                start = time.monotonic()
                self._beat()

                fg = self._fg = win.foreground_hwnd()
                fresh = fg != last_focus or start - listed_at >= WINDOW_REFRESH
                if fresh:
                    if self._layout is not None and win.layout() != self._layout:
                        raise ScreensChanged()
                    windows = win.list_windows()
                    listed_at = start
                    if allow:
                        src.sync([w for w in windows if not w.minimized and not w.click_through and sel.keeps(w.app)])

                # 前台窗口换了：发 focus 事件。被屏蔽的软件不报标题
                if fg != last_focus:
                    w = next((w for w in windows if w.hwnd == fg), None)
                    # 上一个前台窗口关掉了（或藏起来了）：记下，跟着下一个 focus 一起报
                    if last_win is not None and (win.window_gone(last_win.hwnd) if win.window_gone
                                                 else all(x.hwnd != last_win.hwnd for x in windows)):
                        closed = last_win.app + (f" — {last_win.title}" if self.focus_title and last_win.title
                                                 and sel.keeps(last_win.app) else "")
                        last_win = None
                    # 新窗口刚弹出的一瞬间可能还不在列表里：先别记下，接着找（每帧重新列一次窗口），最多 FOCUS_WAIT 秒
                    if focus_wait is None or focus_wait[0] != fg:
                        focus_wait = (fg, start)
                    if w is not None or start - focus_wait[1] >= FOCUS_WAIT:
                        last_focus, focus_wait = fg, None
                        if w is None:  # 前台换成了找不到的窗口：之后上一个窗口再关掉就不算「关掉前台」了
                            last_win = None
                    if w is not None:
                        l, t, r, b = w.rect
                        n, _ = find_screen(screens, (l + r) // 2, (t + b) // 2)
                        title = w.title if self.focus_title and sel.keeps(w.app) else None
                        last_title, new_title, last_win = title, None, w
                        on_screen, new_screen = n, None
                        self.emit(FocusEvent(frame=frame_no + 1, app=w.app, title=title, screen=n, closed=closed))
                        closed = None
                elif fresh and self.focus_title:
                    # 没换窗口，标题变了（记事本存盘后、浏览器换页）：稳住 TITLE_SETTLE 秒再报。被屏蔽的软件不报
                    w = next((w for w in windows if w.hwnd == fg), None)
                    if w is None or not sel.keeps(w.app) or w.title == last_title:
                        new_title = None
                    elif new_title is None or new_title[0] != w.title:
                        new_title = (w.title, start)
                    elif start - new_title[1] >= TITLE_SETTLE:
                        last_title, new_title, last_win = w.title, None, w
                        l, t, r, b = w.rect
                        n, _ = find_screen(screens, (l + r) // 2, (t + b) // 2)
                        self.emit(FocusEvent(frame=frame_no + 1, app=w.app, title=w.title, screen=n, retitled=True))

                # 没换窗口，但它被拖到了另一块屏幕：也报一下，不然认东西、画面标签这些还在看原来那块。拖动途中不报
                if fresh and fg == last_focus and on_screen and len(screens) > 1:
                    w = next((w for w in windows if w.hwnd == fg), None)
                    n = on_screen if w is None or w.minimized else find_screen(
                        screens, (w.rect[0] + w.rect[2]) // 2, (w.rect[1] + w.rect[3]) // 2)[0]
                    if n == on_screen:
                        new_screen = None
                    elif new_screen is None or new_screen[0] != n:
                        new_screen = (n, start)
                    elif start - new_screen[1] >= MOVE_SETTLE:
                        on_screen, new_screen = n, None
                        title = w.title if self.focus_title and sel.keeps(w.app) else None
                        self.emit(FocusEvent(frame=frame_no + 1, app=w.app, title=title, screen=n, moved=True))

                if allow:
                    # 勾选的窗口出现在、或者被拖到另一块屏幕上时，报告一下
                    for w in windows:
                        if w.listed and not w.minimized and sel.keeps(w.app):
                            l, t, r, b = w.rect
                            n, _ = find_screen(screens, (l + r) // 2, (t + b) // 2)
                            if where_is.get(w.hwnd) != n:
                                moved = w.hwnd in where_is
                                where_is[w.hwnd] = n
                                self.emit(WindowEvent(frame=frame_no + 1, app=w.app, title=w.title, screen=n, moved=moved))
                    # 白名单：只截勾选窗口自己的画面，其他地方都是黑的
                    pixels = selection.compose(windows, sel, monitor, src.grab)
                    ts, dirty, keeps, seen = time.monotonic(), None, sel.keeps, windows
                    wait = self.rate.interval(start)
                else:
                    # 黑名单：截整个屏幕，屏蔽的窗口立刻涂黑，然后才放进帧槽
                    frame = src.latest()
                    wait = self.rate.poll_interval() if src.signals_change else self.rate.interval(start)
                    if frame is None and self._raw is not None and start >= self._settled_at:
                        frame = Frame(self._raw, start)  # 动画结束后画面没再变：用原图重新涂，把多涂的地方露出来
                    if frame is None:  # 画面没变
                        self._sleep_until(start + wait)
                        continue
                    if not fresh:
                        windows = self._refresh_hidden(windows)
                    pixels, ts, dirty, keeps = frame.pixels, frame.ts, frame.dirty, None
                    seen = self._black_out(pixels, windows, fg)
                    if sel.apps:
                        # Alt+Tab 等会显示被屏蔽窗口的标题和缩略图：也涂黑。每帧都查，不等窗口列表刷新
                        selection.black_rects(pixels, win.overlay_rects(), monitor)

                frame_no += 1
                self.capture_time.add(time.monotonic() - start)
                self._frames += 1
                captured = Captured(frame_no, pixels, ts, seen, keeps, dirty, wall_time(ts))
                self._latest = captured
                self.slot.put(captured)
                self._sleep_until(start + wait)
        finally:
            try:
                src.stop()
            except Exception:  # 已经坏了的截屏方式，关也关不好：别盖住原来的错误
                pass
            if self._grabber is not None:
                self._grabber.stop()
                self._grabber = None

    def _black_out(self, pixels: np.ndarray, windows: list, fg: int) -> list:
        """黑名单：把屏蔽的窗口涂黑。屏蔽软件的透明浮层盖住了前台窗口时，贴上前台窗口自己的画面。

        返回这一帧画面里有的窗口：看穿了的浮层不算，免得把游戏里的东西记到聊天软件头上。
        """
        moving = self._settling(windows, time.monotonic()) if self.sel.apps else set()
        self._raw = pixels.copy() if moving else None

        def black_out(shown):
            # 动画里的窗口当成半透明的：挡不住下面的东西
            selection.black_out(pixels, [dataclasses.replace(w, layered=True) if w.hwnd in moving else w for w in shown],
                                self.sel, self.monitor)

        black_out(windows)
        target, overlays = selection.see_through_overlays(windows, self.sel, fg)
        img = self._grab_under(target)
        if img is None:  # 没有浮层，或者截不到：就用涂黑的
            return windows
        selection.paste_window(pixels, target, img, self.monitor)
        seen = [w for w in windows if not any(w is o for o in overlays)]
        black_out(seen)  # 别的屏蔽窗口（如置顶的小窗）重新涂黑
        return seen

    def _settling(self, windows: list, now: float) -> set[int]:
        """还在打开、还原、变大小的动画里的窗口（编号）。Glance 启动时就在的窗口不算。"""
        old, self._sizes = self._sizes, {}
        for w in windows:
            if w.minimized:  # 不记：还原时重新算
                continue
            size = (w.rect[2] - w.rect[0], w.rect[3] - w.rect[1])
            since = -1e9 if old is None else now
            if old and w.hwnd in old and old[w.hwnd][0] == size:
                since = old[w.hwnd][1]
            self._sizes[w.hwnd] = (size, since)
        self._settled_at = max((t for _, t in self._sizes.values()), default=-1e9) + COVER_AFTER
        return {h for h, (_, t) in self._sizes.items() if now < t + COVER_AFTER}

    def _grab_under(self, target) -> np.ndarray | None:
        """浮层下面那个窗口自己的画面。target 是 None（没有浮层）时关掉截屏会话。"""
        if target is None:
            if self._grabber is not None:
                self._grabber.stop()
                self._grabber = None
            return None
        while self._grabber is None:
            if not self.overlay_grabbers:
                return None
            try:
                self.overlay_grabbers[0].start()
                self._grabber = self.overlay_grabbers[0]
            except Exception:
                self.overlay_grabbers.pop(0)
        self._grabber.sync([target])
        return self._grabber.grab(target)

    def _sleep_until(self, deadline: float) -> None:
        """等到 deadline（time.monotonic()）再截下一帧。

        不用 Event.wait 等：在 Windows 上它最少要等约 15.6 毫秒（系统时钟的一格），
        想 60 帧（每帧 16.7 毫秒）实际只能做到 30 帧。time.sleep 在 Python 3.11 起
        用的是高精度计时器。每次最多睡 50 毫秒，好及时发现要退出。
        """
        while not self._stop.is_set():
            left = deadline - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 0.05))

    def _refresh_hidden(self, windows: list) -> list:
        """窗口列表最多 200 毫秒才全部刷新一次；有屏蔽的软件时，每帧都重新查一下每个窗口的位置。

        屏蔽的窗口被拖动时不能露出来；挡在它上面的窗口被拖开时，下面露出来的部分也要马上涂黑。
        """
        if not self.sel.apps:
            return windows
        out = []
        for w in windows:
            if not w.minimized:
                rect = self.win.window_rect(w.hwnd)
                if rect is not None and rect != w.rect:
                    w = dataclasses.replace(w, rect=rect)
            out.append(w)
        return out

    # ---- 分析线程 ----

    def _analyze_loop(self) -> None:
        last: Captured | None = None  # 最近一帧：没有新帧时，停稳的区域从这里裁
        waiting: list[tuple[float, Region]] = []  # 没停稳的区域：等到这个时刻，再裁一次同一个地方，一起去识别
        self.tracker.reset()  # 出错重来时，上次的可能只更新了一半
        while not self._stop.is_set():
            self._beat()
            item: Captured | None = self.slot.take(SETTLE_POLL if self.tracker.pending or waiting else POLL)
            t0 = time.monotonic()
            now_px = (item or last).pixels if item or last else None
            while waiting and t0 >= waiting[0][0]:
                region = waiting.pop(0)[1]
                h, w = region.pixels.shape[:2]
                region.again = now_px[region.top:region.top + h, region.left:region.left + w].copy()
                self.regions.put(region)
            if item is not None:
                boxes = self.tracker.update(item.pixels, item.ts, item.dirty)
                last = item
                if self.tracker.changed:
                    self.rate.note_change(t0)
                self.detect_time.add(time.monotonic() - t0)
            elif last is not None and (self.tracker.pending or self.tagger):
                boxes = self.tracker.poll(t0)  # 画面没变：看看等着的区域停稳了没有
            else:
                continue
            read = self._read_moving(last, t0) if self.tagger and self.full_ocr else []
            for left, top, right, bottom, still in self._by_screen(boxes):
                if right - left < MIN_REGION or bottom - top < MIN_REGION:
                    continue
                crop = last.pixels[top:bottom, left:right].copy()
                region = Region(last.frame, crop, left, top, last.windows, last.keeps, last.wall,
                                still=still)
                if self.uia_on:
                    ox, oy = self.monitor["left"], self.monitor["top"]
                    with self._uia_lock:
                        self._uia_boxes.append((left + ox, top + oy, right + ox, bottom + oy))
                cx, cy = (left + right) // 2, (top + bottom) // 2
                if self.full_ocr and not self._uia_covers(last, left, top, right, bottom) \
                        and not any(l <= cx < r and t <= cy < b for l, t, r, b in read):
                    if region.still or self.confirmer.need < 2:
                        self.regions.put(region, last.pixels, lambda box: self.tracker.settled(box, max(t0, last.ts)))
                    else:
                        waiting.append((t0 + self.confirmer.gap, region))
                if self.frame_changes:
                    self._emit_frame_change(last, left, top, right, bottom)
                if self.icon_regions is not None:  # 图标和 OCR 用同一批区域（各自只读，不改像素）
                    self.icon_regions.put(region)

    def _by_screen(self, boxes: list) -> list[tuple[int, int, int, int, bool]]:
        """跨了两块屏幕的变化区域，按屏幕切开：(左, 上, 右, 下, 停稳了没有)。

        不切开的话，两块屏的字会拼成一行；两块屏加起来又太宽，认字前要缩小，小字就认不出来了。"""
        ox, oy, pad = self.monitor["left"], self.monitor["top"], self.tracker.pad
        out = []
        for box in boxes:
            still = box not in self.tracker.moving
            l, t, r, b = box
            for _, s in self.screens:
                x, y = s["left"] - ox, s["top"] - oy
                part = max(l, x), max(t, y), min(r, x + s["width"]), min(b, y + s["height"])
                # 每块区域四周多留了 pad：只有这一圈伸进旁边那块屏时，那边其实没变
                if (part[2] - part[0] > (pad if part[2] - part[0] < r - l else 0)
                        and part[3] - part[1] > (pad if part[3] - part[1] < b - t else 0)):
                    out.append((*part, still))
        return out

    def _open_sides(self, reg: Region) -> tuple[bool, bool, bool, bool]:
        """区域的 (左, 上, 右, 下) 边外面还有没有同一块屏幕的画面：有，碰到这条边的字就可能被切断了。"""
        l, t, r, b = reg.box
        ox, oy = self.monitor["left"], self.monitor["top"]
        _, s = find_screen(self.screens, (l + r) // 2 + ox, (t + b) // 2 + oy)
        x, y = s["left"] - ox, s["top"] - oy
        return l > x, t > y, r < x + s["width"], b < y + s["height"]

    def _read_moving(self, item: Captured, now: float) -> list:
        """画面在动、又选了「动态」标签的窗口：每隔 READ_S 秒主动读一次。返回这些窗口在截图里的范围。"""
        from .windows import window_at

        out = []
        ox, oy = self.monitor["left"], self.monitor["top"]
        fh, fw = item.pixels.shape[:2]
        for w in item.windows:
            spec = None if w.minimized or (item.keeps and not item.keeps(w.app)) or not self.sel.keeps(w.app) else self.tagger.find(w.app, w.title)
            if spec is None or not (spec.moving or spec.playing):
                continue
            l, t, r, b = max(w.rect[0] - ox, 0), max(w.rect[1] - oy, 0), min(w.rect[2] - ox, fw), min(w.rect[3] - oy, fh)
            if r - l < MIN_REGION or b - t < MIN_REGION:
                continue
            top = window_at(item.windows, (l + r) // 2 + ox, (t + b) // 2 + oy, item.keeps)
            if top is None or top.hwnd != w.hwnd:  # 被别的窗口挡住了
                continue
            if not self.playing.update(w.hwnd, self.tracker.moving_share((l, t, r, b), now), now) or not spec.moving:
                continue
            out.append((l, t, r, b))
            if not self._window_busy and now - self._window_reads.get(w.hwnd, -1e9) >= tags_mod.READ_S:
                self._window_reads[w.hwnd] = now
                self._window_busy = True
                self.regions.put(Region(item.frame, item.pixels[t:b, l:r].copy(), l, t, item.windows, item.keeps, item.wall, whole=True))
        return out

    def _in_front(self, reg: Region) -> bool:
        """区域中心在不在现在的前台窗口里。"""
        from .windows import window_at

        l, t, r, b = reg.box
        w = window_at(reg.windows, (l + r) // 2 + self.monitor["left"], (t + b) // 2 + self.monitor["top"], reg.keeps)
        return w is not None and w.hwnd == self._fg

    def _uia_covers(self, item: Captured, left: int, top: int, right: int, bottom: int) -> bool:
        """replace_ocr：区域中心所在的窗口 UIA 已经读得到字，就不用 OCR 了。"""
        cover = self._uia_cover
        if cover is None:
            return False
        from .windows import window_at

        cx = (left + right) // 2 + self.monitor["left"]
        cy = (top + bottom) // 2 + self.monitor["top"]
        w = window_at(item.windows, cx, cy, item.keeps)
        return w is not None and w.hwnd == cover

    def _emit_frame_change(self, item: Captured, left: int, top: int, right: int, bottom: int) -> None:
        x, y = left + self.monitor["left"], top + self.monitor["top"]
        w, h = right - left, bottom - top
        cx, cy = x + w // 2, y + h // 2
        n, scr = find_screen(self.screens, cx, cy)
        self.emit(FrameChangeEvent(
            frame=item.frame, ts=item.wall, bbox=[x, y, w, h], screen=n,
            region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
            app=self.win.app_at(item.windows, cx, cy, item.keeps),
        ))

    # ---- 给插件取画面（ctx.grab、ctx.windows） ----

    def windows(self) -> list[dict]:
        """最新一帧里的窗口，从最上层到最下层，最小化的也在。被屏蔽的软件 seen=False，不给程序名和标题；
        白名单模式下没勾选的窗口不在画面里，也就不列。"""
        item = self._latest
        if item is None:
            return []
        out = []
        for w in item.windows:
            seen = self.sel.keeps(w.app)
            if w.click_through or (item.keeps and not seen):
                continue
            out.append({"id": w.hwnd, "app": w.app if seen else "", "title": w.title if seen else "", "rect": tuple(w.rect),
                        "minimized": w.minimized, "layered": w.layered, "seen": seen})
        return out

    def grab(self, bbox=None, screen: int | None = None, window_at=None) -> np.ndarray | None:
        """从最新一帧（已经涂黑）里裁一块，返回拷贝。坐标都是虚拟桌面坐标。

        bbox=[x, y, w, h]；screen=屏幕编号；window_at=(x, y)：这个点所在窗口的范围。
        都不写时返回整帧。范围和画面没有交集时返回 None。
        """
        item = self._latest
        if item is None:
            return None
        ox, oy = self.monitor["left"], self.monitor["top"]
        if bbox is not None:
            x, y, w, h = bbox
            rect = (x, y, x + w, y + h)
        elif window_at is not None:
            rect = None
            px, py = window_at
            for win in item.windows:  # 从上到下找第一个包含这个点的窗口
                if win.minimized or win.click_through or (item.keeps and not item.keeps(win.app)):
                    continue
                l, t, r, b = win.rect
                if l <= px < r and t <= py < b:
                    rect = win.rect
                    break
            if rect is None:  # 点不在任何窗口里：退回整块屏幕
                n, scr = find_screen(self.screens, px, py)
                rect = (scr["left"], scr["top"], scr["left"] + scr["width"], scr["top"] + scr["height"])
        elif screen is not None:
            scr = next((s for n, s in self.screens if n == screen), None)
            if scr is None:
                return None
            rect = (scr["left"], scr["top"], scr["left"] + scr["width"], scr["top"] + scr["height"])
        else:
            return item.pixels.copy()
        h, w = item.pixels.shape[:2]
        l, t = max(rect[0] - ox, 0), max(rect[1] - oy, 0)
        r, b = min(rect[2] - ox, w), min(rect[3] - oy, h)
        if r <= l or b <= t:
            return None
        return item.pixels[t:b, l:r].copy()

    # ---- 识别线程 ----

    def _ocr_loop(self, ocr) -> None:
        confirmer = self.confirmer
        self._window_busy = False
        while not self._stop.is_set():
            self._beat()
            began = time.monotonic()
            # 有等着确认的行时轮询快一点：静止的字靠下一轮对比像素来确认
            reg: Region | None = self.regions.get(min(POLL, confirmer.gap) if confirmer.pending else POLL)
            waited = time.monotonic() - began
            ready = [] if reg is None else self._read_region(ocr, reg)
            if reg is not None and reg.again is not None and confirmer.pending:  # 读到了字才值得再读一遍
                ready += self._read_region(ocr, dataclasses.replace(reg, pixels=reg.again))
            if reg is None or reg.whole:  # 队列空了也算：那一块可能因为队列满被丢掉了
                self._window_busy = False
            latest = self._latest
            if latest is not None:
                for event in self._read_updates(ocr, latest):
                    if _has_words(event.text):
                        self.masked.note(event.text, _ltrb(event.bbox))
                        self.updates.remember(event.text, _ltrb(event.bbox))
                        self.typed.remember(event.text, _ltrb(event.bbox))
                    self.painted.forget(self._in_frame(event.bbox))
                    self._emit_text(event)
            ready += confirmer.check(None if latest is None else latest.pixels, time.monotonic())
            if self._stop.is_set():  # 已经在停止了：不再发事件
                return
            now = time.monotonic()
            for event in self.scrolled.fresh(ready, now):
                if self.typed.repeats(event.text, _ltrb(event.bbox), event.cut):
                    continue
                if self.painted.misread(event.text, event.confidence, event.paint, now):
                    continue
                if _has_words(event.text):
                    self.masked.note(event.text, _ltrb(event.bbox))
                    self.updates.remember(event.text, _ltrb(event.bbox))
                    self.typed.remember(event.text, _ltrb(event.bbox))
                    self._emit_text(event)
                else:
                    self.figures.add(event, now)
            for event in self.figures.due(now):
                self._emit_text(event)
            if reg is not None and self.pace.level:  # 电脑忙：歇一会儿再读下一块。等着的地方有了新画面会换成新的，不会越积越多
                self._stop.wait(self.pace.rest(now - began - waited))

    def _emit_text(self, event: TextEvent) -> None:
        event.delay = round(max(event.delay + time.time() - event.ts, 0.0), 2)
        self.emit(event)

    def _read_region(self, ocr, reg: Region) -> list:
        """识别一块区域，交给两次确认，返回这一轮确认了的 text 事件。"""
        events = self._read_lines(ocr, reg)
        if self.trends is not None:
            self._see_numbers(events, reg)
        events = self._hold_updates(events, reg)
        slid = self._tag(events, reg) if self.tagger else None
        rh, rw = reg.pixels.shape[:2]
        found = []
        for event in events:
            # 两次确认用：这行字在截图里的位置（不加屏幕偏移）和当时的像素
            l, t, r, b = self._in_frame(event.bbox)
            event.paint = Painted.cut(reg.pixels, reg.left, reg.top, (l, t, r, b))
            l, t, r, b = max(l - reg.left, 0), max(t - reg.top, 0), min(r - reg.left, rw), min(b - reg.top, rh)
            found.append((event.text, (reg.left + l, reg.top + t, reg.left + r, reg.top + b),
                          reg.pixels[t:b, l:r].copy(), event))
        return self.confirmer.read(reg.box, found, time.monotonic(), slid, rounds=2 if reg.still else 1)

    def _in_frame(self, bbox) -> tuple[int, int, int, int]:
        """事件的 bbox（虚拟桌面坐标）在截图里的 (左, 上, 右, 下)。"""
        l, t, r, b = _ltrb(bbox)
        return l - self.monitor["left"], t - self.monitor["top"], r - self.monitor["left"], b - self.monitor["top"]

    def _hold_updates(self, events: list, reg: Region) -> list:
        """只读到半行的、只有数字变了的：先不报，交给 self.updates 等它停住。返回照常处理的那些。"""
        out = []
        l, t, r, b = reg.box
        x, y, pad = self.monitor["left"], self.monitor["top"], self.tracker.pad
        area = (l + x + pad, t + y + pad, r + x - pad, b + y - pad)
        small = b - t <= SMALL
        more_l, more_t, more_r, more_b = self._open_sides(reg)
        partial = not any(_has_words(e.text) for e in events)  # 什么都没读到，或者只读到半行
        # 上下挨着的那行只带进来半截，会读成乱码。变了的那行总是完整的，所以全都碰到边时（字大）不算
        sliced = [e for e in events if small and not reg.whole and
                  (more_t and e.bbox[1] - y <= t + SLICED or more_b and e.bbox[1] + e.bbox[3] - y >= b - SLICED)]
        if sliced and len(sliced) < len(events):
            events, partial = [e for e in events if not any(e is s for s in sliced)], True
        for e in events:
            words, box = _has_words(e.text), _ltrb(e.bbox)
            if not reg.whole:
                e.cut = more_l and box[0] - x <= l + CUT, more_r and box[2] - x >= r - CUT  # 屏幕边上的不算切断
                cut = any(e.cut)
                partial = partial or cut
                if words and self.masked.risky(e.text, box, False, small):
                    continue
                # 计算器里的数字是算出来的结果，不是计数：照旧由 self.figures 等它停住
                if e.app not in figures.CALCULATORS and self.updates.hold(e.text, box, cut, words, small, reg.wall):
                    continue
            if self._reportable(e):
                out.append(e)
        if small and partial and not reg.whole:
            self.typed.wait(area, reg.wall)
        if small and not reg.whole and not any(figures.has_digits(e.text) for e in events):
            self.updates.hold_place(area, reg.wall)  # 只变了一个数字时，那一小块常常什么都认不出来
        return out

    @staticmethod
    def _reportable(event: TextEvent) -> bool:
        return _has_words(event.text) or event.secret or figures.worth(event.text, event.confidence, event.app)

    def _see_numbers(self, events: list, reg: Region) -> None:
        """这一块里读到的数字交给 self.trends 记着。"""
        l, t, r, b = reg.box
        x, y, pad = self.monitor["left"], self.monitor["top"], self.tracker.pad
        small = b - t <= SMALL and not reg.whole
        more_l, _, more_r, _ = self._open_sides(reg)

        def cut(box):
            return not reg.whole and (more_l and box[0] - x <= l + CUT or more_r and box[2] - x >= r - CUT)

        # 带说明的整行字不经过这里就已经遮好了；半行字、遮过字的地方照 mask.Places 的规则不看
        self.trends.see(events, reg.wall, (l + x + pad, t + y + pad, r + x - pad, b + y - pad) if small else None, cut,
                        lambda text, box: self.masked.risky(text, box, False, small))
        if self.colors is not None:
            self.colors.read(reg.box, [(self._in_frame(e.bbox), e.text) for e in events
                                       if not e.secret and not cut(_ltrb(e.bbox)) and not self.masked.risky(e.text, _ltrb(e.bbox), False, small)])

    def _read_trends(self, item: Captured) -> None:
        """在变的数字：从最新一帧裁出那一小块再认一次，连着升、降的就发 trend 事件。"""
        ox, oy = self.monitor["left"], self.monitor["top"]
        fh, fw = item.pixels.shape[:2]
        t0, wall = time.monotonic(), time.time()  # 没有新的一帧 = 画面现在还是这样，所以用现在的时间
        self.trends.watch(lambda box: item.pixels[max(box[1] - oy, 0):max(box[3] - oy, 0), max(box[0] - ox, 0):max(box[2] - ox, 0)], wall)
        places = self.trends.due(t0, wall)
        for place, (l, t, r, b) in places:
            if self._trend_ocr is None:
                self._trend_ocr = self._make_ocr()
                t0 = time.monotonic()
            l, t, r, b = max(l - ox, 0), max(t - oy, 0), min(r - ox, fw), min(b - oy, fh)
            if r - l >= MIN_REGION // 2 and b - t >= MIN_REGION // 2:
                self.trends.read(place, item.pixels[t:b, l:r], wall, self._trend_ocr.read_roi, lambda text, box: self.masked.risky(text, box, False, True))
        if places:
            done = time.monotonic()
            self.trends.took(done, done - t0)
        for f in self.trends.found(time.time()):
            e = f.event
            self._emit_trend("number", e.bbox, e.app, item.frame, f.ts, label=f.label or None, **self._moved(f.move))

    @staticmethod
    def _moved(move) -> dict:
        return {"change": move.change, "start": move.start, "end": move.end, "seconds": round(move.seconds, 1)}

    def _emit_trend(self, what: str, bbox: list, app: str, frame: int, ts: float, **values) -> None:
        if self._stop.is_set():
            return
        cx, cy = bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2
        n, scr = find_screen(self.screens, cx, cy)
        self.emit(TrendEvent(frame=frame, ts=ts, what=what, bbox=list(bbox), screen=n, app=app,
                             region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
                             source={"number": "core:ocr-trend", "bar": "core:bars", "color": "core:colors"}[what], **values))

    def _emit_seen(self, what: str, box: tuple, item: Captured, **values) -> None:
        """只看像素看出来的。box：截图里的位置。"""
        l, t, r, b = box
        x, y = l + self.monitor["left"], t + self.monitor["top"]
        app = self.win.app_at(item.windows, x + (r - l) // 2, y + (b - t) // 2, item.keeps)
        self._emit_trend(what, [x, y, r - l, b - t], app, item.frame, item.wall, **values)

    def _trend_loop(self) -> None:
        try:
            self._keep(self._trend_run)
        except Exception as e:  # 不影响截屏和读字：只是这次不再看
            print(tr("看数字和进度条的升降时出错，这次不再看（其他照常）：{e}",
                     "Watching numbers and bars failed and is off for this run (everything else continues): {e}", e=e), flush=True)

    def _trend_run(self) -> None:
        """盯着在变的数字，和每 bars.EVERY_S 秒看一次进度条和颜色（只看像素，不认字）。"""
        last, bars_at = None, -1e9
        while not self._stop.wait(POLL):
            item = self._latest
            if item is None:
                continue
            if self.trends is not None:
                self._read_trends(item)
            now = time.monotonic()
            if now - bars_at < bars_mod.EVERY_S or item is last and now - item.ts > LOOK_ON_S:
                continue
            last, bars_at = item, now
            for bar, move in self.bars.look(item.pixels, time.time()):  # 没有新的一帧 = 画面现在还是这样
                self._emit_seen("bar", bar.box, item, **self._moved(move))
            for c in self.colors.look(item.pixels, time.time()) if self.colors is not None else ():
                self._emit_seen("color", c.box, item, label=self.colors.label(c.box) or None, change="color", from_color=c.start, to_color=c.end)

    def _read_updates(self, ocr, item: Captured) -> list:
        """停住了的数字，和刚打完的字：从最新一帧裁出那一整行（连同上面几行，验证码的说明常在那里）再读，返回要报的 text 事件。"""
        from .windows import window_at

        now, (ox, oy) = time.monotonic(), (self.monitor["left"], self.monitor["top"])

        def grab(box):
            l, t, r, b = (max(v, 0) for v in (box[0] - ox, box[1] - oy, box[2] - ox, box[3] - oy))
            return item.pixels[t:b, l:r]

        def window(box):
            w = window_at(item.windows, (box[0] + box[2]) // 2, (box[1] + box[3]) // 2, item.keeps)
            return None if w is None else w.rect

        take = now >= self._updates_next
        numbers = self.updates.due(now, grab, window, take)
        typed = self.typed.due(now, grab, window, take, numbers[0].box if numbers else None)
        places = numbers + typed
        if not places:
            return []
        fh, fw = item.pixels.shape[:2]
        l, t, r, b = figures.around([p.box for p in places], window(places[0].box) or (ox, oy, ox + fw, oy + fh))
        l, t, r, b = max(l - ox, 0), max(t - oy, 0), min(r - ox, fw), min(b - oy, fh)
        if r - l < MIN_REGION or b - t < MIN_REGION:
            return []
        reg = Region(item.frame, item.pixels[t:b, l:r].copy(), l, t, item.windows, item.keeps, item.wall,
                     since=min(p.since for p in places))
        events = [e for e in self._read_lines(ocr, reg) if self._reportable(e)]
        done = time.monotonic()
        self._updates_next = done + figures.REST * (done - now)
        if self.tagger:
            self._tag(events, reg)
        # 刚打完的字：变了的可能只有行尾的光标，紧挨着它的那行也算
        side = max((p.box[3] - p.box[1] for p in typed), default=0)
        spots = [(self.updates, p.box) for p in numbers] + [(self.typed, (p.box[0] - side, p.box[1], p.box[2] + side, p.box[3])) for p in typed]

        def report(e) -> bool:
            box, words = _ltrb(e.bbox), _has_words(e.text)
            sources = [s for s in (self.updates, self.typed) if any(s is o and figures.same_row(box, spot) for o, spot in spots)]
            if not sources and words and typed and self.typed.mends(e.text, box):
                sources = [self.typed]
            return (bool(sources) and not (words and self.masked.risky(e.text, box, False, True))
                    and any([s.changed(e.text, box, words or e.secret, now, **({"grab": grab} if s is self.typed else {})) for s in sources]))

        return [e for e in events if report(e)]

    def _read_lines(self, ocr, reg: Region) -> list:
        """识别一块区域，返回每行一个 text 事件（遮挡过，还没筛选）。"""
        monitor, screens = self.monitor, self.screens
        place, rows = self._try_rows(reg)
        key = _fingerprint(reg.pixels) + (b"" if rows else b"-")  # 没试过整行重读的结果，停稳后不能拿来用
        lines = self._cached_lines(key)
        if lines is None:
            t0 = time.monotonic()
            options = {} if rows else {"rows": False}
            lines = self._read_small(ocr, reg.pixels, **options) if reg.whole else ocr.read(reg.pixels, **options)
            ok = getattr(ocr, "rows_ok", None)
            if ok:
                self._rows_fails.pop(place, None)
            elif ok is False:
                self._rows_fails[place] = (self._rows_fails.get(place, (0, 0.0))[0] + 1, time.monotonic())
            lines = mask_lines(merge_lines(mask_lines(lines)))  # 拼段落前后各遮一次：表格会拼乱，折行的密钥要拼好才认得出
            self.ocr_time.add(time.monotonic() - t0)
            self._remember_lines(key, lines)
        events = []
        for item in lines:
            line = item.text
            if OWN_OUTPUT.match(line):
                continue
            # 换成真实屏幕坐标（主屏幕左上角是 (0,0)，副屏在左边/上边时可能是负数）
            x = reg.left + item.left + monitor["left"]
            y = reg.top + item.top + monitor["top"]
            w, h = item.right - item.left, item.bottom - item.top
            cx, cy = x + w // 2, y + h // 2  # 这行字的中心点
            # 九宫格位置按这行字所在的那块屏幕算
            n, scr = find_screen(screens, cx, cy)
            app = self.win.app_at(reg.windows, cx, cy, reg.keeps)
            if HIDDEN in line:  # 整行都遮掉的不会报，所以在这里记
                self.masked.note(line, (x, y, x + w, y + h))
            events.append(TextEvent(
                frame=reg.frame, ts=reg.wall, text=line, screen=n, bbox=[x, y, w, h],
                region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
                app=app, confidence=item.score, delay=reg.wall - reg.since,
            ))
            events[-1].secret = item.secret
        return events

    def _try_rows(self, reg: Region) -> tuple[Any, bool]:
        """这块区域属于哪个窗口，要不要试整行重读。一直在动、又连着几次没成的窗口先不试；停稳了的总是试，免得漏掉终端最后几行。"""
        from .windows import window_at

        l, t, r, b = reg.box
        w = window_at(reg.windows, (l + r) // 2 + self.monitor["left"], (t + b) // 2 + self.monitor["top"], reg.keeps)
        place = w and (w.hwnd or w.app)
        fails, last = self._rows_fails.get(place, (0, 0.0))
        return place, reg.still or fails < ROWS_FAILS or time.monotonic() - last >= ROWS_WAIT

    @staticmethod
    def _read_small(ocr, pixels: np.ndarray, **options) -> list:
        """先缩小再识别，位置换回原来的大小。"""
        k = pixels.shape[1] / tags_mod.READ_W
        if k <= 1:
            return ocr.read(pixels, **options)
        small = cv2.resize(pixels, (tags_mod.READ_W, round(pixels.shape[0] / k)), interpolation=cv2.INTER_AREA)
        return [dataclasses.replace(i, left=round(i.left * k), top=round(i.top * k), right=round(i.right * k), bottom=round(i.bottom * k))
                for i in ocr.read(small, **options)]

    def _tag(self, events: list, reg: Region):
        """给这一轮的字标上内容标签。返回确认时用的 slid（见 Confirmer.read）；这块地方没有「横着飘」的标签时是 None。"""
        from .windows import window_at

        now, groups, sliding = time.monotonic(), {}, {}
        for e in events:
            x, y, w, h = e.bbox
            win = window_at(reg.windows, x + w // 2, y + h // 2, reg.keeps)
            spec = self.tagger.find(win.app, win.title) if win is not None else None
            if spec is not None:
                groups.setdefault(win.hwnd, (win, spec, []))[2].append(e)
        for win, spec, mine in groups.values():
            playing = self.playing.now(win.hwnd, now)
            items = [tags_mod.Item(e.text, _ltrb(e.bbox)) for e in mine]
            inside = self.win.client_rect(win.hwnd) if self.win.client_rect else None  # 不含标题栏：标题栏里的字不标
            for e, name in zip(mine, tags_mod.tag(spec, inside or win.rect, items, playing)):
                e.tag = name
            if spec.sliding and playing:
                sliding.update((id(e), spec.sliding) for e in mine)
        if not sliding:
            return None

        def slid(event):
            event.tag = sliding.get(id(event), event.tag)

        return slid

    def _cached_lines(self, key: bytes):
        with self._ocr_cache_lock:
            lines = self._ocr_cache.get(key)
            if lines is not None:
                self._ocr_cache.move_to_end(key)
                self.ocr_reused += 1
            return lines

    def _remember_lines(self, key: bytes, lines: list) -> None:
        with self._ocr_cache_lock:
            self._ocr_cache[key] = lines
            self._ocr_cache.move_to_end(key)
            while len(self._ocr_cache) > OCR_CACHE_SIZE:
                self._ocr_cache.popitem(last=False)

    # ---- 图标线程（启用了图标包才有） ----

    def _icon_loop(self) -> None:
        monitor, screens = self.monitor, self.screens
        ox, oy = monitor["left"], monitor["top"]
        frame, wall = 0, None
        while not self._stop.is_set():
            reg: Region | None = self.icon_regions.get(0.05 if self.icon_tracker.pending else POLL)
            now = time.monotonic()
            if reg is None:
                changes = self.icon_tracker.tick(now)
                windows, keeps, wall = [], None, None  # 「消失」是等出来的，用现在的时间
            else:
                frame, windows, keeps, wall = reg.frame, reg.windows, reg.keeps, reg.wall
                h, w = reg.pixels.shape[:2]
                l, t = reg.left + ox, reg.top + oy
                n, _ = find_screen(screens, l + w // 2, t + h // 2)
                app = self.win.app_at(windows, l + w // 2, t + h // 2, keeps)
                t0 = time.monotonic()
                found = self.icons.match(reg.pixels, n, app)
                self.icon_time.add(time.monotonic() - t0)
                for f in found:  # 换成虚拟桌面坐标
                    f.bbox = [f.bbox[0] + l, f.bbox[1] + t, f.bbox[2], f.bbox[3]]
                changes = self.icon_tracker.update((l, t, l + w, t + h), found, now)
            if self._stop.is_set():
                return
            for state, icon in changes:
                x, y, bw, bh = icon.bbox
                cx, cy = x + bw // 2, y + bh // 2
                n, scr = find_screen(screens, cx, cy)
                self.emit(IconEvent(
                    frame=frame, ts=wall if wall is not None else time.time(), name=icon.name, pack=icon.pack, state=state, bbox=list(icon.bbox), screen=n,
                    region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
                    app=self.win.app_at(windows, cx, cy, keeps) if windows else "",
                    score=icon.score if state == "appear" else None,
                ))

    # ---- 规则线程（启用了规则包才有） ----

    def _rule_loop(self) -> None:
        """按规则包的 fps 看最新一帧（已涂黑）。画面没变时 ROI 也没变，用缓存的结果，几乎不花时间。"""
        monitor, screens = self.monitor, self.screens
        origin = (monitor["left"], monitor["top"])
        client_rect = self.win.client_rect or self.win.window_rect
        tick = 1 / min(self.rules.fps * 2, 60)  # 比最快的包再快一倍地醒来，各包自己按 fps 决定看不看
        while not self._stop.is_set():
            start = time.monotonic()
            item = self._latest
            if item is not None:
                changes = self.rules.step(item.pixels, origin, item.windows, self.win.foreground_hwnd(),
                                          self.sel.keeps, client_rect, start)
                self.rule_time.add(time.monotonic() - start)
                if self._stop.is_set():
                    return
                for c in changes:
                    x, y, w, h = c.reading.bbox or (0, 0, 0, 0)
                    cx, cy = x + w // 2, y + h // 2
                    n, scr = find_screen(screens, cx, cy)
                    self.emit(RuleEvent(
                        frame=item.frame, ts=wall_time(c.since), source=f"rule:{c.pack.name}.{c.rule.name}",
                        priority=c.rule.priority, pack=c.pack.name, name=c.rule.name, kind=c.rule.kind,
                        text=c.text, bbox=[x, y, w, h], screen=n,
                        region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
                        app=c.app, hit=c.reading.hit, value=c.reading.value, score=c.reading.score,
                        read_text=c.reading.text,
                    ))
            self._sleep_until(start + tick)

    # ---- UIA 线程（配置 "uia" 开了才有） ----

    def _uia_loop(self) -> None:
        """前台窗口换了就读一次；之后它里面画面有变化时，最多每秒再读一次。

        只读当前选择允许观察的软件；被上面的窗口挡住的部分不读（见 uia.judge）。
        """
        try:
            self._keep(self._uia_run)
        except Exception as e:  # UIA 出错不影响截屏和 OCR：只是这次不再读
            self.uia_error = e
            self._uia_cover = None
            print(tr("UIA 读取出错，这次不再读（其他照常）：{e}", "UIA reading failed and is off for this run (everything else continues): {e}",
                     e=e), flush=True)

    def _uia_run(self) -> None:
        screens, reader = self.screens, self.uia
        tracker = uia_mod.Tracker()
        shown = ("", [])  # 上次发的 controls 事件：(程序, 开关们)
        with reader.thread():
            last_fg, last_read, changed = None, -1e9, False
            focus_reads = 0  # 切到窗口后的头两次读（马上一次、补读一次）还剩几次
            while not self._stop.is_set():
                self._sleep_until(time.monotonic() + POLL)
                if not self.uia_on:  # 再打开时从头读
                    last_fg, tracker, self._uia_cover = None, uia_mod.Tracker(), None
                    if shown[1]:  # 不再读了，就不知道它们还在不在
                        shown = (shown[0], [])
                        self.emit(ControlsEvent(app=shown[0], controls=[]))
                    continue
                item = self._latest
                if item is None:
                    continue
                fg = self.win.foreground_hwnd()
                w = next((w for w in item.windows if w.hwnd == fg), None)
                with self._uia_lock:
                    boxes, self._uia_boxes = self._uia_boxes, []
                if fg != last_fg:
                    self._uia_cover = None
                    if w is None:  # 窗口列表还没刷新到这个窗口：下一轮再看
                        continue
                    last_fg, changed, last_read, focus_reads = fg, True, -1e9, 2
                elif w is not None and not changed:
                    l, t, r, b = w.rect
                    changed = any(bl < r and br > l and bt < b and bb > t for bl, bt, br, bb in boxes)
                if w is None or w.minimized or not self.sel.keeps(w.app):
                    self._uia_cover = None
                    changed = False
                    continue
                now = time.monotonic()
                if not changed or now - last_read < uia_mod.REREAD_S:
                    continue
                changed, last_read = False, now
                wall = time.time()
                nodes, limited = reader.read(fg, selection.visible_parts(item.windows, fg))
                nodes = mask_nodes(nodes)  # 整个窗口一起看：说明没变、只有验证码变了时也认得出
                self.uia_time.add(time.monotonic() - now)
                if limited:
                    self.uia_limits += 1
                after_focus = focus_reads > 0
                if focus_reads == 2:  # 刚切到这个窗口：过一会儿再补读一次（不管画面变没变）
                    changed, last_read = True, now - uia_mod.REREAD_S + uia_mod.FOLLOW_UP_S
                focus_reads = max(focus_reads - 1, 0)
                new = tracker.diff(fg, nodes)
                switches = [{"name": n.name, "state": n.state} for n in nodes if n.role in uia_mod.SWITCH_ROLES and n.name and n.state]
                if limited and shown[0] == w.app:  # 没读全：没读到的不等于不在了
                    read = {s["name"] for s in switches}
                    switches = [s for s in shown[1] if s["name"] not in read] + switches
                if reader.s.replace_ocr:
                    # 碰到上限时没读全：剩下的部分还要靠 OCR，不能跳过。
                    # 画面变了、UIA 却没读到任何变化（Chrome 滚动时就会这样）：说明 UIA 跟不上，也交回给 OCR
                    enough = (not limited and uia_mod.text_chars(nodes) >= uia_mod.ENOUGH_CHARS
                              and (after_focus or bool(new)))
                    self._uia_cover = fg if enough else None
                if self._stop.is_set():
                    return
                spec = self.tagger.find(w.app, w.title) if self.tagger else None
                names = tags_mod.tag(spec, w.rect, [tags_mod.Item(n.value or n.name, n.rect, n.role) for n in new],
                                     self.playing.now(fg, now)) if spec else [None] * len(new)
                for n, name in zip(new, names):
                    l, t, r, b = n.rect
                    cx, cy = (l + r) // 2, (t + b) // 2
                    num, scr = find_screen(screens, cx, cy)
                    self.emit(UiaEvent(
                        frame=item.frame, ts=wall, app=w.app, role=n.role, name=n.name, value=n.value, state=n.state,
                        bbox=[l, t, r - l, b - t], screen=num, tag=name,
                        region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
                    ))
                if (w.app, switches) != shown and (switches or shown[1]):
                    self.emit(ControlsEvent(frame=item.frame, ts=wall, app=w.app, controls=switches))
                shown = (w.app, switches)
