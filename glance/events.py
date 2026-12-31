"""结构化事件：主循环产出的每一样东西都是一个事件。

格式说明见 docs/events.md（schema 1，从 v0.3 起正式：只加不改）。
每个事件都能用 to_dict() 变成普通的 dict，方便打印、写 JSON、交给插件。
消费方必须忽略不认识的字段和事件类型。
"""

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, ClassVar

from .i18n import tr
from .mask import mask_event

SCHEMA = 1  # 事件格式的主版本号；只有不兼容的改动才会加 1

# 九宫格标签：[行][列]
REGIONS = [
    ["top_left", "top", "top_right"],
    ["left", "center", "right"],
    ["bottom_left", "bottom", "bottom_right"],
]


# 事件的重要程度（v0.4 新增）。现在主程序发的事件都是 normal，stats、frame_change 是 low
PRIORITIES = ("high", "normal", "low")

# 九宫格标签给人看的中文写法（英文用 top-right 这样的写法）
REGION_ZH = {
    "top_left": "左上", "top": "上方", "top_right": "右上",
    "left": "左侧", "center": "中间", "right": "右侧",
    "bottom_left": "左下", "bottom": "下方", "bottom_right": "右下",
}


def region_label(region: str) -> str:
    """九宫格标签给人看的写法：中文「右上」，英文 top-right。"""
    return tr(REGION_ZH.get(region, region), region.replace("_", "-"))


def region_of(x: int, y: int, width: int, height: int) -> str:
    """屏幕内坐标 (x,y) 落在九宫格的哪一格，如 "top_right"。"""
    col = min(max(x * 3 // width, 0), 2)
    row = min(max(y * 3 // height, 0), 2)
    return REGIONS[row][col]


@dataclass(kw_only=True)
class Event:
    """所有事件共有的字段。type 由子类决定。

    v0.4 起每个事件都带 source、modality、priority；带位置的事件另有 location（见 to_dict），
    icon、focus、window 等还带一句给模型读的人话 text（见各子类的 describe）。
    """

    type: ClassVar[str] = ""
    default_source: ClassVar[str] = "core"  # 主程序发的事件的 source，子类改写，如 "core:ocr"
    default_priority: ClassVar[str] = "normal"
    seq: int = 0  # 单调递增序号，由 Emitter 填
    ts: float = field(default_factory=time.time)  # Unix 时间戳（秒）。和画面有关的事件是截到那一帧的时刻
    frame: int = 0  # 帧编号，同一帧产生的事件相同
    source: str | None = None  # 谁发的：主程序是 "core:…"，插件是插件名。不填用 default_source
    modality: str = "screen"  # 来自哪种感官。现在只有 screen；预留 camera / lidar / radar / audio
    priority: str | None = None  # high / normal / low。不填用 default_priority

    def __post_init__(self) -> None:
        if self.source is None:
            self.source = self.default_source
        if self.priority is None:
            self.priority = self.default_priority
        if hasattr(self, "text") and getattr(self, "text") is None:
            self.text = self.describe()

    def describe(self) -> str | None:
        """一句给模型读的人话（字段 text）。没有就返回 None，不输出 text。"""
        return None

    def to_dict(self) -> dict[str, Any]:
        d = {"schema": SCHEMA, "type": self.type}
        d.update((k, v) for k, v in asdict(self).items() if v is not None)
        # 带位置的事件：再给一份通用的 location，以后摄像头、雷达等用同一种写法（space 预留 "world"）
        if "bbox" in d and "screen" in d:
            d["location"] = {"space": "screen", "screen": d["screen"], "bbox": list(d["bbox"])}
        return d


@dataclass(kw_only=True)
class TextEvent(Event):
    """OCR 读到一行新文字。"""

    type: ClassVar[str] = "text"
    default_source: ClassVar[str] = "core:ocr"
    text: str  # 读到的这行字本身就是给模型读的那句话
    screen: int  # 屏幕编号，1 = 主屏幕
    bbox: list[int]  # [x, y, w, h]，虚拟桌面绝对坐标（物理像素）
    region: str  # 九宫格标签，如 "top_right"（在这块屏幕内算）
    app: str = ""  # 文字所在窗口的程序名，如 "chrome.exe"；查不到为 ""
    confidence: float | None = None  # OCR 置信度 0~1；没有就不输出
    tag: str | None = None  # 内容标签，如 "字幕"（v0.6.5，见 tags.py）；没有或拿不准就不输出
    delay: float | None = None  # 从截到这个地方的新画面，到报出这行字，过了几秒（v0.6.5）
    secret: ClassVar[bool] = False  # 完整模式：这行是验证码、卡号这些，只有数字也要报。只在程序里用，不写进事件
    cut: ClassVar[tuple] = (False, False)  # 左边、右边是不是被变化区域切断了。也只在程序里用
    paint: ClassVar[tuple | None] = None  # 当时的像素，见 repeats.Painted。也只在程序里用


@dataclass(kw_only=True)
class IconEvent(Event):
    """图标包里的图标出现或消失了。"""

    type: ClassVar[str] = "icon"
    default_source: ClassVar[str] = "core:icon"
    name: str  # 图标名（图片文件名，不含 .png）
    pack: str  # 图标包名
    state: str  # "appear" 出现 / "gone" 消失
    bbox: list[int]  # [x, y, w, h]，虚拟桌面绝对坐标（物理像素）
    screen: int
    region: str  # 九宫格标签
    app: str = ""  # 图标所在窗口的程序名
    score: float | None = None  # 相似度 0~1（出现时）
    text: str | None = None  # 不填自动生成，如「右上出现图标 gold_coin」

    def describe(self) -> str:
        where = region_label(self.region)
        if self.state == "appear":
            return tr("{where}出现图标 {name}", "Icon {name} appeared ({where})", where=where, name=self.name)
        return tr("{where}的图标 {name} 消失了", "Icon {name} gone ({where})", where=where, name=self.name)


@dataclass(kw_only=True)
class RuleEvent(Event):
    """规则包里的一条规则状态变了（v0.4）。source 是 "rule:<包名>.<规则名>"。"""

    type: ClassVar[str] = "rule"
    pack: str  # 规则包名
    name: str  # 规则名
    kind: str  # color / gauge / template / ocr / all / any / not
    text: str  # 一句人话，来自规则里写的 text（{value} 换成数值）
    bbox: list[int]  # [x, y, w, h]，虚拟桌面坐标（组合规则是用到的各块合起来的范围）
    screen: int
    region: str
    app: str = ""  # 规则包看的窗口的程序名
    hit: bool | None = None  # 是否成立（color / template / 组合）
    value: float | None = None  # 数值：gauge 是 0~100；color 是颜色占比（%）
    score: float | None = None  # template 的相似度；ocr 是识别置信度
    read_text: str | None = None  # ocr 规则读到的字（没读到是空字符串）


@dataclass(kw_only=True)
class UiaEvent(Event):
    """UIA 读到前台窗口里一个新出现或变了的控件（v0.4，配置 "uia" 开了才有）。"""

    type: ClassVar[str] = "uia"
    default_source: ClassVar[str] = "core:uia"
    app: str  # 窗口的程序名
    role: str  # 控件种类：button、edit、text、list_item、menu_item、hyperlink、document……
    name: str  # 控件名（按钮上的字、文字的内容、输入框的标签）；可能是 ""
    value: str | None = None  # 输入框、文档、下拉框里的内容（可选）
    state: str | None = None  # 开关/勾选框/单选框/按钮的状态，如 "on"、"off"、"selected"、"disabled"（v0.5，可选）
    bbox: list[int]  # [x, y, w, h]，虚拟桌面坐标（物理像素）
    screen: int
    region: str  # 九宫格标签
    text: str | None = None  # 不填自动生成，如「notepad.exe 的按钮：保存」
    tag: str | None = None  # 内容标签（v0.6.5），和 text 事件一样

    def describe(self) -> str:
        from .uia import role_label, state_label

        what = self.name if not self.value else (f"{self.name}: {self.value}" if self.name else self.value)
        if self.state:
            what += tr("（{s}）", " ({s})", s=state_label(self.state))
        return tr("{app} 的{role}：{what}", "{role} in {app}: {what}", app=self.app, role=role_label(self.role), what=what)


@dataclass(kw_only=True)
class FrameChangeEvent(Event):
    """画面上一块区域变了（已经停稳）。只有插件在 PLUGIN["events"] 里写了 "frame_change" 才会生成。

    不带像素：插件要看画面，用 ctx.grab(bbox)。
    """

    type: ClassVar[str] = "frame_change"
    default_source: ClassVar[str] = "core:change"
    default_priority: ClassVar[str] = "low"
    bbox: list[int]  # [x, y, w, h]，虚拟桌面绝对坐标（物理像素）
    screen: int
    region: str  # 九宫格标签
    app: str = ""  # 区域中心所在窗口的程序名


@dataclass(kw_only=True)
class ModelEvent(Event):
    """看图/语言模型给出了回答（builtin:model 发出）。"""

    type: ClassVar[str] = "model"
    default_source: ClassVar[str] = "builtin:model"
    text: str  # 模型的回答
    trigger: str  # 哪条触发规则（规则的 label，没写是「规则1」「规则2」……）
    provider: str  # ollama / openai / anthropic
    model: str
    latency_ms: int  # 这次调用用了多少毫秒（复用上次回答时为 0）
    cost_usd: float  # 这次调用花了多少美元（本地模型、没填单价、复用回答时为 0）
    cached: bool | None = None  # True = 同样的文字/图标刚问过，直接复用了上次的回答
    escalated: bool | None = None  # True = 本地模型没把握，升级问了云端模型（cascade）


@dataclass(kw_only=True)
class SceneEvent(Event):
    """「当前局面」有实质变化（builtin:scene 发出）。"""

    type: ClassVar[str] = "scene"
    default_source: ClassVar[str] = "builtin:scene"
    summary: str  # 一两句话：现在在哪个程序、哪个界面、在做什么
    app: str  # 前台程序名
    changes: str  # 刚刚发生了什么变化；说不出来时为 ""
    model: str
    latency_ms: int


@dataclass(kw_only=True)
class ControlsEvent(Event):
    """前台窗口里现在看得见的开关、勾选框、单选框（v0.7，配置 "uia" 开了才有）。和上次不一样才发；一个都没有了发空的。

    uia 事件只报新出现和变了的控件，不报不见了的：离开那一页以后，靠它知道哪些开关已经不在屏幕上。"""

    type: ClassVar[str] = "controls"
    default_source: ClassVar[str] = "core:uia"
    app: str  # 窗口的程序名
    controls: list[dict]  # [{"name": 名字, "state": 状态}]，状态和 uia 事件一样


@dataclass(kw_only=True)
class LabelEvent(Event):
    """画面的标签换了（builtin:labels 发出，v0.5）。标签是配置里写的，由本地小模型（SigLIP 2）选出最像的一个。"""

    type: ClassVar[str] = "label"
    default_source: ClassVar[str] = "builtin:labels"
    name: str  # 标签名（配置里的 name）
    score: float  # 把握，0~1（所有标签加起来是 1）
    previous: str | None = None  # 上一个标签；刚开始时没有
    app: str  # 前台程序名
    model: str
    latency_ms: int  # 这次看图用了多少毫秒
    text: str | None = None  # 如「画面：游戏菜单（92%）」

    def describe(self) -> str:
        return tr("画面：{n}（{p}%）", "Screen: {n} ({p}%)", n=self.name, p=round(self.score * 100))


@dataclass(kw_only=True)
class ObjectEvent(Event):
    """看到的东西变了（builtin:objects 发出，v0.5）。本地物体检测模型（D-FINE 或 RF-DETR，默认不看人）找出的东西，是模型猜的。"""

    type: ClassVar[str] = "object"
    default_source: ClassVar[str] = "builtin:objects"
    objects: list[dict]  # [{"name", "score" 0~1, "bbox": [x, y, w, h] 虚拟桌面坐标}]，按把握从高到低；空 = 看不到了
    names: str  # 如 "cat ×2, remote"；空 = 什么都看不到
    previous: str | None = None  # 上一次的 names；刚开始时没有
    app: str  # 前台程序名
    screen: int | None = None
    model: str
    latency_ms: int
    # 跟踪到的变化（同名的不到 3 个时才有）：[{"change": appear / move / gone, "id", "name", "bbox", "region"}]，
    # move 另有 direction（如 "right"、"up_left"）、from_region；objects 里对应的东西也带同一个 id
    changes: list[dict] | None = None
    text: str | None = None  # 如「看到：cat ×2, remote」「car 向右移动（左侧 → 中间）」


@dataclass(kw_only=True)
class MotionEvent(Event):
    """视角转了一下、开始/停止走动（builtin:motion 发出，v0.5）。由整幅画面的光流估计，角度是估计值。"""

    type: ClassVar[str] = "motion"
    default_source: ClassVar[str] = "builtin:motion"
    kind: str  # turn（转了一次视角）/ move_start（开始走）/ move_stop（停下）
    app: str  # 前台程序名
    yaw_deg: float | None = None  # turn：左右转了多少度，右为正
    pitch_deg: float | None = None  # turn：上下转了多少度，上为正
    direction: str | None = None  # move_start / move_stop：forward 或 backward
    duration_s: float = 0.0  # turn：转了多久；move_stop：走了多久
    text: str  # 如「视角向左转约 40°」「开始往前走」「停下了（往前走了约 3 秒）」


@dataclass(kw_only=True)
class TrendEvent(Event):
    """同一个地方的数字或进度条一直在升、在降，或者掉得很快（v0.7，见 trend.py）；一小块只变了颜色（v1.0，见 colors.py）。"""

    type: ClassVar[str] = "trend"
    default_source: ClassVar[str] = "core:ocr-trend"  # 进度条是 "core:bars"，变色是 "core:colors"
    what: str  # number / bar / color
    change: str  # rise / fall / drop（掉得很快）/ color（变色）
    start: float | None = None  # 从多少；进度条是填满的百分比；变色没有
    end: float | None = None  # 到多少（发事件时）
    seconds: float | None = None  # 用了几秒；变色没有
    from_color: str | None = None  # 变色：原来的颜色，如 "green"（colors.NAMES）
    to_color: str | None = None
    label: str | None = None  # 数字同一行或紧挨着的字，如 "km/h"；没有就不输出
    bbox: list[int]
    screen: int
    region: str  # 九宫格标签
    app: str = ""
    text: str | None = None  # 不填自动生成，如「右下的数字（旁边写着「km/h」）在升：43 → 120，用了 3.0 秒」

    def describe(self) -> str:
        from .trend import sentence

        return sentence(asdict(self), region_label(self.region))


@dataclass(kw_only=True)
class FocusEvent(Event):
    """前台窗口换了。"""

    type: ClassVar[str] = "focus"
    default_source: ClassVar[str] = "core:focus"
    app: str
    title: str | None = None  # 配置关掉标题、或者是被屏蔽的软件时为 None（不输出）
    screen: int
    retitled: bool | None = None  # v0.5：True = 没换窗口，只是标题变了（如存盘后变成 hello.txt）；换窗口时不输出
    moved: bool | None = None  # True = 没换窗口，只是它被拖到了另一块屏幕（screen 是新的那块）；换窗口时不输出
    closed: str | None = None  # v0.5：上一个前台窗口关掉了（不在窗口列表里了），如 "notepad.exe — hello.txt - 记事本"；没关时不输出
    text: str | None = None  # 不填自动生成，如「切换到 chrome.exe：标题」

    def describe(self) -> str:
        if self.moved:
            return tr("{app} 移到屏幕{n}", "{app} moved to screen {n}", app=self.app, n=self.screen)
        if self.retitled:
            return tr("{app} 的窗口标题变成：{title}", "Window title of {app} is now: {title}", app=self.app, title=self.title or "")
        if self.title:
            text = tr("切换到 {app}：{title}", "Switched to {app}: {title}", app=self.app, title=self.title)
        else:
            text = tr("切换到 {app}", "Switched to {app}", app=self.app)
        if self.closed:
            text = tr("关掉了 {closed}；", "Closed {closed}. ", closed=self.closed) + text
        return text


@dataclass(kw_only=True)
class WindowEvent(Event):
    """白名单模式：选中的窗口出现在某块屏幕上，或被拖到另一块屏幕。"""

    type: ClassVar[str] = "window"
    default_source: ClassVar[str] = "core:window"
    app: str
    title: str
    screen: int
    moved: bool  # False = 第一次看到，True = 从别的屏幕移过来
    text: str | None = None  # 不填自动生成，如「窗口 notepad.exe 移到屏幕2」

    def describe(self) -> str:
        if self.moved:
            return tr("窗口 {app} 移到屏幕{n}", "Window {app} moved to screen {n}", app=self.app, n=self.screen)
        return tr("窗口 {app} 在屏幕{n}", "Window {app} is on screen {n}", app=self.app, n=self.screen)


@dataclass(kw_only=True)
class LifecycleEvent(Event):
    """启动、停止、插件被禁用等。"""

    type: ClassVar[str] = "lifecycle"
    state: str  # "start" / "waiting"（选好的显示器没接上，先不看）/ "stop" / "plugin_disabled" / "model_budget_reached" / "recovered"
    detail: str = ""
    # 只有 start 带：每块屏幕的 {"screen", "left", "top", "width", "height", "scale"}
    screens: list[dict] | None = None
    backend: str | None = None  # 只有 start 带：实际使用的截屏方式，如 "dxgi"
    max_fps: float | None = None  # 只有 start 带：每秒最多截几帧


@dataclass(kw_only=True)
class StatsEvent(Event):
    """每 10 秒一次的性能统计。控制台和文字日志不显示，jsonl 日志里有。"""

    type: ClassVar[str] = "stats"
    default_source: ClassVar[str] = "core:stats"
    default_priority: ClassVar[str] = "low"
    fps: float  # 这段时间平均每秒截了几帧
    dropped_frames: int  # 截到了、但分析线程来不及看就被新帧盖掉的帧数
    dropped_regions: int  # 等待识别的区域太多、被丢掉的区域数
    ocr_queue: int  # 现在还有多少个区域在排队等 OCR
    capture_ms: float  # 平均每帧截屏（含涂黑）用了多少毫秒
    detect_ms: float  # 平均每帧变化检测用了多少毫秒
    ocr_ms: float  # 平均每个区域 OCR 用了多少毫秒（这段时间没做 OCR 为 0）
    backend: str  # 截屏后端
    cpu: float | None = None  # Glance 进程的 CPU 占用，占整台电脑的百分比
    icon_ms: float | None = None  # 平均每个区域找图标的毫秒数（没启用图标包时没有这个字段）
    icon_timeouts: int | None = None  # 找图标超过 20 毫秒、没找完就跳过的区域数（同上）
    rule_ms: float | None = None  # 平均每轮检查规则包用了多少毫秒（没启用规则包时没有这个字段）
    ocr_reused: int | None = None  # 和最近识别过的区域一模一样、直接用了上次结果的区域数（不做整屏 OCR 时没有这个字段）
    ocr_regions: int | None = None  # 一共来了多少个要 OCR 的区域（同上）
    replaced_regions: int | None = None  # 还没识别、同一个地方就有了新画面，被换掉的区域数（同上）
    uia_ms: float | None = None  # 平均每次 UIA 读窗口用了多少毫秒（没开 UIA 时没有这个字段）
    uia_limits: int | None = None  # UIA 读的时候碰到上限（控件太多、太深、太慢）的次数（同上）
    slower: int | None = None  # 电脑忙，现在放慢到几分之一（2 / 4，见 pace.py）；没放慢时没有这个字段
    # 下面这些由 perf.Meter 量（只有 Windows 上有）
    threads: dict | None = None  # 每组线程的 CPU 占用，占整台电脑的百分比；库自己开的线程写线程名或 dll 名
    mem_mb: int | None = None  # 内存
    gpu: float | None = None  # Glance 自己的显卡占用 %；没有显卡计数器时没有下面三个字段
    gpu_total: float | None = None  # 整台电脑的显卡占用 %
    vram_mb: int | None = None  # Glance 自己的显存


class Emitter:
    """把事件交给事件层（eventlayer.py），再编上序号，转成 dict 交给输出（sink）。

    可以传 Event 对象，也可以传已经是 dict 的事件（插件用 ctx.emit 发的就是 dict）。
    所有事件都从这里过，所以验证码、密钥也在这里遮（见 mask.py）：隐私模式下，日志、插件、AI 拿到的都是遮过的。
    序号在事件层之后才编：被去重、防抖拦下的事件不占序号。

    截屏、识别等好几个线程都会发事件。这里加锁，保证序号不重复，
    而且事件按序号顺序交给 sink（插件看到的 seq 一定是递增的）。

    layer：事件层，None = 原样直接发。keep_seq：本来就带 seq 的事件（回放的记录）保留原来的序号。
    """

    def __init__(self, sink: Callable[[dict], None], layer=None, keep_seq: bool = False):
        self._sink = sink
        self.layer = layer
        self._keep_seq = keep_seq
        self._last = 0  # 最近编的序号
        # 可重入：sink 里可能再发事件（比如分发器补发「插件被禁用」）
        self._lock = threading.RLock()

    def __call__(self, event: Event | dict) -> None:
        with self._lock:
            d = mask_event(event if isinstance(event, dict) else event.to_dict())
            self._send(self.layer.push(d) if self.layer is not None else [d])

    def tick(self, now: float | None = None) -> None:
        """让事件层发出到时间的事件（防抖稳定了的、合并好的、digest）。now 不写用现在的时间。"""
        if self.layer is not None:
            with self._lock:
                self._send(self.layer.tick(time.time() if now is None else now))

    def flush(self, now: float | None = None) -> None:
        """退出前：发出事件层里还攒着的合并事件和最后一个 digest。"""
        if self.layer is not None:
            with self._lock:
                self._send(self.layer.flush(time.time() if now is None else now))

    def _send(self, events: list[dict]) -> None:
        for d in events:
            seq = d.get("seq")
            if self._keep_seq and isinstance(seq, int) and seq > 0:
                self._last = max(self._last, seq)
            else:
                self._last += 1
                d["seq"] = self._last
            self._sink(d)
