"""再看一眼（builtin:objects 的 second_look，默认关）：认东西的模型说「这是灯」，把那一小块裁出来，问本机的看图模型对不对。

- 只问新出现的：同一个地方的同一样东西问过就记住，不会每次看画面都问。问的时候在自己的线程里，不耽误看画面。
- 模型说不对的，不报。它只负责挡，不负责加：平时因为把握不够而丢掉的，不拿去问
  （录像上试过「它说对就报」，挡掉多少错的，又放进来差不多一样多，比如把带瞄准镜的枪说成相机）。
- 最多等 WAIT 秒，来不及回答就照平时报；模型用不了时，和没开这个功能一样。
- 省显存：有东西要问、而且显存够，才加载；加载后显存紧张（比如开了大型游戏），或一会儿没东西要问，就卸载。
  显存从 NVIDIA 的驱动（nvml.dll）读，是整块显卡剩多少；读不到就不加载。
- 只用本机的 Ollama，画面不出电脑。Ollama 里还没有这个模型时自动下载一次（"download": false 关掉）。人不拿去问（公平原则：不认人）。
"""

import ctypes
import sys
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import providers
from .i18n import tr
from .track import overlap

MODEL = "qwen3.5:2b-q8_0"
MODEL_MB = 2700  # 下载前告诉用户有多大（Ollama 网站上写的）
NUM_CTX = 2048  # 一张小图加一句话够用；越长越占显存
SIDE = 448  # 裁下来的图最长边缩到这么多像素
NEED_MB = 4500  # 剩这么多显存才加载（模型约占 3100，再给别的程序留一些）
LOW_MB = 1000  # 加载后剩得比这还少，就卸载
REST = 60.0  # 因为显存紧张卸载、或者调用失败以后，这么多秒内不再加载
IDLE = 240.0  # 这么久没东西要问，就卸载
CHECK = 2.0  # 隔这么多秒看一次显存
WAIT = 2.0  # 最多等这么多秒的回答
KEEP = 5.0  # 看不到以后，回答还记这么多秒（检测器常常漏看几次）
AGAIN = 15.0  # 说过「不对」的，这么多秒后还在，再问一次（可能走近了，看得更清楚）
TIMEOUT = 20.0


def wanted(options: dict) -> bool:
    """builtin:objects 的选项里开没开 second_look。写成 {"enabled": false, ...} 是关掉但留着别的设置。"""
    value = options.get("second_look")
    return value.get("enabled", True) is not False if isinstance(value, dict) else bool(value)


def download_mb(options: dict) -> int:
    """开了 second_look 的话要下载多少 MB：Ollama 里已经有这个模型，或者换成了自己选的模型时是 0。"""
    value = options.get("second_look")
    value = value if isinstance(value, dict) else {}
    if value.get("model", MODEL) != MODEL or value.get("download", True) is False:
        return 0
    return 0 if MODEL in providers.Ollama(MODEL, value.get("base_url")).have() else MODEL_MB


def question(name: str) -> str:
    return f"This is a crop from a computer screen (a game, video or program). Is the main thing in it a {name}? Answer only yes or no."


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


_nvml = None


def free_vram() -> int | None:
    """显存还剩多少 MB（有几块 NVIDIA 显卡时看最大的那块）。没有 NVIDIA 显卡时是 None。"""
    global _nvml
    try:
        if _nvml is None:
            lib = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
            if lib.nvmlInit_v2():
                return None
            _nvml = lib
        count, cards = ctypes.c_uint(), []
        _nvml.nvmlDeviceGetCount_v2(ctypes.byref(count))
        for i in range(count.value):
            card, memory = ctypes.c_void_p(), _Memory()
            if not _nvml.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(card)) and not _nvml.nvmlDeviceGetMemoryInfo(card, ctypes.byref(memory)):
                cards.append((memory.total, memory.free))
        return int(max(cards)[1] / 2**20) if cards else None
    except (OSError, AttributeError):
        return None


@dataclass
class _Thing:
    name: str
    bbox: list[int]
    since: float  # 第一次看到的时间
    seen: float
    score: float = 0.0
    picture: np.ndarray | None = field(default=None, repr=False)  # 要拿去问的图
    ok: bool | None = None  # 模型说对不对；None = 还没问到
    told: float = 0.0  # 什么时候回答的


class SecondLook:
    def __init__(self, options, post=None, free=free_vram, clock=time.monotonic):
        if options is True:
            options = {}
        if not isinstance(options, dict):
            raise ValueError(tr("builtin:objects 的 second_look 要写成 true 或 {...}", "second_look of builtin:objects must be true or {...}"))
        extra = {"post": post} if post is not None else {}
        self.provider = providers.Ollama(str(options.get("model") or MODEL), options.get("base_url"), max_tokens=16, num_ctx=NUM_CTX, temperature=0, **extra)
        if not self.provider.local:
            raise ValueError(tr("second_look 只能用本机的模型", "second_look only works with a model on this PC"))
        self.need = float(options.get("need_mb", NEED_MB))
        self.low = float(options.get("low_mb", LOW_MB))
        self.download = bool(options.get("download", True))
        self.free, self.clock = free, clock
        self.things: list[_Thing] = []
        self.loaded = False
        self.rest_until = self.used_at = self.checked_at = float("-inf")
        self.cleared = False  # 有没有清过上次留下的模型
        self.noted = ""  # 上次说过的不加载的原因：同一个原因不重复说
        self.asked = self.dropped = 0
        self._lock = threading.Lock()
        self._wake = threading.Event()

    # ---- 看画面的线程 ----

    def filter(self, img: np.ndarray, objects: list[dict], crop) -> list[dict]:
        """认出的东西 -> 该报的。crop(img, bbox) 裁一块。"""
        now, out, taken = self.clock(), [], []
        with self._lock:
            self.things = [t for t in self.things if now - t.seen <= KEEP]
            for o in objects:
                if o["name"] == "person":
                    out.append(o)
                    continue
                same = [t for t in self.things if t.name == o["name"] and not any(t is k for k in taken)]
                thing = max(same, key=lambda t: overlap(t.bbox, o["bbox"]), default=None)
                if thing is None or overlap(thing.bbox, o["bbox"]) < 0.3:
                    thing = _Thing(o["name"], o["bbox"], now, now)
                    self.things.append(thing)
                taken.append(thing)
                thing.bbox, thing.seen, thing.score = list(o["bbox"]), now, o["score"]
                if thing.ok is None or (thing.ok is False and now - thing.told >= AGAIN):
                    thing.picture = crop(img, o["bbox"]).copy()
                if self._passes(thing, now):
                    out.append(o)
            waiting = any(t.picture is not None for t in self.things)
        if waiting:
            self._wake.set()
        return out

    def _passes(self, thing: _Thing, now: float) -> bool:
        if thing.ok is not None:
            return thing.ok
        if any(t.ok and t.name == thing.name for t in self.things):  # 刚确认过有这样东西：镜头一转位置就变了，不用从头等
            return True
        return not self.loaded or now - thing.since >= WAIT

    # ---- 自己的线程 ----

    def run(self, log, stop: threading.Event) -> None:
        try:
            while not stop.is_set():
                self._wake.wait(CHECK)
                self._wake.clear()
                try:
                    while not stop.is_set() and self.step(log):
                        pass
                except Exception as e:  # 当作这次没问成，过一会儿再加载
                    log.warning(tr("再看一眼：出错了，过一会儿再试：%s", "Second look: error, trying again later: %s"), e)
                    self.rest_until = self.clock() + REST
        finally:
            self._unload()

    def wake(self) -> None:
        self._wake.set()

    def step(self, log) -> bool:
        """看显存，该加载就加载、该卸载就卸载，然后最多问一个。问了返回 True。"""
        now = self.clock()
        with self._lock:
            waiting = [t for t in self.things if t.picture is not None and now - t.seen <= KEEP]
            thing = max(waiting, key=lambda t: (t.ok is None, t.score), default=None)
        if self.loaded:
            if now - self.checked_at >= CHECK:
                self.checked_at, free = now, self.free()
                if free is None or free < self.low:
                    self._unload()
                    self.rest_until = now + REST
                    log.info(tr("再看一眼：显存紧张，先退出，把显存让给别的程序", "Second look: GPU memory is tight, stepping aside for other programs"))
                    return False
            if thing is None:
                if now - self.used_at >= IDLE:
                    self._unload()
                return False
        elif thing is None or now < self.rest_until or not self._load(log):
            return False
        with self._lock:
            picture, thing.picture = thing.picture, None
        try:
            says = self.provider.chat(question(thing.name), _png(picture), TIMEOUT).text.lower()
        except providers.ProviderError as e:
            self._failed(log, e)
            return False
        self.asked += 1
        self.used_at = self.clock()
        if not says.startswith(("yes", "no")):  # 没按要求回答：当作没问过，按平时的规矩来
            return True
        with self._lock:
            thing.ok, thing.told = says.startswith("yes"), self.used_at
        self.dropped += not thing.ok
        return True

    def _load(self, log) -> bool:
        free, now = self.free(), self.clock()
        if free is not None and free < self.need and not self.cleared:
            self.cleared = True  # 上次被强行关掉时，模型还占着显存，自己挡住自己：先卸掉，过一会儿再看
            try:
                self.provider.unload()
                self.rest_until = now + CHECK
                return False
            except providers.ProviderError:
                pass
        if free is None or free < self.need:
            self.rest_until = now + REST
            self._note(log, tr("再看一眼：读不到显存还剩多少，不加载模型", "Second look: can't read free GPU memory, so the model is not loaded") if free is None else
                       tr("再看一眼：显存不够，先不加载模型，照平时认东西", "Second look: not enough free GPU memory, going on without it"))
            return False
        try:
            try:
                self.provider.warm_up()
            except providers.ProviderError as e:
                if not self.download or "not found" not in str(e).lower():
                    raise
                self.download = False  # 只试一次
                log.info(tr("再看一眼：第一次用，正在下载 %s", "Second look: first use, downloading %s"), self.provider.model)
                self.provider.pull()
                self.provider.warm_up()
        except providers.ProviderError as e:
            self._failed(log, e)
            return False
        self.loaded, self.noted = True, ""
        self.checked_at, self.used_at = float("-inf"), self.clock()
        log.info(tr("再看一眼：%s 已加载（%.0f 秒），只在本机处理", "Second look: %s loaded (%.0f s), processed on this computer only"),
                 self.provider.model, self.used_at - now)
        return True

    def _failed(self, log, error) -> None:
        self.loaded = False
        self.rest_until = self.clock() + REST
        self._note(log, tr("再看一眼用不了，照平时认东西：{e}", "Second look unavailable, going on without it: {e}", e=error))

    def _note(self, log, text: str) -> None:
        if text != self.noted:
            self.noted = text
            log.warning(text)

    def _unload(self) -> None:
        if not self.loaded:
            return
        self.loaded = False
        try:
            self.provider.unload()
        except providers.ProviderError:  # Ollama 已经关了：显存也就放掉了
            pass


def _png(picture: np.ndarray) -> bytes:
    h, w = picture.shape[:2]
    if max(h, w) > SIDE:
        scale = SIDE / max(h, w)
        picture = cv2.resize(picture, (max(round(w * scale), 1), max(round(h * scale), 1)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".png", picture)[1].tobytes()
