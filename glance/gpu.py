"""显卡（DirectML）上的模型：一次只跑一个，打开了就一直留着。

认字、认东西、画面标签各有自己的线程和模型，但用的是同一块显卡：
- 两个线程同时在 DirectML 上建模型或跑模型，程序会直接崩溃（不是 Python 错误，拦不住），所以大家共用一把锁；
- 释放一个 DirectML 模型以后，同一个进程里别的模型再跑也会崩溃，先后错开也一样（onnxruntime-directml 1.24.4 上测到）。
  所以打开过的都留到进程结束，再要同一个模型时接着用（open_session 里的 opened），反复开关不会越占越多。
CPU 上的模型不受影响。

配置低的电脑：显卡自己的显存（memory_mb）太少时，不默认在上面跑大模型，见 room。
"""

import ctypes
import sys
import threading

DML = "DmlExecutionProvider"
LOCK = threading.RLock()
OCR_MB = 3500  # 显存有这么多才默认用显卡认字（要占约 2.6 GB）：4 GB 的显卡够，核显不够
OBJECTS_MB = 5500  # 显存有这么多才默认用大的物体模型、复查和认背景（连认字一共到过 3.9 GB）：6 GB 的显卡够
_kept: list = []  # 打开过的 DirectML 模型：留着引用，不让 Python 释放
_works: bool | None = None  # available() 试过的结果；None = 还没试
# 只有一步（y = Relu(x)）的 ONNX 模型，用来试显卡
TINY = (b'\x08\x07:3\n\x0c\n\x01x\x12\x01y"\x04Relu\x12\x01gZ\x0f\n\x01x\x12\n\n\x08\x08\x01\x12\x04\n\x02\x08\x01'
        b'b\x0f\n\x01y\x12\n\n\x08\x08\x01\x12\x04\n\x02\x08\x01B\x04\n\x00\x10\x0b')
opened: dict = {}  # (文件, 选项) -> 已经打开、能用的 DirectML 模型


class Locked:
    """包住一个 onnxruntime 的 session：run() 时拿着锁，别的原样转交。"""

    def __init__(self, session):
        self._session = session

    def run(self, *args, **kw):
        with LOCK:
            return self._session.run(*args, **kw)

    def __getattr__(self, name):
        return getattr(self._session, name)


def guard(session):
    """在显卡（DirectML）上跑的包上锁并留住，CPU 上的原样返回。"""
    if DML not in session.get_providers():
        return session
    _kept.append(session)
    return Locked(session)


def available() -> bool:
    """显卡能不能用：装的是显卡版 onnxruntime（见 gpu.bat），而且真的能在显卡上建模型。每次启动只试一次。"""
    global _works
    try:
        import onnxruntime
    except ImportError:
        return False
    if DML not in onnxruntime.get_available_providers():
        return False
    with LOCK:
        if _works is None:
            _works = _try(onnxruntime)
        return _works


def room(need_mb: int) -> bool:
    """显卡能用，而且自己的显存至少有 need_mb。读不到显存多大时当作够（和以前一样）。"""
    if not available():
        return False
    have = memory_mb()
    return have is None or have >= need_mb


class _Adapter(ctypes.Structure):  # DXGI_ADAPTER_DESC1
    _fields_ = [("name", ctypes.c_uint16 * 128), ("ids", ctypes.c_uint32 * 4), ("video", ctypes.c_size_t), ("system", ctypes.c_size_t),
                ("shared", ctypes.c_size_t), ("luid", ctypes.c_uint32 * 2), ("flags", ctypes.c_uint32)]


_memory: list = []  # memory_mb() 的结果，只查一次


def memory_mb() -> int | None:
    """这台电脑上显存最多的那块显卡，自己有多少 MB 显存（借用内存的不算，所以核显很小）。读不到时是 None。"""
    if not _memory:
        try:
            _memory.append(_read_memory() if sys.platform == "win32" else None)
        except (OSError, AttributeError):
            _memory.append(None)
    return _memory[0]


def _read_memory() -> int | None:
    """问 Windows 的 DXGI（N 卡、A 卡、Intel 都行，不用另外装东西）。"""
    def call(obj, index, *args):  # 调用 COM 对象的第 index 个函数
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *(type(a) if not hasattr(a, "_obj") else ctypes.c_void_p for a in args))(
            table[index])(obj, *args)

    iid = (ctypes.c_ubyte * 16).from_buffer_copy(bytes.fromhex("78ae0a776ff2ba4da829253c83d1b387"))  # IDXGIFactory1
    factory, sizes = ctypes.c_void_p(), []
    if ctypes.WinDLL("dxgi").CreateDXGIFactory1(iid, ctypes.byref(factory)) < 0:
        return None
    try:
        for i in range(16):
            adapter, desc = ctypes.c_void_p(), _Adapter()
            if call(factory, 12, ctypes.c_uint(i), ctypes.byref(adapter)) < 0:  # EnumAdapters1，数完了会返回错误
                break
            if call(adapter, 10, ctypes.byref(desc)) >= 0 and not desc.flags & 2:  # GetDesc1；2 = Windows 自带的软件显卡
                sizes.append(desc.video)
            call(adapter, 2)  # Release
    finally:
        call(factory, 2)
    return max(sizes) >> 20 if sizes else None


def _try(onnxruntime) -> bool:
    """建一个只有一步的小模型。没有显卡、只有 Windows 自带的软件显卡、驱动坏了，都会建不成。"""
    opts = onnxruntime.SessionOptions()
    opts.enable_mem_pattern = False  # DirectML 要求关掉
    opts.log_severity_level = 4
    device = {"performance_preference": "high_performance", "device_filter": "gpu"}
    try:
        session = onnxruntime.InferenceSession(TINY, opts, providers=[(DML, device)], enable_fallback=0)
    except Exception:
        return False
    if DML not in session.get_providers():
        return False
    _kept.append(session)
    return True
