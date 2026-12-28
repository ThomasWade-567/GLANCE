"""显卡（DirectML）上的模型：一次只跑一个，打开了就一直留着。

认字、认东西、画面标签各有自己的线程和模型，但用的是同一块显卡：
- 两个线程同时在 DirectML 上建模型或跑模型，程序会直接崩溃（不是 Python 错误，拦不住），所以大家共用一把锁；
- 释放一个 DirectML 模型以后，同一个进程里别的模型再跑也会崩溃，先后错开也一样（onnxruntime-directml 1.24.4 上测到）。
  所以打开过的都留到进程结束，再要同一个模型时接着用（open_session 里的 opened），反复开关不会越占越多。
CPU 上的模型不受影响。
"""

import threading

DML = "DmlExecutionProvider"
LOCK = threading.RLock()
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
