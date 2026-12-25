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
    """装的是不是显卡版 onnxruntime（见 gpu.bat）。"""
    try:
        import onnxruntime
    except ImportError:
        return False
    return DML in onnxruntime.get_available_providers()
