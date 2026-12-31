"""硬盘上的记录：自动清理旧日志，和界面里的「清空记录」。

日志文件夹里有什么：
- glance-*.log / glance-*.jsonl：识别到的文字（builtin:logfile）；配置里自己起的文件名也算
- memory.db：长期记忆（builtin:memory），它自己按 days / max_mb 清理，见 memory.py
- watches.json：AI 交代盯着的事（见 watch.py），重启后接着盯用；它自己清理
- perf-*.jsonl：性能数字，没有屏幕内容
- crashes.log：图形界面记下的，看屏幕的进程什么时候意外停下、当时的最后几行提示（见 gui.Engine）
- model-usage.jsonl：调用模型的次数和花费，没有屏幕内容。每天的花费上限靠它算，所以从不删
- glance-mcp.json、glance-ask.json：正在运行的 Glance 的端口，自己会删

自动清理只看配置里的 "logs"：

    "logs": {"days": 90, "max_mb": 1000}

没写 days 或者写 0 = 一直保留，什么都不删（以前就是这样）。全新安装时界面和选择窗口会写上 90 天，见 first_setup。
只删名字是 Glance 自己起的日志，别的文件不碰。
"""

import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .i18n import tr
from .memory import DB_FILE
from .model_plugin import USAGE_FILE
from .watch import FILE as WATCH_FILE

NEW_DAYS = 90  # 全新安装时写进配置的保留天数
MAX_MB = 1000.0
CLEAN_S = 3600.0
DELETING = ".deleting"  # 正在删的文件先改成这个名字；删到一半断电，下次接着删
CRASHES = "crashes.log"
OURS = re.compile(r"(glance|perf)-\d{8}-\d{6}\.(log|jsonl)|crashes\.log")
MEMORY = (DB_FILE, DB_FILE + "-journal", DB_FILE + "-wal", DB_FILE + "-shm")
WATCHES = (WATCH_FILE, WATCH_FILE + ".part")
KEPT = (USAGE_FILE, "glance-mcp.json", "glance-ask.json")


@dataclass
class Settings:
    days: float = 0.0  # 0 = 一直保留
    max_mb: float = MAX_MB


def settings(config: dict) -> Settings:
    raw = config.get("logs") or {}
    if not isinstance(raw, dict):
        raise ValueError(tr('glance-config.json 里的 logs 要写成 {{"days": 90}} 这样，现在是 {v!r}',
                            'logs in glance-config.json must look like {{"days": 90}}, not {v!r}', v=raw))
    out = Settings(raw.get("days") or 0, raw.get("max_mb", MAX_MB))
    for name, value, low in (("days", out.days, 0), ("max_mb", out.max_mb, 1)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not low <= value < float("inf"):
            raise ValueError(tr("glance-config.json 里 logs 的 {k} 必须是不小于 {n} 的数，现在是 {v!r}",
                                "{k} of logs in glance-config.json must be a number of {n} or more, not {v!r}", k=name, n=low, v=value))
    return out


def first_setup(before: dict, after: dict, log_dir: Path = Path("logs")) -> None:
    """第一次保存选择、而且还没有任何日志，才是全新安装：写上默认的保留天数。老用户升级后照旧一直保留。"""
    if "mode" not in before and "mode" in after and not files(log_dir):
        after.setdefault("logs", {"days": NEW_DAYS})


def files(log_dir: Path) -> list[Path]:
    """Glance 自己起名的日志，包括上次没删完的。旧的在前。"""
    found = [p for p in _entries(log_dir) if p.name.endswith(DELETING) and p.name.removesuffix(DELETING) not in (*MEMORY, *WATCHES) or OURS.fullmatch(p.name)]
    return sorted(found, key=lambda p: (_stat(p)[1], p.name))


def _entries(folder: Path) -> list[Path]:
    try:
        return [p for p in folder.iterdir() if p.is_file() and not p.is_symlink()]
    except OSError:  # 还没有这个文件夹
        return []


def _stat(path: Path) -> tuple[int, float]:
    try:
        s = path.stat()
        return s.st_size, s.st_mtime
    except OSError:
        return 0, 0.0


def named(config: dict, log_dir: Path) -> tuple[list[Path], list[Path]]:
    """配置里自己起了文件名的日志：（在日志文件夹里的，在别处的）。别处的不敢替人删，只告诉他。"""
    inside, outside = [], []
    for p in config.get("plugins") or []:
        if not isinstance(p, dict) or p.get("name") != "builtin:logfile":
            continue
        name = (p.get("options") or {}).get("path")
        path = log_dir / name if isinstance(name, str) and name else None
        if path is None or not path.is_file() or path.name in (*MEMORY, *WATCHES, *KEPT):
            continue
        where = inside if path.resolve().is_relative_to(log_dir.resolve()) else outside
        if path not in where:
            where.append(path)
    return inside, outside


def erase(path: Path) -> bool:
    """先改名，再用 0 盖掉内容，最后删。别的程序正开着它时，Windows 不让改名，那就原样留着，返回 False。"""
    try:
        gone = path if path.name.endswith(DELETING) else path.with_name(path.name + DELETING)
        if gone != path:
            os.replace(path, gone)
        with open(gone, "r+b") as f:
            left = os.fstat(f.fileno()).st_size
            while left > 0:
                left -= f.write(bytes(min(left, 1 << 20)))
            f.flush()
            os.fsync(f.fileno())
        gone.unlink()
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False


def expired(log_dir: Path, s: Settings, now: float, keep=()) -> list[Path]:
    """按现在的设置该删的日志。keep：正在写的，不删。"""
    if not s.days:
        return []
    keep = {p.resolve() for p in keep}
    old, rest = [], []
    for p in files(log_dir):
        if p.resolve() in keep:
            continue
        late = p.name.endswith(DELETING) or _stat(p)[1] < now - s.days * 86400
        (old if late else rest).append(p)
    size = sum(_stat(p)[0] for p in (*rest, *keep))
    while rest and size > s.max_mb * 2**20:
        size -= _stat(rest[0])[0]
        old.append(rest.pop(0))
    return old


def clean(log_dir: Path, s: Settings, now: float | None = None, keep=()) -> int:
    """删掉过期的日志，返回删了几个。"""
    return sum(erase(p) for p in expired(log_dir, s, time.time() if now is None else now, keep))


def clean_in_background(log_dir: Path, s: Settings, active) -> None:
    """启动时清一次，之后每小时一次。active()：正在写的文件。"""
    def loop():
        while True:
            clean(log_dir, s, keep=active())
            time.sleep(CLEAN_S)

    if s.days:
        threading.Thread(target=loop, name="log-cleanup", daemon=True).start()


# ---- 清空记录 ----

def _all(config: dict, log_dir: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """（日志，长期记忆，盯着的事）"""
    logs = files(log_dir)
    logs += [p for p in named(config, log_dir)[0] if p not in logs]

    def those(names):
        return [p for p in _entries(log_dir) if p.name.removesuffix(DELETING) in names]

    return logs, those(MEMORY), those(WATCHES)


def survey(config: dict, log_dir: Path) -> dict:
    """现在存了什么：个数、大小，和清空时不会动的文件。"""
    logs, memory, watches = _all(config, log_dir)
    known = {p.resolve() for p in (*logs, *memory, *watches)}
    return {"logs": len(logs), "log_bytes": sum(_stat(p)[0] for p in logs),
            "memory": bool(memory), "memory_bytes": sum(_stat(p)[0] for p in memory), "watches": bool(watches),
            "others": [p.name for p in _entries(log_dir) if p.name not in KEPT and p.resolve() not in known],
            "outside": [str(p) for p in named(config, log_dir)[1]]}


def clear(config: dict, log_dir: Path) -> dict:
    """删掉全部日志、长期记忆和 AI 交代盯着的事。调用前看屏幕的进程要先停下。返回删了几个、哪些没删掉。"""
    logs, memory, watches = _all(config, log_dir)
    failed = [p.name for p in (*logs, *memory, *watches) if not erase(p)]

    def gone(paths):
        return bool(paths) and not any(p.name in failed for p in paths)

    return {"logs": sum(p.name not in failed for p in logs), "memory": gone(memory), "watches": gone(watches), "failed": failed}
