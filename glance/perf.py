"""Glance 自己用了多少电脑：CPU（分线程）、内存、显卡、显存。

运行时每 10 秒量一次，写进 stats 事件和 <日志文件夹>/perf-年月日-时分秒.jsonl；`glance perf` 把它汇总成一张表。
数字都来自 Windows 自己的计数器（和任务管理器一样），只看占用，不看别的程序的内容。
"""

import collections
import ctypes
import json
import os
import re
import statistics
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

from .i18n import tr

PREFIX = "perf-"
TOP_THREADS = 10  # 只记最忙的这么多组线程


class _GpuCounters:
    """Windows 性能计数器里的显卡占用（PDH）。显卡驱动不支持时创建会出错。"""

    ENGINE = r"\GPU Engine(*)\Utilization Percentage"
    MEMORY = r"\GPU Process Memory(*)\Dedicated Usage"
    PDH_FMT_DOUBLE = 0x200
    PDH_FMT_NOCAP100 = 0x8000
    PDH_MORE_DATA = 0x800007D2

    class _Value(ctypes.Structure):
        _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_double)]

    class _Item(ctypes.Structure):
        pass

    _Item._fields_ = [("name", wintypes.LPWSTR), ("v", _Value)]

    def __init__(self, paths=(ENGINE, MEMORY)):
        self._pdh = ctypes.WinDLL("pdh")
        self._query = ctypes.c_void_p()
        self._check(self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._query)))
        self._counters = []
        for path in paths:
            c = ctypes.c_void_p()
            self._check(self._pdh.PdhAddEnglishCounterW(self._query, path, None, ctypes.byref(c)))
            self._counters.append(c)
        self._pdh.PdhCollectQueryData(self._query)  # 占用率要两次采样才算得出来

    @staticmethod
    def _check(status: int) -> None:
        if status:
            raise OSError(f"PDH 0x{status & 0xFFFFFFFF:08x}")

    def _array(self, counter) -> list[tuple[str, float]]:
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        fmt = self.PDH_FMT_DOUBLE | self.PDH_FMT_NOCAP100
        status = self._pdh.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size), ctypes.byref(count), None)
        if status & 0xFFFFFFFF != self.PDH_MORE_DATA:
            return []
        buf = ctypes.create_string_buffer(size.value)
        if self._pdh.PdhGetFormattedCounterArrayW(counter, fmt, ctypes.byref(size), ctypes.byref(count), buf):
            return []
        items = ctypes.cast(buf, ctypes.POINTER(self._Item))
        return [(items[i].name, items[i].v.value) for i in range(count.value) if items[i].v.status <= 1]

    def others(self, pid: int) -> tuple[float, float]:
        """(别的程序, Glance 自己) 各用了显卡的百分之几。"""
        self._check(self._pdh.PdhCollectQueryData(self._query))
        return others_gpu(self._array(self._counters[0]), pid)

    def sample(self, pid: int) -> dict:
        self._check(self._pdh.PdhCollectQueryData(self._query))
        return summarize_gpu(self._array(self._counters[0]), self._array(self._counters[1]), pid)


def summarize_gpu(engines: list[tuple[str, float]], memory: list[tuple[str, float]], pid: int) -> dict:
    """计数器的名字像 pid_123_luid_..._eng_0_engtype_3d。占用按「引擎」算，取最忙的那个（和任务管理器一样）。"""
    own, total = collections.Counter(), collections.Counter()
    mine = f"pid_{pid}_"
    for name, value in engines:
        engine = name.partition("_luid_")[2]
        total[engine] += value
        if name.startswith(mine):
            own[engine] += value
    return {"gpu": round(max(own.values(), default=0.0), 1),
            "gpu_total": round(min(max(total.values(), default=0.0), 100.0), 1),
            "vram_mb": round(sum(v for n, v in memory if n.startswith(mine)) / 2**20)}


def others_gpu(engines: list[tuple[str, float]], pid: int) -> tuple[float, float]:
    """(别的程序, Glance 自己) 各用了显卡的百分之几：各取最忙的那个引擎。只看画图和计算的，视频解码、拷贝再忙也不耽误谁。

    引擎的名字由显卡驱动定：3D、Compute_0、Cuda、Graphics_1（有的 NVIDIA 驱动把 DirectML 算在这里）、High Priority 3D（AMD）。"""
    others, own, mine = collections.Counter(), collections.Counter(), f"pid_{pid}_"
    for name, value in engines:
        engine = name.partition("_luid_")[2]
        if re.search(r"engtype_.*(3d|compute|cuda|graphics)", engine, re.IGNORECASE):
            (own if name.startswith(mine) else others)[engine] += value
    return min(max(others.values(), default=0.0), 100.0), min(max(own.values(), default=0.0), 100.0)


class Others:
    """别的程序现在让电脑多忙（见 pace.py）。不是 Windows 时 sample() 返回 None。"""

    def __init__(self):
        self._gpu, self._last = None, None
        if sys.platform != "win32":
            return
        self._k = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k.GetSystemTimes.argtypes = [ctypes.c_void_p] * 3
        try:
            self._gpu = _GpuCounters((_GpuCounters.ENGINE,))
        except OSError:  # 没有显卡计数器：只看处理器
            pass
        self._last = self._times()

    def _times(self) -> tuple[float, float, float]:
        """整台电脑到现在 (一共, 闲着, Glance 自己) 的处理器秒数。"""
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))  # 单位 100 纳秒；kernel 里包含闲着的
        self._k.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return (kernel.value + user.value) / 1e7, idle.value / 1e7, time.process_time()

    def sample(self) -> list[tuple[float, float]] | None:
        """从上一次到现在，处理器和显卡（量得到的话）各一对：(别的程序, Glance 自己) 用了百分之几。"""
        if self._last is None:
            return None
        now, last = self._times(), self._last
        self._last = now
        total, idle, own = (a - b for a, b in zip(now, last))
        loads = [(max(total - idle - own, 0.0) / total * 100, own / total * 100)] if total > 0 else []
        try:
            return loads + ([self._gpu.others(os.getpid())] if self._gpu else [])
        except OSError:
            return loads


class _MemoryCounters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]


class _ThreadEntry(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("tid", wintypes.DWORD), ("pid", wintypes.DWORD),
                ("base", wintypes.LONG), ("delta", wintypes.LONG), ("flags", wintypes.DWORD)]


class Meter:
    """量 Glance 自己的占用。不是 Windows 时 sample() 返回空的。"""

    def __init__(self):
        self._gpu = None
        self._last: dict[int, float] = {}
        self._at = time.monotonic()
        if sys.platform != "win32":
            return
        self._k = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k.OpenThread.restype = self._k.CreateToolhelp32Snapshot.restype = self._k.GetCurrentProcess.restype = ctypes.c_void_p
        self._k.CloseHandle.argtypes = [ctypes.c_void_p]
        self._k.Thread32First.argtypes = self._k.Thread32Next.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._k.GetThreadTimes.argtypes = [ctypes.c_void_p] * 5
        self._k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
        self._k.LocalFree.argtypes = [ctypes.c_void_p]
        self._names: dict[int, str] = {}  # 库自己开的线程：编号 -> 名字
        try:
            self._gpu = _GpuCounters()
        except OSError:  # 没有显卡计数器：只量 CPU 和内存
            pass
        self._at, self._last = time.monotonic(), self._thread_times()  # 建计数器要一点时间，不算在里面

    def _library(self, tid: int) -> str:
        """库自己开的线程叫什么：有名字用名字（onnxruntime 的是 session-2-intra-op-0，去掉编号），没有就用它所在的 dll。"""
        name = ""
        h = self._k.OpenThread(0x40 | 0x800, False, tid)  # 0x40 = 查线程从哪里开始运行
        if h:
            text, start, path = ctypes.c_wchar_p(), ctypes.c_void_p(), ctypes.create_unicode_buffer(300)
            h = ctypes.c_void_p(h)
            try:
                if self._k.GetThreadDescription(h, ctypes.byref(text)) >= 0:
                    name = re.sub(r"-\d+", "", text.value or "")
                    self._k.LocalFree(ctypes.cast(text, ctypes.c_void_p))
            except AttributeError:  # 老版本 Windows 没有
                pass
            if not name:
                ctypes.WinDLL("ntdll").NtQueryInformationThread(h, 9, ctypes.byref(start), ctypes.sizeof(start), None)  # 9 = 起始地址
                process = ctypes.c_void_p(self._k.GetCurrentProcess())
                if start.value and self._k.K32GetMappedFileNameW(process, start, path, len(path)):
                    name = path.value.rsplit("\\", 1)[-1]
            self._k.CloseHandle(h)
        return name or "native"

    def _thread_times(self) -> dict[int, float]:
        """每个线程到现在用了多少秒 CPU。"""
        snap, pid, out = self._k.CreateToolhelp32Snapshot(4, 0), os.getpid(), {}  # 4 = 列出线程
        entry = _ThreadEntry(size=ctypes.sizeof(_ThreadEntry))
        times = [ctypes.c_ulonglong() for _ in range(4)]  # 创建、退出、内核、用户，单位 100 纳秒
        ok = self._k.Thread32First(snap, ctypes.byref(entry))
        while ok:
            if entry.pid == pid:
                h = self._k.OpenThread(0x800, False, entry.tid)  # 0x800 = 只查有限的信息
                if h:
                    if self._k.GetThreadTimes(h, *(ctypes.byref(t) for t in times)):
                        out[entry.tid] = (times[2].value + times[3].value) / 1e7
                    self._k.CloseHandle(h)
            ok = self._k.Thread32Next(snap, ctypes.byref(entry))
        self._k.CloseHandle(snap)
        return out

    def sample(self) -> dict:
        """从上一次到现在的占用。threads：每组线程占整台电脑 CPU 的百分比，最忙的在前。"""
        if sys.platform != "win32":
            return {}
        now, times = time.monotonic(), self._thread_times()
        span = max(now - self._at, 1e-9) * (os.cpu_count() or 1) / 100
        names = {t.native_id: t.name for t in threading.enumerate()}
        used = collections.Counter()
        self._names = {tid: n for tid, n in self._names.items() if tid in times}
        for tid, t in times.items():
            spent = (t - self._last.get(tid, 0.0)) / span
            if tid not in names and spent > 0 and tid not in self._names:
                self._names[tid] = self._library(tid)
            used[names.get(tid) or self._names.get(tid, "native")] += spent
        self._last, self._at = times, now
        mem = _MemoryCounters(cb=ctypes.sizeof(_MemoryCounters))
        self._k.K32GetProcessMemoryInfo(self._k.GetCurrentProcess(), ctypes.byref(mem), mem.cb)
        out = {"threads": {n: round(v, 1) for n, v in used.most_common(TOP_THREADS) if v >= 0.05}, "mem_mb": round(mem.ws / 2**20)}
        if self._gpu is not None:
            try:
                out.update(self._gpu.sample(os.getpid()))
            except OSError:
                pass
        return out


def report(rows: list[dict]) -> str:
    """把 perf 记录汇总成给人看的几行字。"""
    lines = [tr("共 {n} 条记录，约 {m:.0f} 分钟", "{n} records, about {m:.0f} min", n=len(rows), m=(rows[-1]["ts"] - rows[0]["ts"]) / 60),
             tr("{x:<22}{a:>8}{b:>8}", "{x:<22}{a:>8}{b:>8}", x="", a=tr("一般", "typical"), b=tr("最高", "max"))]
    for key, label in (("cpu", tr("CPU %（整台电脑）", "CPU % (whole PC)")), ("gpu", tr("显卡 %（Glance）", "GPU % (Glance)")),
                       ("gpu_total", tr("显卡 %（整台电脑）", "GPU % (whole PC)")), ("vram_mb", tr("显存 MB", "GPU memory MB")),
                       ("mem_mb", tr("内存 MB", "memory MB")), ("fps", tr("截屏 帧/秒", "captures/s")),
                       ("capture_ms", tr("每次截屏 毫秒", "capture ms")), ("ocr_queue", tr("OCR 排队", "OCR queue"))):
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            lines.append(f"{label:<22}{statistics.median(values):>8.1f}{max(values):>8.1f}")
    names = {n for r in rows for n in r.get("threads") or {}}
    if names:
        lines.append(tr("CPU 花在哪些线程（平均 %）：", "CPU by thread (average %):"))
        mean = {n: sum((r.get("threads") or {}).get(n, 0) for r in rows) / len(rows) for n in names}
        lines += [f"  {n:<20}{v:>6.1f}" for n, v in sorted(mean.items(), key=lambda kv: -kv[1]) if v >= 0.05]
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    """glance perf [文件]：不写文件时看 logs 里最新的一个。"""
    files = [Path(argv[0])] if argv else sorted(Path("logs").glob(PREFIX + "*.jsonl"))[-1:]
    rows = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()] if files and files[0].is_file() else []
    if not rows:
        print(tr("没有性能记录。先运行 Glance 10 秒以上。", "No performance records yet. Run Glance for more than 10 seconds first."))
        return 1
    print(files[0])
    print(report(rows))
    return 0
