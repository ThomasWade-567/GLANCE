"""性能记录的测试：显卡计数器的算法用假数据；真的 Meter 在哪个系统上都要能跑。

运行：python -m tests.test_perf
"""

import json
import os
import tempfile
import time
from pathlib import Path

from glance import perf


def test_summarize_gpu():
    eng = "luid_0x0_0x1_phys_0_eng_{n}_engtype_{t}"
    engines = [(f"pid_7_{eng.format(n=0, t='3d')}", 4.0), (f"pid_7_{eng.format(n=5, t='copy')}", 1.0),
               (f"pid_77_{eng.format(n=0, t='3d')}", 80.0)]
    memory = [("pid_7_luid_0x0_0x1_phys_0", 300 * 2**20), ("pid_77_luid_0x0_0x1_phys_0", 2**30)]
    # 同一个引擎上各程序相加，不同引擎取最忙的；pid_77 不能算到 pid_7 头上
    assert perf.summarize_gpu(engines, memory, 7) == {"gpu": 4.0, "gpu_total": 84.0, "vram_mb": 300}
    assert perf.summarize_gpu([], [], 7) == {"gpu": 0.0, "gpu_total": 0.0, "vram_mb": 0}


def test_meter_counts_busy_thread():
    meter = perf.Meter()
    end = time.monotonic() + 0.4
    while time.monotonic() < end:
        pass
    s = meter.sample()
    if os.name != "nt":
        assert s == {}
        return
    one_core = 100 / (os.cpu_count() or 1)
    assert s["threads"]["MainThread"] > one_core * 0.4 and s["mem_mb"] > 5, s


def test_report_and_main():
    rows = [{"ts": 0, "cpu": 10.0, "threads": {"native": 8.0, "capture": 1.0}, "mem_mb": 600},
            {"ts": 60, "cpu": 20.0, "threads": {"native": 12.0}, "mem_mb": 610, "gpu": 4.0}]
    text = perf.report(rows)
    assert "20.0" in text and text.index("native") < text.index("capture") and "10.0" in text
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "perf-1.jsonl"
        assert perf.main([str(path)]) == 1  # 没有这个文件
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        assert perf.main([str(path)]) == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
