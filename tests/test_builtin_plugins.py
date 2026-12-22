"""内置插件（控制台、日志文件）和示例插件的测试。

运行：python -m tests.test_builtin_plugins
"""

import contextlib
import importlib.util
import io
import json
import logging
import tempfile
from datetime import datetime
from pathlib import Path

from glance.builtin_plugins import factories
from glance.events import Emitter, LifecycleEvent, TextEvent
from glance.plugins import Dispatcher, PluginContext, parse_config

ROOT = Path(__file__).resolve().parent.parent
STARTED = datetime(2026, 12, 14, 9, 30, 0)
SCREENS = [{"screen": 1, "left": 0, "top": 0, "width": 1920, "height": 1080, "scale": None}]


def run(config: dict, log_dir: Path):
    """按配置加载插件，发几个事件，返回控制台输出。"""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        disp = Dispatcher()
        disp.load(*parse_config(config, ROOT), factories(log_dir, STARTED))
        emit = Emitter(disp.publish)
        disp.emit = emit
        ts = datetime(2026, 12, 14, 9, 30, 5).timestamp()
        emit(LifecycleEvent(state="start", screens=SCREENS))
        emit(TextEvent(ts=ts, frame=1, text="任务完成", screen=1, bbox=[100, 50, 80, 20], region="top_left"))
        emit(LifecycleEvent(state="stop"))
        disp.shutdown()
    return out.getvalue()


def test_default_is_v01_console_and_text_log():
    with tempfile.TemporaryDirectory() as d:
        console = run({}, Path(d))  # 没写 plugins：默认 console + logfile
        lines = ["屏幕1：1920x1080 横屏 左上角(0,0)", "[09:30:05] 左上 (140,60) 任务完成"]
        assert console.splitlines() == lines + ["已停止。"]
        log = Path(d) / "glance-20261214-093000.log"
        assert log.read_text(encoding="utf-8").splitlines() == lines


def test_jsonl_log():
    with tempfile.TemporaryDirectory() as d:
        console = run({"plugins": [
            {"name": "builtin:logfile", "options": {"path": "events.jsonl", "format": "jsonl"}},
        ]}, Path(d))
        assert console == ""  # 没启用 console
        events = [json.loads(l) for l in (Path(d) / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [(e["type"], e["seq"]) for e in events] == [("lifecycle", 1), ("text", 2), ("lifecycle", 3)]
        assert events[1]["text"] == "任务完成" and events[1]["bbox"] == [100, 50, 80, 20]


def test_bad_logfile_format_skipped():
    logging.getLogger("glance").setLevel(logging.CRITICAL)
    disp = Dispatcher()
    disp.load(*parse_config({"plugins": [{"name": "builtin:logfile", "options": {"format": "xml"}},
                                         {"name": "builtin:nope"}]}, ROOT),
              factories(Path("."), STARTED))
    assert disp.runners == []


def test_example_keyword():
    spec = importlib.util.spec_from_file_location("kw", ROOT / "plugins" / "example_keyword.py")
    kw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kw)
    kw.setup(PluginContext("example_keyword", {"keywords": ["任务完成", "Victory"], "cooldown": 30},
                           logging.getLogger("test")))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        kw.on_event({"type": "text", "text": "主线任务完成！"})
        kw.on_event({"type": "text", "text": "任务完成"})  # 冷却中，不提示
        kw.on_event({"type": "text", "text": "VICTORY"})  # 不分大小写
        kw.on_event({"type": "text", "text": "无关文字"})
    assert out.getvalue().splitlines() == [
        "[关键词] 看到「任务完成」：主线任务完成！", "[关键词] 看到「Victory」：VICTORY"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
