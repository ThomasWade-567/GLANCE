"""replay 的端到端测试：用录好的事件文件跑一遍插件，不需要屏幕、不需要 Windows。

运行：python -m tests.test_replay
"""

import contextlib
import io
import json
import logging
import tempfile
from datetime import datetime
from pathlib import Path

from glance.plugins import Dispatcher
from glance.replay import main, read_events, replay

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "tests" / "fixtures" / "sample.jsonl"


def hms(ts: float) -> str:
    return f"{datetime.fromtimestamp(ts):%H:%M:%S}"


def test_replay_end_to_end():
    events = [json.loads(l) for l in SAMPLE.read_text(encoding="utf-8").splitlines()]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        config = d / "glance-config.json"
        config.write_text(json.dumps({
            "plugin_dirs": [str(ROOT / "plugins")],
            "plugins": [
                {"name": "builtin:console"},
                {"name": "builtin:logfile", "options": {"path": "out.jsonl", "format": "jsonl"}},
                {"name": "example_keyword", "options": {"keywords": ["任务完成"]}},
            ],
        }), encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            main([str(SAMPLE), "--config", str(config), "--log-dir", str(d)])

        lines = out.getvalue().splitlines()
        # 控制台（和 v0.1 格式一样，时间是事件里记录的时间）
        console = [l for l in lines if not l.startswith("[关键词]")]
        assert console == [
            "屏幕1：1920x1080 横屏 缩放100% 左上角(0,0)",
            f"[{hms(events[2]['ts'])}] 左上 (100,102) 今日待办",
            f"[{hms(events[3]['ts'])}] 上方 (960,76) 主线任务完成！领取奖励",
            f"[{hms(events[5]['ts'])}] 右下 (1580,914) 支线任务完成",
            "已停止。",
        ]
        # 关键词插件：第二次「任务完成」还在冷却时间内，不再提示
        assert [l for l in lines if l.startswith("[关键词]")] == ["[关键词] 看到「任务完成」：主线任务完成！领取奖励"]
        # JSONL 日志：原样写回，和输入一模一样（包括不认识的类型和字段）
        written = [json.loads(l) for l in (d / "out.jsonl").read_text(encoding="utf-8").splitlines()]
        assert written == events


def test_bad_lines_skipped():
    logging.getLogger("glance").setLevel(logging.CRITICAL)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.jsonl"
        path.write_text('\n不是 JSON\n{"schema": 2, "type": "text"}\n[1]\n{"schema": 1, "type": "text"}\n',
                        encoding="utf-8")
        assert list(read_events(path)) == [{"schema": 1, "type": "text"}]


def test_realtime_waits_between_events():
    slept = []
    disp = Dispatcher()
    n = replay(SAMPLE, disp, realtime=True, sleep=slept.append)
    assert n == 8
    assert [round(s, 3) for s in slept] == [0.1, 0.5, 1.4, 0.5, 0.5, 0.2]  # 同一时刻的事件不等
    slept.clear()
    replay(SAMPLE, disp, realtime=False, sleep=slept.append)
    assert slept == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
