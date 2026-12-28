"""内置插件：builtin:console（控制台）、builtin:logfile（日志文件）、builtin:model（看图/语言模型，见 model_plugin.py）、builtin:scene（当前局面，见 scene_plugin.py）、builtin:labels（画面标签，见 labels.py）、builtin:objects（物体检测，见 objects.py）、builtin:motion（视角/移动检测，见 motion.py）、builtin:memory（长期记忆，见 memory.py）、builtin:mcp（只读 MCP 接口，见 mcp.py）。

它们和普通插件走同一套分发器（自己的线程、队列、出错隔离），只是代码在 glance 包里。
"""

import json
from datetime import datetime
from pathlib import Path

from .textout import TextOutput
from .i18n import tr

TEXT = "text"  # v0.1 的文字日志，给人看
JSONL = "jsonl"  # 一行一个完整事件（JSON），给程序看，replay 用它


class Console:
    """builtin:console：在控制台打印，和 v0.1 完全一样。"""

    def __init__(self, options: dict):
        self._out = TextOutput()

    def on_event(self, event: dict) -> None:
        self._out(event)


class LogFile:
    """builtin:logfile：写日志文件。

    options:
      format: "text"（默认，v0.1 的文字日志）或 "jsonl"（一行一个事件）
      path:   文件路径；相对路径放在日志文件夹（--log-dir，默认 logs）里。
              不写时为 glance-年月日-时分秒.log（jsonl 格式是 .jsonl）

    daily：每天换一个新文件。开了自动清理时才这样（见 logstore.py），不然一直开着的 Glance 只写一个文件，旧内容永远不过期。
    自己起了文件名的不换。
    """

    def __init__(self, options: dict, log_dir: Path, started: datetime, daily: bool = False):
        self.format = options.get("format", TEXT)
        if self.format not in (TEXT, JSONL):
            raise ValueError(tr("builtin:logfile 的 format 只能是 text 或 jsonl，现在是 {f!r}",
                                "format of builtin:logfile must be text or jsonl, not {f!r}", f=self.format))
        self._dir = log_dir
        self.path = log_dir / (options.get("path") or self._name(started))
        self._day = started.date() if daily and not options.get("path") else None
        self._file = None
        self._text = None

    def _name(self, now: datetime) -> str:
        return f"glance-{now:%Y%m%d-%H%M%S}.{'log' if self.format == TEXT else 'jsonl'}"

    def _new_day(self, now: datetime) -> None:
        self._file.close()
        self._day, self.path = now.date(), self._dir / self._name(now)
        self._file = open(self.path, "a", encoding="utf-8")
        if self._text is not None:
            self._text.reopen(self._file)

    def setup(self, ctx) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a", encoding="utf-8")
        if self.format == TEXT:
            self._text = TextOutput(self._file, console=False)

    def on_event(self, event: dict) -> None:
        if self._day is not None and (now := datetime.now()).date() != self._day:
            self._new_day(now)
        if self._text is not None:
            self._text(event)
        else:
            self._file.write(json.dumps(event, ensure_ascii=False) + "\n")
            self._file.flush()

    def shutdown(self) -> None:
        if self._file is not None:
            self._file.close()


def factories(log_dir: Path, started: datetime, full: bool = False, features=None, shared: dict | None = None,
              daily_logs: bool = False) -> dict:
    """内置插件名 -> 用 options 创建插件对象的函数。full：满载档（见 __main__.power）；features：AI 能开关的功能（见 features.py），None = 不能开关。

    shared：建好的插件放在这里，别的插件借用：builtin:mcp 的 look_at 借 builtin:objects 的检测模型，search_history 搜 builtin:memory。"""
    shared = {} if shared is None else shared

    return {
        "builtin:console": lambda options: Console(options),
        "builtin:logfile": lambda options: LogFile(options, log_dir, started, daily_logs),
        "builtin:model": lambda options: _model(options, log_dir),
        "builtin:scene": lambda options: _scene(options, log_dir),
        "builtin:labels": lambda options: _labels(options),
        "builtin:motion": lambda options: _motion(options),
        "builtin:objects": lambda options: _objects(options, log_dir, shared, full),
        "builtin:memory": lambda options: _memory(options, log_dir, shared),
        "builtin:mcp": lambda options: _mcp(options, log_dir, shared, features),
    }


def _mcp(options: dict, log_dir: Path, shared: dict, features):
    from .mcp import McpPlugin

    return McpPlugin(options, log_dir, objects=lambda: shared.get("objects"), memory=lambda: shared.get("memory"), features=features)


def _memory(options: dict, log_dir: Path, shared: dict):
    from .memory import MemoryPlugin

    shared["memory"] = MemoryPlugin(options, log_dir)
    return shared["memory"]


def _motion(options: dict):
    from .motion import MotionPlugin

    return MotionPlugin(options)


def _objects(options: dict, log_dir: Path, shared: dict, full: bool):
    from .objects import ObjectsPlugin

    shared["objects"] = ObjectsPlugin(options, log_dir=log_dir, full=full)
    return shared["objects"]


def _labels(options: dict):
    from .labels import LabelsPlugin

    return LabelsPlugin(options)


def _scene(options: dict, log_dir: Path):
    from .scene_plugin import ScenePlugin

    return ScenePlugin(options, log_dir)


def _model(options: dict, log_dir: Path):
    from .model_plugin import ModelPlugin  # 用到时才加载

    return ModelPlugin(options, log_dir)
