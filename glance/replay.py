"""glance replay <file.jsonl>：不截屏、不做 OCR，把录下的事件按顺序交给插件。

用途：不开游戏也能调试插件；在没有屏幕的环境（比如 Linux 服务器）里跑测试。
事件文件就是 builtin:logfile 用 "format": "jsonl" 写出来的文件，一行一个事件。
插件按 glance-config.json 加载，和正常运行时一样。
"""

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path

from . import builtin_plugins, plugins, selection
from .eventlayer import EventLayer
from .events import SCHEMA, Emitter
from .i18n import tr

log = logging.getLogger("glance.replay")


def read_events(path: Path):
    """逐行读出事件（dict）。空行、坏行、不认识的 schema 跳过并提示。"""
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                log.warning(tr("%s 第 %d 行不是合法的 JSON，已跳过", "%s line %d is not valid JSON, skipped"), path, n)
                continue
            if not isinstance(event, dict) or event.get("schema") != SCHEMA:
                log.warning(tr("%s 第 %d 行不是 schema %d 的事件，已跳过", "%s line %d is not a schema %d event, skipped"), path, n, SCHEMA)
                continue
            yield event


def replay(path: Path, dispatcher: plugins.Dispatcher, realtime: bool = False, sleep=time.sleep,
           emit: Emitter | None = None) -> int:
    """把文件里的事件依次交给分发器，返回读到的事件数。

    realtime=True 时按事件原来的时间间隔（ts 之差）播放，否则全速。
    emit：带事件层的 Emitter（v0.4）。不写 = 不经过事件层，原样交给插件（保留文件里的 seq）。
    事件层的时间按事件自己的 ts 算，所以全速回放和实时结果一样。
    """
    emit = emit or Emitter(dispatcher.publish, keep_seq=True)
    count = 0
    last_ts = None
    for event in read_events(path):
        ts = event.get("ts")
        if realtime and isinstance(ts, (int, float)):
            if last_ts is not None and ts > last_ts:
                sleep(ts - last_ts)
            last_ts = ts
        emit(event)
        if isinstance(ts, (int, float)):
            emit.tick(ts)
        count += 1
    emit.flush(dispatcher.now())
    return count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="glance replay", description=tr("回放录下的事件文件（JSONL），交给插件处理",
                                                                         "Play back a recorded event file (JSONL) to the plugins"))
    parser.add_argument("file", help=tr("事件文件，一行一个事件（builtin:logfile 的 jsonl 格式）",
                                              "Event file, one event per line (builtin:logfile jsonl format)"))
    parser.add_argument("--realtime", action="store_true", help=tr("按原来的时间间隔播放；默认全速", "Keep the original timing; default is full speed"))
    parser.add_argument("--config", default=str(selection.CONFIG_PATH), help=tr("配置文件，默认 glance-config.json", "Config file, default glance-config.json"))
    parser.add_argument("--log-dir", default="logs", help=tr("builtin:logfile 的记录文件夹，默认 logs", "Log folder for builtin:logfile, default logs"))
    args = parser.parse_args(argv)

    path = Path(args.file)
    if not path.is_file():
        parser.error(tr("找不到文件 {path}", "File not found: {path}", path=path))
    config_path = Path(args.config)
    plugins.setup_logging()
    dispatcher = plugins.Dispatcher()
    # 事件先过事件层再交给插件；插件发的事件、插件被自动禁用时的 lifecycle 也走这里。
    # 没配置 event_layer 时保留文件里的序号（和 v0.3 一样）；配置了就重新编号，
    # 因为事件层会拦下、合并、新生成事件，原来的序号对不上了
    config = selection.read_config(config_path)
    emit = Emitter(dispatcher.publish, EventLayer.from_config(config), keep_seq="event_layer" not in config)
    dispatcher.emit = emit
    dispatcher.load(
        *plugins.parse_config(config, config_path.resolve().parent),
        builtin_plugins.factories(Path(args.log_dir), datetime.now()),
    )
    try:
        replay(path, dispatcher, args.realtime, emit=emit)
    except KeyboardInterrupt:
        pass
    finally:
        dispatcher.shutdown()
