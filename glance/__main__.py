"""命令行入口：python -m glance
（回放事件文件：python -m glance replay <file.jsonl>；测速度：python -m glance bench；
  问正在运行的 Glance：python -m glance ask "现在在做什么"）

持续截屏 → 找出变化区域 → 只对变化区域 OCR → 把新出现的文字等作为「事件」发出。
截屏、变化检测、OCR 各在自己的线程里跑，见 pipeline.py。
事件格式见 docs/events.md。事件交给插件处理：默认的内置插件 builtin:console
打印到控制台，builtin:logfile 写进日志文件（和 v0.1 一样）。
按 Ctrl+C 停止。
"""

import argparse
import dataclasses
import json
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from . import __version__, backends, builtin_plugins, features, i18n, icons, logstore, mask, ocr, pace, perf, plugins, rules, selection, tags, uia
from .events import Emitter, LifecycleEvent
from .eventlayer import EventLayer
from .i18n import tr
from .backends.mss_backend import monitors
from .pipeline import MAX_FPS, Pipeline, RateControl, ScreensChanged
from .windows import OWN_CONSOLE, own_console, screen_scale

POWERS = ("daily", "full")
AGAIN = 75  # 退出码：运行中出了救不回来的错，重开一次多半就好（start.bat 看到它会重开；图形界面不管什么码都会重开）
STATS_EVERY = 10.0  # 每隔这么多秒发一个 stats 事件


def ocr_workers(config: dict) -> int:
    """配置里的 "ocr_workers"：识别线程个数，默认 1。"""
    n = config.get("ocr_workers", 1)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError(tr("glance-config.json 里的 ocr_workers 必须是 1 或更大的整数，现在是 {n!r}",
                            "ocr_workers in glance-config.json must be a whole number of 1 or more, not {n!r}", n=n))
    return n


def power(config: dict, chosen: str | None = None) -> str:
    """用多少电脑资源：daily（日常档，默认，少占显卡）/ full（满载档）。命令行 --power 优先于配置里的 "power"。"""
    value = chosen or config.get("power", "daily")
    if value not in POWERS:
        raise ValueError(tr('glance-config.json 里的 power 只能是 "daily" 或 "full"，现在是 {v!r}',
                            'power in glance-config.json must be "daily" or "full", not {v!r}', v=value))
    return value


def max_fps(config: dict, chosen: float | None = None) -> float:
    """画面在动时每秒最多截几帧。命令行 --max-fps 优先于配置里的 "max_fps"。"""
    n = chosen or config.get("max_fps", MAX_FPS)
    if not isinstance(n, (int, float)) or isinstance(n, bool) or n <= 0:
        raise ValueError(tr("glance-config.json 里的 max_fps 必须是大于 0 的数，现在是 {n!r}",
                            "max_fps in glance-config.json must be a number above 0, not {n!r}", n=n))
    return n


def load_icons(config: dict, config_dir: Path, screen_list):
    """读配置里启用的图标包。没启用返回 None（完全不做图标识别）。"""
    dirs, names = icons.parse_config(config, config_dir)
    packs = []
    for name in names:
        path = icons.find_pack(name, dirs)
        if path is None:
            print(tr("找不到图标包 {name}（在 {dirs} 里找过），已跳过", "Icon pack {name} not found (looked in {dirs}), skipped",
                     name=name, dirs=tr("、", ", ").join(str(d) for d in dirs)))
            continue
        pack = icons.load_pack(path)
        if not pack.icons:
            print(tr("图标包 {name} 里没有 PNG 图片，已跳过", "Icon pack {name} has no PNG images, skipped", name=name))
            continue
        packs.append(pack)
    if not packs:
        return None
    matcher = icons.IconMatcher(packs, screen_list, screen_scale)
    print(tr("图标包：{names}（共 {n} 个图标）", "Icon packs: {names} ({n} icons)",
             names=tr("、", ", ").join(p.name for p in packs), n=matcher.count))
    return matcher


def load_rules(config: dict, config_dir: Path):
    """读配置里启用的规则包。没启用返回 None（不开规则线程）。写错的包打印原因后跳过。"""
    dirs, names = rules.parse_config(config, config_dir)
    packs = []
    for name in names:
        path = rules.find_pack(name, dirs)
        if path is None:
            print(tr("找不到规则包 {name}（在 {dirs} 里找过），已跳过", "Rule pack {name} not found (looked in {dirs}), skipped",
                     name=name, dirs=tr("、", ", ").join(str(d) for d in dirs)))
            continue
        try:
            pack, notes = rules.load_pack(path)
        except rules.RuleError as e:
            print(tr("规则包 {name} 有错，已跳过：{e}", "Rule pack {name} has an error, skipped: {e}", name=name, e=e))
            continue
        for note in notes:
            print(note)
        packs.append(pack)
    if not packs:
        return None
    engine = rules.RuleEngine(packs)
    print(tr("规则包：{names}（共 {n} 条规则）", "Rule packs: {names} ({n} rules)",
             names=tr("、", ", ").join(p.name for p in packs), n=engine.count))
    return engine


def main() -> None:
    if sys.argv[1:2] == ["mcp"]:  # glance mcp：给 Claude 等助手用的只读 MCP 服务器（stdio）。
        from .mcp import main as mcp_main  # 放在最前面：标准输出只能有 MCP 消息，不能先打印别的

        return mcp_main(sys.argv[2:])
    if sys.argv[1:2] == ["watch-wait"]:  # glance watch-wait <编号>：等一件 watch 结束，给收不到推送的助手在后台运行
        from .mcp import wait_main

        return wait_main(sys.argv[2:])
    try:
        config = selection.read_config()
        i18n.setup(config)
        mask.setup(config)
    except (ValueError, OSError) as e:  # 配置文件坏了：用默认语言，后面读配置时会再报具体错误
        print(e)
    if sys.argv[1:2] == ["replay"]:  # glance replay <file.jsonl>：不截屏，回放录下的事件
        from .replay import main as replay_main

        return replay_main(sys.argv[2:])
    if sys.argv[1:2] in (["icon-capture"], ["icon-test"]):  # 图标包工具
        from .icon_tools import main as icon_main

        return icon_main(sys.argv[1:])
    if sys.argv[1:2] in (["rule-capture"], ["rule-test"]):  # 规则包工具
        from .rule_tools import main as rule_main

        return rule_main(sys.argv[1:])
    if sys.argv[1:2] == ["label-test"]:  # 用 builtin:labels 的标签给截图打分
        from .labels import label_test

        return label_test(sys.argv[2:])
    if sys.argv[1:2] == ["object-test"]:  # 用 builtin:objects 的模型看截图
        from .objects import object_test

        return object_test(sys.argv[2:])
    if sys.argv[1:2] == ["download-size"]:  # 图形界面用：开一个功能要先下载多少
        from .objects import download_size

        return download_size(sys.argv[2:])
    if sys.argv[1:2] == ["motion-test"]:  # 用录好的视频试 builtin:motion
        from .motion import motion_test

        return motion_test(sys.argv[2:])
    if sys.argv[1:2] == ["ask"]:  # glance ask "问题"：问正在运行的 Glance 现在屏幕上是什么情况
        from .ask import main as ask_main

        return ask_main(sys.argv[2:])
    if sys.argv[1:2] == ["perf"]:  # glance perf：汇总上次运行时 Glance 自己的占用
        from .perf import main as perf_main

        return perf_main(sys.argv[2:])
    if sys.argv[1:2] == ["gui"]:  # glance gui：图形界面（主窗口 + 托盘）
        from .gui import main as gui_main

        return gui_main()
    if sys.argv[1:2] == ["bench"]:  # glance bench：测一测本机每个环节有多快
        from .bench import main as bench_main

        return bench_main(sys.argv[2:])
    parser = argparse.ArgumentParser(prog="glance", description=tr("屏幕文字变化记录器", "Screen text change recorder"))
    parser.add_argument("--interval", type=float, default=None,
                        help=tr("固定每隔多少秒截一次（不写 = 自适应：画面不动时每秒 2 帧，在动时最高 --max-fps）",
                                "Capture every N seconds, fixed (default: adaptive, 2 fps while still, up to --max-fps while moving)"))
    parser.add_argument("--max-fps", type=float, default=None, help=tr("画面在动时每秒最多截几帧，默认 {n:g}（配置里的 max_fps）", "Most frames per second while the screen moves, default {n:g} (max_fps in the config)", n=MAX_FPS))
    parser.add_argument("--backend", choices=backends.CHOICES, default="auto",
                        help=tr("截屏方式，默认 auto：黑名单模式 dxgi，白名单模式 wgc，用不了自动换 mss / printwindow",
                                "Capture method, default auto: dxgi in deny mode, wgc in allow mode, falling back to mss / printwindow"))
    parser.add_argument("--monitor", type=int, default=None, help=tr("看哪块显示器：0 = 所有显示器一起；1 = 主屏幕，2 = 第二块……不写 = 用选择界面里选的（默认 0）",
                                                                            "Which monitor: 0 = all, 1 = main screen, 2 = second, ... Default: the one chosen in the picker (0)"))
    parser.add_argument("--show-stats", action="store_true", help=tr("每 10 秒在控制台打印一行状态（CPU 占用、帧率、OCR 排队）",
                                                                          "Print a status line every 10 seconds (CPU, frame rate, OCR queue)"))
    parser.add_argument("--log-dir", default="logs", help=tr("记录文件夹，默认 logs", "Log folder, default logs"))
    parser.add_argument("--power", choices=POWERS, default=None,
                        help=tr("用多少电脑资源：daily = 日常档（默认），full = 满载档，认东西更勤、更占显卡",
                                "How much of the PC to use: daily (default), or full = looks for objects more often, more GPU load"))
    parser.add_argument("--pick", action="store_true", help=tr("重新选择要观察/屏蔽的窗口", "Choose again which windows to watch / hide"))
    parser.add_argument("--console", action="store_true", help=tr("在黑窗口里运行：start.bat 不加参数会打开图形界面，加上它就在黑窗口里显示实时文字",
                                                                      "Run in the black window: start.bat alone opens the GLANCE window, with this it prints the live text instead"))
    parser.add_argument("--gui-child", action="store_true", help=argparse.SUPPRESS)  # 由图形界面启动，见 gui.py
    parser.add_argument("--hide-app", default="", help=argparse.SUPPRESS)  # 这次运行另外屏蔽一个程序（图形界面自己），不写进配置
    args = parser.parse_args()
    if args.interval is not None and args.interval <= 0 or args.max_fps is not None and args.max_fps <= 0:
        parser.error(tr("--interval 和 --max-fps 都必须大于 0", "--interval and --max-fps must both be greater than 0"))

    # 第一次运行（还没保存过选择）或加了 --pick 时，弹出选择窗口
    sel = selection.load()
    if sel is None or args.pick:
        from .picker import pick

        sel = pick(sel)
        if sel is None:
            print(tr("没有保存选择，已退出。", "Nothing was saved, exiting."))
            return
        selection.save(sel)
        print(tr("选择已保存到 {path}", "Choice saved to {path}", path=selection.CONFIG_PATH))

    if args.monitor is None:
        args.monitor = sel.monitor
    apps = tr("、", ", ").join(sel.apps) or tr("（无）", "(none)")
    if sel.mode == selection.ALLOW:
        print(tr("只观察：{apps}", "Watching only: {apps}", apps=apps))
    else:
        print(tr("屏蔽：{apps}", "Hiding: {apps}", apps=apps))
    print(tr("想重新选择，用 python -m glance --pick", "To choose again, use python -m glance --pick"))

    # 配置里写 "focus_title": false 时，focus 事件不带窗口标题
    config = selection.read_config()
    focus_title = config.get("focus_title", True)
    workers = ocr_workers(config)
    level = power(config, args.power)
    speed = pace.Pace.from_config(config)
    args.max_fps = max_fps(config, args.max_fps)
    print(tr("满载档：认东西更勤，更占显卡", "Full power: looks for objects more often, more GPU load") if level == "full"
          else tr("日常档：少占电脑（满载档用 start-full.bat 或 --power full）", "Everyday mode: light on the PC (full power: start-full.bat or --power full)"))
    print(tr("完整模式：什么都不遮，验证码、密码和卡号会原样写进记录、给 AI 看到", "Full mode: nothing is masked; codes, passwords and card numbers go to the log and the AI as they are") if not mask.masking()
          else tr('隐私模式（开发中）：遮住验证码、密码和卡号，字可能读不完整。想读全，在配置里写 "text_mode": "full"',
                  'Privacy mode (in development): codes, passwords and card numbers are masked, and some text may be left out. To read everything, put "text_mode": "full" in the config'))
    ocr_set = ocr.settings(config)
    log_set = logstore.settings(config)
    layer = EventLayer.from_config(config)
    uia_set = uia.settings(config)
    tagger = tags.Tagger.from_config(config)

    if args.gui_child:
        from . import gui

        gone = gui.stop_when_closed()
        if args.hide_app and sel.mode == selection.DENY:
            sel.apps.append(args.hide_app)
    elif sys.stdout.isatty():
        if own_console():
            print(tr("不看自己这个黑窗口（同一个窗口里的其他标签页也不看，想让 Glance 看就放到另一个窗口）",
                     "Not watching this window (nor its other tabs; move them to another window if GLANCE should see them)"))
            if sel.mode == selection.DENY:  # keeps() 已经不认它；写进这次的名单，拖动窗口、Alt+Tab 时也按屏蔽的软件处理
                sel.apps.append(OWN_CONSOLE)
        else:
            print(tr("认不出自己在哪个窗口里（比如编辑器里的终端），只能跳过自己打印的行；想完全不看，请直接双击 start.bat 打开图形界面，或在单独的终端窗口里运行",
                     "Can't tell which window this is (e.g. a terminal inside an editor), so only GLANCE's own lines are skipped. Double-click start.bat for the GLANCE window, or use a separate terminal window to leave it out completely"))

    plugins.setup_logging()
    dispatcher = plugins.Dispatcher()
    dispatcher.live = True
    dirs, entries = plugins.parse_config(config, selection.CONFIG_PATH.resolve().parent)
    auto, shared = None, {}  # auto：「AI 自动」，没开 AI 访问或者人关掉了就是 None
    if features.allowed(config) and any(e.name == "builtin:mcp" and e.enabled for e in entries):
        auto = features.AutoFeatures({"uia": uia_set.enabled, **{n: any(e.name == f"builtin:{n}" and e.enabled for e in entries)
                                                                 for n in ("objects", "motion")}})
    builtins = builtin_plugins.factories(Path(args.log_dir), datetime.now(), full=level == "full", features=auto, shared=shared,
                                          daily_logs=bool(log_set.days))
    if args.gui_child:  # 没有黑窗口，不用打印
        entries = [e for e in entries if e.name != "builtin:console"]
    dispatcher.load(dirs, entries, builtins)
    log_paths = "、".join(str(r.module.path) for r in dispatcher.runners if isinstance(r.module, builtin_plugins.LogFile))

    emit = Emitter(gui.child_sink(dispatcher.publish) if args.gui_child else dispatcher.publish, layer)
    dispatcher.emit = emit
    try:
        wait_for_monitor(args.monitor, emit, gone if args.gui_child else threading.Event())
    except KeyboardInterrupt:
        print(tr("正在停止……", "Stopping..."), flush=True)
        emit(LifecycleEvent(state="stop"))
        _ignore_ctrl_c(dispatcher.shutdown)
        return
    monitor, screen_list = monitors(args.monitor)
    sources, notes = backends.make_sources(sel.mode == selection.ALLOW, args.backend, args.monitor)
    for note in notes:
        print(note)
    matcher = load_icons(config, selection.CONFIG_PATH.resolve().parent, screen_list)
    engine = load_rules(config, selection.CONFIG_PATH.resolve().parent)
    rule_ocr = engine is not None and engine.has_ocr
    if rule_ocr and ocr_set.mode == "off":
        print(tr('配置里 "ocr" 是 "off"：规则包里的 ocr 规则不会运行', 'The config has "ocr": "off": ocr rules in rule packs will not run'))
        rule_ocr = False
    if ocr_set.mode == "full" or rule_ocr:
        print(tr("正在加载 OCR 模型...", "Loading OCR models..."))
        if rule_ocr:
            engine.ocr = ocr.OCR.from_settings(ocr_set)  # 规则线程自己用一个，不和整屏 OCR 抢
    if ocr_set.mode != "full":
        print(tr("整屏 OCR 已关闭（配置 \"ocr\": \"{m}\"）", "Full-screen OCR is off (config \"ocr\": \"{m}\")", m=ocr_set.mode))
    reader = None
    if uia_set.enabled or auto:
        if sys.platform != "win32" or not uia.available():
            if uia_set.enabled:
                print(tr("UIA 读取需要 Windows 和 uiautomation 库（pip install uiautomation），这次不读",
                         "UIA reading needs Windows and the uiautomation library (pip install uiautomation); skipped this time"))
        else:
            reader = uia.Reader(uia_set)
        if reader and uia_set.enabled:
            print(tr("UIA 读取已开启：只读前台窗口里看得见的控件，密码框不读", "UIA reading is on: only visible controls in the foreground window, never password boxes")
                  + (tr("；读得到字的窗口不再 OCR", "; windows UIA can read skip OCR") if uia_set.replace_ocr else ""))
    rate = RateControl(max_fps=args.max_fps, fixed=args.interval, pace=speed)
    pipe = Pipeline(sel, sources, monitor, screen_list, lambda: ocr.OCR.from_settings(ocr_set), emit, rate=rate,
                    focus_title=focus_title, ocr_workers=workers, icons=matcher,
                    frame_changes=dispatcher.wants_type("frame_change"), rules=engine, full_ocr=ocr_set.mode == "full",
                    uia=reader, ocr_confirm=ocr_set.confirm, tagger=tagger, trends=config.get("trends", True) is not False,
                    color_changes=config.get("color_changes") is True,
                    overlay_grabbers=backends.make_sources(True)[0] if sel.mode == selection.DENY and sel.apps else None)
    pipe.uia_on = reader is not None and uia_set.enabled
    dispatcher.slower = lambda: speed.slower
    dispatcher.grabber = pipe.grab
    dispatcher.window_lister = pipe.windows

    def turn(name: str, on: bool) -> bool:
        if name == "uia":
            pipe.uia_on = on and reader is not None and pipe.uia_error is None
            return pipe.uia_on == on
        ok = dispatcher.turn(f"builtin:{name}", on, entries, builtins)
        if not on:
            shared.pop(name, None)  # look_at 不能再借它用
        return ok

    def objects_download() -> int:
        from .objects import ObjectsPlugin

        options = next((e.options for e in entries if e.name == "builtin:objects"), {})
        return sum(ObjectsPlugin(options, start_thread=False, full=level == "full").missing().values())

    if auto:
        auto.turn, auto.download_mb = turn, objects_download
    screens = [
        {"screen": i, "left": s["left"], "top": s["top"], "width": s["width"],
         "height": s["height"], "scale": screen_scale(s)}
        for i, s in screen_list
    ]

    def ready():
        for why in pipe.failed:
            print(tr("截屏方式 {why}，已换下一种", "Capture method {why}, trying the next one", why=why))
        speed = (tr("每 {n:g} 秒一帧", "one frame every {n:g} s", n=args.interval) if args.interval
                 else tr("自适应，最高 {n:g} 帧/秒", "adaptive, up to {n:g} fps", n=args.max_fps))
        print(tr("截屏方式：{name}（{speed}）", "Capture method: {name} ({speed})", name=pipe.backend_name, speed=speed))
        if log_paths:
            print(tr("开始观察屏幕，记录写入 {paths}，按 Ctrl+C 停止。", "Started watching the screen, logging to {paths}. Press Ctrl+C to stop.",
                     paths=log_paths))
        else:
            print(tr("开始观察屏幕，按 Ctrl+C 停止。", "Started watching the screen. Press Ctrl+C to stop."))
        emit(LifecycleEvent(state="start", detail=f"glance {__version__}", screens=screens,
                            backend=pipe.backend_name, max_fps=round(1 / args.interval, 2) if args.interval else args.max_fps))

    pipe.start(ready)
    meter, others = perf.Meter(), perf.Others() if speed.auto else None
    perf_path = Path(args.log_dir) / f"{perf.PREFIX}{datetime.now():%Y%m%d-%H%M%S}.jsonl"
    perf_path.parent.mkdir(parents=True, exist_ok=True)
    logstore.clean_in_background(Path(args.log_dir), log_set, lambda: [perf_path] + [
        r.module.path for r in dispatcher.runners if isinstance(r.module, builtin_plugins.LogFile)])
    failed = None
    try:
        next_stats = time.monotonic() + STATS_EVERY
        next_pace = time.monotonic() + pace.SAMPLE_S
        while True:
            time.sleep(0.2)
            if args.gui_child and gone.is_set():  # 界面要它停：和按 Ctrl+C 一样收尾
                raise KeyboardInterrupt
            pipe.check()  # 哪个线程出错了，在这里报出来
            emit.tick()  # 事件层：发出防抖稳定了的、合并好的事件和 digest
            if others is not None and time.monotonic() >= next_pace:
                next_pace = time.monotonic() + pace.SAMPLE_S
                if speed.feed(others.sample()):
                    print(tr("电脑忙，现在的速度是平时的 1/{n}", "The PC is busy, now running at 1/{n} of the normal speed", n=speed.slower) if speed.level
                          else tr("电脑不忙了，恢复正常速度", "The PC is no longer busy, back to normal speed"), flush=True)
            if time.monotonic() >= next_stats:
                next_stats = time.monotonic() + STATS_EVERY  # 不补：电脑睡了一夜，醒来只记一次
                stats = dataclasses.replace(pipe.stats(), **meter.sample())
                emit(stats)
                try:
                    with open(perf_path, "a", encoding="utf-8") as f:  # 只有占用数字，没有屏幕内容
                        f.write(json.dumps(stats.to_dict(), ensure_ascii=False) + "\n")
                except OSError:  # 硬盘满了之类：少一条性能记录，不能停下
                    pass
                if args.show_stats:
                    line = tr("[状态] CPU {cpu:.1f}%  帧率 {fps:.1f}  截屏 {cap:.1f}ms  变化检测 {det:.1f}ms  OCR {ocr:.0f}ms  排队 {q}",
                              "[status] CPU {cpu:.1f}%  fps {fps:.1f}  capture {cap:.1f}ms  detect {det:.1f}ms  OCR {ocr:.0f}ms  queue {q}",
                              cpu=stats.cpu, fps=stats.fps, cap=stats.capture_ms, det=stats.detect_ms, ocr=stats.ocr_ms,
                              q=stats.ocr_queue)
                    if stats.gpu is not None:
                        line += tr("  显卡 {g:.1f}%（整机 {t:.0f}%）", "  GPU {g:.1f}% (whole PC {t:.0f}%)", g=stats.gpu, t=stats.gpu_total)
                    if stats.icon_ms is not None:
                        line += tr("  图标 {ms:.1f}ms 超时 {n}", "  icons {ms:.1f}ms timeouts {n}", ms=stats.icon_ms, n=stats.icon_timeouts)
                    if stats.ocr_reused:
                        line += tr("  OCR 复用 {n}", "  OCR reused {n}", n=stats.ocr_reused)
                    if stats.rule_ms is not None:
                        line += tr("  规则 {ms:.1f}ms", "  rules {ms:.1f}ms", ms=stats.rule_ms)
                    if stats.uia_ms is not None:
                        line += tr("  UIA {ms:.0f}ms 超限 {n}", "  UIA {ms:.0f}ms limits {n}", ms=stats.uia_ms, n=stats.uia_limits)
                    print(line, flush=True)
    except KeyboardInterrupt:
        print(tr("正在停止……", "Stopping..."), flush=True)
        _ignore_ctrl_c(pipe.stop)
        emit.flush()
        emit(pipe.stats())  # 最后不满 10 秒的那一段
        emit(LifecycleEvent(state="stop"))
    except Exception as e:
        failed = str(e) if isinstance(e, ScreensChanged) else traceback.format_exc()
    finally:
        _ignore_ctrl_c(pipe.stop)
        _ignore_ctrl_c(dispatcher.shutdown)
    if failed:  # 最后才打印：图形界面拿最后几行给人看
        print(failed, flush=True)
        sys.exit(AGAIN)


def wait_for_monitor(n: int, emit, gone: threading.Event, every: float = 1.0) -> None:
    """选好的那块显示器没接上时在这里等，接回来才返回：不去看人没选的屏幕。gone 设上了（界面要它停）就抛 KeyboardInterrupt。"""
    if n <= len(monitors(0)[1]):
        return
    why = tr("选好的显示器 {n} 没有接上，Glance 先不看任何屏幕，接回来会自动继续。想看别的屏幕，请重新选择。",
             "The chosen monitor {n} is not connected. GLANCE watches nothing for now and goes on when it is back. To watch another screen, choose again.", n=n)
    print(why, flush=True)
    emit(LifecycleEvent(state="waiting", detail=why))
    while n > len(monitors(0)[1]):
        if gone.wait(every):
            raise KeyboardInterrupt
    print(tr("显示器 {n} 接回来了，继续", "Monitor {n} is back, going on", n=n), flush=True)


def _ignore_ctrl_c(fn) -> None:
    """停止过程中又按了 Ctrl+C：不要因此报一大段错，继续把该停的停掉。"""
    try:
        fn()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
