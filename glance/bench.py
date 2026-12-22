"""glance bench：在本机跑一小会儿，看每种截屏方式实际有多快、每个环节花多少时间。

用法：python -m glance bench [--seconds 10] [--monitor 0] [--max-fps 60]
      python -m glance bench --model [模型名 ...] [--rounds 3]   测看图模型每轮多久（见 bench_models）
      python -m glance bench --ocr <截图文件夹> [--threads N] [--cls on|off] [--min-side N]
          在同一组截图上比较 v0.3 的 OCR 设置和新设置（见 bench_ocr）

和平时运行走的是同一条管线（同样的截屏、涂黑、变化检测、OCR），只是：
- 帧率固定在最高（--max-fps），不自适应，测出这台电脑能不能跟上；
- 不打印、不记录识别到的文字，最后只打印统计。
窗口选择用 glance-config.json 里保存的；还没保存过就当作「什么都不屏蔽」。
黑名单模式测 dxgi 和 mss，白名单模式测 wgc 和 printwindow。
"""

import argparse
import collections
import statistics
import time
from pathlib import Path

import cv2

from . import backends, icons, selection
from .backends.mss_backend import monitors
from .i18n import tr
from .ocr import settings as ocr_settings
from .pipeline import MAX_FPS, Pipeline, RateControl


def run_one(source, monitor: int, seconds: float, sel: selection.Selection, make_ocr, workers: int,
            max_fps: float):
    """用一种截屏方式跑 seconds 秒，返回 stats 事件（整段时间的平均值）。"""
    mon, screens = monitors(monitor)
    pipe = Pipeline(sel, [source], mon, screens, make_ocr, lambda event: None,
                    rate=RateControl(fixed=1.0 / max_fps), ocr_workers=workers)
    pipe.start()
    try:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            time.sleep(0.2)
            pipe.check()
        return pipe.stats()
    finally:
        pipe.stop()


class _NoOCR:
    """测模型时只要一帧画面，不做 OCR。"""

    def read(self, img):
        return []


def grab_frame(sel: selection.Selection, monitor: int):
    """用平时的管线截一帧（屏蔽的窗口已经涂黑），返回 BGR numpy 数组；截不到返回 None。"""
    mon, screens = monitors(monitor)
    sources, _ = backends.make_sources(sel.mode == selection.ALLOW, "auto", monitor)
    pipe = Pipeline(sel, sources, mon, screens, _NoOCR, lambda event: None, rate=RateControl(fixed=0.1))
    pipe.start()
    try:
        end = time.monotonic() + 5
        while time.monotonic() < end:
            time.sleep(0.1)
            pipe.check()
            img = pipe.grab()
            if img is not None:
                return img
        return None
    finally:
        pipe.stop()


def config_models(config: dict) -> list[dict]:
    """配置里 builtin:scene / builtin:model 用的模型（去重）。"""
    out, seen = [], set()
    for item in config.get("plugins") or []:
        if isinstance(item, dict) and item.get("name") in ("builtin:scene", "builtin:model"):
            opts = dict(item.get("options") or {})
            opts.setdefault("provider", "ollama")
            if opts["provider"] == "ollama":
                opts.setdefault("model", "qwen3.5:4b")
            key = (opts["provider"], opts.get("model"), opts.get("base_url"))
            if opts.get("model") and key not in seen:
                seen.add(key)
                out.append(opts)
    return out


def bench_models(model_opts: list[dict], image, rounds: int, out=print) -> list[dict]:
    """每个模型：先加载（本机模型），再带图问 rounds 轮、纯文字问 1 轮，打印每轮耗时。

    不记账、不受档位限制：这是你手动运行的测速。云端模型会真的花钱（每轮一次调用）。
    """
    from . import providers
    from .model_plugin import encode_jpeg
    from .scene_plugin import answer_format, default_prompt

    jpeg = [encode_jpeg(image)] if image is not None else None
    prompt = "\n".join([default_prompt(), "", tr("上一次的局面：（还没有）", "Previous scene: (none yet)"), "",
                        tr("这段时间的事件：", "Events during this time:"), tr("（没有）", "(none)"), "", answer_format()])
    results = []
    for opts in model_opts:
        name = f"{opts.get('provider', 'ollama')}:{opts.get('model')}"
        out(tr("\n正在测 {n} ...", "\nTesting {n} ...", n=name))
        try:
            prov = providers.make(opts)
        except ValueError as e:
            out(tr("  用不了：{e}", "  Not usable: {e}", e=e))
            continue
        res = {"model": name, "load_s": None, "image_s": [], "text_s": None, "tokens_per_s": None, "error": None}
        try:
            if prov.local:
                t0 = time.monotonic()
                prov.warm_up()
                res["load_s"] = time.monotonic() - t0
                out(tr("  加载模型：{s:.1f} 秒", "  Model load: {s:.1f} s", s=res["load_s"]))
            speeds = []
            for i in range(rounds):
                t0 = time.monotonic()
                reply = prov.chat(prompt, jpeg, prov.default_timeout)
                took = time.monotonic() - t0
                res["image_s"].append(took)
                if reply.output_tokens:
                    speeds.append(reply.output_tokens / took)
                kind = tr("带图", "with image") if jpeg else tr("没有图", "no image")
                out(tr("  第 {n} 轮（{k}）：{s:.1f} 秒，输入 {i} / 输出 {o} token", "  Round {n} ({k}): {s:.1f} s, input {i} / output {o} tokens",
                       n=i + 1, k=kind, s=took, i=reply.input_tokens, o=reply.output_tokens))
                if i == 0:
                    out(tr("    回答：{t}", "    Answer: {t}", t=" ".join(reply.text.split())[:120]))
            t0 = time.monotonic()
            prov.chat(tr("用一句话回答：1 加 1 等于几？", "Answer in one sentence: what is 1 plus 1?"), None, prov.default_timeout)
            res["text_s"] = time.monotonic() - t0
            res["tokens_per_s"] = statistics.mean(speeds) if speeds else None
            out(tr("  纯文字一轮：{s:.1f} 秒", "  Text-only round: {s:.1f} s", s=res["text_s"]))
            out(tr("  平均每轮（带图）：{s:.1f} 秒", "  Average per round (with image): {s:.1f} s", s=statistics.mean(res["image_s"])) +
                (tr("，约 {n:.0f} token/秒（含读图）", ", about {n:.0f} tokens/s (including reading the image)", n=res["tokens_per_s"])
                 if res["tokens_per_s"] else ""))
        except providers.ProviderError as e:
            res["error"] = str(e)
            out(tr("  出错：{e}", "  Error: {e}", e=e))
        results.append(res)
    return results


IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".bmp")
PER_IMAGE = 3  # 每张截图最多取几块小区域、几行字
REGION_PAD = 12  # 小区域：在一段字的框外面留几像素（像变化检测找到的区域）
LINE_PAD = 4  # 单行：在一行字的框外面留几像素


def _timed(fn):
    """运行 fn()，返回 (结果, 实际耗时秒, CPU 时间秒)。CPU 时间算的是整个进程（OCR 的所有线程加起来）。"""
    w0, c0 = time.perf_counter(), time.process_time()
    out = fn()
    return out, time.perf_counter() - w0, time.process_time() - c0


def _describe(s) -> str:
    threads = tr("不限", "no limit") if not s.threads else str(s.threads)
    side = tr("不放大", "off") if s.min_side == 0 else tr("到 {n}", "to {n}", n=s.min_side)
    reread = tr("关", "off") if not s.reread else tr("低于 {r:g}", "below {r:g}", r=s.reread)
    return tr("线程 {t}，方向判断 {c}，放大 {m}，低分重读 {r}", "threads {t}, direction check {c}, enlarge {m}, re-read low scores {r}",
              t=threads, c=tr("开", "on") if s.cls else tr("关", "off"), m=side, r=reread)


def _pad(img, line, pad):
    h, w = img.shape[:2]
    return img[max(line.top - pad, 0):min(line.bottom + pad, h), max(line.left - pad, 0):min(line.right + pad, w)]


def _compare(title: str, images: list, old, new_ocr, out) -> dict:
    """images 里每张图分别用两套设置做 OCR（轮流先跑），打印并返回总耗时、CPU 时间、行数和不一样的行。"""
    from .layout import merge_lines

    total = {"old": [0.0, 0.0, 0], "new": [0.0, 0.0, 0]}  # 耗时、CPU、行数
    only_old, only_new = collections.Counter(), collections.Counter()
    results = []
    for i, img in enumerate(images):
        res = {}
        order = [("old", old), ("new", new_ocr)] if i % 2 == 0 else [("new", new_ocr), ("old", old)]
        for key, engine in order:
            lines, wall, cpu = _timed(lambda: merge_lines(engine.read(img)))
            res[key] = lines
            total[key][0] += wall
            total[key][1] += cpu
            total[key][2] += len(lines)
        a = collections.Counter(l.text for l in res["old"])
        b = collections.Counter(l.text for l in res["new"])
        only_old.update(a - b)
        only_new.update(b - a)
        results.append(res["old"])

    def pct(a, b):
        return (b - a) / a * 100 if a else 0.0

    (ow, oc, on), (nw, nc, nn) = total["old"], total["new"]
    out(f"\n{title}")
    out(tr("  总耗时：   {a:.2f} 秒 → {b:.2f} 秒（{p:+.0f}%）", "  Total time: {a:.2f} s → {b:.2f} s ({p:+.0f}%)", a=ow, b=nw, p=pct(ow, nw)))
    out(tr("  CPU 时间： {a:.2f} 秒 → {b:.2f} 秒（{p:+.0f}%）", "  CPU time:   {a:.2f} s → {b:.2f} s ({p:+.0f}%)", a=oc, b=nc, p=pct(oc, nc)))
    out(tr("  认出的行： {a} → {b}（{p:+.1f}%）", "  Lines read: {a} → {b} ({p:+.1f}%)", a=on, b=nn, p=pct(on, nn)))
    if only_old or only_new:
        out(tr("  不一样的行（- 只有 v0.3 认出，+ 只有新设置认出；最多各列 10 行）：",
               "  Lines that differ (- only v0.3, + only new settings; up to 10 each):"))
        for text, n in only_old.most_common(10):
            out(f"    - {text}" + (f"  ×{n}" if n > 1 else ""))
        for text, n in only_new.most_common(10):
            out(f"    + {text}" + (f"  ×{n}" if n > 1 else ""))
    else:
        out(tr("  两边认出的行完全一样", "  Both read exactly the same lines"))
    return {"old": total["old"], "new": total["new"], "only_old": only_old, "only_new": only_new, "lines": results}


def bench_ocr(folder: Path, new, out=print, make_ocr=None) -> dict | None:
    """同一组截图分别用 v0.3 的设置（不限线程、判断方向、放大到 736）和新设置做 OCR，比较耗时、CPU 时间和认出的行。

    三部分：
    1. 整张截图；
    2. 小区域：从每张截图里切几块有字的地方（像平时变化检测找到的区域，平时 OCR 的大多是这种）；
    3. 单行：比较「只识别」（ocr 规则 lines=1 的做法）和完整流程各要多久。
    make_ocr(settings) 给测试用；默认就是 OCR.from_settings。
    """
    from .ocr import OCR, V03

    make_ocr = make_ocr or OCR.from_settings
    files = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_TYPES) if folder.is_dir() else []
    images = [img for img in (icons.imread(f, cv2.IMREAD_COLOR) for f in files) if img is not None]
    if not images:
        out(tr("{d} 里没有能读的截图（PNG / JPG / BMP）", "No readable screenshots (PNG / JPG / BMP) in {d}", d=folder))
        return None
    old_set = V03
    out(tr("正在加载 OCR 模型...", "Loading OCR models..."))
    old, new_ocr = make_ocr(old_set), make_ocr(new)
    out(tr("v0.3 设置：{a}\n新设置：  {b}", "v0.3 settings: {a}\nNew settings:  {b}", a=_describe(old_set), b=_describe(new)))
    old.read(images[0]), new_ocr.read(images[0])  # 第一次运行要准备，不算进去

    whole = _compare(tr("整张截图（{n} 张）：", "Whole screenshots ({n}):", n=len(images)), images, old, new_ocr, out)
    regions, singles = [], []
    for img, lines in zip(images, whole["lines"]):
        regions += [_pad(img, l, REGION_PAD) for l in lines[:PER_IMAGE]]
        singles += [(l.text, _pad(img, l, LINE_PAD)) for l in lines if l.bottom - l.top >= 8 and "\n" not in l.text][:PER_IMAGE]
    result = {"whole": whole, "regions": None, "roi": None}
    if regions:
        result["regions"] = _compare(tr("小区域（{n} 块，从截图里切的有字的地方，像平时 OCR 的变化区域）：",
                                        "Small areas ({n}, cut from the screenshots where there is text, like the changed areas OCR usually gets):",
                                        n=len(regions)), regions, old, new_ocr, out)
    if singles:
        same = 0
        t_line = t_full = 0.0
        for text, box in singles:
            (got, _), wall, _ = _timed(lambda: new_ocr.read_roi(box, 1))
            t_line += wall
            same += got.replace(" ", "") == text.replace(" ", "")
            _, wall, _ = _timed(lambda: new_ocr.read(box))
            t_full += wall
        n = len(singles)
        roi = {"count": n, "line_ms": t_line / n * 1000, "full_ms": t_full / n * 1000, "same": same}
        result["roi"] = roi
        out(tr("\n单行（ocr 规则 lines=1 的做法，{n} 行，新设置）：", "\nSingle lines (how ocr rules with lines=1 work, {n} lines, new settings):", n=n))
        out(tr("  只识别：   平均 {a:.1f} 毫秒/行", "  Read only:  {a:.1f} ms per line on average", a=roi["line_ms"]))
        out(tr("  完整流程： 平均 {b:.1f} 毫秒/行", "  Full OCR:   {b:.1f} ms per line on average", b=roi["full_ms"]))
        out(tr("  只识别的结果和整张截图里认出的一样：{s} / {n} 行", "  Read-only result matches the whole-screenshot text: {s} / {n} lines", s=same, n=n))
    return result


def report(s, seconds: float) -> str:
    return "\n".join([
        tr("截屏方式 {b}", "Capture method {b}", b=s.backend),
        tr("  帧率：        {n:.1f} 帧/秒", "  Frame rate:        {n:.1f} fps", n=s.fps)
        + (tr("（dxgi 只在画面有变化时才算一帧）", " (dxgi only counts a frame when the picture changes)") if s.backend == "dxgi" else ""),
        tr("  截屏+涂黑：   平均 {n:.1f} 毫秒/帧", "  Capture+blackout:  {n:.1f} ms/frame on average", n=s.capture_ms),
        tr("  变化检测：    平均 {n:.1f} 毫秒/帧", "  Change detection:  {n:.1f} ms/frame on average", n=s.detect_ms),
        tr("  OCR：         平均 {n:.1f} 毫秒/区域", "  OCR:               {n:.1f} ms/region on average", n=s.ocr_ms) if s.ocr_ms
        else tr("  OCR：         这段时间没有要识别的区域", "  OCR:               no regions to read during this time"),
        tr("  丢帧：        {n}（{s:g} 秒内，分析来不及看就被新帧盖掉的帧）",
           "  Dropped frames:    {n} (in {s:g} s, overwritten by newer frames before analysis)", n=s.dropped_frames, s=seconds),
        tr("  丢弃的区域：  {n}（OCR 来不及做被丢掉的），结束时还在排队 {q} 个",
           "  Dropped regions:   {n} (OCR couldn't keep up), {q} still queued at the end", n=s.dropped_regions, q=s.ocr_queue),
    ])


def main(argv: list[str] | None = None) -> None:
    from .__main__ import ocr_workers
    from .ocr import OCR

    parser = argparse.ArgumentParser(prog="glance bench", description=tr("测一测本机截屏、变化检测、OCR 各有多快",
                                                                      "Measure how fast capture, change detection and OCR are on this PC"))
    parser.add_argument("--seconds", type=float, default=10.0, help=tr("每种截屏方式跑几秒，默认 10", "Seconds per capture method, default 10"))
    parser.add_argument("--monitor", type=int, default=0, help=tr("看哪块显示器：默认 0 = 所有显示器一起；1 = 主屏幕……", "Which monitor: 0 = all (default), 1 = main screen, ..."))
    parser.add_argument("--max-fps", type=float, default=MAX_FPS, help=tr("每秒最多截几帧，默认 {n:g}", "Most frames per second, default {n:g}", n=MAX_FPS))
    parser.add_argument("--model", nargs="*", default=None,
                        help=tr("改成测看图模型：后面写 Ollama 模型名（可以写几个）；不写名字就测配置里 builtin:scene / builtin:model 用的模型",
                                "Time vision models instead: list Ollama model names; without names, test the models used by builtin:scene / builtin:model"))
    parser.add_argument("--rounds", type=int, default=3, help=tr("--model：每个模型带图问几轮，默认 3", "--model: rounds with an image per model, default 3"))
    parser.add_argument("--ocr", type=Path, metavar="FOLDER",
                        help=tr("改成比较 OCR 设置：在这个文件夹里的截图上，分别用 v0.3 的设置和新设置做 OCR",
                                "Compare OCR settings instead: run OCR on the screenshots in this folder with the v0.3 settings and the new ones"))
    parser.add_argument("--threads", type=int, help=tr("--ocr：新设置用几个线程（不写 = 用配置里的 ocr_threads）",
                                                       "--ocr: threads for the new settings (default: ocr_threads from the config)"))
    parser.add_argument("--cls", choices=("on", "off"), help=tr("--ocr：新设置要不要判断文字方向（不写 = 用配置里的 ocr_cls）",
                                                               "--ocr: direction check for the new settings (default: ocr_cls from the config)"))
    parser.add_argument("--min-side", type=int, help=tr("--ocr：新设置把区域放大到多少（0 = 不放大；不写 = 用配置里的 ocr_min_side）",
                                                        "--ocr: enlarge areas to this size for the new settings (0 = don't; default: ocr_min_side from the config)"))
    args = parser.parse_args(argv)

    config = selection.read_config()
    ocr_set = ocr_settings(config)
    if args.ocr is not None:
        if args.threads is not None:
            if args.threads < 1:
                parser.error(tr("--threads 必须是 1 或更大", "--threads must be 1 or more"))
            ocr_set.threads = args.threads
        if args.cls is not None:
            ocr_set.cls = args.cls == "on"
        if args.min_side is not None:
            if args.min_side < 0:
                parser.error(tr("--min-side 必须是 0 或更大", "--min-side must be 0 or more"))
            ocr_set.min_side = args.min_side
        bench_ocr(args.ocr, ocr_set)
        return
    sel = selection.load() or selection.Selection()
    if args.model is not None:
        models = [{"provider": "ollama", "model": m} for m in args.model] or config_models(config)
        if not models:
            parser.error(tr("没写模型名，配置里也没有打开 builtin:scene 或 builtin:model",
                            "No model names given, and neither builtin:scene nor builtin:model is on in the config"))
        print(tr("正在截一帧画面（屏蔽的窗口照常涂黑）...", "Capturing one frame (hidden windows blacked out as usual)..."))
        image = grab_frame(sel, args.monitor)
        if image is None:
            print(tr("没截到画面，只测纯文字。", "Couldn't capture a frame; testing text only."))
        bench_models(models, image, max(args.rounds, 1))
        return
    workers = ocr_workers(config)
    allow = sel.mode == selection.ALLOW
    names = backends.WINDOW_BACKENDS if allow else backends.SCREEN_BACKENDS
    print(tr("正在加载 OCR 模型（第一次运行会自动下载，请稍等）...", "Loading OCR models (downloaded automatically on the first run, please wait)..."))
    mode = tr("白名单", "Allow") if allow else tr("黑名单", "Deny")
    print(tr("{m}模式，每种截屏方式跑 {s:g} 秒。测的时候请一直滚动网页或拖动窗口，让画面一直有变化。",
             "{m} mode, {s:g} seconds per capture method. Keep scrolling a web page or dragging a window so the screen keeps changing.",
             m=mode, s=args.seconds))
    for name in names:
        print(tr("\n正在测 {n} ...", "\nTesting {n} ...", n=name), flush=True)
        try:
            source = backends.create_window(name) if allow else backends.create_screen(name, args.monitor)
            stats = run_one(source, args.monitor, args.seconds, sel, lambda: OCR.from_settings(ocr_set), workers, args.max_fps)
        except Exception as e:
            print(tr("{n} 用不了：{e}", "{n} is not usable: {e}", n=name, e=e))
            continue
        print(report(stats, args.seconds), flush=True)
