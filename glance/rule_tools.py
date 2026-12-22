"""规则包工具。

    python -m glance rule-capture --pack <包名> [--name <规则名>] [--kind color|gauge|template|ocr] [--direction up]
        在定格的屏幕截图上框选一块区域：自动认出是哪个程序的窗口，把位置换算成基准分辨率，
        取框里的主要颜色，写成一条规则加进 rules/<包名>/pack.json（template 规则另存一张 PNG）。
    python -m glance rule-test <截图.png> [--pack <包名>]
        用一张截图测试规则包：截图要是整个窗口内容区（不含标题栏），打印每条规则看到了什么。
"""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from . import icons, rules, selection
from .i18n import tr


def _dirs_and_packs(pack: str | None) -> tuple[list[Path], list[str]]:
    config = selection.read_config()
    dirs, names = rules.parse_config(config, selection.CONFIG_PATH.resolve().parent)
    return dirs, ([pack] if pack else names)


def main_color(patch: np.ndarray) -> str:
    """框里最多的那种颜色，写成 "#rrggbb"。先把颜色粗分成 16 级找出最多的一组，再取这组的平均值。"""
    flat = patch.reshape(-1, 3).astype(np.int32)
    bins = flat // 16
    keys = bins[:, 0] * 256 + bins[:, 1] * 16 + bins[:, 2]
    top = np.bincount(keys).argmax()
    b, g, r = flat[keys == top].mean(axis=0).round().astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def to_base(box: tuple[int, int, int, int], client: tuple[int, int, int, int], base: tuple[int, int]) -> list[int]:
    """虚拟桌面上的框 (左, 上, 右, 下) → 按 base 大小写的 [x, y, 宽, 高]。"""
    l, t, r, b = box
    cl, ct, cr, cb = client
    sx, sy = base[0] / max(cr - cl, 1), base[1] / max(cb - ct, 1)
    return [round((l - cl) * sx), round((t - ct) * sy), max(round((r - l) * sx), 1), max(round((b - t) * sy), 1)]


def make_rule(name: str, kind: str, roi: list[int], patch: np.ndarray, direction: str) -> dict:
    """根据框出来的画面写一条规则（之后可以在 pack.json 里再改）。"""
    rule: dict = {"name": name, "kind": kind, "roi": roi}
    if kind in ("color", "gauge"):
        rule["color"] = main_color(patch)
    if kind == "gauge":
        rule["direction"] = direction
        rule["text"] = f"{name} {{value}}%"
    if kind == "template":
        rule["template"] = f"{name}.png"
    return rule


def add_rule(folder: Path, app: str, rule: dict) -> Path:
    """把规则加进 pack.json（没有就新建；同名规则会被替换），返回 pack.json 的路径。"""
    folder.mkdir(parents=True, exist_ok=True)
    meta_file = folder / "pack.json"
    meta = {"apps": [], "base": list(rules.DEFAULT_BASE), "rules": []}
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if app and app not in [a.lower() for a in meta.setdefault("apps", [])]:
        meta["apps"].append(app)
    meta["rules"] = [r for r in meta.setdefault("rules", []) if r.get("name") != rule["name"]] + [rule]
    meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta_file


# ---- rule-capture ----

def capture(pack: str, name: str | None, kind: str, direction: str, dirs: list[Path]) -> Path | None:
    """全屏显示一张截图，让用户框一块区域，写成一条规则。返回 pack.json 的路径；取消返回 None。"""
    import tkinter as tk
    from tkinter import simpledialog

    import mss

    from . import windows

    with mss.mss() as sct:  # mss 会把程序设成「感知 DPI」，坐标都是真实像素
        mon = sct.monitors[0]
        shot = np.asarray(sct.grab(mon))[:, :, :3].copy()  # BGR
    all_wins = windows.list_windows()  # 先记下来，免得算上自己的窗口
    # 和正常运行一样：屏蔽的软件先涂黑，再显示、再存图
    selection.black_out_saved(shot, all_wins, mon, windows.overlay_rects())
    keeps = (selection.load() or selection.Selection()).keeps
    wins = [w for w in all_wins if not w.minimized and not w.click_through]

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.geometry(f"{mon['width']}x{mon['height']}+{mon['left']}+{mon['top']}")
    _, png = cv2.imencode(".png", shot)
    photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
    canvas = tk.Canvas(root, width=mon["width"], height=mon["height"], highlightthickness=0, cursor="crosshair")
    canvas.pack()
    canvas.create_image(0, 0, image=photo, anchor="nw")
    canvas.create_text(mon["width"] // 2, 30, text=tr("在游戏窗口里拖动鼠标框选要看的区域（比如血条），松开后输入规则名；按 Esc 取消",
                                                     "Drag a box inside the game window around what to watch (e.g. a health bar), then type a rule name; Esc cancels"),
                       fill="yellow", font=("Microsoft YaHei", 16))
    state = {"start": None, "rect": None, "box": None}

    def press(e):
        state["start"] = (e.x, e.y)
        if state["rect"]:
            canvas.delete(state["rect"])
        state["rect"] = canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="red", width=1)

    def drag(e):
        if state["start"]:
            x0, y0 = state["start"]
            canvas.coords(state["rect"], x0, y0, e.x, e.y)

    def release(e):
        if not state["start"]:
            return
        x0, y0 = state["start"]
        l, t, r, b = min(x0, e.x), min(y0, e.y), max(x0, e.x), max(y0, e.y)
        if r - l >= 2 and b - t >= 2:
            state["box"] = (l, t, r, b)
            root.quit()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", release)
    root.bind("<Escape>", lambda e: root.quit())
    root.focus_force()
    root.mainloop()
    root.withdraw()  # 先把全屏截图藏起来，下面的输入框才不会被挡住

    result = None
    if state["box"]:
        l, t, r, b = state["box"]
        vl, vt, vr, vb = l + mon["left"], t + mon["top"], r + mon["left"], b + mon["top"]  # 虚拟桌面坐标
        cx, cy = (vl + vr) // 2, (vt + vb) // 2
        win = next((w for w in wins if w.rect[0] <= cx < w.rect[2] and w.rect[1] <= cy < w.rect[3]), None)
        if win is None:
            print(tr("框的位置不在任何窗口里。", "The box is not inside any window."))
        elif not keeps(win.app):
            print(tr("{app} 是你屏蔽的软件，Glance 不会看它，没有写规则。", "{app} is an app you hid; GLANCE won't look at it, so no rule was written.",
                     app=win.app))
        else:
            client = windows.client_rect(win.hwnd) or win.rect
            folder = rules.find_pack(pack, dirs) or dirs[0] / pack
            base = rules.DEFAULT_BASE
            meta_file = folder / "pack.json"
            if meta_file.exists():
                base = tuple(json.loads(meta_file.read_text(encoding="utf-8")).get("base", base))
            if not name:
                name = simpledialog.askstring(tr("规则名", "Rule name"), tr("给这条规则起个名字（英文字母、数字、下划线）：",
                                                                         "Name this rule (letters, digits, underscores):"),
                                              initialvalue=kind, parent=root)
            if name:
                patch = shot[t:b, l:r]
                roi = to_base((vl, vt, vr, vb), client, base)
                rule = make_rule(name, kind, roi, patch, direction)
                if kind == "template":
                    folder.mkdir(parents=True, exist_ok=True)
                    icons.imwrite(folder / f"{name}.png", patch)
                result = add_rule(folder, win.app, rule)
                print(tr("窗口：{app}，内容区 {w}x{h}；规则：", "Window: {app}, content area {w}x{h}; rule:",
                         app=win.app, w=client[2] - client[0], h=client[3] - client[1]))
                print("  " + json.dumps(rule, ensure_ascii=False))
    root.destroy()
    return result


# ---- rule-test ----

def test(image: Path, pack_names: list[str], dirs: list[Path]) -> int:
    """返回成立的规则条数。"""
    img = icons.imread(image, cv2.IMREAD_COLOR)
    if img is None:
        print(tr("读不了图片：{p}", "Can't read image: {p}", p=image))
        return 0
    h, w = img.shape[:2]
    print(tr("截图：{p}（{w}x{h}），当作整个窗口内容区", "Screenshot: {p} ({w}x{h}), treated as the whole window content area", p=image, w=w, h=h))

    def crop(x, y, cw, ch):
        if x < 0 or y < 0 or x + cw > w or y + ch > h:
            return None
        return img[y:y + ch, x:x + cw]

    total = 0
    reader = None  # 有 ocr 规则时才加载 OCR
    for name in pack_names:
        path = rules.find_pack(name, dirs)
        if path is None:
            print(tr("\n找不到规则包 {n}（在 {d} 里找过）", "\nRule pack {n} not found (looked in {d})",
                     n=name, d=tr("、", ", ").join(str(d) for d in dirs)))
            continue
        try:
            pack, notes = rules.load_pack(path)
        except rules.RuleError as e:
            print(tr("\n规则包 {n} 有错：{e}", "\nRule pack {n} has an error: {e}", n=name, e=e))
            continue
        for note in notes:
            print(note)
        print(tr("\n规则包 {n}：{c} 条规则", "\nRule pack {n}: {c} rules", n=pack.name, c=len(pack.rules)))
        if reader is None and any(r.kind == "ocr" for r in pack.rules):
            from . import ocr

            print(tr("正在加载 OCR 模型...", "Loading OCR models..."))
            reader = ocr.OCR.from_settings(ocr.settings(selection.read_config()))
        readings = rules.read_rules(pack, crop, (0, 0, w, h), rules.TemplateCache(), ocr=reader)
        for rule in pack.rules:
            r = readings.get(rule.name)
            if r is None:
                print(tr("  {n}（{k}）：区域在截图外面，没法看", "  {n} ({k}): area is outside the screenshot", n=rule.name, k=rule.kind))
                continue
            parts = []
            if r.hit is not None:
                parts.append(tr("成立", "yes") if r.hit else tr("不成立", "no"))
                total += bool(r.hit)
            if r.value is not None:
                parts.append(tr("数值 {v:g}", "value {v:g}", v=r.value))
            if r.text is not None:
                parts.append(tr("读到「{t}」", "read \"{t}\"", t=r.text))
            if r.score is not None:
                parts.append(tr("置信度 {s:.3f}", "confidence {s:.3f}", s=r.score) if rule.kind == "ocr"
                             else tr("相似度 {s:.3f}", "score {s:.3f}", s=r.score))
            where = tr("  位置 {b}", "  at {b}", b=list(r.bbox)) if r.bbox else ""
            print(f"  {rule.name} ({rule.kind}): " + ", ".join(parts) + where)
    return total


def main(argv: list[str]) -> None:
    command, rest = argv[0], argv[1:]
    if command == "rule-test":
        parser = argparse.ArgumentParser(prog="glance rule-test", description=tr("用一张截图测试规则包", "Test rule packs on a screenshot"))
        parser.add_argument("image", type=Path, help=tr("截图文件（PNG/JPG），要是整个窗口内容区", "Screenshot file (PNG/JPG) of the whole window content area"))
        parser.add_argument("--pack", help=tr("只测这个规则包；不写 = 测配置里 rule_packs 启用的", "Test only this pack; default: the packs in rule_packs"))
        args = parser.parse_args(rest)
        dirs, names = _dirs_and_packs(args.pack)
        if not names:
            parser.error(tr("没有要测的规则包：用 --pack 指定，或者在 glance-config.json 里写 rule_packs",
                            "No rule pack to test: use --pack, or set rule_packs in glance-config.json"))
        test(args.image, names, dirs)
    else:
        parser = argparse.ArgumentParser(prog="glance rule-capture", description=tr("在屏幕上框选一块区域，写成一条规则",
                                                                                     "Select an area of the screen and turn it into a rule"))
        parser.add_argument("--pack", required=True, help=tr("加到哪个规则包（rules/<包名>/）", "Rule pack to add to (rules/<pack>/)"))
        parser.add_argument("--name", help=tr("规则名；不写会弹窗问", "Rule name; asked in a dialog if omitted"))
        parser.add_argument("--kind", choices=rules.KINDS, default="color",
                            help=tr("规则种类，默认 color", "Rule kind, default color"))
        parser.add_argument("--direction", choices=rules.DIRECTIONS, default="right",
                            help=tr("gauge 规则：条从哪边往哪边涨，默认 right（从左往右）", "gauge rules: which way the bar grows, default right (left to right)"))
        args = parser.parse_args(rest)
        dirs, _ = _dirs_and_packs(None)
        path = capture(args.pack, args.name, args.kind, args.direction, dirs)
        print(tr("已写入：{p}", "Written: {p}", p=path) if path else tr("已取消。", "Cancelled."))
