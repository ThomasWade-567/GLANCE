"""图标包工具。

    python -m glance icon-capture --pack <包名> [--name <图标名>]
        在屏幕上框选一块区域，存成图标 PNG（icons/<包名>/<图标名>.png）。
    python -m glance icon-test <截图.png> [--pack <包名>] [--scale 100]
        用一张截图测试图标包：打印找到了什么、得分多少；没找到的图标也打印最高得分，方便调阈值。
"""

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

from . import icons, selection
from .i18n import tr


def _dirs_and_packs(pack: str | None) -> tuple[list[Path], list[str]]:
    config = selection.read_config()
    dirs, names = icons.parse_config(config, selection.CONFIG_PATH.resolve().parent)
    return dirs, ([pack] if pack else names)


# ---- icon-test ----

def best_score(img: np.ndarray, templates: list[icons.Template]) -> float:
    """这些模板在图里的最高得分（不管阈值）。"""
    best = 0.0
    for tpl in templates:
        th, tw = tpl.image.shape[:2]
        if img.shape[0] < th or img.shape[1] < tw:
            continue
        best = max(best, float(icons.similarity(img, tpl).max()))
    return best


def test(image: Path, pack_names: list[str], dirs: list[Path], scale: float) -> int:
    """返回找到的图标总数。"""
    img = icons.imread(image, cv2.IMREAD_COLOR)
    if img is None:
        print(tr("读不了图片：{p}", "Can't read image: {p}", p=image))
        return 0
    print(tr("截图：{p}（{w}x{h}），按屏幕缩放 {s:g}% 准备图标", "Screenshot: {p} ({w}x{h}), preparing icons for {s:g}% screen scaling",
             p=image, w=img.shape[1], h=img.shape[0], s=scale))
    total = 0
    for name in pack_names:
        path = icons.find_pack(name, dirs)
        if path is None:
            print(tr("\n找不到图标包 {n}（在 {d} 里找过）", "\nIcon pack {n} not found (looked in {d})",
                     n=name, d=tr("、", ", ").join(str(d) for d in dirs)))
            continue
        pack = icons.load_pack(path)
        templates = pack.templates(scale)
        found, _ = icons.find(img, templates, pack.threshold, budget=None)
        print(tr("\n图标包 {n}：{c} 个图标，阈值 {t:g}", "\nIcon pack {n}: {c} icons, threshold {t:g}", n=pack.name, c=len(pack.icons), t=pack.threshold))
        for f in sorted(found, key=lambda f: (f.name, f.bbox[1], f.bbox[0])):
            x, y, w, h = f.bbox
            print(tr("  找到 {n}  得分 {s:.3f}  位置 ({x},{y})  大小 {w}x{h}", "  Found {n}  score {s:.3f}  at ({x},{y})  size {w}x{h}",
                     n=f.name, s=f.score, x=x + w // 2, y=y + h // 2, w=w, h=h))
        total += len(found)
        missing = [n for n in pack.icons if n not in {f.name for f in found}]
        for n in missing:
            score = best_score(img, [t for t in templates if t.name == n])
            print(tr("  没找到 {n}  最高得分 {s:.3f}", "  Not found {n}  best score {s:.3f}", n=n, s=score))
    print(tr("\n共找到 {n} 个", "\nFound {n} in total", n=total))
    return total


# ---- icon-capture ----

def capture(pack: str, name: str | None, dirs: list[Path]) -> Path | None:
    """全屏显示一张截图，让用户拖一个框，把框里的部分存成图标。返回保存的路径；取消返回 None。"""
    import tkinter as tk
    from tkinter import simpledialog

    import mss

    from . import windows

    with mss.mss() as sct:  # mss 会把程序设成「感知 DPI」，坐标都是真实像素
        mon = sct.monitors[0]
        shot = np.asarray(sct.grab(mon))[:, :, :3].copy()  # BGR
    # 和正常运行一样：屏蔽的软件先涂黑，再显示、再存图
    selection.black_out_saved(shot, windows.list_windows(), mon, windows.overlay_rects())

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.geometry(f"{mon['width']}x{mon['height']}+{mon['left']}+{mon['top']}")
    _, png = cv2.imencode(".png", shot)
    photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
    canvas = tk.Canvas(root, width=mon["width"], height=mon["height"], highlightthickness=0, cursor="crosshair")
    canvas.pack()
    canvas.create_image(0, 0, image=photo, anchor="nw")
    canvas.create_text(mon["width"] // 2, 30, text=tr("拖动鼠标框选图标，松开后输入名字；按 Esc 取消", "Drag a box around an icon, then type a name; press Esc to cancel"),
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
        if r - l >= icons.MIN_SIZE and b - t >= icons.MIN_SIZE:
            state["box"] = (l, t, r, b)
            root.quit()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", release)
    root.bind("<Escape>", lambda e: root.quit())
    root.focus_force()
    root.mainloop()

    path = None
    root.withdraw()  # 先把全屏截图藏起来，下面的输入框才不会被挡住
    if state["box"]:
        l, t, r, b = state["box"]
        folder = (icons.find_pack(pack, dirs) or dirs[0] / pack)
        if not name:
            n = 1
            while (folder / f"icon{n}.png").exists():
                n += 1
            name = simpledialog.askstring(tr("图标名字", "Icon name"), tr("给这个图标起个名字（会作为文件名）：", "Name this icon (used as the file name):"),
                                          initialvalue=f"icon{n}", parent=root)
        if name:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{name}.png"
            icons.imwrite(path, shot[t:b, l:r])
            try:  # 框的那块屏幕的缩放：几块屏幕可能各不一样
                scale = windows.screen_scale({"left": l + mon["left"], "top": t + mon["top"], "width": r - l, "height": b - t})
            except Exception:
                scale = None
            meta_file = folder / "pack.json"
            if not meta_file.exists() and scale:
                # 记下截图时屏幕的缩放比例，以后在别的缩放下也能找到
                meta_file.write_text(json.dumps({"scale": scale}, indent=2) + "\n", encoding="utf-8")
    root.destroy()
    return path


def main(argv: list[str]) -> None:
    command, rest = argv[0], argv[1:]
    if command == "icon-test":
        parser = argparse.ArgumentParser(prog="glance icon-test", description=tr("用一张截图测试图标包", "Test icon packs on a screenshot"))
        parser.add_argument("image", type=Path, help=tr("截图文件（PNG/JPG）", "Screenshot file (PNG/JPG)"))
        parser.add_argument("--pack", help=tr("只测这个图标包；不写 = 测配置里 icon_packs 启用的", "Test only this pack; default: the packs in icon_packs"))
        parser.add_argument("--scale", type=float, default=100, help=tr("截图时屏幕的 Windows 缩放（%%），默认 100", "Windows scaling (%%) of the screen the screenshot was taken on, default 100"))
        args = parser.parse_args(rest)
        dirs, names = _dirs_and_packs(args.pack)
        if not names:
            parser.error(tr("没有要测的图标包：用 --pack 指定，或者在 glance-config.json 里写 icon_packs",
                            "No icon pack to test: use --pack, or set icon_packs in glance-config.json"))
        test(args.image, names, dirs, args.scale)
    else:
        parser = argparse.ArgumentParser(prog="glance icon-capture", description=tr("在屏幕上框选一块区域，存成图标", "Select an area of the screen and save it as an icon"))
        parser.add_argument("--pack", required=True, help=tr("存到哪个图标包（icons/<包名>/）", "Icon pack to save into (icons/<pack>/)"))
        parser.add_argument("--name", help=tr("图标名字；不写会弹窗问", "Icon name; asked in a dialog if omitted"))
        args = parser.parse_args(rest)
        dirs, _ = _dirs_and_packs(None)
        path = capture(args.pack, args.name, dirs)
        print(tr("已保存：{p}", "Saved: {p}", p=path) if path else tr("已取消。", "Cancelled."))
