"""测试录像的读写。一段录像是一个文件夹：

    clip.jsonl   第一行是录制信息；之后每行是「画面变了」（frame）或「窗口变了」（windows）
    pixels.bin   变了的那些小块画面：小块无损（PNG），大块（视频、游戏）用高质量 JPEG，省硬盘

看录像里的画面：python -m eval.clip <录像文件夹> --every 5    （每 5 秒存一张图到录像文件夹的 stills 里）
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from glance.windows import Window

TILE = 64  # 按这么大的格子找变了的地方
LOSSY_SHARE = 0.15  # 一块变化占整个画面这么多以上，就用 JPEG
JPEG_QUALITY = 92


def changed_boxes(old: np.ndarray, new: np.ndarray) -> list[tuple[int, int, int, int]]:
    """两帧之间变了的范围 [(左, 上, 宽, 高)]，一个像素不同也算。"""
    h, w = new.shape[:2]
    diff = (old != new).any(axis=2)
    tiles = np.logical_or.reduceat(np.logical_or.reduceat(diff, range(0, h, TILE), axis=0), range(0, w, TILE), axis=1)
    n, _, stats, _ = cv2.connectedComponentsWithStats(tiles.astype(np.uint8), connectivity=8)
    out = []
    for x, y, bw, bh, _ in stats[1:n]:
        l, t = int(x) * TILE, int(y) * TILE
        out.append((l, t, min(int(x + bw) * TILE, w) - l, min(int(y + bh) * TILE, h) - t))
    return out


class ClipWriter:
    def __init__(self, folder: Path, info: dict):
        folder.mkdir(parents=True, exist_ok=True)
        self._lines = open(folder / "clip.jsonl", "w", encoding="utf-8")
        self._bin = open(folder / "pixels.bin", "wb")
        self._last: np.ndarray | None = None
        self._last_windows = None
        self.size = 0
        self._write(info)

    def _write(self, d: dict) -> None:
        self._lines.write(json.dumps(d, ensure_ascii=False) + "\n")

    def frame(self, t: float, pixels: np.ndarray) -> None:
        h, w = pixels.shape[:2]
        boxes = [(0, 0, w, h)] if self._last is None else changed_boxes(self._last, pixels)
        patches = []
        for x, y, bw, bh in boxes:
            lossy = self._last is not None and bw * bh > LOSSY_SHARE * w * h
            args = (".jpg", [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]) if lossy else (".png", [cv2.IMWRITE_PNG_COMPRESSION, 1])
            data = cv2.imencode(args[0], pixels[y:y + bh, x:x + bw], args[1])[1].tobytes()
            self._bin.write(data)
            patches.append([x, y, bw, bh, self.size, len(data)])
            self.size += len(data)
        self._last = pixels.copy()
        if patches:
            self._write({"t": round(t, 3), "frame": patches})

    def windows(self, t: float, fg: int, windows: list[Window]) -> None:
        now = {"fg": fg, "windows": [asdict(w) for w in windows]}
        if now != self._last_windows:
            self._last_windows = now
            self._write({"t": round(t, 3), **now})

    def close(self) -> None:
        self._lines.close()
        self._bin.close()


class ClipReader:
    """按时间往前放。go(t) 走到第 t 秒，之后 pixels、windows、fg 就是那一刻的样子。"""

    def __init__(self, folder: Path):
        with open(folder / "clip.jsonl", encoding="utf-8") as f:
            self.info = json.loads(f.readline())
            self._steps = [json.loads(line) for line in f if line.strip()]
        self._bin = open(folder / "pixels.bin", "rb")
        self._next = 0
        self.pixels: np.ndarray | None = None
        self.windows: list[Window] = []
        self.fg = 0

    @property
    def seconds(self) -> float:
        return self.info["seconds"]

    def front_app(self, t: float) -> str | None:
        """第 t 秒时前台窗口是哪个程序；查不到是 None。"""
        app = None
        for step in self._steps:
            if step["t"] > t:
                break
            if "windows" in step:
                app = next((w["app"] for w in step["windows"] if w["hwnd"] == step["fg"]), None)
        return app

    def go(self, t: float) -> bool:
        """返回画面有没有变。"""
        moved = False
        while self._next < len(self._steps) and self._steps[self._next]["t"] <= t:
            step = self._steps[self._next]
            self._next += 1
            if "windows" in step:
                self.fg = step["fg"]
                self.windows = [Window(**{**w, "rect": tuple(w["rect"])}) for w in step["windows"]]
                continue
            for x, y, w, h, start, size in step["frame"]:
                self._bin.seek(start)
                img = cv2.imdecode(np.frombuffer(self._bin.read(size), np.uint8), cv2.IMREAD_COLOR)
                if self.pixels is None:
                    self.pixels = img
                else:
                    self.pixels[y:y + h, x:x + w] = img
            moved = True
        return moved

    def close(self) -> None:
        self._bin.close()


def stills(folder: Path, every: float) -> list[Path]:
    clip = ClipReader(folder)
    out = folder / "stills"
    out.mkdir(exist_ok=True)
    paths, t = [], 0.0
    while t <= clip.seconds:
        clip.go(t)
        if clip.pixels is not None:
            path = out / f"{t:05.1f}.png"
            path.write_bytes(cv2.imencode(".png", clip.pixels)[1].tobytes())  # imwrite 在 Windows 上写不了中文路径
            paths.append(path)
        t += every
    clip.close()
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m eval.clip", description="Save still pictures from a recorded clip")
    parser.add_argument("clip", type=Path)
    parser.add_argument("--every", type=float, default=5.0, help="seconds between pictures (default 5)")
    args = parser.parse_args()
    for p in stills(args.clip, args.every):
        print(p)
