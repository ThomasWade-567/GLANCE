"""这张图整个是什么（和认背景一起用，见 background.py）：雕塑、海报、地图、月亮、烟花……

检测模型和分割模型都只能在自己认识的类里选，这些不在里面。SigLIP 不用框也能说出一整张图像什么，
所以先在屏幕上找出一张张图片（find），再问 SigLIP 每张图整个最像什么；整块屏幕也算一张（全屏的视频、游戏）。
检测模型认识的名字（vocab）也一起比：框没找对、把握不够而漏掉的，看整张图常常认得出来。

- 要在所有名字里最像，也比「有人的照片」「软件窗口」「网页」更像才报；vocab 里的名字还要领先第二名一截。说不清就不说。
- 说的是整张图，不是图里某个角落的小东西；框是整张图的框。不放像真人的（假人模特），免得等于说那里有人。
"""

import cv2
import numpy as np

from .labels import Labeler, changed, thumb

NAMES = {  # 我们用的名字 -> 拿去和画面比的说法
    "statue": ["a photo of a statue", "a photo of a sculpture"], "poster": ["a poster with a picture and big text"],
    "billboard": ["a photo of a billboard"], "painting": ["a painting"],
    "cartoon": ["a cartoon picture", "a page of a comic book"], "drawing": ["a pencil drawing"],
    "map": ["a map"], "leaves": ["a close-up photo of leaves"], "toy figure": ["a photo of a toy figure"], "graffiti": ["a photo of graffiti on a wall"],
    "tower": ["a photo of a tower"], "mirror": ["a photo of a mirror"], "rug": ["a photo of a rug"], "diagram": ["a diagram"],
    "robot": ["a photo of a robot"], "trophy": ["a photo of a trophy"], "fountain": ["a photo of a fountain"],
    "ruins": ["a photo of ancient ruins"], "cave": ["a photo of a cave"], "coral reef": ["a photo of a coral reef"], "fire": ["a photo of fire"],
    "fireworks": ["a photo of fireworks"], "moon": ["a photo of the moon"], "rainbow": ["a photo of a rainbow"], "lightning": ["a photo of lightning"]}
RIVALS = ("a photo of a person", "a photo of people", "a photo of a crowd", "a screenshot of a computer program window", "a web page with text")
LIKE = 0.1  # NAMES 里的名字：至少这么像才报
VOCAB_LIKE, VOCAB_LEAD = 0.12, 0.02  # vocab 里的名字：至少这么像，而且领先第二名这么多
STILL = 0.01  # 同一张图变化不到这么多：用上次的结果，不再问
SCORE = 0.9  # 写给 AI 的把握：公开照片上看过的，大约九成多是对的（SigLIP 给的数不是把握）
CELL = 16  # 找图片时，屏幕缩到 960 宽，按这么大的小格看
WIDTH = 960
PLAIN = 0.4  # 一格里有这么多像素是同一个颜色：是底色或字，不是照片
MIN_SHARE = 0.04  # 图片至少占屏幕这么大
FILL = 0.6  # 图片是长方形的：找到的那片要填满自己的框这么多
MOST = 4  # 一次最多看这么多张，大的先看


def find(bgr: np.ndarray) -> list[list[int]]:
    """屏幕上一张张图片的框 [x, y, w, h]，大的在前；最后加上整块屏幕。"""
    height, width = bgr.shape[:2]
    rows, cols = max(round(WIDTH * height / width / CELL), 1), WIDTH // CELL
    gray = cv2.cvtColor(cv2.resize(bgr, (cols * CELL, rows * CELL), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2GRAY)
    cells = gray.reshape(rows, CELL, cols, CELL).swapaxes(1, 2).reshape(rows * cols, -1)
    counts = np.zeros((rows * cols, 256), np.int32)
    np.add.at(counts, (np.arange(rows * cols)[:, None], cells), 1)
    page = int(np.bincount(gray.ravel(), minlength=256).argmax())  # 整块屏幕最多的颜色：页面的底色
    busy = counts.max(axis=1) < PLAIN * CELL * CELL
    other = counts[:, page] < 0.2 * CELL * CELL  # 底色不是页面底色的地方：海报、卡通这些大片单色的图
    found: list[list[int]] = []
    for mask in (busy, other):
        grid = cv2.morphologyEx(mask.reshape(rows, cols).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=4)
        for x, y, w, h, area in stats[1:]:
            if w * h < MIN_SHARE * rows * cols or w * h > 0.9 * rows * cols or area < FILL * w * h:
                continue
            box = [round(x * width / cols), round(y * height / rows), round(w * width / cols), round(h * height / rows)]
            if not any(_same(box, f) for f in found):
                found.append(box)
    found.sort(key=lambda b: -b[2] * b[3])
    return found[:MOST - 1] + [[0, 0, width, height]]


def _same(a: list[int], b: list[int]) -> bool:
    w, h = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]), min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both >= 0.7 * (a[2] * a[3] + b[2] * b[3] - both)


class Pictures:
    """look(图片) -> 每张图是什么：[{"name", "score", "bbox", "background": True}]。

    labeler：看图的那一半和别处共用；vocab：{名字: SigLIP 向量}，从 objects.Namer 拿现成的。"""

    def __init__(self, siglip_dir, vocab: dict[str, np.ndarray], device: str = "auto", threads: int = 4, labeler=None):
        texts = [(t, [t]) for ts in NAMES.values() for t in ts] + [(t, [t]) for t in RIVALS]
        self.labeler = labeler or Labeler(texts, siglip_dir, device, threads)
        vocab = {n: v for n, v in vocab.items() if n not in NAMES}
        self.names = [n for n, ts in NAMES.items() for _ in ts] + [None] * len(RIVALS) + list(vocab)  # None：不报
        self.own = len(self.names) - len(vocab)
        self.vectors = np.concatenate([self.labeler.text_embs, np.stack(list(vocab.values()))]) if vocab else self.labeler.text_embs
        self.last: list[tuple[list[int], np.ndarray, str | None]] = []  # 上次看的 (框, 缩略图, 名字)

    def look(self, bgr: np.ndarray) -> list[dict]:
        seen, out = [], []
        for box in find(bgr):
            x, y, w, h = box
            part = bgr[y:y + h, x:x + w]
            small = thumb(part)
            # 留着问的时候的缩略图，慢慢变的画面才会变到要再问一次
            old = next((o for o in self.last if _same(o[0], box) and changed(small, o[1]) < STILL), None)
            seen.append(old or (box, small, self._name(self.labeler.embed([part])[0])))
            name = seen[-1][2]
            if name and not any(o["name"] == name for o in out):
                out.append({"name": name, "score": SCORE, "bbox": box, "background": True})
        self.last = seen
        return out

    def _name(self, emb: np.ndarray) -> str | None:
        like = self.vectors @ emb
        best = int(like.argmax())
        name = self.names[best]
        if name is None:
            return None
        second = max(float(v) for v, n in zip(like, self.names) if n != name)
        ok = like[best] >= LIKE if best < self.own else like[best] >= VOCAB_LIKE and like[best] - second >= VOCAB_LEAD
        return name if ok else None
