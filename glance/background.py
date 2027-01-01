"""认背景（builtin:objects 的 background 选项）：树、天空、山、水、房子、路、门窗、楼梯这些。

物体检测模型（objects.py）只会框一件一件的东西，对这些没有清楚边界的几乎一个都不报。这里用一个分割模型把整块屏幕看一遍，
每一小格算出最像什么，占地够大、够像的才报：

- 模型是 EoMT small（埃因霍温理工，MIT），COCO 的 133 类，约 96 MB，只在本机跑，画面不出电脑。
  model.onnx 由官方权重转换而来，输出多合并了一步：[1, 类, 高, 宽]，每一小格像每一类的程度。
- 只取它认的背景（NAMES）。一件一件的东西仍然听检测模型的：它认动物、家具不如 D-FINE。人不取（公平原则）。
- 复查：把认出的每一块单独留下、别处涂灰，给 SigLIP 看（和 objects.py 用的是同一个模型）。像「纸箱、墙、游戏背包界面」这些
  （OTHER）明显多过像这个名字的，丢掉。分割模型只能在 133 类里选，遇到不认识的画面会硬说一个。
- 网页、文档的底色有时会被当成天空：一块地方大半是同一个颜色的，当作界面，不报。
"""

import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .labels import SIZE as SIGLIP_SIZE, Labeler, open_session

FOLDER = "eomt-small"
MODEL_FILES = {"model.onnx": "eomt-small.onnx"}  # 本地文件名 -> 下载地址里的文件名
SIZE_MB = 96  # 下载前告诉用户有多大
MODEL_URL = "https://github.com/ThomasWade-567/GLANCE/releases/download/models/"
SIZE = 640  # 模型的输入：整块屏幕压成 640×640
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
MIN_SHARE = 0.006  # 占屏幕这么大才报
MIN_SCORE = 0.5  # 这块地方平均要这么像
CELL_SCORE = 0.3  # 没有内容的一小格（见 PLAIN），最像的那一类连这么多都没有：什么都不算。黑边、网页空白处哪一类都不像，硬挑一个常常挑到树，把真的树也拖下水
PLAIN = 4  # 一小格和旁边的灰度最多差这么多：没有内容
TOP_SCORE = 0.95  # 模型给的数会超过 1；看过的照片里大约 95% 是对的，最多就写这么多
FLAT = 0.5  # 一块地方有这么多是同一个灰度：多半是网页、窗口的底色
NAMES = {  # 模型的类别号 -> 我们用的名字；分得太细、来回跳的合成一个（house / roof / building）
    82: "bridge", 85: "curtain", 86: "door", 88: "flower", 89: "fruit", 91: "building", 93: "mirror", 97: "sports field", 98: "railroad",
    99: "river", 100: "road", 101: "building", 102: "sand", 103: "sea", 104: "shelf", 105: "snow", 106: "stairs", 107: "tent", 113: "water",
    114: "window blind", 115: "window", 116: "tree", 117: "fence", 119: "sky", 124: "mountain", 125: "grass", 128: "food", 129: "building",
    130: "rock"}
OTHER = (  # 复查时用来对比的说法：分割模型不认识、常被它硬说成背景的画面
    "a cardboard box", "a dark room", "a concrete floor", "a wall", "a warehouse", "a studio", "an inventory screen of a video game", "a game menu",
    "a sign with text", "a person", "a piece of clothing", "a car", "an animal", "a machine", "a gas cylinder", "a metal frame", "a blurred picture",
    "a plain colored background", "furniture", "leaves of a plant", "a stone wall", "a cave", "an aquarium",
    "a screenshot of a computer program window", "a web page with text")
MARGIN = 0.02  # 像 OTHER 里的某一句，比像这个名字多出这么多：丢掉。在测试录像上，错的 16 个剩 4 个，对的 47 个留下 41 个
KEEP_S = 3.0  # 同一块地方、同一个名字，复查过的结果用这么久，不用每次都问
SAME = 0.7
NO_ARTICLE = frozenset({"sky", "water", "grass", "snow", "sand", "food", "fruit"})
WATER = frozenset({"sea", "river", "water"})  # 同一片水常常一半叫海一半叫河：合成一片，用占地大的那个名字


def regions(scores: np.ndarray, gray: np.ndarray, width: int, height: int) -> list[tuple[dict, np.ndarray]]:
    """scores [类, 高, 宽]、同样大小的灰度图 -> [({"name", "score", "bbox", "background": True}, 是哪些小格)]，占地大的在前。"""
    best, like = scores.argmax(axis=0), scores.max(axis=0)
    near = np.ones((3, 3), np.uint8)
    plain = cv2.dilate((cv2.dilate(gray, near) - cv2.erode(gray, near) <= PLAIN).astype(np.uint8), near) > 0
    some = (like >= CELL_SCORE) | ~plain
    masks: dict[str, np.ndarray] = {}
    for c in np.unique(best):
        name = NAMES.get(int(c))
        if name:
            masks[name] = masks.get(name, False) | ((best == c) & some)
    wet = sorted((n for n in masks if n in WATER), key=lambda n: -int(masks[n].sum()))
    for n in wet[1:]:
        masks[wet[0]] = masks[wet[0]] | masks.pop(n)
    rows, cols = best.shape
    out = []
    for name, mask in sorted(masks.items(), key=lambda m: -int(m[1].sum())):
        if mask.mean() < MIN_SHARE:
            continue
        score = float(like[mask].mean())
        if score < MIN_SCORE or np.bincount(gray[mask]).max() >= FLAT * mask.sum():
            continue
        ys, xs = np.nonzero(mask)
        (x0, x1), (y0, y1) = np.percentile(xs, (2, 98)), np.percentile(ys, (2, 98))  # 零星几格不算
        x, y = round(x0 * width / cols), round(y0 * height / rows)
        out.append(({"name": name, "score": round(min(score, TOP_SCORE), 3),
                     "bbox": [x, y, round((x1 + 1) * width / cols) - x, round((y1 + 1) * height / rows) - y], "background": True}, mask))
    return out


def only(bgr: np.ndarray, bbox: list[int], mask: np.ndarray) -> np.ndarray:
    """按框裁下来，缩到 SigLIP 要的大小，不是这一块的地方涂灰。先缩再涂：4K 屏幕上快得多。"""
    x, y, w, h = bbox
    part = cv2.resize(bgr[y:y + h, x:x + w], (SIGLIP_SIZE, SIGLIP_SIZE), interpolation=cv2.INTER_AREA)
    at = (np.arange(SIGLIP_SIZE) + 0.5) / SIGLIP_SIZE
    rows = ((y + at * h) * mask.shape[0] / bgr.shape[0]).astype(int).clip(0, mask.shape[0] - 1)
    cols = ((x + at * w) * mask.shape[1] / bgr.shape[1]).astype(int).clip(0, mask.shape[1] - 1)
    part[~mask[np.ix_(rows, cols)]] = 128
    return part


def same_place(a: list[int], b: list[int]) -> bool:
    """两个框几乎是同一块地方（重叠占合起来的 SAME 以上）。"""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both >= SAME * (a[2] * a[3] + b[2] * b[3] - both)


class Background:
    """look(图片) -> 这张图里的背景（见 regions），经过 SigLIP 复查。"""

    def __init__(self, model_dir: Path, siglip_dir: Path, device: str = "auto", threads: int = 4, labeler=None):
        self.names = sorted(set(NAMES.values()))
        texts = [(n, [f"a photo of {'' if n in NO_ARTICLE else 'a '}{n}"]) for n in self.names] + [(t, [t]) for t in OTHER]
        self.labeler = labeler or Labeler(texts, siglip_dir, device, threads)
        self.session = open_session(model_dir / "model.onnx", device, threads, check=lambda s: s.run(
            None, {"pixel_values": np.zeros((1, 3, SIZE, SIZE), np.float32)}))
        self.device = self.session.get_providers()[0].replace("ExecutionProvider", "")
        self.checked: list[tuple[float, str, list[int], bool]] = []  # 最近复查过的 (时间, 名字, 框, 留不留)
        self.lock = threading.Lock()  # 和 objects.Detector.lock 一样

    def look(self, bgr: np.ndarray, masks: bool = False) -> list[dict]:
        """masks：每一片多带 "mask"，是哪些小格（算远近用，见 space.py）。"""
        rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        with self.lock:
            scores = self.session.run(None, {"pixel_values": ((rgb - MEAN) / STD).transpose(2, 0, 1)[None]})[0][0]
        rows, cols = scores.shape[1:]
        gray = cv2.cvtColor(cv2.resize(bgr, (cols, rows), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2GRAY)
        found = regions(scores, gray, bgr.shape[1], bgr.shape[0])
        now = time.monotonic()
        with self.lock:
            self.checked = [c for c in self.checked if now - c[0] < KEEP_S]
            known = {o["name"]: c[3] for o, _ in found for c in self.checked if c[1] == o["name"] and same_place(c[2], o["bbox"])}
            ask = [(o, mask) for o, mask in found if o["name"] not in known]
            if ask:
                like = np.asarray(self.labeler.embed([only(bgr, o["bbox"], mask) for o, mask in ask])) @ self.labeler.text_embs.T
                for (o, _), s in zip(ask, like):
                    known[o["name"]] = bool(s[self.names.index(o["name"])] >= s[len(self.names):].max() - MARGIN)
                    self.checked.append((now, o["name"], o["bbox"], known[o["name"]]))
        return [{**o, "mask": mask} if masks else o for o, mask in found if known[o["name"]]]
