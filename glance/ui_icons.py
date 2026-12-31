"""认图标：没有文字的小按钮是什么、在哪里（v1.0）。

工具栏上的「保存」「设置」「关闭」常常只画一个小图，旁边没有字。Windows 知道一部分（UIA 的控件名，见 uia.py），
但网页里没写名字的按钮、远程桌面、图片和自己画界面的软件，都问不到。这里从画面上认：

1. candidates()：不用模型。和底色不一样、大小像图标、离别的东西有空隙的小块，都算可能是图标；OCR 认出是字的地方不算。
2. Namer：很小的分类模型（models/ui-icons.onnx，随程序附带，不下载），认约 230 种常见图标，不认识的不报。
   只看形状，不看颜色：深色、浅色界面都一样。

模型是用开源图标集训练的（名单和许可证见 models/ui-icons.md），不针对任何一个软件或游戏。
结果是「猜的」，都带把握。只说是什么、在哪里，不点任何东西。
"""

import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).parent / "data" / "ui-icons.onnx"
SIDE, PAD = 40, 4  # 模型看的图：40×40，四周留 4
SMALLEST, LARGEST = 7, 44  # 图标长边（100% 缩放时的像素）
GAPS = (0, 2, 4, 6)  # 一个图标常由几块组成（三个点、三条横线、Wi-Fi 的弧）：隔这么多像素以内的合成一块，几种都试
EDGE = 18  # 相邻像素差这么多才算边
MIN_SCORE = 0.6
MINUS_SCORE = 0.85  # 一条短横线到处都有（照片里的边、分隔线），要更有把握
DOUBT = 0.8  # 模型常拿不准「没见过的画风」和「不认识的图标」：给「都不是」的那份把握打折，只要剩下的名字里有一个明显领先就报
TEXT_SCORE = 0.7  # OCR 说那里是字：更有把握才报
PLAIN = frozenset({"circle", "square (stop or empty box)", "minus"})  # 太简单的形状。0、口、一：OCR 说是字时不报这些
MANY = 3  # 同一个简单形状多于这么多个：是色块、页码条、单选框这类，不是图标，都不报
ROOM = 5  # 字的框里的小块，左右至少空这么多像素（100% 缩放时），
ROOM_LINE = 0.5  # 也至少空这行字高度的这么多倍，才可能是图标：代码里的 + = # 两边只隔一个空格
FRAME = 22  # 这么高的竖线（100% 缩放时）是边框，不是字的笔画
OFF_CENTER = 0.1  # 小块的中心离整个图案的中心超过边长的这么多：是图案的一角，不单独报
BIGGER = 0.3  # 大块套着小块、两块都认得：小的要多出这么多把握才用小的（三条横线是菜单，不是三个减号）
MAX_CANDIDATES = 1500  # 一次最多看这么多块（大图、照片里的小块会很多）
FAINT = 20  # 和底色最多只差这么点：看不出是什么


@dataclass
class UiIcon:
    name: str
    score: float
    bbox: list[int]  # [x, y, w, h]，相对于传进来的图


def prepare(img: np.ndarray) -> np.ndarray | None:
    """一小块画面 -> SIDE×SIDE，每个点是「和底色差多少」（0~1）。看不出东西时返回 None。训练时用的是同一个函数。"""
    edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(np.float32)
    diff = np.abs(img.astype(np.float32) - np.median(edge, axis=0)).max(axis=2)
    top = np.percentile(diff, 99.5) if diff.size > 400 else diff.max()
    if top < FAINT:
        return None
    diff = np.clip(diff / top, 0, 1)
    ys, xs = np.flatnonzero((diff > 0.25).any(1)), np.flatnonzero((diff > 0.25).any(0))
    diff = diff[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    h, w = diff.shape
    k = (SIDE - 2 * PAD) / max(h, w)
    w, h = max(round(w * k), 1), max(round(h * k), 1)
    out = np.zeros((SIDE, SIDE), np.float32)
    y, x = (SIDE - h) // 2, (SIDE - w) // 2
    out[y:y + h, x:x + w] = cv2.resize(diff, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    return out


def _text_height(box, texts) -> int:
    """box（左, 上, 右, 下）有三成以上在字的框里时，那行字的高度；不在是 0。"""
    l, t, r, b = box
    area = max((r - l) * (b - t), 1)
    return max((y1 - y0 for x0, y0, x1, y1 in texts if max(min(r, x1) - max(l, x0), 0) * max(min(b, y1) - max(t, y0), 0) >= 0.3 * area), default=0)


def _alone(edges: np.ndarray, box, room: int) -> bool:
    """box 左右 room 个像素以内没有别的东西（一行字里的字母挨得很近，图标不会）。"""
    l, t, r, b = box
    return not edges[t:b, max(l - room, 0):l].any() and not edges[t:b, r:r + room].any()


def candidates(img: np.ndarray, texts: list[tuple[int, int, int, int]], scale: float = 1.0) -> list[tuple[int, int, int, int, bool, int]]:
    """可能是图标的小块：[(左, 上, 右, 下, 可不可能是字, 合成一块时隔开的像素)]。texts：字的框；scale：屏幕缩放（1.5 = 150%）。

    OCR 常把图标认成一个字（三、+、★），或者把图标和旁边的字框在一起，所以字的框里单独站着的小块也留下，标成「可能是字」。"""
    edges = (cv2.morphologyEx(img, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)).max(axis=2) > EDGE).astype(np.uint8)
    small, large = SMALLEST * scale, LARGEST * scale
    out: dict[tuple, int] = {}
    for gap in GAPS:
        k = round(gap * scale / 2) * 2 + 1  # 单数：合并后位置不会偏
        joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) if k > 1 else edges
        _, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        longer = np.maximum(stats[:, 2], stats[:, 3])
        for x, y, w, h, _ in stats[1:][((longer >= small) & (longer <= large))[1:]]:
            out.setdefault((int(x), int(y), int(x + w), int(y + h)), gap)
    # 看左右空不空时，竖着的长线（按钮的边框、面板的边）不算
    others = edges & ~cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((max(round(FRAME * scale), 1), 1), np.uint8))
    found = []
    for box, gap in out.items():
        line = _text_height(box, texts)
        if not line or _alone(others, box, max(round(ROOM * scale), round(ROOM_LINE * line))):
            found.append((*box, line > 0, gap))
    return found[:MAX_CANDIDATES]


def _overlap(a, b) -> float:
    """两个框重叠的部分占小的那个多少。"""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max(min(_area(a), _area(b)), 1)


def _area(box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def _part_of(box, whole) -> bool:
    """box 是不是 whole 这个图案的一角：在它里面，而且不在正中（正中的多半是带边框按钮里的图标）。"""
    if whole[5] > 2 or _area(whole) < 1.5 * _area(box) or _overlap(box, whole) < 0.9:
        return False
    side = max(whole[2] - whole[0], whole[3] - whole[1])
    return max(abs(box[0] + box[2] - whole[0] - whole[2]), abs(box[1] + box[3] - whole[1] - whole[3])) / 2 > OFF_CENTER * side


class Namer:
    def __init__(self, model: Path = MODEL, threads: int = 2):
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])  # 太小，用不着显卡
        self.names = self.session.get_modelmeta().custom_metadata_map["names"].split("|")
        self.lock = threading.Lock()

    def scores(self, crops: np.ndarray) -> np.ndarray:
        """[n, SIDE, SIDE] -> [n, 名字数 + 1]，最后一列 = 不是认识的图标。"""
        with self.lock:
            return self.session.run(None, {"x": crops[:, None]})[0]

    def find(self, img: np.ndarray, texts: list[tuple[int, int, int, int]] = (), scale: float = 1.0,
             min_score: float = MIN_SCORE) -> list[UiIcon]:
        """在 img（BGR）里认图标，从上到下、从左到右排。"""
        boxes, crops = [], []
        for box in candidates(img, list(texts), scale):
            l, t, r, b = box[:4]
            crop = prepare(img[max(t - 1, 0):b + 1, max(l - 1, 0):r + 1])
            if crop is not None:
                boxes.append(box)
                crops.append(crop)
        if not boxes:
            return []
        like = self.scores(np.stack(crops))
        best = like[:, :-1].argmax(axis=1)
        score = like[np.arange(len(best)), best] / (1 - DOUBT * like[:, -1])
        for i, (*_, texty, _) in enumerate(boxes):
            if texty and (score[i] < TEXT_SCORE or self.names[best[i]] in PLAIN):
                score[i] = 0
            elif self.names[best[i]] == "minus" and score[i] < MINUS_SCORE:
                score[i] = 0
        kept: list[int] = []
        for i in sorted(np.flatnonzero(score >= min_score), key=lambda i: (-_area(boxes[i]), -score[i])):  # 大的先来
            same = [k for k in kept if _overlap(boxes[i], boxes[k]) >= 0.5]
            if any(score[i] < score[k] + BIGGER for k in same) or any(_part_of(boxes[i], b) for b in boxes):
                continue
            kept = [k for k in kept if k not in same] + [i]
        found = [UiIcon(self.names[best[i]], round(float(score[i]), 3), [boxes[i][0], boxes[i][1], boxes[i][2] - boxes[i][0], boxes[i][3] - boxes[i][1]])
                 for i in kept]
        count = Counter(f.name for f in found)
        found = [f for f in found if f.name not in PLAIN or count[f.name] <= MANY]
        return sorted(found, key=lambda f: (f.bbox[1] // max(round(12 * scale), 1), f.bbox[0]))
