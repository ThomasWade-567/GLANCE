"""远近和位置：3D 画面（游戏、视频、照片、3D 软件）里哪样东西离得近、哪样远，谁挡在谁前面。

给 builtin:mcp 的 depth 工具用。AI 问一次才看一次，平时不占电脑；第一次用时才下载、加载模型。

- 模型是 Depth Anything V2 Small（Apache-2.0，约 99 MB），只在本机跑，画面不出电脑。它看一张图，给每一点一个数，越大越近，远到天边是 0。
- 只有先后，没有几米几米：同一张画面里才能比，换一张就不能比了。所以换算成 0（最远）~ 100（最近），差不到 GAP 的当作分不清。
- 平的画面（网页、文档）没有远近，模型也会硬说一个：最近和最远差得太少（FLAT）时直说这是平的。
- 靠近还是变远（seconds）：连着看一小会儿，看每样东西在画面里变大了还是变小了（growth）。不拿两次的远近数字相减：
  每张画面的 0~100 各算各的，试下来常常说反；把几张的远近平均起来，先后也不会更准，所以远近只算最后一张。
- 放大再看（closer_look）：小的、远的几样东西常常挤在一起分不清，把它们那一块单独裁下来再算一次，多半就分得开了。
- 东西的名字和框来自 builtin:objects，人照样不报（公平原则，见 objects.py）。
"""

import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .i18n import tr
from .labels import download, open_session
from .objects import inside, preprocess

FOLDER = "depth-anything-v2-small"
MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/"
MODEL_FILES = {"model.onnx": "onnx/model.onnx"}
SIZE = 518  # 模型的输入：画面压成 518×518
GAP = 5  # 远近（0~100）差不到这么多：分不清。在 480 多对带答案的点上，差这么多的约 98% 是对的，全算上是 95%
FLAT = 0.7  # 最远处比最近处只远了不到这么多：多半是平的。看过的网页、文档、代码截图都低于它，28 张 3D 画面里只有 1 张低于它
COVERS = 0.2  # 两个框重叠的部分占小框这么多：近的那个挡在远的前面
MAX_FRONT = 10  # 最多说这么多句「谁在谁前面」
CLOSER_GAP = 10  # 放大以后要差这么多才算分清：小的差别在放大后的画面里也会被拉大
LOOKS = 4  # 放大再看最多这么多次
AROUND = 1.8  # 裁下来的一块，边长是两样东西合起来的这么多倍
CROP_MIN = 64  # 再小就只剩一团色块
CROP_SHARE = 0.6  # 裁下来的比整张的这么多还大，就跟没放大一样，不看
MAX_CLOSER = 10  # 最多说这么多句
WATCH_MAX = 3.0  # 看靠近还是变远，最多看这么多秒
WATCH_FPS = 20
WIDTH = 960  # 跟着看时画面缩到多宽
POINTS = 60  # 一样东西身上最多取多少个点
MIN_POINTS = 8
INNER = 0.8  # 只在框的中间这么多里取点，边上常常是背景
BACK_ERROR = 1.0  # 光流正着找一遍再倒着找回来，差这么多像素以内才信
FIT_ERROR = 3.0  # 点和「整体挪动、放大」差这么多像素以内，算合得上
FIT_SHARE = 0.5  # 合得上的点至少要这么多
RESEED = 0.4  # 还跟得住的点少于这么多，重新取点
ALIKE = 0.5  # 倒着跟到最早一张，那里要和现在的样子这么像（-1~1），不然就是跟错了
CHANGED = 0.15  # 大小变了 e 的这么多次方（约 16%）才说靠近、变远
EVEN = 0.9  # 满画面的点里这么多成，像一张平的图那样一起放大：多半是变焦、放大图片，不是走近
EVEN_ERROR = 4.5  # 差这么多像素以内算一起
MIN_TIME = 0.6  # 至少跟住这么多秒才下结论
IDLE_S = 300.0  # 这么久没人问：放掉模型（显卡上的留着，见 gpu.py）


class Depth:
    """look(图片) -> (每一点的远近 [高, 宽]，0~100，越大越近；是不是平的)。"""

    def __init__(self, model_dir: Path, device: str = "auto", threads: int = 4):
        self.session = open_session(model_dir / "model.onnx", device, threads, dims={"batch_size": 1, "height": SIZE, "width": SIZE},
                                    check=lambda s: s.run(None, {"pixel_values": np.zeros((1, 3, SIZE, SIZE), np.float32)}))

    def look(self, bgr: np.ndarray) -> tuple[np.ndarray, bool]:
        return scaled(self.session.run(None, {"pixel_values": preprocess(bgr, SIZE)})[0][0])


def scaled(raw: np.ndarray) -> tuple[np.ndarray, bool]:
    """模型给的数 -> 0~100，和「是不是平的」。最远、最近各去掉 2%，免得几个怪点把别的都压到一起。"""
    far, near = (float(v) for v in np.percentile(raw, (2, 98)))
    return np.clip((raw - far) / max(near - far, 1e-6), 0, 1) * 100, near - far < FLAT * near


def _part(near: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """按 0~1 的位置取一块，至少一格。"""
    h, w = near.shape
    left, top = min(max(int(x0 * w), 0), w - 1), min(max(int(y0 * h), 0), h - 1)
    return near[top:max(int(np.ceil(y1 * h)), top + 1), left:max(int(np.ceil(x1 * w)), left + 1)]


def of_box(near: np.ndarray, bbox: list[int], width: int, height: int) -> int:
    """一个框里的东西有多近。框的边上常常是背景：只看中间一半，再取偏近的（第 65 百分位），比取平均准。"""
    x, y, w, h = bbox
    return round(float(np.percentile(_part(near, (x + w / 4) / width, (y + h / 4) / height, (x + w * 3 / 4) / width, (y + h * 3 / 4) / height), 65)))


def of_point(near: np.ndarray, x: float, y: float, width: int, height: int) -> int:
    return round(float(np.median(_part(near, x / width - 0.004, y / height - 0.004, x / width + 0.004, y / height + 0.004))))


def of_area(near: np.ndarray, mask: np.ndarray) -> tuple[int, int]:
    """一片背景（路、草地、墙）常常从眼前伸到远处：最远到最近。mask 是哪些小格（见 background.py）。"""
    h, w = near.shape
    rows, cols = np.arange(h) * mask.shape[0] // h, np.arange(w) * mask.shape[1] // w
    far, close = np.percentile(near[mask[np.ix_(rows, cols)]], (10, 90))
    return round(float(far)), round(float(close))


def place(near: np.ndarray, objects: list[dict], width: int, height: int) -> list[dict]:
    """给每样东西加上 near（背景是 [最远, 最近]），近的在前。"""
    out = []
    for o in objects:
        mask = o.get("mask")
        out.append({**{k: v for k, v in o.items() if k != "mask"},
                    "near": of_box(near, o["bbox"], width, height) if mask is None else list(of_area(near, mask))})
    return sorted(out, key=lambda o: -(o["near"] if isinstance(o["near"], int) else sum(o["near"]) / 2))


def in_front(placed: list[dict]) -> list[tuple[dict, dict]]:
    """(近的, 远的)：两个框重叠、远近又分得清的。背景不算。placed 是 place 的结果。"""
    things = [o for o in placed if isinstance(o["near"], int)]
    return [(a, b) for i, a in enumerate(things) for b in things[i + 1:]
            if a["near"] - b["near"] >= GAP and inside(a["bbox"], b["bbox"]) >= COVERS][:MAX_FRONT]


def near_of(near: np.ndarray, o: dict, width: int, height: int, left: int = 0, top: int = 0) -> int:
    """东西（bbox）或者一个点（point）有多近。near 是从 (left, top) 裁下来的一块、大小 width×height 的远近。"""
    if "point" in o:
        return of_point(near, o["point"][0] - left, o["point"][1] - top, width, height)
    x, y, w, h = o["bbox"]
    return of_box(near, [x - left, y - top, w, h], width, height)


def closer_look(model, bgr: np.ndarray, items: list[dict]) -> list[tuple[dict, dict]]:
    """整张里分不清先后的（near 差不到 GAP），把那一块裁下来放大再看。-> [(近的, 远的)]，还是分不清的不写。

    items 有 near，和 bbox 或 point。裁的一块小的先看；裁进来的别的东西一起比，省得每两样看一次。"""
    height, width = bgr.shape[:2]
    boxes = [o["bbox"] if "bbox" in o else [*o["point"], 0, 0] for o in items]
    pairs = []
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes[:i]):
            if abs(items[i]["near"] - items[j]["near"]) >= GAP:
                continue
            x0, y0, x1, y1 = min(a[0], b[0]), min(a[1], b[1]), max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
            side = max((x1 - x0) * AROUND, (y1 - y0) * AROUND, CROP_MIN)
            w, h = int(min(side, width)), int(min(side, height))
            if w * h <= CROP_SHARE * width * height:
                pairs.append((side, i, j, int(min(max((x0 + x1 - w) / 2, 0), width - w)), int(min(max((y0 + y1 - h) / 2, 0), height - h)), w, h))
    done, looks, out = set(), 0, []
    for _, i, j, x, y, w, h in sorted(pairs):
        if (i, j) in done:
            continue
        if looks == LOOKS:
            break
        looks += 1
        near, _ = model.look(bgr[y:y + h, x:x + w])
        within = [k for k, b in enumerate(boxes) if x <= b[0] and y <= b[1] and b[0] + b[2] <= x + w and b[1] + b[3] <= y + h]
        value = {k: near_of(near, items[k], w, h, x, y) for k in {*within, i, j}}
        for a in value:
            for b in value:
                if b < a and (a, b) not in done and abs(items[a]["near"] - items[b]["near"]) < GAP:
                    done.add((a, b))
                    if abs(value[a] - value[b]) >= CLOSER_GAP:
                        out.append((items[a], items[b]) if value[a] > value[b] else (items[b], items[a]))
    return out


def small(bgr: np.ndarray) -> np.ndarray:
    """跟着看用的灰度小图。"""
    h, w = bgr.shape[:2]
    if w > WIDTH:
        bgr = cv2.resize(bgr, (WIDTH, max(round(h * WIDTH / w), 1)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _points(gray: np.ndarray, box) -> np.ndarray | None:
    x, y, w, h = box
    m = (1 - INNER) / 2
    x0, x1 = int(max(x + m * w, 0)), int(min(x + (1 - m) * w, gray.shape[1]))
    y0, y1 = int(max(y + m * h, 0)), int(min(y + (1 - m) * h, gray.shape[0]))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    pts = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], POINTS, 0.01, 4)
    return None if pts is None or len(pts) < MIN_POINTS else pts.reshape(-1, 2) + (x0, y0)


def _patch(gray: np.ndarray, box, side: int = 48) -> np.ndarray:
    x, y, w, h = box
    gray = cv2.GaussianBlur(gray, (0, 0), max(w, h) / side / 2 + 0.1)
    return cv2.warpAffine(gray, np.float32([[w / side, 0, x], [0, h / side, y]]), (side, side), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP).ravel()


class _Thing:
    """倒着跟的一样东西。start 是取点那张上的框，size 是那时候的大小（现在 = 1）。"""

    def __init__(self, gray: np.ndarray, box):
        self.box = self.start = [float(v) for v in box]
        self.now = self.size = 1.0
        self.seen = 0  # 往回跟住了几张
        self.seed(gray)

    def seed(self, gray: np.ndarray) -> None:
        self.start, self.size = self.box, self.now
        self.first = self.last = _points(gray, self.box)
        self.count = 0 if self.first is None else len(self.first)

    def step(self, gray: np.ndarray, moved: np.ndarray, good: np.ndarray) -> None:
        self.first, self.last = self.first[good], moved[good]
        m, fits = cv2.estimateAffinePartial2D(self.first.astype(np.float32), self.last.astype(np.float32), ransacReprojThreshold=FIT_ERROR) \
            if len(self.first) >= MIN_POINTS else (None, None)
        if m is None or fits.sum() < max(MIN_POINTS - 2, FIT_SHARE * len(self.first)):
            self.first = None
            return
        scale = float(np.hypot(m[0, 0], m[0, 1]))
        x, y, w, h = self.start
        cx, cy = m @ (x + w / 2, y + h / 2, 1)
        self.box, self.now = [cx - w * scale / 2, cy - h * scale / 2, w * scale, h * scale], self.size * scale
        self.seen += 1
        if len(self.first) < RESEED * self.count:
            self.seed(gray)


def growth(grays: list[np.ndarray], times: list[float], boxes: list) -> list[tuple[float, float] | None]:
    """grays 旧的在前，times 是各自的时间，boxes 是最后一张里的框（小图的像素）。
    -> 每样东西 (现在是那时候的多少倍大, 那时候是几秒前)；跟不住、不敢说的是 None。

    从最后一张倒着往前跟：框是在最后一张上认出来的。"""
    things = [_Thing(grays[-1], b) for b in boxes]
    args = {"winSize": (21, 21), "maxLevel": 4}
    for a, b in zip(grays[:0:-1], grays[-2::-1]):
        alive = [t for t in things if t.first is not None]
        if not alive:
            break
        p = np.concatenate([t.last for t in alive]).astype(np.float32).reshape(-1, 1, 2)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **args)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **args)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - p).reshape(-1, 2), axis=1) < BACK_ERROR)
        at = 0
        for t in alive:
            n = len(t.last)
            t.step(b, q.reshape(-1, 2)[at:at + n], good[at:at + n])
            at += n
    out = []
    for t, box in zip(things, boxes):
        ago = times[-1] - times[-1 - t.seen]
        if ago < MIN_TIME:
            out.append(None)
            continue
        now, then = _patch(grays[-1], box), _patch(grays[-1 - t.seen], t.box)
        same = now.std() > 0 and then.std() > 0 and np.corrcoef(now, then)[0, 1] >= ALIKE
        out.append((1 / t.now, ago) if same else None)
    return out


def zoomed(grays: list[np.ndarray]) -> float | None:
    """整个画面是不是均匀地放大、缩小了：现在是最早那张的多少倍；不是就是 None。

    走近时，近处的东西比远处的长得快；变焦、放大图片时，处处一样。正对着一面墙走过去也一样，分不出来。"""
    p = cv2.goodFeaturesToTrack(grays[-1], 400, 0.005, 10)
    if p is None or len(grays) < 2 or grays[0].shape != grays[-1].shape:
        return None
    args = {"winSize": (21, 21), "maxLevel": 4}
    first, good = p, np.ones(len(p), bool)
    for a, b in zip(grays[:0:-1], grays[-2::-1]):
        q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, first, None, **args)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **args)
        good &= (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - first).reshape(-1, 2), axis=1) < BACK_ERROR)
        first = q
    if good.sum() < 30:
        return None
    H, together = cv2.findHomography(first[good], p[good], cv2.RANSAC, EVEN_ERROR)
    if H is None or together.mean() < EVEN:
        return None
    h, w = grays[0].shape
    middle = np.float32([[[w * 0.45, h * 0.45], [w * 0.55, h * 0.45], [w * 0.55, h * 0.55], [w * 0.45, h * 0.55]]])
    times = math.sqrt(cv2.contourArea(cv2.perspectiveTransform(middle, H)) / (w * h * 0.01))
    return times if times > 0 and abs(math.log(times)) >= CHANGED else None


def coming(change: tuple[float, float] | None) -> str:
    """growth 的一项 -> 给 AI 的话。"""
    if change is None:
        return "closer or farther: can't tell"
    times, ago = change
    if abs(np.log(times)) < CHANGED:
        return f"distance about the same for {ago:.1f} s"
    return f"{'coming closer' if times > 1 else 'moving away'} ({times:.2f}x the size of {ago:.1f} s ago)"


def grid(near: np.ndarray) -> list[list[int]]:
    """画面分成 3×3 格，每格有多近。认不出东西的时候，也能知道哪边近、哪边远。"""
    return [[round(float(np.median(_part(near, c / 3, r / 3, (c + 1) / 3, (r + 1) / 3)))) for c in range(3)] for r in range(3)]


class DepthLoader:
    """用到时才下载、加载模型。get() 马上返回：(模型, 还不能用的原因)。"""

    def __init__(self, model_dir: Path | None = None, log=None, factory=None, clock=time.monotonic):
        self.model_dir = model_dir or Path("models") / FOLDER
        self.log = log
        self.factory = factory or (lambda: Depth(self.model_dir))
        self.clock = clock
        self.model = None
        self.error = ""
        self.used = 0.0
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()

    def get(self, wait_s: float = 20.0):
        with self.lock:
            self.used = self.clock()
            if self.model is not None:
                return self.model, ""
            if self.thread is None or not self.thread.is_alive():
                self.error = ""
                self.thread = threading.Thread(target=self._load, name="depth-load", daemon=True)
                self.thread.start()
            thread = self.thread
        thread.join(wait_s)
        with self.lock:
            if self.model is not None:
                return self.model, ""
            return None, f"the model can't be used: {self.error}" if self.error else \
                "the model (about 99 MB) is being downloaded for the first use; try again in a minute"

    def _load(self) -> None:
        try:
            download(self.model_dir, MODEL_URL, log=self.log, files=MODEL_FILES)
            model = self.factory()
        except Exception as e:  # 断网、文件坏了：说清楚，下次问的时候再试
            self.error = str(e)
            if self.log:
                self.log(tr("看远近的模型用不了：{e}", "The near/far model can't be used: {e}", e=e))
            return
        with self.lock:
            self.model, self.used = model, self.clock()

    def rest(self) -> None:
        """很久没人问了：放掉模型。"""
        with self.lock:
            if self.model is not None and self.clock() - self.used >= IDLE_S:
                self.model = None
