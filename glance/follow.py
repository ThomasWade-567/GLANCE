"""盯住一个东西（v1.0）：画面在晃、镜头在转的时候，也一直跟着 AI 指定的那一个，说清楚它自己怎么了。

给 builtin:mcp 的 follow 工具用。这里的 Follower 只有计算，不碰屏幕、不调用模型；FollowLoop 负责取画面、请 builtin:objects 认东西、发消息。

- 每秒约 30 次：在东西身上取一些点，用光流看它们去了哪里（位置、大小）；同时在它周围取点，看背景怎么动 = 镜头怎么动。
  两者相减，才是它自己动了没有。近处、远处的背景动得不一样多（视差）时分不清，就不说它动了。
- 每隔一会儿，请物体检测模型在它附近认一次，把框校正回来，免得越跟越偏。检测模型认不出的东西也能跟，只是没有这一步。
- 出了画面就结束，不再管它；只是晃出去一下（HOLD_S 秒内回来）不算。被挡住、认不出了：等 LOST_S 秒，还找不到就如实说跟丢了。
"""

import base64
import math
import threading
import time
from collections import deque

import cv2
import numpy as np

from .events import region_of
from .i18n import tr
from .track import SAME_LOOK, direction, look_of, overlap, same_look

WIDTH = 960  # 画面缩到多宽再算
POINTS = 60  # 东西身上最多取多少个点
MIN_POINTS = 6
BACK_POINTS = 120
BACK_ERROR = 1.0  # 光流正着找一遍再倒着找回来，差这么多像素以内才信
APART = 1.5  # 和背景差这么多像素的点，是它身上的
OTHER_NAME = 0.25  # 检测模型换了叫法（motorcycle / scooter）：颜色要更像这么多才认
PATCH = 32  # 记住的样子缩成多大
LIKE = 0.45  # 和记住的样子的相似度（-1~1）低于它：可能被挡住了
FIND = 0.75  # 跟丢以后，光凭样子找回来要这么像
HOLD_S = 1.0  # 出了画面这么久才算离开
LOST_S = 3.0  # 在画面里却找不到，这么久就算跟丢
IN_VIEW = 0.3  # 露在画面里的部分少于三成：算出去了
BIG = 0.2  # 露出来的部分还占着画面这么多：是离得太近，不是出去了
WINDOW_S = 1.0  # 看最近这么久它自己挪了多少
MOVE_SIZE = 0.35  # 一秒里自己挪了自身大小的这么多才算在动
MOVE_MIN = 0.015  # 而且至少是画面宽的这么多
STILL = 0.4  # 低于上面的这么多倍才算停下
MOVE_HOLD_S = 0.4  # 在动 / 停下，持续这么久才算数
PARALLAX = 2.0  # 它自己挪的，要比背景各处之间差的多这么多倍
LIKEWISE = 0.1
ALSO = 0.15  # 背景里这么多地方也多挪（少挪）了它的 LIKEWISE 倍：不说它自己在动
NONE = np.zeros((0, 2))
SAME_BOX = 0.4  # 检测到的框和正跟着的重叠这么多：就是它
REACH = 2.0  # 跟丢后在自身大小的这么多倍以内找
LEAVING_S = 2.0  # 跟丢之前这么久里，
SHRUNK = 0.6  # 贴着画面的边、露出来的宽（高）只剩最多时的这么多：是从那边出去的
KNOWN = 3  # 检测模型认出过它这么多次，
KNOWN_SHARE = 0.7  # 而且十次里有七次：平时认得出
DOUBTS = 2  # 按样子找回来以后，连着这么多次认不出：找错了
MISSES = 3  # 平时认得出的东西，连着这么多次在原处认不出：不是它了


def small(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w > WIDTH:
        bgr = cv2.resize(bgr, (WIDTH, max(round(h * WIDTH / w), 1)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _flow(a: np.ndarray, b: np.ndarray, pts: np.ndarray, guess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pts 从 a 到 b 去了哪里：(新位置, 可信不可信)。guess 是猜的新位置。"""
    args = {"winSize": (21, 21), "maxLevel": 3, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}
    p = pts.astype(np.float32).reshape(-1, 1, 2)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, guess.astype(np.float32).reshape(-1, 1, 2), **args)
    r, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, p.copy(), **args)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((r - p).reshape(-1, 2), axis=1) < BACK_ERROR)
    q = q.reshape(-1, 2)
    h, w = b.shape
    return q, good & (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < w) & (q[:, 1] < h)


def _warp(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = pts @ m[:, :2].T + m[:, 2]
    return q[:, :2] / q[:, 2:]


class Follower:
    """跟着一个东西。坐标都是这幅画面里的像素（原图大小）。

    step(灰度小图, 时间) -> 发生了什么 [{"change": moving / stopped / turned / hidden / back / left / lost, "direction"}]；
    left、lost 之后就结束了（over 为真）。anchor(检测到的东西, 时间, 原图) 用检测结果校正。"""

    def __init__(self, img: np.ndarray, box: list[float], now: float, name: str = ""):
        self.names = {name}  # 检测模型叫过它什么
        self.height, self.width = img.shape[:2]
        self.k = min(WIDTH / self.width, 1.0)
        self.prev = small(img)
        self.box = [v * self.k for v in box]  # 小图上的 [x, y, w, h]，小数
        self.look = look_of(img, [round(v) for v in box])
        self.like = self._patch(self.prev, self.box)  # 最近确认是它时的样子
        self.sure = self.like  # 最近一次检测模型认出它时的样子
        self.speed = np.zeros(2)  # 小图上每帧挪多少（含镜头）
        self.pan = np.zeros(2)  # 背景上一帧挪了多少（一半大小的图上）
        self.now = now
        self.lost: float | None = None  # 从什么时候起找不到
        self.since: float | None = None  # 从什么时候起没把握：找不到，或者按样子找回来了、检测模型还没确认
        self.out: float | None = None  # 从什么时候起出了画面
        self.leaving = ""  # 跟丢时正从哪边出去
        self.denied = False  # 检测模型说那里不是它：光凭样子不能再找回来
        self.told_hidden = False
        self.over = ""
        self.moving = ""  # 正往哪个方向动；空 = 没在动
        self.want: tuple[str, float] = ("", now)
        self.own: deque = deque()  # 最近 WINDOW_S 秒 (时间, 自己挪的 x, y, 背景各处差多少)
        self.shown: deque = deque()  # 最近 LEAVING_S 秒 (时间, 露在画面里的宽, 高)
        self.past: deque = deque(maxlen=90)  # (时间, 框)：检测结果出来时画面已经往前走了
        self.recognized, self.missed = int(bool(name)), 0  # 在原处认出过几次、连着几次认不出
        self.unseen = 0  # 中间有几次没认出来，后来又认出来了

    # ---- 给外面看 ----

    def bbox(self) -> list[int]:
        """原图上的框，露在画面里的部分。"""
        x0, y0 = max(self.box[0], 0), max(self.box[1], 0)
        x1, y1 = min(self.box[0] + self.box[2], self.prev.shape[1]), min(self.box[1] + self.box[3], self.prev.shape[0])
        return [round(v / self.k) for v in (x0, y0, max(x1 - x0, 1), max(y1 - y0, 1))]

    def visible(self) -> float:
        """露在画面里的比例。"""
        w, h = self.box[2:]
        iw, ih = self._shown()
        return iw * ih / (w * h)

    def resume(self, seconds: float) -> None:
        """中间停了 seconds 秒没看：这段时间不算在「找不到」「出了画面」里。"""
        self.lost, self.out = (None if t is None else t + seconds for t in (self.lost, self.out))
        self.since = None if self.since is None else self.since + seconds
        self.own.clear()

    # ---- 每一帧 ----

    def step(self, gray: np.ndarray, now: float, img: np.ndarray | None = None) -> list[dict]:
        """img：这一帧的原图，用来核对颜色；没有就只看样子。"""
        if self.over or gray.shape != self.prev.shape:
            return []
        prev, self.prev = self.prev, gray
        self.now = now
        camera, spread = self._camera(prev, gray)
        if self.lost is None and not self._track(prev, gray, camera):
            self.lost = now
            self.since = now if self.since is None else self.since
            self.leaving = self._leaving()
        if self.lost is not None:  # 找不到：假定它跟着背景走，在那附近按样子找
            if camera is not None:
                self._shift(camera(self._center()) - self._center())
            if not self.denied:
                self._search(gray, img)
        out = []
        x, y, w, h = self.box
        if self.visible() < IN_VIEW and self.visible() * w * h < BIG * gray.size or self.lost is not None and self.leaving:
            self.out = now if self.out is None else self.out
            if now - self.out >= HOLD_S:
                return self._end("left", {"direction": self.lost is not None and self.leaving or self._side()})
        else:
            self.out = None
            if self.lost is not None:
                if now - self.since >= LOST_S:
                    return self._end("lost")
                if now - self.since >= HOLD_S and not self.told_hidden:
                    self.told_hidden = True
                    out.append({"change": "hidden"})
        if self.since is None and self.told_hidden:
            self.told_hidden = False
            out.append({"change": "back"})
        self.past.append((now, list(self.box)))
        if self.lost is None:
            self.shown.append((now, *self._shown()))
            while now - self.shown[0][0] > LEAVING_S:
                self.shown.popleft()
        return out + self._own_motion(now, camera, spread)

    def _end(self, what: str, more: dict | None = None) -> list[dict]:
        self.over = what
        return [{"change": what, **(more or {})}]

    def _leaving(self) -> str:
        """刚跟丢时：它贴着画面的边，露出来的越来越少，就是从那边出去了。返回那个方向，不是就是空的。
        只露一部分时检测模型圈的是露出来的部分，框不会越过画面的边，所以要看这个。"""
        (x, y, w, h), (height, width) = self.box, self.prev.shape
        near = 0.01 * width
        before = [max((s[i] for s in self.shown), default=0) for i in (1, 2)]
        now = self._shown()
        dx, dy = (int(at + size >= full - near) - int(at <= near) if part < SHRUNK * most else 0
                  for at, size, full, part, most in ((x, w, width, now[0], before[0]), (y, h, height, now[1], before[1])))
        return direction(dx, dy) if dx or dy else ""

    def _shown(self) -> tuple[float, float]:
        """露在画面里的宽和高。"""
        x, y, w, h = self.box
        return max(min(x + w, self.prev.shape[1]) - max(x, 0), 0), max(min(y + h, self.prev.shape[0]) - max(y, 0), 0)

    def _side(self) -> str:
        c, (h, w) = self._center(), self.prev.shape
        return direction(min(c[0], 0) + max(c[0] - w, 0) or (c[0] - w / 2) * 1e-3, min(c[1], 0) + max(c[1] - h, 0) or (c[1] - h / 2) * 1e-3)

    def _center(self) -> np.ndarray:
        x, y, w, h = self.box
        return np.array([x + w / 2, y + h / 2])

    def _shift(self, d, scale: float = 1.0) -> None:
        c, w, h = self._center() + d, self.box[2] * scale, self.box[3] * scale
        self.box = [c[0] - w / 2, c[1] - h / 2, w, h]

    def _camera(self, a: np.ndarray, b: np.ndarray):
        """它周围的背景怎么动：(函数：a 上的点 -> b 上的点, 背景各处和它差多少)。看不出来时 (None, 空)。"""
        x, y, w, h = (v / 2 for v in self.box)
        a, b = (cv2.resize(i, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for i in (a, b))
        mask = np.full(a.shape, 255, np.uint8)
        mask[max(int(y - 0.1 * h), 0):max(int(y + 1.1 * h) + 1, 0), max(int(x - 0.1 * w), 0):max(int(x + 1.1 * w) + 1, 0)] = 0
        pts = cv2.goodFeaturesToTrack(a, BACK_POINTS, 0.01, 7, mask=mask)
        if pts is None or len(pts) < 8:
            return None, NONE
        pts = pts.reshape(-1, 2)
        q, ok = _flow(a, b, pts, pts + self.pan)
        if ok.sum() < 0.5 * len(pts):  # 镜头突然转得很快：先看整个画面大概挪了多少，再从那里找
            tiny = [cv2.resize(i, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32) for i in (a, b)]
            jump, _ = cv2.phaseCorrelate(*tiny, cv2.createHanningWindow(tiny[0].shape[::-1], cv2.CV_32F))
            q2, ok2 = _flow(a, b, pts, pts + 2 * np.array(jump))
            if ok2.sum() > ok.sum():
                q, ok = q2, ok2
        if ok.sum() < max(8, 0.3 * len(pts)):
            self.pan = np.zeros(2)
            return None, NONE
        p, q = pts[ok], q[ok]
        moved = np.linalg.norm(q - p, axis=1) >= 0.2
        if 8 <= moved.sum() >= 0.2 * len(p):  # 界面、准星、字幕不跟着镜头动：只看动了的点
            p, q = p[moved], q[moved]
        m, inside = cv2.findHomography(p, q, cv2.RANSAC, 1.0) if len(p) >= 20 else (None, None)  # 镜头转动正好是这种变换
        if m is None:
            m, inside = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=1.0)
            m = None if m is None else np.vstack([m, [0, 0, 1]])
        if m is None:
            return None, NONE
        if inside.sum() < 0.4 * len(p):
            if moved.sum() < 0.5 * ok.sum():  # 只有几样东西各动各的，镜头没动
                m, p, q = np.eye(3), pts[ok][~moved], pts[ok][~moved]
            else:
                self.pan = np.median(q - p, axis=0)
                return None, NONE
        self.pan = np.median(q - p, axis=0)
        rest = q - _warp(m, p)  # 各处和整体差多少：近处、远处不一样多
        return (lambda c: 2 * _warp(m, np.reshape(c, (1, 2)) / 2)[0]), 2 * rest

    def _track(self, a: np.ndarray, b: np.ndarray, camera) -> bool:
        x, y, w, h = self.box
        mask = np.zeros(a.shape, np.uint8)
        m = 0.1 if min(w, h) >= 24 else 0.0  # 框边上多半是背景
        mask[max(int(y + m * h), 0):max(int(y + (1 - m) * h) + 1, 0), max(int(x + m * w), 0):max(int(x + (1 - m) * w) + 1, 0)] = 255
        pts = cv2.goodFeaturesToTrack(a, POINTS, 0.01, max(min(w, h) / 12, 2), mask=mask)
        if pts is None:
            return False
        pts = pts.reshape(-1, 2)
        best = None
        guesses = [self.speed] + ([camera(self._center()) - self._center()] if camera is not None else [])
        for g in guesses:  # 按上一帧的速度猜，或者按背景这一帧的移动猜（突然一晃）
            q, ok = _flow(a, b, pts, pts + g)
            if best is None or ok.sum() > best[1].sum():
                best = q, ok
            if ok.sum() >= 0.8 * len(pts):
                break
        q, ok = best
        if ok.sum() < max(MIN_POINTS, 0.25 * len(pts)):
            return False
        p, q = pts[ok], q[ok]
        if camera is not None:  # 框里总有几块背景：有一伙点和背景走得不一样，那伙才是它
            apart = np.linalg.norm(q - np.array([camera(v) for v in p]), axis=1) >= APART
            if max(MIN_POINTS, 0.25 * len(p)) <= apart.sum() < len(p):
                p, q = p[apart], q[apart]
        d = np.median(q - p, axis=0)
        near = np.linalg.norm(q - p - d, axis=1) <= max(2.0, 0.05 * max(w, h))
        if near.sum() < max(MIN_POINTS, 0.4 * len(p)):
            return False
        p, q = p[near], q[near]
        i, j = np.triu_indices(len(p), 1)
        dp, dq = np.linalg.norm(p[i] - p[j], axis=1), np.linalg.norm(q[i] - q[j], axis=1)
        far = dp >= 0.2 * max(w, h)
        s = float(np.clip(np.median(dq[far] / dp[far]), 0.9, 1.1)) if far.sum() >= 5 else 1.0
        # 点的中心不一定是框的中心：绕着点的中心放大
        c = self._center()
        d = np.median(q, axis=0) + (c - np.median(p, axis=0)) * s - c
        old = list(self.box)
        self._shift(d, s)
        if self.visible() >= 0.6 and self._alike(b, self.box) < LIKE:
            self.box = old
            return False
        self.speed = d
        self.like = 0.95 * self.like + 0.05 * self._patch(b, self.box)
        return True

    @staticmethod
    def _patch(gray: np.ndarray, box: list[float]) -> np.ndarray:
        """框里的样子，缩成 PATCH 见方，减去平均、除以标准差。出了画面的部分用边上的补。"""
        x, y, w, h = box
        m = np.float32([[w / PATCH, 0, x], [0, h / PATCH, y]])
        part = cv2.warpAffine(gray, m, (PATCH, PATCH), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        return (part - part.mean()) / max(float(part.std()), 2.0)

    def _alike(self, gray: np.ndarray, box: list[float], like: np.ndarray | None = None) -> float:
        a, b = self.like if like is None else like, self._patch(gray, box)
        return float((a * b).mean() / max(float(a.std() * b.std()), 1e-3))

    def _search(self, gray: np.ndarray, img: np.ndarray | None) -> None:
        """在附近按记住的样子找。检测模型平时认得它的话，找到了也要等检测模型确认才算数。"""
        x, y, w, h = self.box
        k = PATCH / math.sqrt(w * h)
        tw, th = max(round(w * k), 8), max(round(h * k), 8)
        pad = 1.0 * max(w, h)
        x0, y0 = max(int(x - pad), 0), max(int(y - pad), 0)
        part = gray[y0:max(int(y + h + pad), 0), x0:max(int(x + w + pad), 0)]
        if min(part.shape[:2], default=0) < 8:
            return
        part = cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        if part.shape[0] < th or part.shape[1] < tw:
            return
        found = cv2.matchTemplate(part.astype(np.float32), cv2.resize(self.like, (tw, th)), cv2.TM_CCOEFF_NORMED)
        _, best, _, at = cv2.minMaxLoc(found)
        box = [x0 + at[0] / k, y0 + at[1] / k, w, h]
        if best >= FIND and (img is None or same_look(self.look, look_of(img, [round(v / self.k) for v in box])) >= SAME_LOOK):
            self.box = box
            self._found(not self._known())

    def _found(self, sure: bool = True) -> None:
        self.lost, self.speed = None, np.zeros(2)
        self.since, self.missed, self.denied = None if sure else self.since, 0, False
        self.own.clear()

    # ---- 它自己动没动 ----

    def _own_motion(self, now: float, camera, spread: np.ndarray) -> list[dict]:
        if self.lost is not None or camera is None or len(self.past) < 2:
            self.own.clear()
            return []
        before = self.past[-2][1]
        c = np.array([before[0] + before[2] / 2, before[1] + before[3] / 2])
        d = self._center() - camera(c)
        step = float(np.hypot(*d))
        # 背景里有多少地方也沿着这个方向多挪或少挪了一截：多半是远近不同（视差），不是它自己在动
        also = float((np.abs(spread @ d) >= LIKEWISE * step * step).mean()) if step > 0 else 0.0
        self.own.append((now, d[0], d[1], float(np.percentile(np.hypot(*spread.T), 75)), also * step, step))
        while now - self.own[0][0] > WINDOW_S:
            self.own.popleft()
        span = now - self.own[0][0]
        if span < 0.5 * WINDOW_S:
            return []
        dx, dy, noise = (sum(o[i] for o in self.own) / span for i in (1, 2, 3))
        need = max(MOVE_SIZE * math.sqrt(self.box[2] * self.box[3]), MOVE_MIN * self.prev.shape[1], PARALLAX * noise)
        fast = math.hypot(dx, dy)
        if sum(o[4] for o in self.own) > ALSO * sum(o[5] for o in self.own):
            fast = 0.0
        if fast >= need:
            want = self.moving if self.moving and fast < 1.5 * need else direction(dx, dy)
        else:
            want = self.moving if fast >= STILL * need else ""
        if want != self.want[0]:
            self.want = (want, now)
        if want == self.moving or now - self.want[1] < MOVE_HOLD_S:
            return []
        old, self.moving = self.moving, want
        return [{"change": "stopped" if not want else "turned" if old else "moving", **({"direction": want} if want else {})}]

    # ---- 用检测结果校正 ----

    def anchor(self, objects: list[dict], at: float, img: np.ndarray) -> dict | None:
        """objects：at 那一刻的画面 img 里（它附近）认出的东西，bbox 是原图坐标。返回对上的那个。"""
        if self.over or self.since is not None and at < self.since:  # 跟丢之前的画面，说明不了它现在还在
            return None
        then = next((b for t, b in reversed(self.past) if t <= at), None)
        if then is None:
            return None
        scaled = [(o, [v * self.k for v in o["bbox"]]) for o in objects]
        sure = True
        best = max(scaled, key=lambda s: overlap(then, s[1]), default=None)
        # 跟丢过的，原处的东西也可能是挡住它的那个：要像它
        if best is None or overlap(then, best[1]) < SAME_BOX or self.since is not None and self._resembles(best[0], img) < SAME_LOOK:
            sure = self.lost is None  # 跟丢后在旁边找到的：下一次还认得出才算数
            best = self._elsewhere(scaled, then, img)  # 跟丢了，或者跟偏到背景上了：旁边那个同名、颜色也像的才是它
        if best is None:
            if self.lost is None:
                self.missed += 1
                # 一直认得出的，现在那里认不出：样子也变了，或者本来就是按样子找回来的，那就不是它
                if self._known() and (self.missed >= DOUBTS if self.since is not None else self.missed >= MISSES and self._alike(self.prev, self.box, self.sure) < FIND):
                    self.lost = self.now
                    self.since = self.now if self.since is None else self.since
                    self.leaving, self.denied = "", True
            return None
        o, b = best
        self.recognized, self.unseen, self.missed = self.recognized + 1, self.unseen + self.missed, 0
        self.names.add(o["name"])
        # 那一刻框偏了多少，现在就挪多少；现在它又变大变小了的部分保留
        sx, sy = self.box[2] / then[2], self.box[3] / then[3]
        c = self._center() + [(b[0] + b[2] / 2 - then[0] - then[2] / 2) * sx, (b[1] + b[3] / 2 - then[1] - then[3] / 2) * sy]
        w, h = b[2] * sx, b[3] * sy
        old = self.box
        self.box = [c[0] - w / 2, c[1] - h / 2, w, h]
        moved = np.array([self.box[0] - old[0], self.box[1] - old[1], w - old[2], h - old[3]])
        self.past = deque(((t, list(np.array(p) + moved)) for t, p in self.past), maxlen=self.past.maxlen)  # 校正框不算它自己动了
        self.like = self._patch(small(img), b)  # 用认出它的那幅画面：现在它可能已经被挡住了
        if sure:
            self.sure = self.like
            self.look = 0.8 * self.look + 0.2 * look_of(img, o["bbox"])
        if self.since is not None:
            self._found(sure)
        return o

    def _known(self) -> bool:
        """检测模型平时认得出它。时有时无的不算：那时认不出，说明不了它不在了。"""
        return self.recognized >= max(KNOWN, KNOWN_SHARE * (self.recognized + self.unseen))

    def _resembles(self, o: dict, img: np.ndarray) -> float:
        """颜色有多像它；叫法没见过的要更像。"""
        return same_look(self.look, look_of(img, o["bbox"])) - (0 if o["name"] in self.names else OTHER_NAME)

    def _elsewhere(self, scaled: list[tuple[dict, list[float]]], then: list[float], img: np.ndarray):
        size = lambda b: math.sqrt(b[2] * b[3])
        middle = lambda b: (b[0] + b[2] / 2, b[1] + b[3] / 2)
        near = []
        for n, (o, b) in enumerate(scaled):
            named = o["name"] in self.names  # 换了叫法的，只在刚跟丢时才认，大小也要差不多
            times = 2.5 if named else 1.5
            if (named or self.lost is not None and self.recognized and self.now - self.since < HOLD_S) and 1 / times <= size(b) / size(then) <= times \
                    and math.dist(middle(b), middle(then)) <= REACH * max(then[2:]):
                near.append((self._resembles(o, img), n))
        alike, n = max(near, default=(0.0, 0))
        return scaled[n] if alike >= SAME_LOOK else None


# ---- 取画面、请检测模型帮忙、发消息 ----

FPS = 30.0
CHECK_S = 0.5  # 隔多久请检测模型认一次
REST = 4.0  # 认一次花了 d 秒，就至少隔 REST × d 秒：没有显卡的电脑上不会一直占着
CHECK_SCORE = 0.4  # 校正时把握低一点的也看：只是用来对位置
AROUND = 2.5  # 校正时看它周围自身大小的这么多倍
AROUND_MIN = 320
PERSON = 0.4  # 和「人」的框重叠这么多：指的是人
MIN_BOX = 12
PAUSE_S = 20.0  # 窗口被挡住、最小化、变了大小，这么久还没恢复就结束
SHOT_S = 1.0  # 每隔这么久留一张它的近照
SHOTS = 6
SHOT_SIDE = 384
SHOT_BAR = 26
MINUTES = 10.0
MINUTES_MAX = 60.0


def _inside(rect, x: float, y: float) -> bool:
    return rect[0] <= x < rect[2] and rect[1] <= y < rect[3]


def _covers(a: list, b: list) -> float:
    """b 有多少在 a 里面。"""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return ix * iy / max(b[2] * b[3], 1)


class FollowLoop:
    """一次只盯一个（人的眼睛也是）。ctx：插件的 ctx；objects()：正在运行的 builtin:objects，没开时是 None；
    tell(事件, 交代它的助手) 发消息；origin()：整张画面左上角的坐标。只在盯着的时候才有线程在跑。"""

    def __init__(self, ctx, objects, tell, origin=lambda: (0, 0), threaded: bool = True):
        self.ctx, self.objects, self.tell, self.origin, self.threaded = ctx, objects, tell, origin, threaded
        self._lock = threading.RLock()
        self.f: Follower | None = None
        self.last = ""  # 上一个是怎么结束的
        self._run = 0  # 第几次开始：换了一个以后，旧线程自己退出

    # ---- 给工具用 ----

    def start(self, args: dict, client: str = "") -> str:
        """开始盯一个。返回说明；没开始时以 not started 开头。"""
        plugin = self.objects()
        detector = getattr(plugin, "detector", None)
        if detector is None:
            return ("not started: this needs object recognition, which is off or still loading. Turn it on with the features tool "
                    "(objects: true), wait some seconds and try again")
        x, y, what = args.get("x"), args.get("y"), " ".join(str(args.get("what") or "").split())[:60]
        if (x is None) != (y is None) or (x is None and not what):
            raise ValueError("follow needs x and y (the center of the thing), or what (its name, e.g. car)")
        if (args.get("width") is None) != (args.get("height") is None):
            raise ValueError("follow needs both width and height, or neither")
        windows = [n for n in self.ctx.windows() if not n["minimized"]]
        window = next((n for n in windows if (_inside(n["rect"], float(x), float(y)) if x is not None else n["seen"])), None)
        if window is None:
            return "not started: no window there"
        if not window["seen"]:
            return "not started: the window there is hidden from GLANCE by the user"
        img, left, top = self._window(window)
        if img is None:
            return "not started: no frame yet, or the window is outside the screens"
        now = self.ctx.now()
        found, why = plugin.look_at(img)
        if why:
            return f"not started: {why}"
        found = [o for o in found if not o.get("background")]
        size = args.get("width") is not None
        if x is None:
            named = [o for o in found if what.lower() in o["name"].lower()]
            if not named:
                names = ", ".join(sorted({o["name"] for o in found})) or "nothing"
                return (f'not started: no "{what}" recognized in {window["app"]} now (recognized: {names}). Look with look_at or look_back and '
                        "give x, y, width and height of the thing")
            pick = max(named, key=lambda o: o["bbox"][2] * o["bbox"][3])
            box = pick["bbox"]
        else:
            px, py = float(x) - left, float(y) - top
            if size:
                w, h = float(args["width"]), float(args["height"])
                box = [px - w / 2, py - h / 2, w, h]
                pick = max(found, key=lambda o: overlap(box, o["bbox"]), default=None)
                if pick is not None and overlap(box, pick["bbox"]) < 0.5:
                    pick = None
            else:
                here = [o for o in found if _inside((o["bbox"][0], o["bbox"][1], o["bbox"][0] + o["bbox"][2], o["bbox"][1] + o["bbox"][3]), px, py)]
                pick = min(here, key=lambda o: o["bbox"][2] * o["bbox"][3], default=None)
                if pick is None:
                    return "not started: nothing recognized at that point. Give width and height too (a box just around the thing); it can be followed without knowing its name"
            box = pick["bbox"] if pick is not None else box
        x0, y0 = max(box[0], 0), max(box[1], 0)
        box = [x0, y0, min(box[0] + box[2], img.shape[1]) - x0, min(box[1] + box[3], img.shape[0]) - y0]
        if min(box[2:]) < MIN_BOX:
            return "not started: it is too small to follow"
        people = window["app"].lower() in plugin.people_apps
        if not people and self._is_person(self._detect(detector, img, box), box):
            return "not started: that looks like a person. GLANCE follows people only in programs the user listed in people_apps"
        with self._lock:
            old = self._close("replaced by another one") if self.f is not None else None
            self.looks, self.spent = 0, 0.0  # 看了几次、一共用了几秒，结束时记一行
            self.f = Follower(img, box, now, pick["name"] if pick is not None else "")
            self.name = (what if x is not None else "") or (pick["name"] if pick is not None else "the thing")
            self.window, self.people, self.client = dict(window), people, client
            self.at = (left, top)
            self.started = now
            self.ends = now + min(max(float(args.get("minutes") or MINUTES), 0.1), MINUTES_MAX) * 60
            self.paused: tuple[str, float] | None = None
            self.persons = 0
            self.shots: deque = deque(maxlen=SHOTS)  # (时间, 近照)：只在内存里，结束就丢
            self.next_check = self.next_shot = 0.0
            self.checked = None  # 检测模型刚给的结果，等着用
            self._busy = False
            self._gray = None
            self._run += 1
            run = self._run
            self._shoot(img, now)
            text = (f"following {self.name} in {window['app']}, now at {self._where()}"
                    + ("" if pick is not None else "; the detector doesn't know what it is, so it is followed by its looks only and is lost more easily"))
        if old:
            self.tell(*old)
        if self.threaded:
            threading.Thread(target=self._loop, args=(run,), name="mcp-follow", daemon=True).start()
        return text

    def stop(self) -> str:
        with self._lock:
            if self.f is None:
                return "not following anything"
            self._close("stopped as asked")
            return self.last

    def line(self) -> str:
        """给 screen_now 的一行；没在盯时是空的。"""
        with self._lock:
            return "" if self.f is None else "following: " + self._now()

    def status(self, picture: bool = False) -> str | dict:
        with self._lock:
            if self.f is None:
                return "not following anything" + (f". Last: {self.last}" if self.last else "")
            text, shots, now = "following: " + self._now(), list(self.shots), self.ctx.now()
        return self._sheet(text, shots, now) if picture and shots else text

    # ---- 说成一句话 ----

    def _place(self) -> tuple[list[int], str]:
        """(虚拟桌面坐标的框, 在窗口里的哪一格)。"""
        x, y, w, h = self.f.bbox()
        return [x + self.at[0], y + self.at[1], w, h], region_of(x + w // 2, y + h // 2, self.f.width, self.f.height)

    def _where(self) -> str:
        (x, y, w, h), region = self._place()
        return f"({x + w // 2},{y + h // 2}) size {w}x{h}, {region.replace('_', '-')} of the window"

    def _now(self) -> str:
        f, now = self.f, self.ctx.now()
        if self.paused is not None:
            how = f"paused: {self.paused[0]}, last"
        elif f.out is not None or f.lost is not None or f.told_hidden:
            how = "can't see it right now, last"
        else:
            how = (f"moving {f.moving.replace('_', '-')} by itself (estimate)" if f.moving else "not moving by itself, or too little to tell") + ","
        return f"{self.name} in {self.window['app']}, for {int(now - self.started)} s | {how} at {self._where()}"

    def _sentence(self, c: dict) -> str:
        way = c.get("direction", "").replace("_", "-")
        return {"moving": f"started moving {way} by itself (estimate, the view's own movement is taken out)",
                "turned": f"is now moving {way} (estimate)",
                "stopped": "stopped moving (estimate)",
                "hidden": "can't be seen: hidden behind something, or it changed too fast",
                "back": "is visible again",
                "left": f"left the view ({way} side), so no longer followed",
                "lost": f"was lost: not seen for {LOST_S:g} s (covered, changed, or out of view after a fast turn), so no longer followed"}[c["change"]]

    # ---- 一直盯着 ----

    def _loop(self, run: int) -> None:
        while True:
            began = time.monotonic()
            with self._lock:
                if self.f is None or self._run != run:
                    return
            try:
                self.step()
            except Exception as e:  # 盯着出错不能弄崩 Glance
                self.ctx.log.warning("follow: %s", e)
                with self._lock:
                    if self._run != run or self.f is None:
                        return
                    done = self._close("stopped because of an error in GLANCE", "error")
                self.tell(*done)
                return
            time.sleep(max(1 / FPS - (time.monotonic() - began), 0.002))

    def step(self) -> None:
        """看一帧。"""
        events = []
        with self._lock:
            if self.f is None:
                return
            began, looks = time.perf_counter(), self.looks
            events = self._step(self.ctx.now())
            if self.looks > looks:
                self.spent += time.perf_counter() - began
        for e in events:
            self.tell(*e)

    def _step(self, now: float) -> list[tuple[dict, str]]:
        f = self.f
        if now >= self.ends:
            return [self._close(f"stopped after {int((self.ends - self.started) / 60)} min as set", "time")]
        why, img = self._see()
        if why:
            self.paused = (why, self.paused[1] if self.paused else now)
            if now - self.paused[1] >= PAUSE_S:
                return [self._close(f"no longer followed: {why}", "lost")]
            return []
        if self.paused:  # 停了一阵再接上：这中间过的时间不算
            gone, self.paused, self._gray = now - self.paused[1], None, None
            f.resume(gone)
        gray = small(img)
        if self._gray is not None and np.array_equal(gray, self._gray) and f.lost is None and f.out is None and now - f.now < 0.2:
            return []  # 画面还没更新
        self._gray = gray
        self.looks += 1
        out = []
        for c in f.step(gray, now, img):
            if f.over:
                return [*out, self._close(self._sentence(c), c["change"], c.get("direction"))]
            out.append(self._event(c["change"], self._sentence(c), c.get("direction")))
        if self.checked is not None:
            objects, at, seen, box = self.checked
            self.checked = None
            if not self.people:
                self.persons = self.persons + 1 if self._is_person(objects, box) else 0
                if self.persons >= 2:
                    return [*out, self._close("no longer followed: it looks like a person, and people are followed only in programs in people_apps", "person")]
            f.anchor([o for o in objects if self.people or o["name"] != "person"], at, seen)
        if not self._busy and now >= self.next_check:
            self._busy = True
            job = (self._run, img, f.bbox(), now)
            if self.threaded:
                threading.Thread(target=self._check, args=job, name="mcp-follow-look", daemon=True).start()
            else:
                self._check(*job)
        if now >= self.next_shot and f.lost is None and f.out is None:
            self._shoot(img, now)
        return out

    def _window(self, n: dict):
        """窗口露在屏幕里的画面和左上角。"""
        l, t, r, b = n["rect"]
        img = self.ctx.grab(bbox=[l, t, r - l, b - t])
        if img is None or min(img.shape[:2]) < 2 * MIN_BOX:
            return None, 0, 0
        ox, oy = self.origin()  # 伸出屏幕的部分被切掉了（最大化的窗口四边各伸出几个像素）
        return img, max(l, ox), max(t, oy)

    def _see(self):
        """它所在的窗口现在的画面：(看不成的原因, 图)。"""
        windows = self.ctx.windows()
        at = next((i for i, n in enumerate(windows) if n["id"] == self.window["id"]), None)
        if at is None:
            return "the window was closed or hidden", None
        n = windows[at]
        if n["minimized"]:
            return "the window is minimized", None
        img, left, top = self._window(n)
        if img is None:
            return "the window is outside the screens", None
        if img.shape[:2] != (self.f.height, self.f.width):
            return "the window changed size", None
        self.at = (left, top)
        x, y, w, h = self._place()[0]
        for up in windows[:at]:
            if not up["minimized"] and _inside(up["rect"], x + w / 2, y + h / 2):
                share = _covers([up["rect"][0], up["rect"][1], up["rect"][2] - up["rect"][0], up["rect"][3] - up["rect"][1]],
                                [left, top, self.f.width, self.f.height])
                if not (up["layered"] and share >= 0.9):  # 整屏的半透明浮层不算挡住
                    return "another window covers it", None
        return "", img

    def _detect(self, detector, img: np.ndarray, box: list) -> list[dict]:
        """在 box 附近认一次，连人也认（只用来判断是不是人）。bbox 是 img 里的坐标。"""
        x, y, w, h = box
        height, width = img.shape[:2]
        side = max(AROUND * max(w, h), AROUND_MIN)
        x0, x1 = (round(min(max(x + w / 2 + s * side / 2, 0), width)) for s in (-1, 1))
        y0, y1 = (round(min(max(y + h / 2 + s * side / 2, 0), height)) for s in (-1, 1))
        found = detector.detect(img[y0:y1, x0:x1], CHECK_SCORE, None, people=True) if min(x1 - x0, y1 - y0) >= MIN_BOX else []
        return [{**o, "bbox": [o["bbox"][0] + x0, o["bbox"][1] + y0, *o["bbox"][2:]]} for o in found]

    @staticmethod
    def _is_person(objects: list[dict], box: list) -> bool:
        """box 指的是人（而不是人旁边、人骑着的东西）。"""
        best = {True: 0.0, False: 0.0}
        for o in objects:
            person = o["name"] == "person"
            share = overlap(box, o["bbox"])
            if person and _covers(o["bbox"], box) >= 0.8:  # 圈的是人身上的一块
                share = max(share, PERSON)
            best[person] = max(best[person], share)
        return best[True] >= PERSON and best[True] > best[False]

    def _check(self, run: int, img: np.ndarray, box: list, at: float) -> None:
        began = time.perf_counter()
        try:
            detector = getattr(self.objects(), "detector", None)
            result = (self._detect(detector, img, box), at, img, box) if detector is not None else None
        except Exception as e:
            self.ctx.log.warning("follow: %s", e)
            result = None
        with self._lock:
            if self._run == run and self.f is not None:
                self.checked, self._busy = result, False
                self.next_check = self.ctx.now() + max(CHECK_S, REST * (time.perf_counter() - began))

    # ---- 消息和近照 ----

    def _event(self, change: str, text: str, way: str | None = None) -> tuple[dict, str]:
        box, region = self._place()
        e = {"type": "follow", "ts": self.ctx.now(), "text": f"{self.name} {text}", "app": self.window["app"], "change": change,
             "name": self.name, "bbox": box, "region": region, "priority": "high"}
        if way:
            e["direction"] = way
        return e, self.client

    def _close(self, text: str, change: str = "stop", way: str | None = None) -> tuple[dict, str]:
        """结束。返回要发的消息。调用时已经拿着锁。"""
        out = self._event(change, text, way)
        self.last = out[0]["text"] + f" (last at {self._where()})"
        if self.looks:
            seconds = max(self.ctx.now() - self.started, 0.1)
            self.ctx.log.info(tr("盯住一个东西：盯了 %.0f 秒，每秒看 %.0f 次，每次 %.0f 毫秒", "Following: %.0f s, %.0f looks/s, %.0f ms each"),
                              seconds, self.looks / seconds, self.spent / self.looks * 1000)
        self.f = None
        self.shots.clear()
        self._gray = self.checked = None
        return out

    def _shoot(self, img: np.ndarray, now: float) -> None:
        """留一张它的近照：它总在正中间，所以镜头怎么晃，看着都是稳的。"""
        x, y, w, h = self.f.bbox()
        half = max(0.8 * max(w, h), 48)
        m = np.float32([[2 * half / SHOT_SIDE, 0, x + w / 2 - half], [0, 2 * half / SHOT_SIDE, y + h / 2 - half]])
        flags = cv2.WARP_INVERSE_MAP | (cv2.INTER_AREA if half * 2 > SHOT_SIDE else cv2.INTER_CUBIC)
        self.shots.append((now, cv2.warpAffine(img, m, (SHOT_SIDE, SHOT_SIDE), flags=flags)))
        self.next_shot = now + SHOT_S

    @staticmethod
    def _sheet(text: str, shots: list, now: float) -> dict:
        from .model_plugin import encode_jpeg

        cols = min(len(shots), 3)
        rows = -(-len(shots) // cols)
        step = SHOT_SIDE + SHOT_BAR
        sheet = np.zeros((rows * step, cols * SHOT_SIDE, 3), np.uint8)
        for i, (ts, shot) in enumerate(shots):
            top, left = i // cols * step, i % cols * SHOT_SIDE
            cv2.putText(sheet, f"{i + 1}: {now - ts:.0f} s ago", (left + 6, top + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            sheet[top + SHOT_BAR:top + step, left:left + SHOT_SIDE] = shot
        text += (f"\npicture: {len(shots)} moments of it, always kept in the middle, oldest first: "
                 + ", ".join(f"{i + 1} = {now - ts:.0f} s ago" for i, (ts, _) in enumerate(shots)))
        return {"text": text, "image": base64.b64encode(encode_jpeg(sheet, sheet.shape[1])).decode("ascii")}
