"""记住离开画面的东西在哪边（v1.1）：镜头转过去、走开以后，还说得出「刚才那棵树现在在你左后方」。

给 builtin:mcp 的 around 工具用。只看画面，不读任何程序的内部数据；AI 叫它开始才看，一段时间没人问就自己停。

- View：在画面上取几百个角点，一张一张跟着它们，算出镜头转了多少、走了多远、每个角点在空间里的哪里。
  没有模型，只有几何；走的远近没有单位（不是米）。镜头有多广（视野角）也是自己估出来的。
  只算转了多少度不够：走上几步，近处的东西就换了方向，所以要知道它在空间里的位置。
- Memory：builtin:objects 认出的东西，记下它身上是哪几个角点；要问的时候，按这些角点的位置算它现在在哪个方向。
- Mapper / Apart：把上面两样放在自己的进程里算，不和截屏、读字抢。
- AroundLoop：取画面、请物体检测认东西。人只用来「盖住」（人自己会动，跟着人算会算错），不记、不说（公平原则）。

画面突然整个换掉、转得太快、没有纹理时会跟丢：先找几秒，认出老地方（菜单关了、转过了素墙）就接着用原来记的；
找不到就从头来，并且如实说；以前的地图再留 5 分钟，回到认识的地方就接着用。
"""

import copy
import math
import os
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

WIDTH = 640  # 画面缩到多宽再算
CORNERS = 300  # 同时跟多少个角点
CELLS = (8, 6)  # 画面分成这么多格，每格的角点一样多：免得都挤在一块花纹上
APART = 8  # 角点之间至少隔这么多像素
FOVS = (50.0, 75.0, 100.0)  # 不知道镜头多广：从这几个水平视野角（度）各算一份、各自校准，留最说得通的
PUZZLED = 0.5  # 还没看出位置、也只有不到这么多点说得通「只转了头」：这个视野角先不要
CHOOSE = 40  # 看出位置以后，再比这么多张才选
BACK_ERROR = 1.0  # 光流正着找一遍再倒着找回来，差这么多像素以内才信
FIT_ERROR = 2.5  # 角点的位置和算出来的差这么多像素以内才算对
START_SHIFT = 2.0  # 近处远处错开的角度（度）的中位数到这么多，才看得出位置
PLACED = 1.0  # 一个角点从两处看，方向差这么多度以上，它的位置才算数
KEYS = 8  # 一起校准最近的这么多张
KEY_EVERY = 8  # 最多隔这么多张留一张用来校准
HOLD = 100  # 跟丢以后，还拿着原来的地图找这么多张（约 5 秒）；认出老地方就接着用，找不到才忘掉。地图用了没多久的，只找差不多那么久
SEARCH = 3  # 每隔这么多张找一次
FOUND = 20  # 至少这么多个点、而且四分之一以上对得上，才算认出老地方（碰巧对上的只有四五个；十几个也能对上，但位置不准）
ALIKE = 0.8  # 样子最像的，要比第二像的近到这么多倍以内才算
NEARLY = 0.9  # 隔了很久再认：要两倍那么多的点，或者几乎每个点都对得上
SPREAD = 0.1  # 对上的点铺开的面积，至少是铺满整个画面时的这么多：挤在一处，位置算不准
BESIDE = 40  # 认出来的点有多远，看这么多像素以内的三个角点
LEVEL = 1.15  # 那三个远近最多差这么多倍
MARKS = 40  # 走过的地方留这么多张画面，朝不同的方向：回到其中一处就认得出来
MARK_TURN = 10.0  # 朝向差了这么多度，或者走了「到周围东西的距离」的 MARK_WALK 倍，才另留一张
MARK_WALK = 0.15
MARK_TRIES = 3  # 每次找，和其中这么多张比，轮流来
OLD_S = 300.0  # 跟丢、重新开始以后，以前的地图再留这么久：回到认识的地方就接着用
OLD_EVERY = 1.0  # 每隔这么久（秒）看看是不是回来了
KNOWN = MARKS + 8  # 最近这么多张画面上认出来的点先留着
TRIES = (1, 3, 6)  # 和倒数第几张留下的比
NEAR = 5  # 一个角点该在哪，先看它旁边这么多个认出来的地方去了哪
FAST = 25.0  # 相邻两张转得比这还多（度）：当作算错了
APART_ERROR = 4.0  # 一个点离它该在的那条线这么多像素：它自己在动
BLOCK = 16  # 记「印在屏幕上的地方」用的小格（像素）
STILL = 0.6  # 别处都在动，这里动了不到这么多像素：印在屏幕上的（血条、文字、准星）
TRAIL = 12  # 看一个点最近这么多张里挪了多少
PASSED = 40  # 这么多张里，别的点多半挪过了这么多像素，
SLOW = 0.25  # 它却只有别的点的这么多倍：跟着屏幕走的（自己的角色、手）
BUNCHED = 0.3  # 靠得住的角点只挤在画面的一小块里：那是一个东西在动，不是镜头

FPS = 20.0  # 每秒看几次
HOP_FPS = 60.0  # 画面动得快时，中间的每一张也跟（只跟角点，不算位置）：隔得越近越跟得住。截屏最多也就这么快
QUICK_FPS = 30.0  # 动得快时每秒看几次；镜头有多广还没定下来时要算三份，还是 FPS
QUICK = 10.0  # 两次之间角点多半挪了这么多像素：动得快
FEW = 0.6  # 中间丢得只剩这么多角点了：不等了，马上算位置、补角点
THREADS = 2  # 它自己的进程里 OpenCV 最多用几个线程：默认用满所有核心，每次只快几毫秒，处理器却多用一倍
CHECK_S = 1.0  # 每隔这么久请物体检测认一次
IDLE_S = 300.0  # 这么久没人问就停
MAX_THINGS = 40
MIN_OWN = 3  # 一样东西身上至少有这么多个有位置的角点，才算知道它在哪
WALKED = 0.3  # 不知道位置、只知道方向的东西：走了「到周围东西的距离」的这么多倍以后，方向就不算数了
SAME = 15.0  # 同名的东西，方向差这么多度以内算同一个
NEXT_TO = 0.3  # 两样东西隔开的，不到「离镜头近的那样有多远」的这么多倍：挨着
MAX_PAIRS = 10
MASK_SCORE = 0.35  # 会自己动的东西有这么像就盖住
MOVERS = frozenset({"person", "dog", "cat", "horse", "bird", "cow", "sheep"})


# ---- 几何 ----

SKEW = -np.cross(np.eye(3)[:, None], np.eye(3)[None]).reshape(3, 9)

def turn(r) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(r, float))[0]


def angle(R: np.ndarray) -> float:
    """转了多少度。"""
    return math.degrees(math.acos(min(max((np.trace(R) - 1) / 2, -1), 1)))


def _skew(v: np.ndarray) -> np.ndarray:
    """v x 什么 = 这个矩阵 @ 什么。v 可以一次给好几个。"""
    return (v @ SKEW).reshape(*v.shape, 3)


def _rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """b = R a 里的 R（最小二乘）。"""
    U, _, V = np.linalg.svd(b.T @ a)
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V


def only_turned(a: np.ndarray, b: np.ndarray, tol: float, rng) -> tuple[np.ndarray, float]:
    """当作镜头只转、没走：(转了多少, 有多少点说得通)。a、b 是同一批点先后的方向。"""
    i = rng.random((100, len(a))).argsort(1)[:, :2]  # 随机取 100 次，每次两个点；一起算，比一次一次算快得多
    U, _, V = np.linalg.svd(b[i].transpose(0, 2, 1) @ a[i])
    U[:, :, 2] *= np.sign(np.linalg.det(U @ V))[:, None]
    fine = ((b - a @ (U @ V).transpose(0, 2, 1)) ** 2).sum(2) < tol ** 2
    best = fine[fine.sum(1).argmax()]
    share = best.mean()
    for _ in range(3):
        if best.sum() < 2:
            return np.eye(3), 0.0
        R = _rotation(a[best], b[best])
        best = np.linalg.norm(b - a @ R.T, axis=1) < tol
    return R, float(share)


def _off(R, t, a, b) -> np.ndarray:
    """每个点离「镜头转了 R、往 t 走」该在的线有多远（弧度，带正负）。R、t 可以一次给好几份。"""
    E = _skew(t) @ R
    x, y = a @ E.swapaxes(-1, -2), b @ E
    e, dot = np.einsum("...j,...j->...", b, x), lambda v: np.einsum("...j,...j->...", v, v)
    return e / np.sqrt(np.maximum(dot(x) + dot(y) - 2 * e ** 2, 0) + 1e-12)  # y 和 a 的点积也是 e


def two_looks(a: np.ndarray, b: np.ndarray, pixel: float, guesses) -> tuple[np.ndarray, np.ndarray, float]:
    """两张之间镜头怎么转、往哪走：(R, t, 有多少点说得通)。从几个猜测出发各自改进，留最好的：只从一个出发常常停在错的地方。"""
    best, s, h = None, 0.5 * pixel, 1e-6
    nudge = np.stack([turn(h * k) for k in np.eye(3)])
    for R in guesses:
        w = np.ones(len(a))
        for _ in range(5):  # 转法定了，走的方向和每个点先后两个方向的叉积垂直
            n = np.cross(a @ R.T, b) * w[:, None]
            t = np.linalg.svd(n.T @ n)[0][:, 2]
            w = 1 / (1 + (_off(R, t, a, b) / (2 * s)) ** 2)
        r = _off(R, t, a, b)
        cost, lam = np.log1p((r / s) ** 2).sum(), 1e-3
        for _ in range(25):
            side = np.linalg.svd(t[None])[2][1:]
            ts = t + h * side
            Rs, ts = np.concatenate([nudge @ R, np.stack([R, R])]), np.concatenate([np.stack([t] * 3), ts / np.linalg.norm(ts, axis=1)[:, None]])
            J = (_off(Rs, ts, a, b) - r).T / h
            w = 1 / (1 + (r / s) ** 2)
            H = (J * w[:, None]).T @ J
            d = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), J.T @ (w * r))
            R2, t2 = turn(d[:3]) @ R, t + d[3:] @ side
            t2 /= np.linalg.norm(t2)
            r2 = _off(R2, t2, a, b)
            cost2 = np.log1p((r2 / s) ** 2).sum()
            if cost2 < cost:
                done = cost - cost2 < 1e-4 * cost
                R, t, r, cost, lam = R2, t2, r2, cost2, max(lam / 5, 1e-9)
                if done:
                    break
            elif (lam := lam * 8) > 1e3:
                break
        if best is None or cost < best[0]:
            best = cost, R, t, float((np.abs(r) < 3 * s).mean())
    return best[1:]


def meet(C0, a, C1, b):
    """两条视线（起点 C、方向）最近的地方：(中点, 沿第一条多远, 沿第二条多远, 两条隔多远)。"""
    cos, d = (a * b).sum(1), C1 - C0
    den = 1 - cos ** 2 + 1e-12
    u, v = ((a * d).sum(1) - cos * (b * d).sum(1)) / den, (cos * (a * d).sum(1) - (b * d).sum(1)) / den
    P0, P1 = C0 + u[:, None] * a, C1 + v[:, None] * b
    return (P0 + P1) / 2, u, v, np.linalg.norm(P0 - P1, axis=1)


def adjust(Rs, ts, X, look, point, uv, f: float, fixed: int, free_f: bool = False, steps: int = 3):
    """一起微调镜头位置（前 fixed 张不动）、点的位置、要的话还有焦距，让每个点都落在看到的地方（光束法平差）。

    look、point：每条记录是第几张、第几个点；uv：以画面中心为 0 的像素。返回 (Rs, ts, X, f, 每条差多少像素)。"""
    K, N = len(Rs), len(X)
    free = np.r_[np.repeat(np.arange(K) >= fixed, 6), free_f]
    cams, eye = 6 * K, np.eye(3)

    def error(Rs, ts, X, f):
        Y = (Rs[look] @ X[point][:, :, None])[:, :, 0] + ts[look]
        z = np.maximum(Y[:, 2], 1e-6)
        r = f * Y[:, :2] / z[:, None] - uv
        r[Y[:, 2] <= 1e-6] = 50
        return Y, z, r

    def total(r):
        return np.log1p((r ** 2).sum(1)).sum()

    def gather(index, n, values):  # 按 index 分组相加
        flat = values.reshape(len(values), -1)
        return np.stack([np.bincount(index, flat[:, k], n) for k in range(flat.shape[1])], 1).reshape(n, *values.shape[1:])

    Y, z, r = error(Rs, ts, X, f)
    cost, lam = total(r), 1e-4
    for _ in range(steps):
        w = 1 / (1 + (r ** 2).sum(1))
        P = np.zeros((len(r), 2, 3))
        P[:, 0, 0] = P[:, 1, 1] = f / z
        P[:, 0, 2], P[:, 1, 2] = -f * Y[:, 0] / z ** 2, -f * Y[:, 1] / z ** 2
        Jc, Jx, Jf = np.concatenate([-P @ _skew(Y - ts[look]), P], 2), P @ Rs[look], (Y[:, :2] / z[:, None])[:, :, None]
        wc, wx, r1 = w[:, None, None] * Jc.transpose(0, 2, 1), w[:, None, None] * Jx.transpose(0, 2, 1), r[:, :, None]
        V, gx = gather(point, N, wx @ Jx), gather(point, N, wx @ r1)[:, :, 0]
        U, g = np.zeros((cams + 1, cams + 1)), np.zeros(cams + 1)
        for k, block in enumerate(gather(look, K, wc @ Jc)):
            U[6 * k:6 * k + 6, 6 * k:6 * k + 6] = block
        g[:cams] = gather(look, K, wc @ r1).ravel()
        U[:cams, cams] = U[cams, :cams] = gather(look, K, wc @ Jf).ravel()
        U[cams, cams], g[cams] = (w * (Jf[:, :, 0] ** 2).sum(1)).sum(), (w * (Jf[:, :, 0] * r).sum(1)).sum()
        W = np.zeros((cams + 1, N, 3))
        W[:cams] = gather(look * N + point, K * N, wc @ Jx).reshape(K, N, 6, 3).transpose(0, 2, 1, 3).reshape(cams, N, 3)
        W[cams] = gather(point, N, wx @ Jf)[:, :, 0]
        for _ in range(4):
            Vi = np.linalg.inv(V + (lam * np.trace(V, axis1=1, axis2=2) + 1e-9)[:, None, None] * eye)
            WV = (W.transpose(1, 0, 2) @ Vi).transpose(1, 0, 2).reshape(cams + 1, -1)
            # 用 cv2 乘：numpy 会为这么小的矩阵叫起所有核，反而慢好几倍
            S = U + np.diag(lam * np.diag(U) + 1e-9) - cv2.gemm(WV, W.reshape(cams + 1, -1), 1, None, 0, flags=cv2.GEMM_2_T)
            d = np.zeros(cams + 1)
            d[free] = -np.linalg.solve(S[np.ix_(free, free)], (g - WV @ gx.ravel())[free])
            dx = -(Vi @ (gx + np.tensordot(d, W, 1))[:, :, None])[:, :, 0]
            step = d[:cams].reshape(K, 6)
            new = np.stack([turn(s[:3]) @ R for s, R in zip(step, Rs)]), ts + step[:, 3:], X + dx, f + d[cams]
            after = error(*new) if new[3] > 0 else None
            if after is not None and total(after[2]) < cost:
                break
            lam *= 10
        else:
            break
        gain = cost - total(after[2])
        (Rs, ts, X, f), (Y, z, r), cost, lam = new, after, cost - gain, max(lam / 10, 1e-8)
        if gain < 1e-3 * cost:
            break
    return Rs, ts, X, f, np.linalg.norm(r, axis=1)


# ---- 跟着画面 ----

class Spots:
    """画面上认得出来的点和它们的样子。同一张画面只算一次，几份 View 一起用：找老地方时这一步最花时间。跟点也一样。"""

    def __init__(self):
        self.sift, self.known = cv2.SIFT_create(1000), []
        self.pair, self.gone, self.strong, self.now, self.pairs = (None, None), {}, (None, None), None, []

    def of(self, gray: np.ndarray):
        for old, spots in self.known:
            if old is gray:
                return spots
        spots = self.sift.detectAndCompute(gray, None)
        self.known = self.known[1 - KNOWN:] + [(gray, spots)]
        return spots

    def same(self, old: np.ndarray, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """两张上样子一样的点：(在 old 的哪里, 在 gray 的哪里)。"""
        if gray is not self.now:
            self.now, self.pairs = gray, []
        for was, pair in self.pairs:
            if was is old:
                return pair
        (before, looks), (after, looks2) = self.of(old), self.of(gray)
        near = cv2.BFMatcher().knnMatch(looks, looks2, k=2) if min(len(before), len(after)) >= FOUND else []
        near = [a for a, b in near if a.distance < ALIKE * b.distance]
        pair = np.array([before[m.queryIdx].pt for m in near]).reshape(-1, 2), np.array([after[m.trainIdx].pt for m in near]).reshape(-1, 2)
        self.pairs.append((old, pair))
        return pair

    def strength(self, gray: np.ndarray) -> np.ndarray:
        """每个像素有多像角点。"""
        if gray is not self.strong[0]:
            self.strong = gray, cv2.cornerMinEigenVal(gray, 3)
        return self.strong[1]

    def flow(self, prev: np.ndarray, gray: np.ndarray, p: np.ndarray, follow) -> tuple[np.ndarray, np.ndarray]:
        """follow(prev, gray, p)，几份 View 里一样的点只跟一次（刚开始时一半以上一样）。"""
        if prev is not self.pair[0] or gray is not self.pair[1]:
            self.pair, self.gone = (prev, gray), {}
        names = [v.tobytes() for v in p]
        new = [i for i, name in enumerate(names) if name not in self.gone]
        if new:
            q, ok = follow(prev, gray, p[new])
            self.gone.update(zip([names[i] for i in new], zip(q, ok)))
        return np.array([self.gone[n][0] for n in names], np.float32).reshape(-1, 2), np.array([self.gone[n][1] for n in names], bool)


class View:
    """镜头现在朝哪、在哪：看到的位置 = R @ 空间里的位置 + t。look() 喂一张一张的灰度小图。"""

    PER = ("p", "id", "first", "key0", "age", "moved", "trail")  # 每个正在跟的角点各有一份的东西

    def __init__(self, width: int, height: int, fov: float, free: bool = True, spots: Spots | None = None):
        self.w, self.h = width, height
        self.f, self.free = width / 2 / math.tan(math.radians(fov) / 2), free
        self.R, self.t, self.step = np.eye(3), np.zeros(3), np.eye(3)
        self.places, self.wide = np.full((0, 3), np.nan), np.zeros(0)  # 每个角点（按编号）在哪；从两处看它方向差了多少度
        self.epoch = 0  # 跟丢几次了：编号不同的，位置对不上
        self.fast = False  # 画面动得快：两次 look 中间的也要跟（hop）
        self.still = np.zeros((height // BLOCK + 1, width // BLOCK + 1))
        self.skip: list = []  # 会自己动的东西的框（x0, y0, x1, y1），不在上面取点
        self.misfit: list[float] = []  # 每一张算出来的和看到的差多少（像素）：越小越可信
        self.fits = 0  # 看出位置以后，又看了几张
        self.spots = spots or Spots()
        self.adrift = 0  # 正在找老地方：已经找了几张
        self.now = self.since = 0.0  # 现在；从什么时候开始找的
        self.prev = None
        self.rng = np.random.default_rng(0)
        self._clear()

    def _clear(self) -> None:
        self.p, self.first, self.trail = np.zeros((0, 2), np.float32), np.zeros((0, 2)), np.zeros((0, TRAIL, 2))
        self.id, self.key0, self.age, self.moved = np.zeros(0, int), np.zeros(0, int), np.zeros(0, int), np.zeros(0, bool)
        self.before: list = []  # 跟丢之前最后一张，和 keys 里的一样
        self.hops = 0  # 上次 look 以后 hop 了几张
        self.keys: list = []  # 留下来校准用的：[R, t, 角点编号, 角点位置, 画面]
        self.turned = 1.0  # 还没看出位置时：最近有多少点说得通「只转了头」
        self.marks: list = []  # 走过的地方：和 keys 里的是同一份，朝不同的方向
        self.next = 0  # 下次从 marks 里的第几张找起
        self.started = False  # 看出位置了没有；没有时只知道转了多少

    @property
    def puzzled(self) -> bool:
        """一直看不出位置，可是只当作转头又说不通：多半是镜头有多广猜错了。"""
        return not self.started and self.turned < PUZZLED

    @property
    def at(self) -> np.ndarray:
        """镜头在哪。"""
        return -self.R.T @ self.t

    def rays(self, p) -> np.ndarray:
        """画面上的点 -> 从镜头看过去的方向。"""
        p = np.asarray(p, float).reshape(-1, 2)
        v = np.column_stack([(p[:, 0] - self.w / 2) / self.f, (p[:, 1] - self.h / 2) / self.f, np.ones(len(p))])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def placed(self) -> np.ndarray:
        """正在跟的角点里，哪些的位置算数。"""
        return self.wide[self.id] >= PLACED

    def _keep(self, ok) -> None:
        for name in self.PER:
            setattr(self, name, getattr(self, name)[ok])

    def _lost(self, gray) -> None:
        self.epoch += 1
        self.t, self.step, self.misfit, self.fits = np.zeros(3), np.eye(3), [], 0
        self._clear()
        self._key(gray)

    def _astray(self, gray) -> None:
        """跟不上了：有地图就先留着，看看能不能认出老地方（菜单关了、转过一面素墙以后）。"""
        self.adrift, self.since = 1 if self.started else HOLD + 1, self.now
        self._search(gray)

    def _search(self, gray) -> None:
        """按样子认老地方：最近几张上的角点在这一张的哪里，倒推镜头在哪。"""
        self.adrift += 1
        if self.adrift > min(HOLD, 10 + self.fits) or self.fits >= CHOOSE and self.now - self.since > HOLD / FPS:  # 菜单不动时没有新画面，光数张数会拖很久
            self.adrift = 0
            self._lost(gray)
            return
        if self.adrift % SEARCH != 2:
            return
        tries = TRIES if self.fits >= CHOOSE else TRIES[:1]
        for key in [self.before] * bool(self.before) + [self.keys[-back] for back in tries if back <= len(self.keys)]:
            if self._again(gray, key):
                return
        if self.fits >= CHOOSE:
            self.back(gray, [])

    def _again(self, gray, key, least: int = FOUND) -> bool:
        """这一张和留下的那张（key）拍的是不是同一个地方；是就接着用原来的地图。"""
        R0, t0, ids, p, old = key
        on = self.wide[ids] >= PLACED
        ids, p = ids[on], p[on]
        if len(ids) < FOUND:
            return False
        a, b = self.spots.same(old, gray)
        if len(a) < FOUND:
            return False
        away = np.linalg.norm(p[:, None] - a[None], axis=2)
        near = np.argsort(away, axis=1)[:, :NEAR]
        q, ok = self._flow(old, gray, p, (p + np.median(b[near] - a[near], axis=1)).astype(np.float32))
        if ok.sum() >= FOUND and self._stands(gray, self.places[ids[ok]], q[ok].astype(float), ids[ok], 0.25, least):
            return True
        # 样子变得太多，角点自己跟不过来：改用认出来的那些点。每个有多远，看旁边三个角点，差不多远才算
        deep = (self.places[ids] @ R0.T + t0)[:, 2]
        by = np.argsort(away, axis=0)[:3]
        z, gap = deep[by], np.take_along_axis(away, by, 0)
        good = (gap.max(0) < BESIDE) & (z.min(0) > 0) & (z.max(0) < LEVEL * z.min(0))
        if good.sum() < FOUND:
            return False
        z = np.median(z, 0)[good]
        X = (np.column_stack([(a[good] - [self.w / 2, self.h / 2]) / self.f * z[:, None], z]) - t0) @ R0
        return self._stands(gray, X, b[good].astype(float), None, 0.25, least)

    def _stands(self, gray, X, q, ids, share: float, least: int = FOUND) -> bool:
        """空间里的 X 现在在画面的 q：倒推镜头在哪，够准就从这里接着走。ids：这些角点的编号，None = 新的点。"""
        K = np.array([[self.f, 0, self.w / 2], [0, self.f, self.h / 2], [0, 0, 1]])
        try:
            fine, r, t, good = cv2.solvePnPRansac(X, q, K, None, iterationsCount=1000, reprojectionError=FIT_ERROR, confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
        except cv2.error:
            return False
        if not fine or good is None or len(good) < max(FOUND, share * len(q)) or len(good) < min(least, NEARLY * len(q)):
            return False
        good, n = good.ravel(), len(good)
        r, t = cv2.solvePnPRefineLM(X[good], q[good], K, None, r, t)
        X, q = X[good], q[good]
        if q.std(0).prod() < SPREAD * self.w * self.h / 12 * math.sqrt(FOUND / n):  # 点多的话，挤一点也算得准
            return False
        if ids is None:
            ids = np.arange(len(self.places), len(self.places) + n)
            self.places, self.wide = np.r_[self.places, X], np.r_[self.wide, np.full(n, float(PLACED))]
        else:
            ids = ids[good]
        self.R, self.t, self.step, self.adrift = turn(r), t.ravel(), np.eye(3), 0
        self.p, self.first, self.id, self.key0 = q.astype(np.float32), q, ids, np.full(n, len(self.keys))
        self.age, self.moved, self.trail = np.zeros(n, int), np.zeros(n, bool), np.repeat(q[:, None], TRAIL, 1)
        self._key(gray)
        return True

    def _flow(self, prev, gray, p, guess=None) -> tuple[np.ndarray, np.ndarray]:
        """prev 上的点 p 到 gray 上去了哪里：(位置, 跟上没有)。"""
        if guess is None:
            return self.spots.flow(prev, gray, p, self._follow_points)
        return self._follow_points(prev, gray, p, guess)

    def _follow_points(self, prev, gray, p, guess=None) -> tuple[np.ndarray, np.ndarray]:
        old, opts = p.reshape(-1, 1, 2), {"winSize": (21, 21), "maxLevel": 4}
        start = None if guess is None else guess.reshape(-1, 1, 2)
        q, ok1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, old, start, flags=0 if start is None else cv2.OPTFLOW_USE_INITIAL_FLOW, **opts)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, q, old.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opts)
        q = q.reshape(-1, 2)
        return q, ((ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - old).reshape(-1, 2), axis=1) < BACK_ERROR)
                   & (q >= 0).all(1) & (q < [self.w, self.h]).all(1))

    def _mark(self, p) -> None:
        c = (p // BLOCK).astype(int)
        self.still[c[:, 1], c[:, 0]] = np.minimum(self.still[c[:, 1], c[:, 0]] + 1, 4)

    def _add(self, gray) -> None:
        """补角点。"""
        q = self._corners(gray, self.p, CORNERS)
        n = len(q)
        if not n:
            return
        self.id = np.r_[self.id, np.arange(len(self.places), len(self.places) + n)]
        self.places, self.wide = np.r_[self.places, np.full((n, 3), np.nan)], np.r_[self.wide, np.zeros(n)]
        self.p, self.first = np.r_[self.p, q].astype(np.float32), np.r_[self.first, q]
        self.key0, self.age = np.r_[self.key0, np.full(n, len(self.keys))], np.r_[self.age, np.zeros(n, int)]
        self.moved, self.trail = np.r_[self.moved, np.zeros(n, bool)], np.r_[self.trail, np.repeat(q[:, None], TRAIL, 1)]

    def _corners(self, gray, taken, many: int) -> np.ndarray:
        """找角点：每格一样多，避开印在屏幕上的、会自己动的、taken 旁边的。"""
        avoid = cv2.dilate((self.still >= 0.5).astype(np.uint8), np.ones((3, 3), np.uint8))  # 旁边一格也避开：多半是同一个东西
        mask = np.kron(avoid == 0, np.ones((BLOCK, BLOCK), np.uint8))[:self.h, :self.w].astype(np.uint8)
        for x0, y0, x1, y1 in self.skip:
            mask[max(int(y0), 0):max(int(y1), 0), max(int(x0), 0):max(int(x1), 0)] = 0
        for x, y in taken.astype(int):
            cv2.circle(mask, (int(x), int(y)), APART, 0, -1)
        nx, ny = CELLS
        cw, ch, per, new = self.w / nx, self.h / ny, many // (nx * ny) + 1, []
        have = np.bincount((taken[:, 1] // ch).astype(int) * nx + (taken[:, 0] // cw).astype(int), minlength=nx * ny) if len(taken) else np.zeros(nx * ny, int)
        strong = self.spots.strength(gray) * mask
        for i in range(nx * ny):
            y0, x0 = int(i // nx * ch), int(i % nx * cw)
            cell = strong[y0:int((i // nx + 1) * ch), x0:int((i % nx + 1) * cw)].copy()
            least = max(0.05 * cell.max(), 1e-4)
            for _ in range(per - have[i]):
                _, v, _, (x, y) = cv2.minMaxLoc(cell)
                if v < least:
                    break
                new.append((x0 + x, y0 + y))
                cv2.circle(cell, (x, y), APART, 0, -1)
        return np.array(new, np.float32).reshape(-1, 2)

    def usual(self) -> float:
        """到周围的东西一般有多远。"""
        on = self.placed()
        return float(np.median(np.linalg.norm(self.places[self.id[on]] - self.at, axis=1))) if on.any() else 0.0

    def back(self, gray, keys: list, least: int = FOUND) -> bool:
        """是不是回到了走过的某个地方（keys 里的，再轮流和几张比）；是就接着用这份地图。"""
        some = [(self.next - i) % len(self.marks) for i in range(1, 1 + min(MARK_TRIES, len(self.marks)))]
        self.next = some[-1] if some else 0
        return any(self._again(gray, key, least) for key in keys + [self.marks[i] for i in some])

    def _key(self, gray) -> None:
        self._add(gray)
        self.keys.append([self.R.copy(), self.t.copy(), self.id.copy(), self.p.copy(), gray])
        key = self.keys[-1]
        if self.started and not any(angle(key[0] @ m[0].T) < MARK_TURN and np.linalg.norm(self.at + m[0].T @ m[1]) < MARK_WALK * self.usual() for m in self.marks):
            self.marks.append(key)
        for old in self.keys[-KEYS - 1:-KEYS] + self.marks[:-MARKS]:
            if not any(old is k for k in self.marks[-MARKS:] + self.keys[-KEYS:]):
                old[4] = None  # 旧的画面用不着了
        self.marks = self.marks[-MARKS:]
        self.fresh = 0

    def look(self, gray: np.ndarray, now: float = 0.0) -> None:
        self.now = now
        if self.prev is None:
            self.prev = gray
            self._key(gray)
            return
        prev, self.prev = self.prev, gray
        self.fresh += 1
        if self.adrift:
            self.hops = 0
            self._search(gray)
            return
        if len(self.p) < 8:
            self._astray(gray)
            return
        if not self.hops:
            self.before, self.had = [self.R, self.t, self.id, self.p, prev], self.placed().sum()
        had, self.hops = self.had, 0
        q, ok = self._flow(prev, gray, self.p)
        ok = self._not_on_screen(q, ok)
        for x0, y0, x1, y1 in self.skip:
            ok &= ~((q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 1] > y0) & (q[:, 1] < y1))
        self.p = q
        self._keep(ok)
        if self.started and had >= 2 * FOUND > 2 * self.placed().sum():  # 一下子丢了一大片：画面跳得太远，剩下的几个靠不住
            self._astray(gray)
            return
        (self._follow if self.started else self._begin)(gray)

    def hop(self, gray: np.ndarray) -> None:
        """两次 look 中间的一张：只让角点跟上，不算镜头在哪。转得快时，隔得越近越跟得住。"""
        if self.prev is None or self.adrift or len(self.p) < 8:
            return
        if not self.hops:
            self.before, self.had, self.many = [self.R, self.t, self.id, self.p, self.prev], self.placed().sum(), len(self.p)
        self.hops += 1
        q, ok = self._flow(self.prev, gray, self.p)
        self.prev, self.p = gray, q
        self._keep(ok)

    def _not_on_screen(self, q, ok) -> np.ndarray:
        """去掉印在屏幕上的、跟着屏幕走的点，记住那些地方不再取。"""
        self.age += 1
        far = np.linalg.norm(q - self.first, axis=1)
        self.moved = far > STILL
        known = ok & (self.age >= 4)
        if known.sum() > 8 and (far[known] > 3).mean() > 0.25:
            printed = known & ~self.moved
            self.still *= 0.99
            c = (q[ok & (far > 3)] // BLOCK).astype(int)  # 有东西从这里经过：不是印着的
            self.still[c[:, 1], c[:, 0]] *= 0.7
            self._mark(self.p[printed])
            ok = ok & ~printed
        self.trail = np.roll(self.trail, 1, 1)
        self.trail[:, 0] = q
        self.fast = ok.sum() < 0.5 * len(ok) or np.median(np.linalg.norm(q - self.trail[:, 1], axis=1)[ok]) > QUICK
        known = ok & (self.age >= TRAIL)
        if known.sum() > 20:
            went = np.linalg.norm(q - self.trail[:, -1], axis=1)
            usual = np.median(went[known])
            along = known & (went < SLOW * usual)
            if usual > PASSED and along.sum() < 0.4 * known.sum():
                self._mark(q[along])
                ok = ok & ~along
        return ok

    def _begin(self, gray) -> None:
        """还没看出位置：先算从头到现在转了多少；近处远处错开得够多了，就定下位置。"""
        R0, t0, ids = self.keys[0][:3]
        use = self.moved if self.moved.mean() > 0.3 else np.ones(len(self.p), bool)  # 印在屏幕上的点怎么都说得通「没动」
        if use.sum() < 12:
            self._lost(gray)
            return
        a, b, since = self.rays(self.first[use]), self.rays(self.p[use]), self.R @ R0.T
        R, share = only_turned(a, b, 1.5 / self.f, self.rng)
        self.turned = 0.8 * self.turned + 0.2 * share
        misfit = float(np.median(np.linalg.norm(b - a @ R.T, axis=1))) * self.f + 2 * (1 - share)
        if share < 0.85 and use.sum() >= 20:
            guesses, K = [since, self.step @ since, R], np.array([[self.f, 0, self.w / 2], [0, self.f, self.h / 2], [0, 0, 1]])
            E, _ = cv2.findEssentialMat(self.first[use], self.p[use].astype(float), K, cv2.USAC_MAGSAC, 0.999, 0.5)
            if E is not None and E.shape == (3, 3):
                guesses.append(min(cv2.decomposeEssentialMat(E)[:2], key=angle))
            R, t, good = two_looks(a, b, 1 / self.f, guesses)
            misfit = min(misfit, float(np.median(np.abs(_off(R, t, a, b)))) * self.f + 2 * (1 - good))
            shift = np.degrees(np.median(np.arccos(np.clip((a @ R.T * b).sum(1), -1, 1))))
            if shift > START_SHIFT and good > 0.6:
                ahead = []
                for way in (t, -t):  # 走的方向有两个可能：东西都得在镜头前面
                    _, u, v, _ = meet(np.zeros(3), a @ R.T, np.broadcast_to(-way, a.shape), b)
                    ahead.append(((u > 0) & (v > 0)).mean())
                if max(ahead) > 0.6:
                    self.step, self.t = R @ R0 @ self.R.T, R @ t0 + (t if ahead[0] > ahead[1] else -t)
                    self.R, self.started = R @ R0, True
                    self._place()
                    self._key(gray)
                    self._refine()
                    self._bunched(gray)
                    return
        self.misfit.append(misfit)
        self.step, self.R = R @ R0 @ self.R.T, R @ R0
        self.t = -self.R @ (-R0.T @ t0)
        if len(self.p) < 0.5 * len(ids):  # 开头的点多半不见了：从这里重新起步，转过的角度还算数
            self._clear()
            self._key(gray)

    def _follow(self, gray) -> None:
        """有位置了：按已经知道位置的点，算镜头现在在哪。"""
        X, K = self.places[self.id], np.array([[self.f, 0, self.w / 2], [0, self.f, self.h / 2], [0, 0, 1]])
        has = np.flatnonzero(self.placed())
        for guess in (True, False):  # 先从上一步猜；猜不对就从头找
            if len(has) < 10:
                break
            opts = {"rvec": cv2.Rodrigues(self.step @ self.R)[0], "tvec": self.t.reshape(3, 1).copy(), "useExtrinsicGuess": True, "iterationsCount": 200,
                    "flags": cv2.SOLVEPNP_ITERATIVE} if guess else {"iterationsCount": 500, "flags": cv2.SOLVEPNP_AP3P}
            seen = self.p[has].astype(float)
            try:
                ok, r, t, good = cv2.solvePnPRansac(X[has], seen, K, None, reprojectionError=FIT_ERROR, confidence=0.999, **opts)
            except cv2.error:
                continue
            if not ok or good is None or len(good) < max(8, 0.35 * len(has)):
                continue
            good = good.ravel()
            r, t = cv2.solvePnPRefineLM(X[has][good], seen[good], K, None, r, t)
            R = turn(r)
            if angle(R @ self.R.T) >= FAST:
                continue
            self.step, self.R, self.t = R @ self.R.T, R, t.ravel()
            off = np.linalg.norm(cv2.projectPoints(X[has][good], r, t, K, None)[0].reshape(-1, 2) - seen[good], axis=1)
            self.misfit.append(float(np.median(off)) + 2 * (1 - len(good) / len(has)))
            self.fits += 1
            keep = np.ones(len(self.p), bool)
            keep[np.delete(has, good)] = False
            self._keep(keep)
            self._apart()
            self._place()
            if self.fresh >= KEY_EVERY or np.isin(self.keys[-1][2], self.id).mean() < 0.75 or (len(self.p) < 0.6 * CORNERS and self.fresh >= 3):
                self._key(gray)
                if len(self.keys) <= KEYS or len(self.keys) % 2 == 0:  # 最花时间的一步：隔一张做一次，一样准
                    self._refine()
                self._bunched(gray)
            return
        self._astray(gray)

    def _apart(self) -> None:
        """自己会动的东西（没被认出来的角色）：镜头怎么走都说不通它身上的点。去掉，那里先不取点。"""
        old = np.flatnonzero(self.age >= 5)
        if not len(old):
            return
        R0, t0 = np.stack([self.keys[k][0] for k in self.key0[old]]), np.stack([self.keys[k][1] for k in self.key0[old]])
        back = self.R @ R0.transpose(0, 2, 1)
        a, b, t = (back @ self.rays(self.first[old])[:, :, None])[:, :, 0], self.rays(self.p[old]), self.t - (back @ t0[:, :, None])[:, :, 0]
        n = np.cross(t, a)  # 点该在的那条线：第一次看它的方向和走的方向定的平面
        size = np.linalg.norm(n, axis=1)
        off = np.where(size > 1e-3 * np.linalg.norm(t, axis=1), np.abs((n * b).sum(1)) / np.maximum(size, 1e-12), 0) * self.f
        bad = old[off > APART_ERROR]
        if 0 < len(bad) < 0.4 * len(old):
            self._mark(self.p[bad])
            keep = np.ones(len(self.p), bool)
            keep[bad] = False
            self._keep(keep)

    def _place(self) -> None:
        """算角点的位置：第一次看到它的方向和现在的方向相交的地方；从更开的两处看到时再算一次，更准。"""
        if not len(self.p):
            return
        R0, t0 = np.stack([self.keys[k][0] for k in self.key0]), np.stack([self.keys[k][1] for k in self.key0])
        a, b = (R0.transpose(0, 2, 1) @ self.rays(self.first)[:, :, None])[:, :, 0], self.rays(self.p) @ self.R
        X, u, v, gap = meet(-(R0.transpose(0, 2, 1) @ t0[:, :, None])[:, :, 0], a, self.at[None], b)
        wide = np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))
        ok = (wide > np.maximum(PLACED, 1.3 * self.wide[self.id])) & (u > 0) & (v > 0) & (gap < 0.01 * np.minimum(u, v))
        self.places[self.id[ok]], self.wide[self.id[ok]] = X[ok], wide[ok]

    def _refine(self) -> None:
        """最近几张一起校准；刚开始的几张顺便校准镜头有多广。"""
        k0 = max(len(self.keys) - KEYS, 0)
        keys = self.keys[k0:]
        look, ids = np.concatenate([np.full(len(k[2]), i) for i, k in enumerate(keys)]), np.concatenate([k[2] for k in keys])
        uv = np.concatenate([k[3] for k in keys]).astype(float) - [self.w / 2, self.h / 2]
        ok = self.wide[ids] >= PLACED
        ok &= np.bincount(ids[ok], minlength=len(self.wide))[ids] > 1
        if ok.sum() < 30:
            return
        used, point = np.unique(ids[ok], return_inverse=True)
        lens = self.free and k0 == 0 and len(keys) >= 4
        Rs, ts, X, f, off = adjust(np.stack([k[0] for k in keys]), np.stack([k[1] for k in keys]), self.places[used], look[ok], point, uv[ok],
                                   self.f, 1 if k0 == 0 else 2, lens)
        if lens:
            self.f = float(np.clip(f, 0.25 * self.w, 2.5 * self.w))
        for k, R, t in zip(keys, Rs, ts):
            k[0], k[1] = R, t
        self.places[used] = X
        worst = np.zeros(len(used))
        np.maximum.at(worst, point, off)
        self.wide[used[worst > 4]] = 0
        self.R, self.t = keys[-1][0].copy(), keys[-1][1].copy()

    def _bunched(self, gray) -> None:
        """靠得住的点只在一小块里、而且不跟着画面走：跟着的多半是自己的角色，不是周围。避开那里，从头来。

        只挤在一起不算：转弯时原来的点都到了一边，新的还没有位置。"""
        on, old = self.placed(), self.age > 0  # 刚补的点还没有位置，不能拿来比
        rest = old & ~on
        if on.sum() < 8 or old.sum() < 30 or self.p[on].std(0).prod() >= BUNCHED * self.p[old].std(0).prod():
            return
        back = np.clip(self.age, 1, TRAIL - 1)
        speed = np.linalg.norm(self.p - self.trail[np.arange(len(back)), back], axis=1) / back
        if rest.sum() >= 8 and np.median(speed[on]) > 0.5 * np.median(speed[rest]):
            return
        self._mark(np.repeat(self.p[on], 4, 0))
        c = (self.p[on] // BLOCK).astype(int)
        self.still[c[:, 1], c[:, 0]] = 4
        (self._astray if self.fits >= CHOOSE else self._lost)(gray)  # 地图用了很久：也可能只是一时跟得不好，先找找老地方


# ---- 记东西 ----

class Memory:
    """看到过的东西，和它们现在在哪个方向。"""

    def __init__(self):
        self.things: list[dict] = []

    @staticmethod
    def mark(view: View, boxes) -> list[dict]:
        """在这一张上，每个框里是哪几个角点、朝哪个方向。检测要花时间，先记下来，认出来以后再配上名字。"""
        out = []
        for x, y, w, h in boxes:
            inside = (np.abs(view.p - [x + w / 2, y + h / 2]) < [w * 0.35, h * 0.35]).all(1)
            out.append({"ids": view.id[inside], "ray": view.R.T @ view.rays([x + w / 2, y + h / 2])[0], "from": view.at, "epoch": view.epoch,
                        "size": math.degrees(math.atan2(max(w, h) / 2, view.f))})
        return out

    @staticmethod
    def where(view: View, thing: dict) -> tuple[np.ndarray, float] | None:
        """现在从镜头看过去的方向（右、下、前）和多远（没有单位，只能互相比；0 = 只知道方向）；说不准了是 None。"""
        if thing["epoch"] != view.epoch or view.adrift:
            return None
        ids = thing["ids"][view.wide[thing["ids"]] >= PLACED]
        if len(ids) >= MIN_OWN:
            far = np.median(np.linalg.norm(view.places[ids] - thing["from"], axis=1))
            v = view.R @ (thing["from"] + far * thing["ray"]) + view.t
            return v / np.linalg.norm(v), float(np.linalg.norm(v))
        walked = np.linalg.norm(view.at - thing["from"])
        if walked:
            if walked > WALKED * view.usual():
                return None
        return view.R @ thing["ray"], 0.0

    def see(self, view: View, found: list[dict], marks: list[dict], when: float) -> None:
        """found：认出来的东西（name、score）；marks：对应的 mark() 结果。"""
        for o, m in zip(found, marks):
            if m["epoch"] != view.epoch:
                continue
            thing, best = {**m, "name": o["name"], "score": o["score"], "when": when}, None
            here = self.where(view, thing)
            if here is None:
                continue
            for old in self.things:
                if old["name"] == o["name"] and old["when"] != when and (at := self.where(view, old)) is not None:
                    apart = math.degrees(math.acos(np.clip(at[0] @ here[0], -1, 1)))
                    if apart < max(SAME, m["size"]) and (best is None or apart < best[0]):
                        best = apart, old
            if best is not None:
                old = best[1]
                if here[1] or not self.where(view, old)[1]:  # 新的有位置，或者旧的也没有：换成新的
                    old.update(thing)
                else:
                    old["when"] = when
            else:
                self.things.append(thing)
        self.things = sorted((t for t in self.things if t["epoch"] == view.epoch), key=lambda t: -t["when"])[:MAX_THINGS]


class Around:
    """一次「记住周围」。FOVS 里每个视野角各算一份（一开始猜得太离谱会一直错下去），比出来以后只留一份。"""

    def __init__(self, width: int, height: int):
        self.spots = Spots()
        self.tries = [(View(width, height, fov, spots=self.spots), Memory()) for fov in FOVS]
        self.lost_at: float | None = None
        self.old: tuple[View, Memory] | None = None  # 跟丢以前的地图
        self.old_until = self.next_old = 0.0

    @property
    def best(self) -> tuple[View, Memory]:
        return min(self.tries, key=lambda t: (t[0].adrift > 0, t[0].epoch, t[0].puzzled, not t[0].misfit, np.mean(t[0].misfit or [0])))

    @property
    def sure(self) -> bool:
        """镜头有多广定下来没有。"""
        return len(self.tries) == 1

    def _each(self, what: str, *args) -> None:
        for view, _ in self.tries:
            getattr(view, what)(*args)

    def look(self, gray: np.ndarray, when: float) -> None:
        before, memory = self.best
        epoch, was = before.epoch, copy.copy(before) if self.sure and before.adrift else None
        self._each("look", gray, when)
        if self.sure and before.epoch > epoch:  # 跟丢了：镜头有多广也重新比（可能选错了，也可能刚才变焦了）
            known = math.degrees(2 * math.atan(before.w / 2 / before.f))
            self.tries = [(View(before.w, before.h, fov, spots=self.spots), Memory()) for fov in (known, *FOVS)]
            self._each("look", gray, when)
            self.lost_at = when
            if was is not None and memory.things and not (self.old and len(self.old[1].things) > len(memory.things)):
                self.old, self.old_until, self.next_old = (was, memory), when + OLD_S, when
        elif not self.sure and self.best[0].fits >= CHOOSE:
            self.tries = [self.best]
            self.tries[0][0].free = False
        elif self.best[0].epoch > epoch:
            self.lost_at, self.next_old = when, when  # 画面换了，可能是菜单关了：马上看看
        self._back(gray, when)

    def _back(self, gray: np.ndarray, when: float) -> None:
        """重新开始以后，又回到了以前认识的地方：换回以前的地图（新的记得更多就不换）。"""
        if self.old is None or when < self.next_old:
            return
        self.next_old = when + OLD_EVERY
        view, memory = self.old
        if when > self.old_until or len(self.best[1].things) > len(memory.things):
            self.old = None
        elif view.back(gray, [view.before] * bool(view.before) + view.keys[-1:], 2 * FOUND):  # 隔了很久，要更有把握
            view.prev, view.hops, view.fast = gray, 0, False
            self.tries, self.old, self.lost_at = [self.old], None, None

    @property
    def fast(self) -> bool:
        return self.best[0].fast

    def hop(self, gray: np.ndarray, when: float) -> None:
        """两次 look 中间的一张。"""
        view = self.best[0]
        if view.hops and not view.adrift and len(view.p) < FEW * view.many:
            self.look(gray, when)
            return
        self._each("hop", gray)

    def things(self) -> list[tuple[dict, np.ndarray, float]]:
        """(东西, 现在的方向, 多远（0 = 只知道方向）)，说不准的不给。"""
        view, memory = self.best
        return [(t, *at) for t in memory.things if (at := memory.where(view, t)) is not None]

    def in_view(self, v: np.ndarray) -> bool:
        view = self.best[0]
        return v[2] > 0 and abs(v[0]) * view.f < v[2] * view.w / 2 and abs(v[1]) * view.f < v[2] * view.h / 2


def next_to(things: list[tuple[dict, np.ndarray, float]]) -> list[tuple[str, str]]:
    """哪些东西挨着，最近的在前。things：Around.things()。同名的不说：可能是同一个记了两次。"""
    placed, out = [(t["name"], v * far, far) for t, v, far in things if far], []
    for i, (a, at, far) in enumerate(placed):
        for b, other, far2 in placed[:i]:
            gap = np.linalg.norm(at - other) / min(far, far2)
            if a != b and gap < NEXT_TO:
                out.append((gap, (b, a)))
    return list({frozenset(pair): pair for _, pair in sorted(out, reverse=True)}.values())[::-1][:MAX_PAIRS]  # 一样的两个名字只说一次，留最近的


def side(v: np.ndarray) -> str:
    """方向 -> 「左后方，约 140°」。v：右、下、前。"""
    right, up = math.degrees(math.atan2(v[0], v[2])), math.degrees(math.asin(np.clip(-v[1], -1, 1)))
    if abs(up) > 60:
        return "above" if up > 0 else "below"
    hand, much = "right" if right > 0 else "left", abs(right)
    word = ("ahead" if much < 20 else f"ahead to the {hand}" if much < 65 else f"to the {hand}" if much < 115
            else f"behind to the {hand}" if much < 160 else "behind")
    word += f" (about {round(much / 10) * 10}° {hand})" if much >= 20 else ""
    return word + (", higher up" if up > 25 else ", lower down" if up < -25 else "")


class Mapper:
    """算的那一半：喂它画面和认出来的东西，问它各样东西在哪。平时跑在自己的进程里（Apart）。"""

    def __init__(self):
        self.around: Around | None = None
        self.prev, self.size, self.looked, self.frozen = None, (0, 0), 0.0, []

    def picture(self, gray: np.ndarray, now: float, check: bool) -> bool:
        """下一张。check：这一张要拿去认东西，记下现在每个角点在哪，认出来以后（see）再对上。返回：画面动得快不快。"""
        if self.around is None or self.size != gray.shape:
            self.around, self.size, self.prev = Around(WIDTH, gray.shape[0]), gray.shape, None
        view = self.around.best[0]
        hop = not check and view.fast and not view.adrift and 0 <= now - self.looked < 0.9 / (QUICK_FPS if self.around.sure else FPS)
        if self.prev is None or not hop and view.hops or not np.array_equal(gray, self.prev):
            (self.around.hop if hop else self.around.look)(gray, now)
            self.prev = gray
        if not hop:
            self.looked = now
        if check:
            self.frozen = [(view, memory, Frozen(view)) for view, memory in self.around.tries]
        return self.around.fast and not self.around.best[0].adrift

    def see(self, skip: list, found: list[dict], boxes: list, when: float) -> None:
        for view, memory, then in self.frozen:
            view.skip = skip
            if view.epoch == then.epoch:  # 认的时候从头来了：这些是以前的位置，也别动留着的旧地图
                memory.see(view, found, memory.mark(then, boxes), when)

    def report(self, now: float) -> list[str]:
        """现在各样东西在哪。"""
        if self.around is None:
            return ["nothing seen yet"]
        out = []
        if self.around.lost_at is not None:
            out.append(f"lost its way {now - self.around.lost_at:.0f} s ago (a cut, a very fast turn, or too little to see): everything from before that is " + ("set aside until the view is back at a place it knows" if self.around.old else "forgotten"))
        if self.around.best[0].adrift:
            return out + [f"can't tell where the view is now (a menu, a plain wall, or somewhere else): looking for a place it knows. If it finds none within {round(HOLD / FPS)} s at most, it starts over"]
        if not self.around.sure:
            out.append("still working out how the view moves (it needs some seconds of moving through the scene): directions are rougher")
        seen, gone, things = [], [], self.around.things()
        near = min((far for _, _, far in things if far), default=0)
        several = sum(far > 0 for _, _, far in things) > 1
        for thing, v, far in things:
            away = f", distance {round(far / near, 1 if far < 10 * near else None):g}" if far and several else ""
            if away:
                away += f", map ({v[0] * far / near:.1f}, {v[2] * far / near:.1f})"
            ago = now - thing["when"]
            if not self.around.in_view(v):
                gone.append((ago, f"{thing['name']}: {side(v)}, last seen {ago:.0f} s ago{away}" + ("" if far else " (direction only, it may be off after walking)")))
            elif ago < 3 * CHECK_S:
                seen.append(thing["name"] + away)
        if several:
            out.append("distance: from the viewer, 1 = the nearest of these things, 2 = twice as far (estimate, not meters). map: seen from above, viewer at (0, 0), (to the right, ahead) in the same unit")
        out.append("in view: " + ("; ".join(seen) or "nothing recognized"))
        out += [f"next to each other: {a} and {b}" for a, b in next_to(things)]
        return out + (["out of view, from where the viewer is now:"] + [line for _, line in sorted(gone)] if gone else ["out of view: nothing remembered"])


def serve() -> None:
    """在自己的进程里跑一个 Mapper：stdin 来一条「叫什么、参数」，算完从 stdout 回一条。那头关了就结束。"""
    get, put, mapper = sys.stdin.buffer, sys.stdout.buffer, Mapper()
    sys.stdout = sys.stderr
    cv2.setNumThreads(THREADS)
    while True:
        try:
            name, args = pickle.load(get)
        except (EOFError, OSError):
            return
        try:
            answer = getattr(mapper, name)(*args), None
        except Exception as e:  # 一张算不出来不能弄停它
            answer = None, f"{type(e).__name__}: {e}"
        try:
            pickle.dump(answer, put, 5)
            put.flush()
        except OSError:
            return


class Apart:
    """另一个进程里的 Mapper。和截屏、读字、认东西在一个进程里跑，要排队等 Python 的锁，每秒只看得了几张。"""

    def __init__(self):
        code = f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); from glance.around import serve; serve()"
        self.proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},  # 都是小矩阵：numpy 叫起所有核反而更慢
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def _call(self, name: str, *args):  # 一次只能有一个线程来问
        pickle.dump((name, args), self.proc.stdin, 5)
        self.proc.stdin.flush()
        answer, error = pickle.load(self.proc.stdout)
        if error:
            raise RuntimeError(error)
        return answer

    def picture(self, gray: np.ndarray, now: float, check: bool) -> bool:
        return self._call("picture", gray, now, check)

    def see(self, *args) -> None:
        self._call("see", *args)

    def report(self, now: float) -> list[str]:
        return self._call("report", now)

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait()
        self.proc.stdout.close()
        try:
            self.proc.stdin.close()
        except OSError:  # 还有没送出去的
            pass


# ---- 看着画面 ----

class AroundLoop:
    """取画面、认东西，交给 Mapper 算。ctx：插件的 ctx；front()：前台窗口的位置；recognize(图, left, top)：认东西，返回 (东西, 没去认的原因)；
    movers(图)：会自己动的东西的框，只用来盖住。只在记着的时候才有线程和另一个进程在跑。"""

    def __init__(self, ctx, front, recognize, movers, threaded: bool = True):
        self.ctx, self.front, self.recognize, self.movers, self.threaded = ctx, front, recognize, movers, threaded
        self._lock = threading.RLock()
        self.mapper: Mapper | Apart | None = None
        self.box: list[int] | None = None
        self._run = 0  # 第几次开始：停了、换了地方以后，旧线程自己退出

    def start(self, box: list[int]) -> None:
        with self._lock:
            self.stop()
            self.box, self.rect = box, self.front()
            self.paused, self.why, self.fast = False, "", False
            self.started = self.asked = self.ctx.now()
            self.next_check, self.checking = 0.0, False
            run = self._run
            try:
                self.mapper = Apart() if self.threaded else Mapper()
            except OSError as e:
                self.ctx.log.warning("around: no process of its own (%s), working without it", e)
                self.mapper = Mapper()
        if self.threaded:
            threading.Thread(target=self._loop, args=(run,), name="mcp-around", daemon=True).start()

    def stop(self) -> bool:
        with self._lock:
            was, self.box = self.box is not None, None
            if isinstance(self.mapper, Apart):
                self.mapper.close()
            self.mapper = None
            self._run += 1
            return was

    def _ask(self, name: str, *args):
        """叫 mapper 做一件事（要拿着锁）。那个进程没了，就在这里接着算，从头来。"""
        try:
            return getattr(self.mapper, name)(*args)
        except (OSError, EOFError, pickle.UnpicklingError) as e:
            self.ctx.log.warning("around: its process ended (%s), going on without it", type(e).__name__)
            self.mapper.close()
            self.mapper = Mapper()
            return getattr(self.mapper, name)(*args)

    def _loop(self, run: int) -> None:
        while run == self._run:
            start = time.monotonic()
            try:
                self.tick()
            except Exception as e:  # 一张算不出来不能弄停它
                self.ctx.log.warning("around: %s", e)
            time.sleep(max(1 / (HOP_FPS if self.fast else FPS) - (time.monotonic() - start), 0.001))

    def tick(self) -> None:
        """看一次。"""
        with self._lock:
            box, run, now = self.box, self._run, self.ctx.now()
            if box is None:
                return
            if now - self.asked > IDLE_S:
                self.stop()
                return
            self.paused = self.front() != self.rect  # 换到别的窗口去了：不看，免得把那边当成转了镜头
            if self.paused:
                return
        img = self.ctx.grab(bbox=box)
        if img is None:
            return
        h, w = img.shape[:2]
        k = WIDTH / w
        gray = cv2.cvtColor(cv2.resize(img, (WIDTH, max(round(h * k), 1)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
        with self._lock:
            if run != self._run:
                return
            check = now >= self.next_check and not self.checking
            self.fast = self._ask("picture", gray, now, check)
            if not check:
                return
            self.next_check, self.checking = now + CHECK_S, True
        if self.threaded:
            threading.Thread(target=self._check, args=(run, img, k, now), name="mcp-around-look", daemon=True).start()
        else:
            self._check(run, img, k, now)

    def _check(self, run: int, img: np.ndarray, k: float, when: float) -> None:
        """认一次东西。"""
        try:
            box = self.box  # 认的时候可能被停下，box 就没了
            if box is None or run != self._run:
                return
            skip = [(x * k - w * k * 0.1, y * k - h * k * 0.1, (x + w * 1.1) * k, (y + h * 1.1) * k) for x, y, w, h in self.movers(img)]
            found, why = self.recognize(img, *box[:2])
            found = [o for o in found if not o.get("background") and o["name"] not in MOVERS]
            boxes = [[v * k for v in (o["bbox"][0] - box[0], o["bbox"][1] - box[1], *o["bbox"][2:])] for o in found]
            with self._lock:
                if run == self._run:
                    self.why = why
                    self._ask("see", skip, found, boxes, when)
        except Exception as e:
            self.ctx.log.warning("around: %s", e)
        finally:
            self.checking = False

    def report(self) -> list[str]:
        """现在各样东西在哪。"""
        with self._lock:
            now = self.asked = self.ctx.now()
            out = [f"remembering for {now - self.started:.0f} s" + ("; paused now, another window is in front" if self.paused else "")]
            if self.why:
                out.append(f"things: not checked ({self.why})")
            return out + self._ask("report", now)


class Frozen:
    """某一刻的 View：只留 Memory.mark 要用的，之后画面接着走也不变。"""

    def __init__(self, view: View):
        self.p, self.id, self.R, self.f, self.epoch, self.at, self.w, self.h = view.p, view.id, view.R, view.f, view.epoch, view.at, view.w, view.h

    rays = View.rays
