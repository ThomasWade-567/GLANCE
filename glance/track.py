"""跟踪：给画面里的东西编号，说清楚谁出现了、谁移动了、谁消失了；另外留意很小的、认不出的东西在动（v0.5，第二层第 3 步）。

builtin:objects 用它。这里只有计算，不碰屏幕、不调用模型，方便测试：

- ObjectTracker：每看一次画面，把这次找到的框和上次的对上号（同名、离得近、大小差不多）。
- SuspectWatch：比较前后两次画面，找出「很小、一直在往一个方向挪」的地方（比如视频里远处的车）。
  原地闪的（光标、时钟、加载圈）、乱抖的（树叶、压缩噪点）、正在出字的地方都不算。
"""

import math

import cv2
import numpy as np

from .events import region_label, region_of
from .i18n import tr

MOVE = 0.1  # 离上次报告的位置超过屏幕宽的 10%，才算「移动了」
REACH = 0.25  # 两次之间最多移动屏幕宽的 25%，再远就当成另一个东西
SIZE_RATIO = 2.5  # 两次的框大小（边长）相差超过这么多倍，不是同一个东西
CROWD = 3  # 同名的东西有这么多个时不一个个报（见 ObjectTracker）
BIG = 0.25  # 高（或宽）占屏幕四分之一以上：离得近的，人群里也报
MAX_BIG = 2  # 同名的东西太多时，最多报这么多个近的
MIN_OVERLAP = 0.1  # 看得勤时，预计的位置和这次的框至少重叠这么多才可能是同一个
SAME_LOOK = 0.35  # 颜色分布的相似度（0~1）低于它，不是同一个
SAME_ONE = 1.0  # 人多时，重叠 + 颜色相似度至少这么多才算同一个（两项都刚过门槛的，多半是换了人）
TURN = 60.0  # 方向变了这么多度才再报一次移动
STOP_S = 1.5  # 这么久基本没挪地方算停下了，再动时重新报
CARRIED = frozenset({"handbag", "backpack", "suitcase", "tie"})  # 人带着的：跟着人走时不单独报（街景里一半以上的消息都是路人的包）
LEFT_S = 3.0  # 包留在原地、旁边没人这么多秒，才报「没人看着」

FINE_WIDTH = 1280  # 比较前后画面时缩成多宽（再小，远处的东西就没了）
BLOCK = 20  # 判断整个画面有没有平移时，小图（FINE_WIDTH 的四分之一）上每块的边长
DIFF = 20  # 灰度差超过这么多算变了
MIN_BLOB = 4  # 小图上变化的地方边长至少这么多像素
MAX_BLOB = 0.08  # 变化的地方边长超过屏幕宽的 8%：不算「很小」
MAX_BLOBS = 12  # 同时有这么多处在变：整个画面都在动，不看
LINK = 0.06  # 前后两次的变化离得不超过屏幕宽的 6%，算同一个东西
HITS = 4  # 连续这么多次都在动才算可疑
SAME_SIZE = 3.0  # 同一个东西在前后几张图里的面积相差不超过这么多倍
STRAIGHT = 0.7  # 起点到终点的直线距离 ÷ 走过的路程，低于它是在乱抖
MIN_TRAVEL = 0.008  # 至少挪了屏幕宽的 0.8%
AGAIN = 10  # 刚报过的地方附近，这么多次之内又有同方向的：当作同一个，不再报


def fine_gray(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    if w > FINE_WIDTH:
        gray = cv2.resize(gray, (FINE_WIDTH, max(round(h * FINE_WIDTH / w), 1)), interpolation=cv2.INTER_AREA)
    return gray


def camera_moving(a: np.ndarray, b: np.ndarray) -> bool:
    """两张 fine_gray 之间，是不是镜头自己在动（转、走、放大）：画面各处均匀取点，六成以上的点都挪了地方。

    这时每样东西在画面里都在动，分不出谁真的动了。人眼转动的那一瞬间也是不看的。"""
    if a.shape != b.shape:
        return False
    sa, sb = (cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for x in (a, b))
    ch, cw = sa.shape[0] // 4, sa.shape[1] // 6
    if min(ch, cw) < 16:
        return False
    pts = []
    for r in range(4):  # 每格最多取一样多的点，免得花纹多的一个大东西说了算
        for c in range(6):
            found = cv2.goodFeaturesToTrack(sa[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw], 6, 0.05, 6)
            if found is not None:
                pts.append(found.reshape(-1, 2) + (c * cw, r * ch))
    if len(pts) < 12:  # 一半以上的格子是素色：说明不了什么
        return False
    p0 = np.concatenate(pts).astype(np.float32)
    p1, ok, _ = cv2.calcOpticalFlowPyrLK(sa, sb, p0.reshape(-1, 1, 2), None, winSize=(21, 21), maxLevel=3)
    ok = ok.ravel() == 1
    if ok.sum() < 0.5 * len(p0):
        return False
    return float((np.linalg.norm((p1.reshape(-1, 2) - p0)[ok], axis=1) >= 1.5).mean()) >= 0.6


def picture_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """两张 fine_gray 之间整个画面平移了多少（占宽、高的比例）。滚动网页、镜头平移时，东西自己其实没动。
    画面没有整体平移（或者看不出来）时是 (0, 0)。

    相位相关只给出「平移量最像是多少」，背景很素时它会跟着一个大东西走。所以再分成小块投票：
    有花纹的小块大多数都这么移了，而且分布在大半个画面上，才算整个画面在移。"""
    if a.shape != b.shape:
        return 0.0, 0.0
    w, h = max(a.shape[1] // 4, 16), max(a.shape[0] // 4, 16)
    fa, fb = (cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) for x in (a, b))
    (dx, dy), response = cv2.phaseCorrelate(fa, fb, cv2.createHanningWindow((w, h), cv2.CV_32F))
    if response < 0.2 or math.hypot(dx, dy) < 1:
        return 0.0, 0.0
    moved = cv2.warpAffine(fa, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderValue=-1000)
    textured, votes = 0, []
    for y in range(0, h - BLOCK + 1, BLOCK):
        for x in range(0, w - BLOCK + 1, BLOCK):
            at = np.s_[y:y + BLOCK, x:x + BLOCK]
            if moved[at].min() < 0 or fb[at].std() < 3:  # 刚移进来的边缘，或者一片素色：说明不了什么
                continue
            textured += 1
            if np.abs(fb[at] - moved[at]).mean() < 0.5 * np.abs(fb[at] - fa[at]).mean():
                votes.append((x, y))
    if not votes or len(votes) < 0.6 * textured:
        return 0.0, 0.0
    xs, ys = zip(*votes)
    if max(xs) - min(xs) + BLOCK < w / 2 or max(ys) - min(ys) + BLOCK < h / 2:
        return 0.0, 0.0
    return dx / w, dy / h


def box_changed(a: np.ndarray, b: np.ndarray, bbox: list[int], width: int) -> bool:
    """bbox（原图坐标，原图宽 width）这一块在两张 fine_gray 之间变了没有（变了 10% 以上的像素）。"""
    if a.shape != b.shape:
        return True
    k = a.shape[1] / width
    x, y, w, h = (round(v * k) for v in bbox)
    x, y = max(x, 0), max(y, 0)
    pa, pb = a[y:y + max(h, 1), x:x + max(w, 1)], b[y:y + max(h, 1), x:x + max(w, 1)]
    return pa.size > 0 and float(np.count_nonzero(cv2.absdiff(pa, pb) > DIFF)) / pa.size >= 0.1


def moving_cells(a: np.ndarray, b: np.ndarray, cell: float, ignore: list[list[float]] = ()) -> dict[tuple[int, int], int]:
    """余光：把画面分成边长 cell（占宽的比例）的小格，两张 fine_gray 之间哪些格子里有东西变了 -> {(列, 行): 变了几个像素}。

    只说「哪里在动」，不管是什么、动得对不对劲。ignore（占宽的比例 [x, y, w, h]）里的变化不算。"""
    if a.shape != b.shape:
        return {}
    w = a.shape[1]
    mask = (cv2.absdiff(cv2.GaussianBlur(a, (3, 3), 0), cv2.GaussianBlur(b, (3, 3), 0)) > DIFF).astype(np.uint8)
    for x, y, bw, bh in ignore:
        mask[max(int(y * w), 0):max(int((y + bh) * w) + 1, 0), max(int(x * w), 0):max(int((x + bw) * w) + 1, 0)] = 0
    side = max(round(cell * w), 1)
    counts = np.add.reduceat(np.add.reduceat(mask, range(0, mask.shape[0], side), axis=0, dtype=np.int32), range(0, w, side), axis=1)
    return {(int(c), int(r)): int(counts[r, c]) for r, c in np.argwhere(counts >= MIN_BLOB ** 2)}


def look_of(bgr: np.ndarray, bbox: list[int]) -> np.ndarray:
    """框中间一块的颜色分布（比如衣服颜色），用来在前后两次之间对号。只是一串颜色比例，认不出是谁，也不保存。"""
    x, y, w, h = bbox
    part = bgr[max(y + h // 8, 0):y + h * 5 // 8 + 1, max(x + w // 5, 0):x + w * 4 // 5 + 1]
    if part.size == 0:
        return np.zeros(144, np.float32)
    hsv = cv2.cvtColor(cv2.resize(part, (24, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [6, 4, 6], [0, 180, 0, 256, 0, 256]).ravel()
    return hist / max(float(hist.sum()), 1.0)


def same_look(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """两个颜色分布有多像，0~1。没有图时当作一样。"""
    return 1.0 if a is None or b is None else float(np.sqrt(a * b).sum())


def overlap(a: list[float], b: list[float]) -> float:
    """两个框的重叠面积 ÷ 合起来的面积。"""
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - ix * iy
    return ix * iy / union if union > 0 else 0.0


def center(b: list[int]) -> tuple[float, float]:
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def direction(dx: float, dy: float) -> str:
    """right / left / up / down，斜着走时如 up_right。"""
    horizontal = ("right" if dx > 0 else "left") if abs(dx) >= 0.4 * abs(dy) else ""
    vertical = ("down" if dy > 0 else "up") if abs(dy) >= 0.4 * abs(dx) else ""
    return "_".join(p for p in (vertical, horizontal) if p)


DIRECTION_ZH = {"right": "右", "left": "左", "up": "上", "down": "下",
                "up_right": "右上", "up_left": "左上", "down_right": "右下", "down_left": "左下"}


def direction_label(d: str) -> str:
    return tr(DIRECTION_ZH.get(d, d), d.replace("_", "-"))


def change_english(c: dict) -> str:
    """同 change_text，固定用英文：给 AI 的文字都是英文，不跟着界面语言变。"""
    n, where = c["name"], c["region"].replace("_", "-")
    if c["change"] == "appear":
        return f"{n} appeared ({where})"
    if c["change"] == "gone":
        return f"{n} gone (was {where})"
    if c["change"] == "left":
        return f"{n} left unattended ({where})"
    if c["change"] == "taken":
        return f"The unattended {n} was taken ({where})"
    before = c["from_region"].replace("_", "-")
    return f"{n} moved {c['direction'].replace('_', '-')} ({where if before == where else f'{before} → {where}'})"


def change_text(c: dict) -> str:
    """一个变化写成一句话，如「car 出现（左侧）」「car 向右移动（左侧 → 中间）」。"""
    where = region_label(c["region"])
    if c["change"] == "appear":
        return tr("{n} 出现（{w}）", "{n} appeared ({w})", n=c["name"], w=where)
    if c["change"] == "gone":
        return tr("{n} 消失（原来在{w}）", "{n} gone (was {w})", n=c["name"], w=where)
    if c["change"] == "left":
        return tr("{n} 留在原地没人看着（{w}）", "{n} left unattended ({w})", n=c["name"], w=where)
    if c["change"] == "taken":
        return tr("没人看着的 {n} 被带走了（{w}）", "The unattended {n} was taken ({w})", n=c["name"], w=where)
    before = region_label(c["from_region"])
    path = where if before == where else f"{before} → {where}"
    return tr("{n} 向{d}移动（{p}）", "{n} moved {d} ({p})", n=c["name"], d=direction_label(c["direction"]), p=path)


class ObjectTracker:
    """update(这次找到的东西) -> 变化列表。坐标是这块屏幕内的像素。

    连续 confirm 次看到才算出现，连续 gone 次没看到才算消失（检测器常常漏看几次）。
    同名的有 CROWD 个以上时：看得慢（fast=False，隔一两秒看一次）就对不准谁是谁，一个都不报；
    看得勤（fast=True）就只报离得近的（BIG）一两个。

    包（CARRIED）：跟人贴在一起就算那个人带着，不单独报；人走开、包留在原地 LEFT_S 秒，报一次 left，
    之后又被人带走，报一次 taken。一直没见过主人的包当普通东西。不看人（people=False）时分不出有没有人带着，一律不单独报。"""

    def __init__(self, confirm: int = 2, gone: int | None = None, fast: bool = False):
        self.confirm = confirm
        self.gone = confirm if gone is None else gone
        self.fast = fast
        self.next_id = 1
        self.tracks: list[dict] = []

    def reset(self) -> None:
        self.tracks = []

    def confirmed(self) -> list[dict]:
        """现在确认在画面里的东西，写法和检测器的结果一样，另带 id；followed = 单独跟着的（会报它移动、消失）。"""
        return [{**t["obj"], "id": t["id"], "followed": t["followed"], "bbox": list(t["obj"]["bbox"])} for t in self.tracks if t["id"]]

    def pending(self) -> bool:
        """有东西还在确认中（刚出现，或刚不见）。"""
        return any(not t["id"] or t["missed"] for t in self.tracks)

    def update(self, objects: list[dict], width: int, height: int, shift: tuple[float, float] = (0.0, 0.0),
               now: float = 0.0, people: bool = False, camera: bool = False,
               looks: list[np.ndarray] | None = None) -> list[dict]:
        """shift：画面整体平移了多少（picture_shift），先扣掉它，滚动网页就不会报「东西移动了」。
        now：现在的时间（秒）；people：这次的 objects 里有没有包括人。
        camera：镜头自己在动（camera_moving）：照样对号，但不报单个的变化，从新位置重新算。
        looks：和 objects 一一对应的颜色分布（look_of），对号时用。"""
        sx, sy = shift[0] * width, shift[1] * height
        for t in self.tracks:
            t["pos"] = (t["pos"][0] + sx, t["pos"][1] + sy)
            t["told"] = (t["told"][0] + sx, t["told"][1] + sy)
            if t["alone"]:
                t["alone"] = (t["alone"][0], (t["alone"][1][0] + sx, t["alone"][1][1] + sy))
        seen = [o["name"] for o in objects]
        pairs = []
        for i, t in enumerate(self.tracks):
            crowded = seen.count(t["obj"]["name"]) >= CROWD
            bx, by, bw, bh = t["obj"]["bbox"]
            steps = t["missed"] + 1  # 漏看了几次，就按原来的速度多往前推几步
            ahead = (t["pos"][0] + t["speed"][0] * steps, t["pos"][1] + t["speed"][1] * steps)
            guess = [ahead[0] - bw / 2, ahead[1] - bh / 2, bw, bh]
            for j, o in enumerate(objects):
                if t["obj"]["name"] != o["name"]:
                    continue
                a, b = max(bw, bh), max(o["bbox"][2:])
                if max(a, b) > SIZE_RATIO * max(min(a, b), 1):
                    continue
                dist = math.dist(t["pos"], center(o["bbox"]))
                if not self.fast:
                    if dist <= (min(REACH * width, a, b) if crowded else REACH * width):
                        pairs.append((dist, i, j))
                    continue
                share = overlap(guess, o["bbox"])
                alike = same_look(t["look"], looks[j] if looks else None)
                # 漏看得越久，猜的位置越不可靠，重叠就要求越多
                same = share >= MIN_OVERLAP * steps and share + alike >= SAME_ONE
                if alike >= SAME_LOOK and (same or (not crowded and dist <= REACH * width)):
                    pairs.append((-(share + alike), i, j))
        old, new = {}, set()
        for _, i, j in sorted(pairs):  # 离得最近（看得勤时：重叠最多、颜色最像）的先配对
            if i not in old and j not in new:
                old[i] = j
                new.add(j)

        changes, kept = [], []
        for i, t in enumerate(self.tracks):
            if i in old:
                t["obj"], t["missed"], t["seen"] = objects[old[i]], 0, t["seen"] + 1
                pos = center(t["obj"]["bbox"])
                steps = t["missed_before"] + 1
                for k in (0, 1):  # 速度取平滑值：框会抖
                    t["speed"][k] = 0.6 * t["speed"][k] + 0.4 * (pos[k] - t["pos"][k]) / steps
                t["pos"], t["missed_before"] = pos, 0
                if looks:
                    t["look"] = looks[old[i]] if t["look"] is None else 0.8 * t["look"] + 0.2 * looks[old[i]]
                if math.dist(pos, t["rest"][1]) > 0.02 * width:
                    t["rest"] = (now, pos)
                elif now - t["rest"][0] >= STOP_S:
                    t["heading"] = None
                if t["followed"]:
                    dx, dy = t["pos"][0] - t["told"][0], t["pos"][1] - t["told"][1]
                    # 东西很大时，框忽大忽小，中心也会跳：至少挪了自己的一半才算
                    w, h = t["obj"]["bbox"][2:]
                    if math.hypot(dx, dy) >= MOVE * width and (abs(dx) >= w / 2 or abs(dy) >= h / 2):
                        if t["heading"] is None or _turned(t["heading"], (dx, dy)) >= TURN:  # 一直往一个方向走，只报一次
                            changes.append({**self._change("move", t, width, height), "direction": direction(dx, dy),
                                            "from_region": self._region(t["told"], width, height)})
                            t["heading"] = (dx, dy)
                        t["told"] = t["pos"]
            else:
                t["missed"] += 1
                t["missed_before"] = t["missed"]
                if not t["id"]:  # 还没确认就不见了：是闪了一下
                    continue
                if t["missed"] >= self.gone:
                    if t["followed"]:
                        changes.append(self._change("gone", t, width, height))
                    continue
            kept.append(t)
        for j, o in enumerate(objects):
            if j not in new:
                pos = center(o["bbox"])
                kept.append({"id": 0, "obj": o, "pos": pos, "told": pos, "seen": 1, "missed": 0, "followed": False,
                             "speed": [0.0, 0.0], "look": looks[j] if looks else None, "missed_before": 0,
                             "rest": (now, pos), "heading": None,
                             "with": 0, "owned": False, "left": False, "alone": None})
        self.tracks = kept
        fresh = []
        for t in self.tracks:
            if not t["id"] and t["seen"] >= self.confirm:
                t["id"], self.next_id = self.next_id, self.next_id + 1
                fresh.append(t)
        self._choose(width, height)
        if camera:
            for t in self.tracks:
                t["told"], t["heading"], t["speed"] = t["pos"], None, [0.0, 0.0]
                if t["alone"]:
                    t["alone"] = (now, t["pos"])
            return []
        bags = self._bags(width, height, now, people)
        taken = {c["id"] for c in bags if c["change"] == "taken"}
        changes = [c for c in changes if c["id"] not in taken] + bags  # 被带走的同时不用再说一遍它移动了
        changes += [self._change("appear", t, width, height) for t in fresh if t["followed"]]
        return changes

    def _choose(self, width: int, height: int) -> None:
        """决定单独跟着谁。中途才跟上的（比如从远处走近的人）不报「出现」，从现在的位置开始算移动。"""
        names: dict[str, list[dict]] = {}
        for t in self.tracks:
            if t["id"]:
                names.setdefault(t["obj"]["name"], []).append(t)
        for name, tracks in names.items():
            if name in CARRIED:
                continue
            if len(tracks) < CROWD:
                follow = tracks
            elif not self.fast:
                follow = []
            else:
                size = lambda t: max(t["obj"]["bbox"][2] / width, t["obj"]["bbox"][3] / height)
                # 已经跟着的优先，免得两个差不多大的人来回换
                near = sorted((t for t in tracks if size(t) >= BIG), key=lambda t: (not t["followed"], -size(t)))
                follow = near[:MAX_BIG]
            for t in tracks:
                on = any(t is f for f in follow)
                if on and not t["followed"]:
                    t["told"] = t["pos"]
                t["followed"] = on

    def _bags(self, width: int, height: int, now: float, people: bool) -> list[dict]:
        """包有没有人带着。每个包记着：with 连续几次贴着人、owned 有过主人、alone (从什么时候、在哪里开始没人)、left 报过没人看着。"""
        changes = []
        persons = [t["obj"]["bbox"] for t in self.tracks if t["obj"]["name"] == "person"]  # 刚漏看的人也算还在
        for t in self.tracks:
            if t["obj"]["name"] not in CARRIED or not t["id"]:
                continue
            if not people or t["obj"]["name"] == "tie":
                t["followed"] = False
                continue
            if t["missed"]:  # 这次没看到包：等下次再说
                continue
            x, y, w, h = t["obj"]["bbox"]
            near = any(_touch([x - w / 2, y - h / 2, 2 * w, 2 * h], p) for p in persons)
            if near:
                t["with"] += 1
                if t["left"]:
                    if math.dist(t["pos"], t["alone"][1]) > max(w, h):
                        changes.append(self._change("taken", t, width, height))
                        t["left"], t["alone"] = False, None
                else:
                    t["alone"] = None
                    t["owned"] = t["owned"] or t["with"] >= self.confirm
            else:
                t["with"] = 0
                if t["alone"] is None or (not t["left"] and math.dist(t["pos"], t["alone"][1]) > max(w, h)):
                    t["alone"] = (now, t["pos"])  # 刚没人，或者还在动（主人没认出来）：重新计时
                elif t["owned"] and not t["left"] and now - t["alone"][0] >= LEFT_S:
                    changes.append(self._change("left", t, width, height))
                    t["left"] = True
            follow = t["left"] or (not near and not t["owned"])
            if follow and not t["followed"]:
                t["told"] = t["pos"]
            t["followed"] = follow
        return changes

    @staticmethod
    def _region(pos: tuple[float, float], width: int, height: int) -> str:
        return region_of(int(pos[0]), int(pos[1]), width, height)

    def _change(self, what: str, t: dict, width: int, height: int) -> dict:
        return {"change": what, "id": t["id"], "name": t["obj"]["name"], "bbox": list(t["obj"]["bbox"]),
                "region": self._region(t["pos"], width, height)}


class SuspectWatch:
    """feed(画面) -> 可疑的小变化 [{"bbox", "direction", "region"}]，每个只给一次。坐标是这块屏幕内的像素。"""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.prev: np.ndarray | None = None
        self.recent: list[np.ndarray] = []  # 最近 HITS + 1 张
        self.trails: list[dict] = []
        self.count = 0  # 第几张
        self.told: list[tuple[int, tuple[float, float], str]] = []  # 最近报过的：第几张、在哪里、往哪个方向

    def feed(self, gray: np.ndarray, width: int, height: int, ignore: list[list[int]] = ()) -> list[dict]:
        """gray 是 fine_gray(画面)；ignore：这些框里的变化不看（已经认出的东西、正在出字的地方）。"""
        prev, self.prev = self.prev, gray
        self.count += 1
        if prev is None or prev.shape != gray.shape:
            self.trails, self.recent = [], [gray]
            return []
        if picture_shift(prev, gray) != (0.0, 0.0) or camera_moving(prev, gray):  # 画面在滚动/平移：到处都在变
            self.trails, self.recent = [], [gray]
            return []
        k = width / gray.shape[1]
        # 动得快时，变化的地方有两处：刚离开的和刚到的。变回了再上一张的样子，就是刚离开的，不要
        before = self.recent[-2] if len(self.recent) > 1 else None
        self.recent = [*self.recent[-HITS:], gray]
        blobs = [b for b in self._blobs(prev, gray)
                 if (before is None or not _back(before, prev, gray, b))
                 and not any(_touch([v * k for v in b], box) for box in ignore)]
        if len(blobs) > MAX_BLOBS:
            self.trails = []
            return []
        reach = LINK * gray.shape[1]
        pairs = sorted((math.dist(t["path"][-1], center(b)), i, j)
                       for i, t in enumerate(self.trails) for j, b in enumerate(blobs))
        old, new = {}, set()
        for dist, i, j in pairs:
            if dist <= reach and i not in old and j not in new:
                old[i] = j
                new.add(j)
        found, kept = [], []
        for i, t in enumerate(self.trails):
            if i not in old:
                t["missed"] += 1
                if t["missed"] <= 1:  # 停一下没关系
                    kept.append(t)
                continue
            t["missed"], t["box"] = 0, blobs[old[i]]
            t["path"].append(center(t["box"]))
            t["at"].append(self.count)
            kept.append(t)
            if not t["told"] and self._drifting(t["path"][-HITS:], gray.shape[1]) and \
                    self._one_thing_moving(self.recent, t["path"][-HITS:], [n - self.count for n in t["at"][-HITS:]], t["box"]):
                t["told"] = True
                (x0, y0), (x1, y1) = t["path"][-HITS], t["path"][-1]
                way = direction(x1 - x0, y1 - y0)
                self.told = [a for a in self.told if self.count - a[0] <= AGAIN]
                again = any(d == way and math.dist(at, (x1, y1)) <= 4 * reach for _, at, d in self.told)
                self.told.append((self.count, (x1, y1), way))
                if again:  # 动得快时跟丢了又接上
                    continue
                found.append({"bbox": [round(v * k) for v in t["box"]], "direction": way,
                              "region": region_of(int(x1), int(y1), gray.shape[1], gray.shape[0])})
        kept += [{"path": [center(b)], "at": [self.count], "box": b, "missed": 0, "told": False} for j, b in enumerate(blobs) if j not in new]
        self.trails = kept
        return found

    @staticmethod
    def _blobs(prev: np.ndarray, gray: np.ndarray) -> list[list[int]]:
        """两张图之间变了的小块 [x, y, w, h]。大块的变化不要。"""
        mask = (cv2.absdiff(cv2.GaussianBlur(prev, (3, 3), 0), cv2.GaussianBlur(gray, (3, 3), 0)) > DIFF).astype(np.uint8)
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))  # 旧位置和新位置连成一块
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        out = []
        for x, y, w, h, _ in stats[1:]:
            if min(w, h) - 8 >= MIN_BLOB and max(w, h) - 8 <= MAX_BLOB * gray.shape[1]:
                out.append([int(x) + 4, int(y) + 4, int(w) - 8, int(h) - 8])
        return out

    @staticmethod
    def _drifting(path: list[tuple[float, float]], width: int) -> bool:
        if len(path) < HITS:
            return False
        walked = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        net = math.dist(path[0], path[-1])
        return net >= MIN_TRAVEL * width and net >= STRAIGHT * walked

    @staticmethod
    def _one_thing_moving(grays: list[np.ndarray], path: list[tuple[float, float]], at: list[int], box: list[int]) -> bool:
        """真的有一个东西换了位置，而不是灯牌、窗户、边缘在原地闪？

        几张图逐点取中位数 = 没有那个东西时的背景（它在每个地方只待了一会儿）。每张图减去背景，
        应该都剩下差不多大、差不多亮的一块，而且这一块一张比一张往前走。
        只看它自己这时该在的地方：旁边有别的车、人在动没关系。

        at：path 每一点是第几张（最新一张是 0）；box：它最近一次的变化范围。"""
        if len(grays) < HITS + 1:
            return False
        xs, ys = zip(*path)
        reach = max(8, round(0.75 * max(box[2:])))
        pad = reach + 12
        # 动得慢时，每一点是新旧两处连成的一块，落在两张的正中间；动得快时两处分开，就是这一张的位置
        step = math.dist(path[0], path[-1]) / max(at[-1] - at[0], 1)
        lag = 0.0 if step >= max(box[2:]) else 0.5
        lines = [np.polyfit([n - lag for n in at], v, 1) for v in (xs, ys)]
        x0, y0 = max(int(min(xs)) - pad, 0), max(int(min(ys)) - pad, 0)
        stack = np.stack([g[y0:int(max(ys)) + pad, x0:int(max(xs)) + pad] for g in grays])
        back = np.median(stack, axis=0).astype(np.uint8)
        spots = []
        for n, img in enumerate(stack, 1 - len(stack)):
            mask = (cv2.absdiff(img, back) > DIFF).astype(np.uint8)
            here = np.zeros_like(mask)
            cv2.circle(here, (round(np.polyval(lines[0], n)) - x0, round(np.polyval(lines[1], n)) - y0), reach, 1, -1)
            mask &= here
            _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
            if len(stats) < 2:
                continue
            i = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < MIN_BLOB or area < 0.6 * int(mask.sum()):  # 别的地方也在变：灯牌、很多东西
                return False
            on = labels == i
            spots.append((area, float(img[on].mean()) - float(back[on].mean()), tuple(centers[i])))
        if len(spots) < len(grays) - 1:
            return False
        areas, light = [a for a, _, _ in spots], [v for _, v, _ in spots]
        if max(areas) > SAME_SIZE * min(areas) or (min(light) < 0 < max(light)):
            return False
        places = [c for _, _, c in spots]
        ex, ey = places[-1][0] - places[0][0], places[-1][1] - places[0][1]
        length = math.hypot(ex, ey)
        if length < math.sqrt(max(areas)):  # 挪得还没有自己大：分不清
            return False
        along = [(x * ex + y * ey) / length for x, y in places]
        return all(b - a > 0.05 * length for a, b in zip(along, along[1:]))


def _back(before: np.ndarray, prev: np.ndarray, gray: np.ndarray, box: list[int]) -> bool:
    """这一块在上一张里变过，现在又变回了再上一张的样子？"""
    x, y, w, h = box
    a, b, c = (g[y:y + h, x:x + w] for g in (before, prev, gray))
    return np.count_nonzero(cv2.absdiff(a, c) > DIFF) < 0.1 * np.count_nonzero(cv2.absdiff(b, c) > DIFF)


def _turned(a: tuple[float, float], b: tuple[float, float]) -> float:
    """两个方向差多少度（0~180）。"""
    return abs((math.degrees(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])) + 180) % 360 - 180)


def _touch(a: list[float], b: list[int]) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]
