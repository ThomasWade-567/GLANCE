"""图标识别（模板匹配）：用户提供图标图片，Glance 在停稳的变化区域里找它们。

图标包是一个文件夹：

    icons/
      <包名>/
        pack.json        # 可选
        gold_coin.png    # 文件名就是图标名
        quest_done.png

pack.json 可选字段：
- apps：只在这些程序的窗口里找，如 ["game.exe"]；不写 = 哪里都找
- threshold：相似度超过多少算找到（0~1），默认 0.9
- scales：额外试的缩放倍数，如 [0.8, 1.25]
- scale：这些图片是在 Windows 缩放多少（%）的屏幕上截的，默认 100。
  运行时会按每块屏幕的缩放比例把图片预先放大/缩小。

PNG 的透明部分不参与比较。不训练模型，不联网，只看像素。
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .i18n import tr

DEFAULT_THRESHOLD = 0.9
BUDGET = 0.020  # 每个区域最多花这么多秒找图标，超时跳过剩下的（并计数）
GONE_AFTER = 0.5  # 图标从原位置消失超过这么多秒，才报告「消失」
MAX_PER_TEMPLATE = 20  # 一个区域里同一个图标最多找出这么多个
MIN_SIZE = 4  # 缩放后宽或高小于这么多像素的模板不用


def imread(path: Path, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    """读图片；支持中文路径（cv2.imread 在 Windows 上读不了中文路径）。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, flags) if data.size else None


def imwrite(path: Path, img: np.ndarray) -> None:
    """存 PNG；支持中文路径。"""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OSError(tr("无法保存 {p}", "Can't save {p}", p=path))
    buf.tofile(str(path))


@dataclass
class Template:
    """一个图标在某个缩放倍数下的样子。"""

    name: str
    pack: str
    image: np.ndarray  # BGR
    mask: np.ndarray | None  # 透明部分为 0；整张都不透明时为 None（比较快）
    # 不透明部分是纯色（比如白色剪影图标）时，「相关系数」算不出来，改用颜色差比较，
    # 再检查图标边缘外面一圈和里面颜色不同（否则一大片同色区域到处都能「找到」）
    flat: bool = False
    ring: np.ndarray | None = None  # 边缘外面一圈（在模板范围内的透明像素），flat 时用
    color: np.ndarray | None = None  # 纯色的颜色（BGR），flat 时用


@dataclass
class Pack:
    name: str
    path: Path
    icons: dict[str, np.ndarray] = field(default_factory=dict)  # 图标名 -> BGRA 原图
    apps: list[str] = field(default_factory=list)
    threshold: float = DEFAULT_THRESHOLD
    scales: list[float] = field(default_factory=list)
    scale: float = 100.0  # 图片是在多少 % 缩放的屏幕上截的

    def templates(self, screen_scale: float | None) -> list[Template]:
        """按屏幕缩放比例（%）准备好的模板。"""
        base = (screen_scale or 100.0) / self.scale
        factors = sorted({round(base, 3), *(round(base * s, 3) for s in self.scales)})
        out = []
        for name, bgra in self.icons.items():
            for f in factors:
                img = bgra if f == 1 else cv2.resize(
                    bgra, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
                if img.shape[0] < MIN_SIZE or img.shape[1] < MIN_SIZE:
                    continue
                alpha = img[:, :, 3]
                if (alpha < 255).any():
                    mask = cv2.cvtColor(np.where(alpha >= 128, 255, 0).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                    if not mask.any():
                        continue  # 整张都是透明的
                else:
                    mask = None
                tpl = Template(name, self.name, np.ascontiguousarray(img[:, :, :3]), mask)
                if mask is not None:
                    inside = mask[:, :, 0] > 0
                    pixels = tpl.image[inside]
                    if pixels.std(axis=0).max() < 2:
                        ring = cv2.dilate(inside.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~inside
                        if ring.any():
                            tpl.flat, tpl.ring, tpl.color = True, ring, pixels.mean(axis=0)
                        else:
                            continue  # 整个方框都是同一种颜色：没法和别的地方区分
                out.append(tpl)
        return out


def load_pack(path: Path) -> Pack:
    """读一个图标包文件夹。"""
    meta = {}
    meta_file = path / "pack.json"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    pack = Pack(
        name=path.name, path=path,
        apps=[a.lower() for a in meta.get("apps", [])],
        threshold=float(meta.get("threshold", DEFAULT_THRESHOLD)),
        scales=[float(s) for s in meta.get("scales", [])],
        scale=float(meta.get("scale", 100)),
    )
    for png in sorted(path.glob("*.png")):
        img = imread(png)
        if img is None:
            continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        pack.icons[png.stem] = img
    return pack


def find_pack(name: str, dirs: list[Path]) -> Path | None:
    for d in dirs:
        if (d / name).is_dir():
            return d / name
    return None


def parse_config(config: dict, config_dir: Path) -> tuple[list[Path], list[str]]:
    """配置里的 icon_dirs（默认 ["icons"]，相对配置文件所在文件夹）和 icon_packs（默认不启用）。"""
    dirs = [(config_dir / d).resolve() for d in config.get("icon_dirs", ["icons"])]
    packs = config.get("icon_packs", [])
    if not isinstance(packs, list) or not all(isinstance(p, str) for p in packs):
        raise ValueError(tr('glance-config.json 里的 icon_packs 必须是图标包名字的列表，如 ["my-game"]',
                            'icon_packs in glance-config.json must be a list of pack names, e.g. ["my-game"]'))
    return dirs, packs


@dataclass
class Found:
    """在图里找到的一个图标。bbox 是 [x, y, w, h]，相对于传进来的图。"""

    name: str
    pack: str
    bbox: list[int]
    score: float


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (aw * ah + bw * bh - inter)


EDGE_CONTRAST = 30  # 纯色图标：边缘外一圈和图标颜色至少差这么多（0~255）


def similarity(img: np.ndarray, tpl: Template) -> np.ndarray:
    """模板放在每个位置时的相似度（0~1，越大越像）。"""
    if tpl.flat:
        # 颜色差：平均每个通道差 0 → 1 分，差 255 → 0 分
        res = cv2.matchTemplate(img, tpl.image, cv2.TM_SQDIFF, mask=tpl.mask)
        n = float(tpl.mask[:, :, 0].astype(bool).sum() * 3)
        res = 1.0 - np.sqrt(np.maximum(res, 0) / n) / 255.0
    else:
        res = cv2.matchTemplate(img, tpl.image, cv2.TM_CCOEFF_NORMED, mask=tpl.mask)
    np.nan_to_num(res, copy=False, nan=0.0, posinf=0.0, neginf=0.0)  # 纯色区域算不出相似度
    return res.astype(np.float32, copy=False)


def _edge_contrast(patch: np.ndarray, tpl: Template) -> bool:
    """纯色图标：图标外面一圈的平均颜色要和图标颜色明显不同。"""
    outside = patch[tpl.ring].astype(np.float32).mean(axis=0)
    return float(np.abs(outside - tpl.color).max()) >= EDGE_CONTRAST


def find(img: np.ndarray, templates: list[Template], threshold: float, budget: float | None = BUDGET
         ) -> tuple[list[Found], bool]:
    """在 img（BGR）里找这些模板。返回 (找到的, 是否因为超时没找完)。

    位置相近的重复结果只保留得分最高的（不同图标之间也一样）。
    """
    start = time.perf_counter()
    found: list[Found] = []
    timed_out = False
    for tpl in templates:
        if budget is not None and time.perf_counter() - start > budget:
            timed_out = True
            break
        th, tw = tpl.image.shape[:2]
        if img.shape[0] < th or img.shape[1] < tw:
            continue
        res = similarity(img, tpl)
        for _ in range(MAX_PER_TEMPLATE * 3):
            _, score, _, (x, y) = cv2.minMaxLoc(res)
            if score < threshold:
                break
            # 把这个位置附近清零，下次找下一个
            res[max(y - th // 2, 0): y + th // 2 + 1, max(x - tw // 2, 0): x + tw // 2 + 1] = 0
            if tpl.flat and not _edge_contrast(img[y:y + th, x:x + tw], tpl):
                continue
            found.append(Found(tpl.name, tpl.pack, [int(x), int(y), tw, th], round(float(score), 3)))
            if sum(f.name == tpl.name for f in found) >= MAX_PER_TEMPLATE:
                break
    # 重叠的只留得分最高的
    found.sort(key=lambda f: -f.score)
    kept: list[Found] = []
    for f in found:
        if all(_iou(f.bbox, k.bbox) < 0.3 for k in kept):
            kept.append(f)
    return kept, timed_out


class IconMatcher:
    """运行时用：每块屏幕一套按缩放比例准备好的模板。"""

    def __init__(self, packs: list[Pack], screens: list[tuple[int, dict]], scale_of):
        """screens：[(编号, 位置和大小)]；scale_of(screen) -> 这块屏幕的缩放（%）或 None。"""
        self.packs = packs
        self.templates = {  # (屏幕编号, 包名) -> 模板
            (n, p.name): p.templates(scale_of(s)) for n, s in screens for p in packs
        }
        self.timeouts = 0  # 因为超过 20 毫秒没找完的区域数

    @property
    def count(self) -> int:
        return sum(len(p.icons) for p in self.packs)

    def match(self, img: np.ndarray, screen: int, app: str) -> list[Found]:
        """在一个区域（BGR）里找所有启用的图标包。app = 区域所在窗口的程序名。"""
        out = []
        deadline = BUDGET
        start = time.perf_counter()
        for pack in self.packs:
            if pack.apps and app not in pack.apps:
                continue
            left = deadline - (time.perf_counter() - start)
            found, timed_out = find(img, self.templates.get((screen, pack.name), []), pack.threshold, max(left, 0))
            out += found
            if timed_out:
                self.timeouts += 1
                break
        return out


@dataclass
class _Seen:
    name: str
    pack: str
    bbox: list[int]  # 虚拟桌面坐标
    score: float
    missing_since: float | None = None


class IconTracker:
    """记住每个位置上的图标：第一次出现报告 appear，从原位置消失超过 0.5 秒报告 gone。"""

    def __init__(self, gone_after: float = GONE_AFTER):
        self.gone_after = gone_after
        self._active: list[_Seen] = []

    def update(self, region: tuple[int, int, int, int], found: list[Found], now: float
               ) -> list[tuple[str, _Seen]]:
        """一个区域（虚拟桌面坐标 (左, 上, 右, 下)）刚找完，found 里的 bbox 已换成虚拟桌面坐标。

        返回 [("appear" 或 "gone", 图标)]。
        """
        events = []
        l, t, r, b = region
        matched = set()
        for f in found:
            same = next((s for s in self._active if s.name == f.name and s.pack == f.pack
                         and _iou(s.bbox, f.bbox) >= 0.5), None)
            if same is None:
                seen = _Seen(f.name, f.pack, f.bbox, f.score)
                self._active.append(seen)
                events.append(("appear", seen))
                matched.add(id(seen))
            else:
                same.missing_since = None
                same.bbox, same.score = f.bbox, f.score
                matched.add(id(same))
        # 这个区域里原来有、这次没找到的图标：开始计时
        for s in self._active:
            x, y, w, h = s.bbox
            inside = l <= x and t <= y and x + w <= r and y + h <= b
            if inside and id(s) not in matched and s.missing_since is None:
                s.missing_since = now
        return events + self.tick(now)

    def tick(self, now: float) -> list[tuple[str, _Seen]]:
        """消失超过 gone_after 秒的图标，报告 gone 并忘掉。"""
        gone = [s for s in self._active if s.missing_since is not None and now - s.missing_since >= self.gone_after]
        self._active = [s for s in self._active if s not in gone]
        return [("gone", s) for s in gone]

    @property
    def pending(self) -> bool:
        return any(s.missing_since is not None for s in self._active)
