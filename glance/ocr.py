"""OCR：用 RapidOCR 在本地识别图片中的文字（支持中英文）。

两种用法：
- read(img)：完整流程（先找文字在哪，再逐行识别）。整屏变化区域用这个。
- read_roi(img, lines)：规则包里 ocr 规则用。lines=1 时只做识别、跳过「找文字」这一步（快很多）。

省 CPU 的设置（glance-config.json，见 settings()）：
- "ocr_threads"：OCR 最多用几个 CPU 核，默认 4；0 = 不限（v0.3 的做法，占满所有核）
- "ocr_cls"：要不要先判断文字方向（倒着的字），默认不判断：屏幕上的字基本是正的，花字体的短数字反而常被误判成倒的（97.6% 读成 %926）
- "ocr_min_side"：找文字位置前，把区域放大到短边至少这么多像素（RapidOCR 默认 736）。
  变化区域常常是又扁又长的一条（比如一行字），放大到 736 会变成几千像素宽，最慢的就是这一步。
  默认 0 = 不放大（太大的图照样缩小到 2000 以内）；写 736 就是 v0.3 的做法
默认值是 2026-12-18 在一台测试电脑（28 核）上用 12 张中英文截图测出来的（glance bench --ocr）：
CPU 时间少 76%~84%，认出的字和 v0.3 一样（中文小字反而更准）。
- "ocr"："full"（默认，整屏变化区域都识别）/ "rules"（只做规则包里的 ocr 规则）/ "off"（完全不做 OCR）
- "ocr_reread"：置信度低于这个值的行，从原图裁出来放大 2 倍再认一次，取把握高的那次（默认 0.8；0 = 不重读）。
  每次识别最多重读 REREAD_MAX 行（每行只做识别、不找文字，几毫秒）。
- "ocr_device"："auto"（默认，装了显卡版 onnxruntime、显卡至少有 4 GB 显存就用显卡，见 gpu.bat）/ "gpu"（显存少也用）/ "cpu"。
  显卡上整屏识别从几秒变成不到一秒，要占约 2.6 GB 显存；核显没有自己的显存，会占掉这么多内存，所以默认不用。
- "ocr_confirm"：一行字要连续几轮都看到才报（默认 2；1 = 不确认，读到就报）。逻辑在 confirm.py。
"""

import copy
import logging
import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np

from . import gpu, ocr_fast
from .i18n import tr
from .layout import MAX_HOLE, Line, broken_rows, merge_lines

# OCR 有时会把挨得近的两段文字（比如相邻两个桌面图标的名字）当成一行。
# 同一行里两个字/词之间的空隙超过行高的这么多倍，就拆成两段。
# 实测正常英文空格最大约为行高的 0.46 倍，相邻图标名之间约 0.4~0.8 倍，
# 两者有重叠，取 0.5：宁可少拆，也不把正常句子拆碎。
SPLIT_GAP = 0.5
# 以省略号结尾的词（如「Counter-Str...」）是被截断的名字，后面一定是另一段。
ELLIPSIS = ("...", "…", "..")

log = logging.getLogger("glance.ocr")

MODES = ("full", "rules", "off")
DEVICES = ("auto", "gpu", "cpu")
DEFAULT_MIN_SIDE = 736  # RapidOCR 自带的值（Det.limit_side_len，limit_type = min）
DEFAULT_THREADS = 4
MAX_SIDE = 2000  # RapidOCR 的 Global.max_side_len：更大的图先缩小到这么大
DEFAULT_REREAD = 0.8  # 置信度低于这个的行放大重读
REREAD_GAIN = 0.1  # 重读后把握至少高这么多才换字
REREAD_MAX = 5  # 每次识别最多重读这么多行（控制耗时）
REREAD_SCALE = 2  # 重读时放大几倍
REREAD_PAD = 0.2  # 裁的时候四周多留行高的这么多倍，免得切掉笔画
ROWS_MAX = 60  # 每次最多整行重读这么多行
ROWS_TRY = 5  # 先试这么多行
ROWS_MIN = 3  # 至少这么多行是等宽字体，才采用
MIN_ROW = 10  # 行比这么多像素还矮，认不准
ROW_TALLER = 0.1  # 报出来的框上下各加行距的这么多倍
SAME_PITCH = 0.05  # 同一片等宽字，各行量出来的字宽相差不到这么多
ROW_SCORE = 0.85  # 整行重读至少要有这么高的把握
ROW_KEEPS = 0.9  # 整行读到的字不能比碎片加起来少太多
INK = 60  # 和底色的亮度差超过这么多，算有字
EVEN = 0.15  # 等宽字体：每个字离均匀排开的位置平均差多少个字宽。实测等宽的不超过 0.13，菜单、句子 0.18 以上
EVEN_LETTERS = 8  # 普通字体里数字也一样宽，所以至少要有这么多个字母才看得出
DEFAULT_CONFIRM = 2


@dataclass
class Settings:
    """OCR 的设置。V03 是 v0.3 的设置（bench 拿它做对比）。"""

    threads: int | None = DEFAULT_THREADS  # None = 不限
    cls: bool = False  # 先判断文字方向
    mode: str = "full"
    min_side: int = 0  # 找文字前把短边放大到至少这么多像素；0 = 不放大
    reread: float = DEFAULT_REREAD  # 置信度低于这个的行放大重读；0 = 不重读
    confirm: int = DEFAULT_CONFIRM  # 一行字连续几轮看到才报；1 = 读到就报
    device: str = "auto"  # auto = 有显卡版 onnxruntime、显存够就用显卡；gpu = 显存少也用；cpu = 只用处理器


V03 = Settings(threads=None, cls=True, mode="full", min_side=DEFAULT_MIN_SIDE, reread=0.0, confirm=1, device="cpu")


def settings(config: dict) -> Settings:
    """读 glance-config.json 里的 ocr_threads / ocr_cls / ocr。写错了抛 ValueError（信息给人看）。"""
    s = Settings()
    threads = config.get("ocr_threads", DEFAULT_THREADS)
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 0:
        raise ValueError(tr("glance-config.json 里的 ocr_threads 必须是 0 或更大的整数（0 = 不限），现在是 {n!r}",
                            "ocr_threads in glance-config.json must be a whole number of 0 or more (0 = no limit), not {n!r}",
                            n=threads))
    s.threads = threads or None
    cls = config.get("ocr_cls", s.cls)
    if not isinstance(cls, bool):
        raise ValueError(tr("glance-config.json 里的 ocr_cls 必须是 true 或 false，现在是 {v!r}",
                            "ocr_cls in glance-config.json must be true or false, not {v!r}", v=cls))
    s.cls = cls
    side = config.get("ocr_min_side", s.min_side)
    if not isinstance(side, int) or isinstance(side, bool) or side < 0:
        raise ValueError(tr("glance-config.json 里的 ocr_min_side 必须是 0 或更大的整数，现在是 {v!r}",
                            "ocr_min_side in glance-config.json must be a whole number of 0 or more, not {v!r}", v=side))
    s.min_side = side
    mode = config.get("ocr", s.mode)
    if mode not in MODES:
        raise ValueError(tr('glance-config.json 里的 ocr 只能是 "full"、"rules" 或 "off"，现在是 {v!r}',
                            'ocr in glance-config.json must be "full", "rules" or "off", not {v!r}', v=mode))
    s.mode = mode
    reread = config.get("ocr_reread", s.reread)
    if not isinstance(reread, (int, float)) or isinstance(reread, bool) or not 0 <= reread <= 1:
        raise ValueError(tr("glance-config.json 里的 ocr_reread 必须是 0 到 1 之间的数（0 = 不重读），现在是 {v!r}",
                            "ocr_reread in glance-config.json must be a number from 0 to 1 (0 = no re-reading), not {v!r}",
                            v=reread))
    s.reread = float(reread)
    confirm = config.get("ocr_confirm", s.confirm)
    if not isinstance(confirm, int) or isinstance(confirm, bool) or confirm < 1:
        raise ValueError(tr("glance-config.json 里的 ocr_confirm 必须是 1 或更大的整数（1 = 不确认），现在是 {v!r}",
                            "ocr_confirm in glance-config.json must be a whole number of 1 or more (1 = no confirming), not {v!r}",
                            v=confirm))
    s.confirm = confirm
    device = config.get("ocr_device", s.device)
    if device not in DEVICES:
        raise ValueError(tr('glance-config.json 里的 ocr_device 只能是 "auto"、"gpu" 或 "cpu"，现在是 {v!r}',
                            'ocr_device in glance-config.json must be "auto", "gpu" or "cpu", not {v!r}', v=device))
    s.device = device
    return s


def _patch_rapidocr() -> bool:
    """RapidOCR 没有的两个设置，只能在它建模型时补上。返回补上了没有（它以后改了写法就补不上，这时不要用显卡）。

    1. 让 onnxruntime 的线程没活时睡觉，不空转等下一次：识别一小块、歇一会儿、再识别时，空转白占好几个 CPU 核。
    2. 在显卡上建模型、跑模型时拿着大家共用的锁（见 gpu.py）。"""
    try:
        from rapidocr.inference_engine.onnxruntime.main import OrtInferSession, ProviderConfig

        original = OrtInferSession._init_sess_opts
        create = OrtInferSession.__init__
        dml_options = ProviderConfig.dml_ep_cfg
    except (ImportError, AttributeError):
        return False
    if getattr(original, "no_spinning", False):
        return True

    def options(cfg):
        opts = original(cfg)
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if cfg.get("use_dml"):
            opts.enable_mem_pattern = False  # DirectML 要求关掉
        return opts

    def init(self, cfg):
        if cfg.engine_cfg.get("use_dml") and not ocr_fast.on_gpu(cfg):
            cfg = copy.deepcopy(cfg)
            cfg.engine_cfg.use_dml = False
        with gpu.LOCK:
            create(self, cfg)
            if cfg.engine_cfg.get("use_dml") and gpu.DML not in self.session.get_providers():
                log.warning(tr("识别文字没能用上显卡，这次用 CPU", "Could not read text on the GPU, using the CPU this time"))
            self.session = gpu.guard(self.session)
            ocr_fast.speed_up(self)

    options.no_spinning = True
    OrtInferSession._init_sess_opts = staticmethod(options)
    OrtInferSession.__init__ = init
    # onnxruntime 只认普通的 dict；RapidOCR 3.10 给的是它自己的配置对象，会悄悄退回 CPU
    ProviderConfig.dml_ep_cfg = lambda self: dict(dml_options(self))
    return True


class OCR:
    rows_ok: bool | None = None  # 上一次 read 里整行重读成没成；None = 没试

    def __init__(self, min_score: float = 0.5, threads: int | None = None, cls: bool = True,
                 min_side: int = DEFAULT_MIN_SIDE, reread: float = 0.0, device: str = "cpu"):
        from rapidocr import RapidOCR  # 加载较慢，放到这里

        params = {"Global.log_level": "error",  # 关掉它的啰嗦日志（包括「没检测到文字」的提示）
                  "Global.use_cls": cls}
        if threads:
            params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        if min_side == 0:  # 不放大，只把太大的缩小
            params["Det.limit_type"] = "max"
            params["Det.limit_side_len"] = MAX_SIDE
        elif min_side != DEFAULT_MIN_SIDE:
            params["Det.limit_side_len"] = min_side
        self.gpu = _patch_rapidocr() and (gpu.room(gpu.OCR_MB) if device == "auto" else device == "gpu" and gpu.available())
        if self.gpu:
            params["EngineConfig.onnxruntime.use_dml"] = True
            params["EngineConfig.onnxruntime.dml_ep_cfg"] = {"performance_preference": "high_performance", "device_filter": "gpu"}
        self._make = lambda: RapidOCR(params=params)
        self._params = params
        self._engine = self._make()
        self.min_score = min_score
        self.cls = cls
        self.reread = reread  # 置信度低于这个的行放大重读；0 = 不重读

    @classmethod
    def from_settings(cls, s: Settings, min_score: float = 0.5) -> "OCR":
        return cls(min_score, threads=s.threads, cls=s.cls, min_side=s.min_side, reread=s.reread, device=s.device)

    def _run(self, img: np.ndarray, **options):
        """跑一次 RapidOCR。显卡上出错时（驱动重启、显存不够）换成 CPU，以后都用 CPU。"""
        try:
            return self._engine(img, **options)
        except Exception as e:
            if not self.gpu:
                raise
            log.warning(tr("显卡上识别文字出错，改用 CPU：%s", "Reading text on the GPU failed, using the CPU: %s"), e)
            self.gpu = False
            self._params["EngineConfig.onnxruntime.use_dml"] = False
            self._engine = self._make()
            return self._engine(img, **options)

    def read(self, img: np.ndarray, rows: bool = True) -> list[Line]:
        """返回识别到的文字行（含位置，坐标相对于 img 左上角）。
        已去掉置信度太低的行。rows=False：不试整行重读。"""
        self.rows_ok = None
        # RapidOCR 会记住上次调用传的开关，所以每次都写全
        result = self._run(img, use_det=True, use_cls=self.cls, use_rec=True, return_word_box=True)
        if not result.txts:
            return []
        words_per_line = result.word_results or [None] * len(result.txts)
        lines = []
        for text, score, box, words in zip(result.txts, result.scores, result.boxes, words_per_line):
            if score < self.min_score or not text.strip():
                continue
            for line in _split_line(text, box, words):
                line.score = round(float(score), 3)
                lines.append(line)
        if self.reread > 0:
            if rows:
                lines = self._whole_rows(img, lines)
            self._reread(img, lines)
        return lines

    def _whole_rows(self, img: np.ndarray, lines: list[Line]) -> list[Line]:
        """终端、代码这种行挨着行的等宽字，「找文字」常把一行切得很碎，还会漏掉单个字母；「认字」拿到一整行却读得对。
        所以没拼成整行的，按行裁出来再认一次：真是等宽字体，才用它换掉那些碎的（菜单、表格不能拼成一句）。"""
        h, w = img.shape[:2]
        crops = []  # (左, 上, 右, 下, 碎片)
        for left, top, right, bottom, pieces in broken_rows(lines)[:ROWS_MAX]:
            t, b = max(top, 0), min(bottom, h)
            if b - t < MIN_ROW:
                continue
            l, r = _ink(img[t:b], max(left - 2, 0), min(right + 2, w), MAX_HOLE * (b - t))  # 「找文字」有时整段都没找到，所以看像素，一直读到空白为止
            if r - l >= 2 * (b - t) and not any(c[1] == t and c[0] <= l and c[2] >= r for c in crops):
                crops.append((l, t, r, b, pieces))
        if len(crops) < ROWS_MIN:
            return lines
        self.rows_ok = False
        # 先试均匀挑出来的几行，都不是等宽字体（菜单、表格）就算了
        trial = crops[::max(len(crops) // ROWS_TRY, 1)][:ROWS_TRY]
        rest = [c for c in crops if not any(c is d for d in trial)]
        found, other = self._mono_rows(img, trial)
        if len(found) <= other:
            return lines
        more, no = self._mono_rows(img, rest)
        found, other = found + more, other + no
        # 普通字体里偶尔也有几行碰巧排得匀：要多数行都是，而且字宽一样
        usual = sorted(f.pitch for f in found)[len(found) // 2]
        found = [f for f in found if abs(f.pitch - usual) <= SAME_PITCH * usual]
        if len(found) < ROWS_MIN or len(found) <= other:
            return lines

        self.rows_ok = True

        def replaced(p):  # 一多半落在重读过的行里（可以跨两行）
            return sum(max(min(p.bottom, f.bottom) - max(p.top, f.top), 0) for f in found
                       if f.left <= (p.left + p.right) / 2 <= f.right) > 0.6 * p.height

        lines = [p for p in lines if not replaced(p)]
        for f in found:  # 和 OCR 平时给的框差不多高：两次确认按框高判断滚动后是不是同一行
            more = round(ROW_TALLER * f.height)
            f.top, f.bottom = max(f.top - more, 0), min(f.bottom + more, h)
        return lines + found

    def _mono_rows(self, img: np.ndarray, crops: list) -> tuple[list[Line], int]:
        """认这几行。返回 (等宽字体的行, 看得出不是等宽字体的有几行)。"""
        found, other = [], 0
        for (l, t, r, b, pieces), (text, score, info) in zip(crops, self._recognize([img[t:b, l:r].copy() for l, t, r, b, _ in crops])):
            if info is None or score < ROW_SCORE:
                continue
            if text.startswith("_") and not pieces.startswith("_"):  # 下一行的色块蹭进来一点，像下划线
                text, cut = text.lstrip("_"), len(text) - len(text.lstrip("_"))
            else:
                cut = 0
            if _chars(text) < ROW_KEEPS * _chars(pieces) or text.count("_") < pieces.count("_"):
                continue
            pitch = even_pitch(text, [c for cols in info.word_cols for c in cols][cut:]) * (r - l) / info.line_txt_len
            if pitch:
                found.append(Line(text.strip(), l, t, r, b, round(score, 3), pitch=pitch))
            elif sum(ch.isalpha() for ch in text) >= EVEN_LETTERS:
                other += 1
        return found, other

    def _recognize(self, crops: list) -> list:
        """只认字，一批一起认（一行行认，显卡上也要好几秒）。返回 [(文字, 把握, 每个字的位置)]；出错就当没读到，不能让 Glance 停下来。"""
        nothing = [("", 0.0, None)] * len(crops)
        if not crops:
            return []
        try:
            self._engine.return_word_box = True
            result = self._engine.recognize_txt(crops)
            return [(str(t), float(s), i) for t, s, i in zip(result.txts, result.scores, result.word_results)]
        except Exception as e:
            log.warning(tr("整行重读出错，这次不重读：%s", "Reading whole rows failed, skipped this time: %s"), e)
            return nothing

    def _reread(self, img: np.ndarray, lines: list[Line]) -> None:
        """把握不高的行（低于 self.reread）从原图裁出来放大 REREAD_SCALE 倍，只做识别再认一次。
        新的把握更高就连字带分一起换掉。最没把握的先重读，最多 REREAD_MAX 行。"""
        low = sorted((l for l in lines if l.score is not None and l.score < self.reread and _worth_reread(l.text)),
                     key=lambda l: l.score)
        h, w = img.shape[:2]
        for line in low[:REREAD_MAX]:
            pad = max(1, round(line.height * REREAD_PAD))
            l, t = max(line.left - pad, 0), max(line.top - pad, 0)
            r, b = min(line.right + pad, w), min(line.bottom + pad, h)
            if r - l < 2 or b - t < 2:
                continue
            crop = cv2.resize(img[t:b, l:r], ((r - l) * REREAD_SCALE, (b - t) * REREAD_SCALE),
                              interpolation=cv2.INTER_CUBIC)
            text, score = self.read_roi(crop, lines=1)
            if text and score is not None and score >= line.score + REREAD_GAIN and _worth_reread(text):  # 换成纯符号的不要（实测 23→☆）  # 只高一点不换：实测会把图标编成别的字
                line.text, line.score = text, score

    def read_roi(self, img: np.ndarray, lines: int = 1) -> tuple[str, float | None]:
        """读一小块区域里的字，返回 (文字, 置信度)。没读到返回 ("", None)。

        lines=1：这块区域就是一行字，只做识别（跳过找文字位置，也不判断方向），快很多。
        lines>1：走完整流程，各行按从上到下、从左到右的顺序用空格连起来。
        """
        if lines <= 1:
            result = self._run(img, use_det=False, use_cls=False, use_rec=True, return_word_box=False)
            if not result.txts:
                return "", None
            text, score = str(result.txts[0]).strip(), float(result.scores[0])
            if score < self.min_score or not text:
                return "", None
            return text, round(score, 3)
        found = merge_lines(self.read(img))
        if not found:
            return "", None
        scores = [l.score for l in found if l.score is not None]
        return " ".join(l.text for l in found), (round(min(scores), 3) if scores else None)


def _chars(text: str) -> int:
    return sum(not ch.isspace() for ch in text)


def _ink(row: np.ndarray, left: int, right: int, hole: int) -> tuple[int, int]:
    """把 [left, right) 往两边延长到这一行字的尽头：中间的空白不超过 hole 就接着往外。两头各留 2 像素。"""
    paper = np.median(row.reshape(-1, row.shape[2]), axis=0).astype(np.uint8)
    cols = np.flatnonzero((cv2.absdiff(row, np.full_like(row, paper)) > INK).any(axis=(0, 2)))
    for c in cols[cols >= right]:
        if c - right > hole:
            break
        right = int(c) + 1
    for c in cols[cols < left][::-1]:
        if left - c > hole:
            break
        left = int(c)
    inside = cols[(cols >= left) & (cols < right)]  # OCR 的框比字宽，收到贴着字
    return (max(int(inside[0]) - 2, 0), min(int(inside[-1]) + 3, row.shape[1])) if len(inside) else (left, right)


def even_pitch(text: str, cols: list) -> float:
    """等宽字体：返回每个字占多宽（和 cols 同一个单位）；不是返回 0。cols：每个字（不含空格）的横向位置。汉字占两格。"""
    at, x = [], 0
    for ch in text:
        wide = 2 if unicodedata.east_asian_width(ch) in "WF" else 1
        if not ch.isspace():
            at.append(x + wide / 2)
        x += wide
    if len(at) != len(cols) or sum(ch.isalpha() for ch in text) < EVEN_LETTERS:
        return 0.0
    slope, start = np.polyfit(at, cols, 1)
    off = np.sqrt(np.mean((np.asarray(cols) - slope * np.asarray(at) - start) ** 2))
    return float(slope) if off <= EVEN * slope else 0.0


def _worth_reread(text: str) -> bool:
    """值不值得放大重读。测试电脑实测：单个英文字母/数字（多半是图标，如 X、6）和纯符号（..*、↓）重读后常被编成
    别的字（の、à），所以跳过；单个汉字（如「案」→「素材」）照样重读。"""
    t = text.strip()
    if not any(ch.isalnum() for ch in t):
        return False
    return not (len(t) == 1 and t.isascii())


def _bounds(box) -> tuple[int, int, int, int]:
    pts = np.asarray(box)  # 文字框的四个角
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return int(x0), int(y0), int(x1), int(y1)


def _split_line(text: str, box, words) -> list[Line]:
    """按字/词之间的大空隙把一行拆开。拆不了就原样返回。"""
    whole = Line(text.strip(), *_bounds(box))
    if not words or len(words) < 2:
        return [whole]

    # 找到每个字/词在原文里的位置
    spans = []  # (原文起点, 原文终点, 左, 上, 右, 下)
    pos = 0
    for word in words:
        token = str(word[0]).strip()
        start = text.find(token, pos) if token else -1
        if start < 0:
            return [whole]  # 对不上就不拆，避免出错
        pos = start + len(token)
        spans.append((start, pos, *_bounds(word[2])))

    h = whole.height
    pieces = []
    seg_start = 0
    for prev, cur in zip(spans, spans[1:]):
        gap = cur[2] - prev[4]  # 当前词的左边 - 上一个词的右边
        # 中英混排时 OCR 逐字给框，所以看原文；省略号还没写完（下一个也是点）时不拆
        truncated = text[: prev[1]].endswith(ELLIPSIS) and text[cur[0] : cur[0] + 1] not in (".", "…")
        if gap > SPLIT_GAP * h or truncated:
            pieces.append((seg_start, spans.index(prev)))
            seg_start = spans.index(cur)
    pieces.append((seg_start, len(spans) - 1))
    if len(pieces) == 1:
        return [whole]

    out = []
    for a, b in pieces:
        seg = spans[a : b + 1]
        seg_text = text[seg[0][0] : seg[-1][1]].strip()
        if seg_text:
            out.append(Line(
                seg_text,
                min(s[2] for s in seg), min(s[3] for s in seg),
                max(s[4] for s in seg), max(s[5] for s in seg),
            ))
    return out or [whole]
