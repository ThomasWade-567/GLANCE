"""内置插件 builtin:labels：用本地小模型给画面「贴标签」（v0.5）。

你在配置里用文字写几个标签，比如「游戏菜单 / 加载画面 / 网页」，插件每隔零点几秒看一眼前台窗口所在的屏幕，
选出最像的标签。标签变了才发一个 label 事件。不用训练模型：改文字就能换用途（零样本分类）。

    {"name": "builtin:labels", "enabled": true, "options": {"labels": [
        {"name": "游戏菜单", "text": "a game main menu"},
        {"name": "加载画面", "text": "a loading screen"},
        "a web page"
    ]}}

- 模型是 SigLIP 2（Google，Apache-2.0），ONNX 格式，用 onnxruntime 在本机跑，画面不出电脑。
  第一次用时从 Hugging Face 下载到 models/siglip2-base-patch16-224/（约 690 MB）；也可以自己放进去。
- 标签的 text 用英文写最准（这个模型的中文不太可靠）；name 是显示和事件里用的名字，什么语言都行。
  text 可以写成几句描述的列表，取平均，通常更准。
- 画面没变就不跑；屏蔽的窗口照样是黑的。有显卡版 onnxruntime（DirectML / CUDA）时自动用显卡，否则用 CPU。
- apps（可选）：只在这几个程序在前台时看，比如 ["game.exe"]；别的程序（比如 Claude 的窗口）不会被贴上游戏的标签。
- 一个标签要连续 confirm 次（默认 2）都是第一、把握不低于 min_score（默认 0.5）才算数，免得来回跳。

python -m glance label-test 图片.png ...：用配置里的标签给截图打分，看分得准不准。
"""

import contextlib
import hashlib
import http.client
import json
import logging
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from . import gpu
from .i18n import tr

log = logging.getLogger("glance.models")

MODEL_NAME = "siglip2-base-patch16-224"
MODEL_URL = "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/main/"
MODEL_FILES = {  # 本地文件名 -> 仓库里的路径
    "vision_model.onnx": "onnx/vision_model.onnx",  # 看图的一半，约 370 MB（不量化，更准）
    "text_model_quantized.onnx": "onnx/text_model_quantized.onnx",  # 读标签的一半，约 280 MB（只在启动时用一次）
    "tokenizer.json": "tokenizer.json",
}
FILE_MB = {"vision_model.onnx": 372, "text_model_quantized.onnx": 283, "tokenizer.json": 34}  # 下载前告诉用户有多大
# 把相似度换成把握的两个数，来自 google/siglip2-base-patch16-224 的 model.safetensors（ONNX 文件里没有）
LOGIT_SCALE = float(np.exp(4.7244534))
LOGIT_BIAS = -16.771725
SIZE = 224  # 模型的输入是 224x224
TEXT_LEN = 64  # 标签补齐到 64 个词元（SigLIP 训练时就是这样）

EVERY = 0.5  # 两次看画面之间至少隔这么多秒
MIN_SCORE = 0.5
CONFIRM = 2
MIN_CHANGE = 0.01  # 和上次看的画面相比变化小于 1% 就不跑模型
THREADS = 4


def parse_labels(items, min_count: int = 2) -> list[tuple[str, list[str]]]:
    """配置里的 labels -> [(name, [text, ...])]。

    一项可以是字符串（name 和 text 相同），或 {"name":…, "text":…}；text 也可以是几句描述的列表，
    模型取它们的平均（换几种说法描述同一个标签，通常更准）。
    """
    if not isinstance(items, list) or len(items) < min_count:
        raise ValueError(tr("labels 至少要写两个标签", "labels needs at least two labels") if min_count == 2 else
                         tr("至少要写 {n} 个名字", "needs at least {n} names", n=min_count))
    out = []
    for i, item in enumerate(items, 1):
        if isinstance(item, dict):
            raw = item.get("text") or item.get("name")
            texts = [str(t).strip() for t in (raw if isinstance(raw, list) else [raw]) if t and str(t).strip()]
            name = str(item.get("name") or (texts[0] if texts else "")).strip()
        else:
            texts = [item.strip()] if isinstance(item, str) and item.strip() else []
            name = texts[0] if texts else ""
        if texts and name:
            out.append((name, texts))
        else:
            raise ValueError(tr("第 {i} 个标签格式不对：{v!r}", "Label {i} is malformed: {v!r}", i=i, v=item))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError(tr("标签的名字不能重复", "Label names must be unique"))
    return out


def preprocess(bgr: np.ndarray) -> np.ndarray:
    """BGR 画面 -> 模型输入 [1, 3, 224, 224]，数值在 -1..1。整张缩放（不裁剪），和 SigLIP 的预处理一致。"""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    small = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return rgb.transpose(2, 0, 1)[None]


def scores(image_emb: np.ndarray, text_embs: np.ndarray) -> np.ndarray:
    """每个标签的把握（加起来是 1）。"""
    logits = (text_embs @ image_emb) * LOGIT_SCALE + LOGIT_BIAS
    e = np.exp(logits - logits.max())
    return e / e.sum()


TRIES = 4  # 下载时断了，接着下，连着这么多次一点都没下到就算了


def download(model_dir: Path, base_url: str = MODEL_URL, log=None, files: dict | None = None, progress=None) -> None:
    """缺哪个文件下载哪个（files 不写 = SigLIP 2 的文件）。先写 .part，下载完再改名；断了从断的地方接着下，下次启动也一样。

    progress(文件, 这个文件一共下好多少字节)：每下一块叫一次；它抛出的异常会停下下载。"""
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, remote in (files or MODEL_FILES).items():
        path = model_dir / name
        if path.is_file():
            continue
        if log:
            log(tr("正在下载 {n} 到 {d} ……", "Downloading {n} to {d} ...", n=name, d=model_dir))
        part = path.with_suffix(path.suffix + ".part")
        fails = 0
        while True:
            before = _size(part)
            try:
                _fetch(base_url + remote, part, (lambda n: progress(path, n)) if progress else None)
                break
            except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError, ssl.SSLError) as e:
                fails = 0 if _size(part) > before else fails + 1
                code = getattr(e, "code", None)
                if fails >= TRIES or code and code < 500 and code != 429:  # 429：请求太多，等等再来；别的 4xx 再试也没用
                    raise
                wait = e.headers.get("Retry-After", "") if code else ""
                time.sleep(min(int(wait), 60) if wait.isdigit() else 2 ** fails)
        part.replace(path)


def _size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def _fetch(url: str, part: Path, progress=None) -> None:
    """下载到 part，已经有一部分就接着下。没下完整时抛出 ConnectionError（urllib 自己不检查）。"""
    have = _size(part)
    try:
        resp = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {}), timeout=60)
    except urllib.error.HTTPError as e:
        if e.code != 416 or not have:
            raise
        part.unlink()  # 留下的部分比整个文件还长，或者正好下完没来得及改名：重新下
        return _fetch(url, part, progress)
    with resp:
        more = getattr(resp, "status", None) == 206  # 不是 206：服务器从头给
        have = have if more else 0
        length = resp.headers.get("Content-Length")
        want = have + int(length) if length else None
        with open(part, "ab" if more else "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                have += len(chunk)
                if progress:
                    progress(have)
    if want is not None and have != want:
        raise ConnectionError(tr("下载中断了", "the download was cut off"))


def providers(device: str) -> list[str]:
    """device：auto（有显卡版 onnxruntime 就用显卡）或 cpu。"""
    import onnxruntime as ort

    if device == "cpu":
        return ["CPUExecutionProvider"]
    have = ort.get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in have] + ["CPUExecutionProvider"]


def open_session(path: Path, device: str = "auto", threads: int = THREADS, check=None, dims: dict | None = None,
                 data: bytes | None = None):
    """打开一个 ONNX 模型，能用显卡就用显卡。check(session)：试跑一次；显卡上打不开或跑不了时退回 CPU。
    dims：把模型里「可变的尺寸」定死，如 {"batch_size": 1}（显卡上尺寸固定才快）。
    data：改过的模型内容（见 objects.dfine_fix），不写就读 path。

    DirectML（onnxruntime-directml，N 卡、A 卡、Intel 显卡都行）：有两块显卡时选快的那块（独立显卡）。"""
    import onnxruntime as ort

    names = providers(device)
    key = (str(path.resolve()), threads, tuple(sorted((dims or {}).items())))
    if gpu.DML in names and key in gpu.opened:
        return gpu.opened[key]
    while True:
        opts = ort.SessionOptions()
        if threads > 0:
            opts.intra_op_num_threads = threads
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")  # 没活时不空转（见 ocr._no_spinning）
        for dim, value in (dims or {}).items():
            opts.add_free_dimension_override_by_name(dim, value)
        if data:
            opts.log_severity_level = 3  # 改过的形状和文件里记的不一样，每处都会警告一次，不影响结果
        with_options = []
        for name in names:
            if name == "DmlExecutionProvider":
                opts.enable_mem_pattern = False  # DirectML 要求关掉
                with_options.append((name, {"performance_preference": "high_performance", "device_filter": "gpu"}))
            else:
                with_options.append(name)
        try:
            with gpu.LOCK if gpu.DML in names else contextlib.nullcontext():
                session = gpu.guard(ort.InferenceSession(data or str(path), opts, providers=with_options))
                if check is not None:
                    check(session)
            if isinstance(session, gpu.Locked):
                gpu.opened[key] = session
            return session
        except Exception as e:
            if names == ["CPUExecutionProvider"]:
                raise
            log.warning(tr("显卡跑不了 %s，改用 CPU：%s", "Can't run %s on the GPU, using the CPU: %s"), path.name, e)
            names = ["CPUExecutionProvider"]


def text_vectors(texts: list[str], model_dir: Path, threads: int = THREADS) -> np.ndarray:
    """每句话的向量（归一化）。几百个名字要算十几秒，所以算过的存在模型文件夹里（text-*.npy），下次直接用。"""
    model = model_dir / "text_model_quantized.onnx"
    key = hashlib.sha256(json.dumps([model.stat().st_size, texts]).encode()).hexdigest()[:16]
    cache = model_dir / f"text-{key}.npy"
    try:
        saved = np.load(cache)
        if saved.shape[0] == len(texts):
            return saved
    except (OSError, ValueError):  # 没算过，或者文件坏了：重新算
        pass
    import onnxruntime as ort
    from tokenizers import Tokenizer

    opts = ort.SessionOptions()
    if threads > 0:
        opts.intra_op_num_threads = threads
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tok.enable_padding(length=TEXT_LEN, pad_id=0)
    tok.enable_truncation(TEXT_LEN)
    ids = np.array([e.ids for e in tok.encode_batch(texts)], dtype=np.int64)
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    embs = np.concatenate([session.run(["pooler_output"], {"input_ids": ids[i:i + 32]})[0] for i in range(0, len(ids), 32)])  # 一起算很占内存
    embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
    try:
        part = cache.with_suffix(".part")
        with open(part, "wb") as f:
            np.save(f, embs)
        part.replace(cache)
    except OSError:  # 存不下就算了，下次再算
        pass
    return embs


class Labeler:
    """SigLIP 2：先把标签文字变成向量（只做一次），之后每张图只跑看图的一半。"""

    def __init__(self, labels: list[tuple[str, str]], model_dir: Path, device: str = "auto", threads: int = THREADS):
        self.names = [n for n, _ in labels]
        flat = [t.lower() for _, texts in labels for t in texts]
        embs = text_vectors(flat, model_dir, threads)
        out, i = [], 0
        for _, texts in labels:  # 一个标签有几句描述时取平均
            mean = embs[i:i + len(texts)].mean(axis=0)
            out.append(mean / np.linalg.norm(mean))
            i += len(texts)
        self.text_embs = np.stack(out)
        self.vision = open_session(model_dir / "vision_model.onnx", device, threads, check=lambda s: s.run(
            ["pooler_output"], {"pixel_values": np.zeros((1, 3, SIZE, SIZE), np.float32)}))
        self.device = self.vision.get_providers()[0].replace("ExecutionProvider", "")

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        """几张图一起过看图的一半，返回归一化的向量 [N, D]（builtin:objects 给每个框起名时用）。"""
        inputs = [preprocess(i) for i in images]
        # CPU 一起算更省；显卡上每次张数不同会重新准备一遍，不如一张一张来
        batches = [np.concatenate(inputs)] if self.device == "CPU" else inputs
        embs = np.concatenate([self.vision.run(["pooler_output"], {"pixel_values": b})[0] for b in batches])
        return embs / np.linalg.norm(embs, axis=1, keepdims=True)

    def classify(self, bgr: np.ndarray) -> list[tuple[str, float]]:
        """[(标签名, 把握)]，按把握从高到低。"""
        emb = self.vision.run(["pooler_output"], {"pixel_values": preprocess(bgr)})[0][0]
        s = scores(emb / np.linalg.norm(emb), self.text_embs)
        return sorted(zip(self.names, map(float, s)), key=lambda x: -x[1])


def thumb(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)


def changed(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.count_nonzero(cv2.absdiff(a, b) > 16)) / a.size


class LabelsPlugin:
    """builtin:labels。options 见模块说明和 README。"""

    PLUGIN = {"name": "builtin:labels", "events": ["focus"]}

    def __init__(self, options: dict, labeler_factory=None, start_thread: bool = True):
        self.labels = parse_labels(options.get("labels"))
        self.every = max(float(options.get("every_s", EVERY)), 0.05)
        self.min_score = float(options.get("min_score", MIN_SCORE))
        self.confirm = max(int(options.get("confirm", CONFIRM)), 1)
        self.min_change = float(options.get("min_change", MIN_CHANGE))
        self.model_dir = Path(options.get("model_dir") or Path("models") / MODEL_NAME)
        self.download = bool(options.get("download", True))
        self.device = str(options.get("device", "auto"))
        self.threads = int(options.get("threads", THREADS))
        apps = options.get("apps") or []
        self.apps = {str(a).lower() for a in (apps if isinstance(apps, list) else [apps])}
        self.factory = labeler_factory or (lambda: Labeler(self.labels, self.model_dir, self.device, self.threads))
        self.start_thread = start_thread
        self.ctx = None
        self.labeler = None
        self.app = ""
        self.screen: int | None = None
        self.current: str | None = None  # 已经发出去的标签
        self.candidate: tuple[str | None, int] = (None, 0)  # (正在确认的标签, 连续几次)
        self.last_thumb = None
        self.last: tuple | None = None  # 上一次模型的结果 (标签或 None, 把握, 毫秒)
        self.runs = 0
        self.total_ms = 0.0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def setup(self, ctx) -> None:
        self.ctx = ctx
        if self.start_thread:  # 下载和加载模型可能要很久，放在自己的线程里，不卡 Glance 启动
            self._thread = threading.Thread(target=self._loop, name="labels", daemon=True)
            self._thread.start()

    def on_event(self, event: dict) -> None:
        if event.get("type") == "focus":
            with self._lock:
                self.app = event.get("app") or ""
                self.screen = event.get("screen")
            self._wake.set()

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(5)
        if self.ctx is not None and self.runs:
            self.ctx.log.info(tr("标签插件：看了 %d 次，平均每次 %.0f 毫秒", "Labels plugin: %d looks, %.0f ms each on average"),
                              self.runs, self.total_ms / self.runs)

    def load(self) -> bool:
        """下载（需要时）并加载模型。失败时写一行提示，返回 False。"""
        missing = [n for n in MODEL_FILES if not (self.model_dir / n).is_file()]
        try:
            if missing:
                if not self.download:
                    self.ctx.log.warning(tr("标签插件：%s 里缺少模型文件 %s，而且 download 关掉了",
                                            "Labels plugin: model files %s missing in %s and download is off"),
                                         self.model_dir, ", ".join(missing))
                    return False
                download(self.model_dir, log=self.ctx.log.info)
            started = time.perf_counter()
            self.labeler = self.factory()
        except Exception as e:  # 下载断了、文件坏了、缺库：插件不工作，Glance 照常运行
            self.ctx.log.warning(tr("标签插件用不了：%s", "Labels plugin unavailable: %s"), e)
            return False
        self.ctx.log.info(tr("标签插件：模型已加载（%s，%.1f 秒），只在本机处理，%d 个标签",
                             "Labels plugin: model loaded (%s, %.1f s), processed on this computer only, %d labels"),
                          getattr(self.labeler, "device", "?"), time.perf_counter() - started, len(self.labels))
        return True

    def _loop(self) -> None:
        if not self.load():
            return
        fails = 0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self.step()
                fails = 0
            except Exception as e:  # 这一次没看成：歇一会儿再看，越错歇得越久
                fails += 1
                self.ctx.log.warning(tr("标签插件：出错了，稍后再试：%s", "Labels plugin: error, trying again soon: %s"), e)
                self._stop.wait(min(2 ** fails, 60))
            self._wake.wait(max(self.every * self.ctx.slower() - (time.monotonic() - started), 0))
            self._wake.clear()

    def step(self) -> None:
        """看一次画面（测试里直接调用它）。"""
        with self._lock:
            screen, app = self.screen, self.app
        if self.apps and app.lower() not in self.apps:
            # 不在 apps 里的程序不看；回来时从头确认，重新发标签
            self.current, self.candidate, self.last_thumb, self.last = None, (None, 0), None, None
            return
        img = self.ctx.grab(screen=screen) if screen else self.ctx.grab()
        if img is None:
            return
        small = thumb(img)
        if self.last_thumb is not None and changed(small, self.last_thumb) < self.min_change:
            # 画面没变：不跑模型，结果和上次一样。新标签还在确认中时，这也算一次确认
            if self.last is not None and self.candidate[0] not in (None, self.current):
                self._decide(*self.last, app)
            return
        self.last_thumb = small
        started = time.perf_counter()
        ranked = self.labeler.classify(img)
        ms = (time.perf_counter() - started) * 1000
        self.runs += 1
        self.total_ms += ms
        name, score = ranked[0]
        if score < self.min_score:
            name = None  # 哪个都不太像：不算换了标签
        self.last = (name, score, int(ms))
        self._decide(name, score, int(ms), app)

    def _decide(self, name: str | None, score: float, ms: int, app: str) -> None:
        prev_name, count = self.candidate
        self.candidate = (name, count + 1 if name == prev_name else 1)
        if name is None or name == self.current or self.candidate[1] < self.confirm:
            return
        previous, self.current = self.current, name
        self.ctx.emit("label", name=name, score=round(score, 3), previous=previous, app=app,
                      model=MODEL_NAME, latency_ms=ms,
                      text=tr("画面：{n}（{p}%）", "Screen: {n} ({p}%)", n=name, p=round(score * 100)))


def label_test(argv: list[str]) -> int:
    """python -m glance label-test 图片.png ... [--config 文件]：给截图打分。"""
    import argparse

    from . import selection

    parser = argparse.ArgumentParser(prog="glance label-test",
                                     description=tr("用 builtin:labels 的标签给截图打分", "Score screenshots with builtin:labels' labels"))
    parser.add_argument("images", nargs="+")
    parser.add_argument("--config", default=None, help=tr("配置文件（默认 glance-config.json）", "config file (default glance-config.json)"))
    args = parser.parse_args(argv)
    config = selection.read_config(Path(args.config)) if args.config else selection.read_config()
    entry = next((p for p in config.get("plugins") or [] if isinstance(p, dict) and p.get("name") == "builtin:labels"), None)
    if entry is None:
        print(tr("配置里没有 builtin:labels", "builtin:labels is not in the config"))
        return 1
    options = dict(entry.get("options") or {})
    try:
        plugin = LabelsPlugin(options, start_thread=False)
    except ValueError as e:
        print(e)
        return 1
    if any(not (plugin.model_dir / n).is_file() for n in MODEL_FILES):
        download(plugin.model_dir, log=print)
    labeler = plugin.factory()
    print(tr("设备：{d}", "Device: {d}", d=labeler.device))
    for path in args.images:
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)  # 支持中文路径
        if img is None:
            print(tr("{p}：读不了这张图", "{p}: can't read this image", p=path))
            continue
        labeler.classify(img)  # 第一次跑会慢一些，不算
        started = time.perf_counter()
        ranked = labeler.classify(img)
        ms = (time.perf_counter() - started) * 1000
        print(f"{path}  ({ms:.0f} ms)")
        for name, score in ranked:
            print(f"  {score * 100:5.1f}%  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(label_test(sys.argv[1:]))
