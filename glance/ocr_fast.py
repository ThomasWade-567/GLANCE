"""让 OCR 在显卡上跑得快（只用在 DirectML 上，只用 CPU 时照旧）。

RapidOCR 原来的做法在显卡上有三处白费时间：
- 每行字有多宽，送进「认字」模型的图就有多宽。DirectML 碰到换了尺寸就要重新准备一遍，一屏字能有十几种宽度。
  这里把宽度凑到固定的几档（SIZES），每一档各开一个尺寸定死的模型。
- 「认字」模型给每个位置的一万八千多个字各打一个分，全部从显卡搬回内存再挑最高的，一屏字要搬几百 MB。
  这里在模型最后加两步，让显卡自己挑好，只搬回「哪个字、多少分」。挑出来的和原来一模一样。
- 「判断文字方向」的模型很小，在显卡上每批却要 30 毫秒，比 CPU 还慢，所以留在 CPU 上（见 on_gpu）。
"""

from pathlib import Path

import numpy as np

from . import gpu

# 宽度 -> 一次认几行。越宽一次越少：每一档都占显存，占多少看「宽度 × 行数」。更宽的还用尺寸不定的那个模型
SIZES = {320: 6, 640: 6, 1120: 3, 2240: 2}
# 接在模型文件后面的一小段（protobuf 直接拼接就是合并）：对 fetch_name_0 的最后一维做 ArgMax 和 ReduceMax
PICK = (b':\xaf\x01\n@\n\x0cfetch_name_0\x12\nglance_idx"\x06ArgMax*\x0b\n\x04axis\x18\x02\xa0\x01\x02*\x0f\n\x08keepdims\x18\x00\xa0\x01\x02'
        b'\nC\n\x0cfetch_name_0\x12\nglance_max"\tReduceMax*\x0b\n\x04axes@\x02\xa0\x01\x07*\x0f\n\x08keepdims\x18\x00\xa0\x01\x02'
        b'b\x12\n\nglance_idx\x12\x04\n\x02\x08\x07b\x12\n\nglance_max\x12\x04\n\x02\x08\x01')
OUTPUTS = ["glance_idx", "glance_max"]


def steps_of(width: int) -> int:
    """这么宽的图，模型给出几个位置（差一个，字的左右坐标就会偏几个像素）。"""
    return ((width + 1) // 2 + 1) // 2 // 2


def cut(idx: np.ndarray, score: np.ndarray, steps: int):
    """去掉右边补出来的那截。右边有了空白，行尾的字（多半是句号、括号）会晚一格才认出来，正好落在外面：挪回最后一格。"""
    a, p = idx[:, :steps].copy(), score[:, :steps].copy()
    if steps >= 2 and idx.shape[1] > steps:
        late = (idx[:, steps] != 0) & ((a[:, -1] == 0) | (a[:, -1] == a[:, -2]))  # 0 = 没有字；和前一格一样 = 同一个字
        a[late, -1], p[late, -1] = idx[late, steps], score[late, steps]
    return a, p


class Recognizer:
    """代替 RapidOCR 认字时的 infer_argmax：给一批图，返回 (每个位置是哪个字, 分数)。"""

    def __init__(self, path, dims: list, threads: int, open_session, sizes=SIZES):
        self.path, self.dims, self.threads, self.open, self.sizes = path, dims, threads, open_session, sizes
        self.data = path.read_bytes() + PICK
        self.sessions: dict = {}  # 宽度 -> 模型；0 = 尺寸不定的

    def _session(self, width: int):
        if width not in self.sessions:
            dims = {self.dims[0]: self.sizes[width], self.dims[3]: width} if width else None
            self.sessions[width] = self.open(self.path, "auto", self.threads, dims=dims, data=self.data)
        return self.sessions[width]

    def __call__(self, batch: np.ndarray):
        w = batch.shape[3]
        width = next((x for x in self.sizes if x >= w), 0)
        if not width:
            return tuple(self._session(0).run(OUTPUTS, {"x": batch}))
        rows, found = self.sizes[width], []
        for i in range(0, len(batch), rows):
            part = batch[i:i + rows]
            full = np.zeros((rows, *batch.shape[1:3], width), np.float32)  # RapidOCR 自己也用 0 补右边
            full[:len(part), :, :, :w] = part
            idx, score = self._session(width).run(OUTPUTS, {"x": full})
            found.append(cut(idx[:len(part)], score[:len(part)], steps_of(w)))
        return tuple(np.concatenate(x) for x in zip(*found))


def on_gpu(cfg) -> bool:
    """RapidOCR 的这个模型要不要放在显卡上。"""
    return cfg.task_type.value != "cls"


def speed_up(engine) -> None:
    """engine：RapidOCR 刚建好的 OrtInferSession。是显卡上的认字模型就换成快的做法，别的不动。"""
    session = engine.session
    if gpu.DML not in session.get_providers() or not engine.have_key():  # 只有认字模型里存着字表
        return
    x, y = session.get_inputs()[0], session.get_outputs()[0]
    if x.name != "x" or y.name != "fetch_name_0" or not isinstance(x.shape[0], str) or not isinstance(x.shape[3], str):
        return  # RapidOCR 换了模型，PICK 接不上：用它原来的做法
    from .labels import open_session

    engine.infer_argmax = Recognizer(Path(session._model_path), x.shape, session.get_session_options().intra_op_num_threads, open_session)
