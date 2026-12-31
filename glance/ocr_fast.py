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

# 宽度 -> 一次认几行。越宽一次越少：每一档都占显存，占多少看「宽度 × 行数」
SIZES = {320: 6, 640: 6, 1120: 3, 2240: 2}
# 比最宽一档还宽的行切成几段认，相邻两段重叠这么宽（要是 STEP 的倍数）。不能用尺寸不定的模型：它会多占约 1 GB 显存，用完也不还
OVERLAP = 320
STEP = 8  # 模型每 8 个像素给出一个位置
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


def join(left, right, overlap: int):
    """接起相邻两段的 (字, 分数)，左段最后 overlap 个位置和右段最前 overlap 个是同一处。
    切口上的半个字会认错，所以找重叠处两段认得一模一样的最长一截，从它中间接。"""
    same = left[0][-overlap:] == right[0][:overlap]
    at, longest, start = overlap // 2, 0, 0  # 一处都不一样：从正中间接
    for i, ok in enumerate([*same, False]):
        if not ok:
            if i - start > longest:
                longest, at = i - start, (start + i) // 2
            start = i + 1
    return tuple(np.concatenate([a[:len(a) - overlap + at], b[at:]]) for a, b in zip(left, right))


class Recognizer:
    """代替 RapidOCR 认字时的 infer_argmax：给一批图，返回 (每个位置是哪个字, 分数)。"""

    def __init__(self, path, dims: list, threads: int, open_session, sizes=SIZES):
        self.path, self.dims, self.threads, self.open, self.sizes = path, dims, threads, open_session, sizes
        self.data = path.read_bytes() + PICK
        self.sessions: dict = {}  # 宽度 -> 模型

    def _session(self, width: int):
        if width not in self.sessions:
            dims = {self.dims[0]: self.sizes[width], self.dims[3]: width}
            self.sessions[width] = self.open(self.path, "auto", self.threads, dims=dims, data=self.data)
        return self.sessions[width]

    def __call__(self, batch: np.ndarray):
        w = batch.shape[3]
        width = next((x for x in self.sizes if x >= w), 0)
        if not width:
            return self._in_pieces(batch)
        rows, found = self.sizes[width], []
        for i in range(0, len(batch), rows):
            part = batch[i:i + rows]
            full = np.zeros((rows, *batch.shape[1:3], width), np.float32)  # RapidOCR 自己也用 0 补右边
            full[:len(part), :, :, :w] = part
            idx, score = self._session(width).run(OUTPUTS, {"x": full})
            found.append(cut(idx[:len(part)], score[:len(part)], steps_of(w)))
        return tuple(np.concatenate(x) for x in zip(*found))

    def _in_pieces(self, batch: np.ndarray):
        """太宽的：每行切成最宽一档那么宽的几段，认完再接起来。"""
        width, steps = max(self.sizes), steps_of(batch.shape[3])
        starts, pieces = [], []
        for row in batch:
            used = np.flatnonzero(row.any(axis=(0, 1)))  # 右边补的 0 不用认
            end = used[-1] + 1 if len(used) else 0
            starts.append(range(0, max(end - OVERLAP, 1), width - OVERLAP))
            for x in starts[-1]:
                piece = row[:, :, x:x + width]
                pieces.append(np.pad(piece, ((0, 0), (0, 0), (0, width - piece.shape[2]))))
        read = zip(*self(np.stack(pieces)))
        idx, score = np.zeros((len(batch), steps + 1), np.int64), np.zeros((len(batch), steps + 1), np.float32)  # 多留一格给 cut
        for r, row in enumerate(starts):
            whole = next(read)
            for _ in row[1:]:
                whole = join(whole, next(read), OVERLAP // STEP)
            n = min(len(whole[0]), steps + 1)
            idx[r, :n], score[r, :n] = whole[0][:n], whole[1][:n]
        return cut(idx, score, steps)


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
