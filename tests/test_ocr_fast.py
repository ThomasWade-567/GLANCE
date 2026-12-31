"""显卡上认字的快做法（ocr_fast.py）和「显卡能不能用」（gpu.available）。不需要显卡：用 CPU 跑真的认字模型来比。"""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import pytest
import rapidocr
from rapidocr import RapidOCR

from glance import gpu, ocr_fast

MODEL = Path(rapidocr.__file__).parent / "models" / "PP-OCRv6_rec_small.onnx"
DIMS = ["DynamicDimension.0", 3, 48, "DynamicDimension.1"]


@pytest.fixture(scope="module")
def engine():
    return RapidOCR(params={"Global.log_level": "error"})._load_rec_model().session


def recognizer(sizes, asked):
    def open_session(path, device, threads, dims=None, data=None):
        asked.append(dims)
        opts = onnxruntime.SessionOptions()
        for name, value in (dims or {}).items():
            opts.add_free_dimension_override_by_name(name, value)
        return onnxruntime.InferenceSession(data, opts, providers=["CPUExecutionProvider"])

    return ocr_fast.Recognizer(MODEL, DIMS, 0, open_session, sizes)


def batch(n, width):
    return np.random.default_rng(width).uniform(-1, 1, (n, 3, 48, width)).astype(np.float32)


def test_picking_inside_the_model_gives_the_same_answer(engine):
    asked = []
    fast, x = recognizer({406: 4}, asked), batch(4, 406)
    (a, p), (b, q) = engine.infer_argmax(x), fast(x)
    assert (a == b).all() and np.allclose(p, q, atol=1e-5) and asked == [{DIMS[0]: 4, DIMS[3]: 406}]


def test_sizes_are_rounded_up_and_the_extra_is_cut_off(engine):
    asked = []
    fast = recognizer({320: 6, 480: 4}, asked)
    for n, w in ((2, 406), (6, 321), (1, 480)):
        idx, score = fast(batch(n, w))
        assert idx.shape == score.shape == engine.infer_argmax(batch(n, w))[0].shape
    assert asked == [{DIMS[0]: 4, DIMS[3]: 480}]  # 三种尺寸只开一个模型


def test_a_character_just_past_the_end_is_kept():
    idx = np.array([[5, 0, 0, 9, 0], [5, 6, 6, 9, 0], [5, 6, 7, 9, 0], [5, 0, 7, 0, 0]])
    a, p = ocr_fast.cut(idx, idx / 10, 3)
    assert a.tolist() == [[5, 0, 9], [5, 6, 9], [5, 6, 7], [5, 0, 7]]  # 第三行：最后一格是别的字，不能盖掉
    assert (p == a / 10).all()


def test_rows_done_in_parts_come_back_in_order():
    whole, parts, x = recognizer({640: 5}, []), recognizer({640: 2}, []), batch(5, 600)
    (a, p), (b, q) = whole(x), parts(x)
    assert (a == b).all() and np.allclose(p, q, atol=1e-3)


def text_line(width):
    """一张画着字的图（高 48，已经是模型要的样子）。"""
    img = np.full((48, width, 3), 255, np.uint8)
    words = [f"item {n} costs {n * 37}" for n in range(1, 99)]
    while cv2.getTextSize(" ".join(words), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0] > width - 12:  # 不留半个字
        words.pop()
    text = " ".join(words)
    cv2.putText(img, text, (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    return img.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1


def test_very_wide_lines_are_read_in_pieces_without_another_model(engine):
    asked = []
    fast, x = recognizer({1120: 3}, asked), np.zeros((3, 3, 48, 4000), np.float32)
    for row, width in zip(x, (700, 1130, 4000)):
        row[:, :, :width] = text_line(width)
    (a, p), (b, q) = engine.infer_argmax(x), fast(x)
    assert asked == [{DIMS[0]: 3, DIMS[3]: 1120}]
    assert a.shape == b.shape == q.shape

    def chars(row):
        at = [i for i in range(len(row)) if row[i] and (i == 0 or row[i] != row[i - 1])]
        return row[at].tolist(), np.array(at)

    for whole, parts in zip(a, b):
        (t, at), (u, au) = chars(whole), chars(parts)
        assert t == u and abs(at - au).max() <= 1  # 字一样，位置最多差一格


def test_pieces_are_joined_where_both_agree():
    left, right = np.array([1, 0, 2, 0, 3, 0, 9]), np.array([8, 0, 3, 0, 4, 0, 5])  # 重叠 5 格，两头各有半个认错的字
    idx, score = ocr_fast.join((left, left / 10), (right, right / 10), 5)
    assert idx.tolist() == [1, 0, 2, 0, 3, 0, 4, 0, 5] and (score == idx / 10).all()
    idx, _ = ocr_fast.join((left, left), (right + 20, right), 5)  # 一处都不一样：从正中间接
    assert len(idx) == 9


def test_only_the_direction_model_stays_on_the_cpu(monkeypatch):
    from rapidocr.inference_engine.onnxruntime.provider_config import ProviderConfig

    from glance import ocr

    asked = []
    monkeypatch.setattr(ProviderConfig, "is_dml_available", lambda self: asked.append(self.cfg_use_dml) or False)
    monkeypatch.setattr(gpu, "available", lambda: True)
    engine = ocr.OCR.from_settings(ocr.Settings())._engine
    for load, wanted in ((engine._load_det_model, True), (engine._load_cls_model, False), (engine._load_rec_model, True)):
        asked.clear()
        load()
        assert asked and set(asked) == {wanted}


def test_a_model_on_the_cpu_is_left_alone(engine):
    before = engine.infer_argmax
    ocr_fast.speed_up(engine)
    assert engine.infer_argmax == before


def test_speed_up_fits_the_installed_rapidocr(monkeypatch):
    """RapidOCR 换了模型或写法时，这里会先发现（否则只是悄悄变慢）。"""
    monkeypatch.setattr(gpu, "DML", "CPUExecutionProvider")
    session = RapidOCR(params={"Global.log_level": "error"})._load_rec_model().session
    ocr_fast.speed_up(session)
    assert isinstance(session.infer_argmax, ocr_fast.Recognizer)
    idx, _ = session.infer_argmax(batch(1, 320))
    assert idx.shape == (1, 40)


def test_available_needs_a_card_that_works(monkeypatch):
    monkeypatch.setattr(gpu, "_kept", [])
    monkeypatch.setattr(gpu, "_works", None)
    assert not gpu.available()  # 装的是 CPU 版

    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: [gpu.DML, "CPUExecutionProvider"])
    tries = []

    class Session:
        def __init__(self, *args, **kw):
            tries.append(kw["providers"])
            if len(tries) == 1:
                raise RuntimeError("no adapter")

        def get_providers(self):
            return [gpu.DML]

    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    assert not gpu.available() and not gpu.available()
    assert len(tries) == 1 and not gpu._kept  # 只试一次
    monkeypatch.setattr(gpu, "_works", None)
    assert gpu.available() and len(gpu._kept) == 1  # 建成的要留着，不能释放


def test_the_tiny_model_is_valid():
    session = onnxruntime.InferenceSession(gpu.TINY, providers=["CPUExecutionProvider"])
    assert session.run(None, {"x": np.array([-1.0], np.float32)})[0].tolist() == [0.0]
