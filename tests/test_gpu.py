"""显卡上的模型一次只跑一个（gpu.py），以及显卡出错时 OCR 退回 CPU。不需要显卡。"""

import threading
import time

import numpy as np

from glance import gpu, ocr


class Session:
    busy = 0
    clash = False

    def __init__(self, *providers):
        self.providers = list(providers)

    def get_providers(self):
        return self.providers

    def run(self, *args):
        Session.clash |= Session.busy > 0
        Session.busy += 1
        time.sleep(0.02)
        Session.busy -= 1
        return args


def test_only_one_model_on_the_gpu_at_a_time():
    a, b = gpu.guard(Session(gpu.DML)), gpu.guard(Session(gpu.DML))
    assert a.run(1, 2) == (1, 2) and a.get_providers() == [gpu.DML]
    threads = [threading.Thread(target=lambda s=s: [s.run() for _ in range(5)]) for s in (a, b)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not Session.clash
    cpu = Session("CPUExecutionProvider")
    assert gpu.guard(cpu) is cpu


def test_gpu_models_are_kept_and_used_again(monkeypatch, tmp_path):
    """释放一个 DirectML 模型会弄崩别的，所以关掉再打开要拿到同一个，而且从不释放。"""
    import gc
    import weakref

    import onnxruntime

    from glance import labels

    made = []

    def session(path, opts, providers):
        s = Session(*[p if isinstance(p, str) else p[0] for p in providers])
        made.append(weakref.ref(s))
        return s

    monkeypatch.setattr(onnxruntime, "InferenceSession", session)
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: [gpu.DML, "CPUExecutionProvider"])
    monkeypatch.setattr(gpu, "opened", {})
    for _ in range(3):
        s = labels.open_session(tmp_path / "a.onnx")
        del s
        gc.collect()
    assert len(made) == 1 and made[0]() is not None
    labels.open_session(tmp_path / "b.onnx")
    assert len(made) == 2

    def broken(s):
        if gpu.DML in s.get_providers():
            raise RuntimeError("device removed")

    for _ in range(2):  # 显卡上跑不了的：不能记成能用
        assert gpu.DML not in labels.open_session(tmp_path / "c.onnx", check=broken).get_providers()
    gc.collect()
    assert made[2]() is not None  # 但也不释放
    assert gpu.DML not in labels.open_session(tmp_path / "a.onnx", device="cpu").get_providers()


def test_ocr_goes_back_to_cpu_when_the_gpu_fails(monkeypatch):
    monkeypatch.setattr(gpu, "available", lambda: True)
    made = []

    class Engine:
        def __init__(self, params):
            made.append(dict(params))

        def __call__(self, img, **options):
            if made[-1].get("EngineConfig.onnxruntime.use_dml"):
                raise RuntimeError("device removed")
            return type("R", (), {"txts": None})()

    monkeypatch.setattr("rapidocr.RapidOCR", Engine)
    reader = ocr.OCR.from_settings(ocr.Settings())
    assert reader.gpu
    assert reader.read(np.zeros((20, 20, 3), np.uint8)) == [] and not reader.gpu
    assert [m["EngineConfig.onnxruntime.use_dml"] for m in made] == [True, False]
    assert not ocr.OCR.from_settings(ocr.Settings(device="cpu")).gpu


def test_real_rapidocr_accepts_the_gpu_settings(monkeypatch):
    """没有显卡版时 RapidOCR 自己用 CPU；这里只看参数写法对不对：onnxruntime 只认 (名字, 普通 dict)。"""
    from rapidocr.inference_engine.onnxruntime.provider_config import ProviderConfig

    asked = []
    original = ProviderConfig.get_ep_list

    def spy(self):
        monkeypatch.setattr(ProviderConfig, "is_dml_available", lambda self: True)
        asked.extend(original(self))
        monkeypatch.setattr(ProviderConfig, "is_dml_available", lambda self: False)
        return original(self)

    monkeypatch.setattr(ProviderConfig, "get_ep_list", spy)
    monkeypatch.setattr(gpu, "available", lambda: True)
    reader = ocr.OCR.from_settings(ocr.Settings())
    reader.read(np.full((60, 200, 3), 255, np.uint8))
    options = [o for name, o in asked if name == gpu.DML]
    assert options and all(type(o) is dict and o["device_filter"] == "gpu" for o in options)
