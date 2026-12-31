"""builtin:labels 的测试：用假的模型，不联网、不需要屏幕。

设置环境变量 GLANCE_LABELS_MODEL=模型文件夹 时，另外用真的 SigLIP 2 模型跑一次（需要先下载）。

运行：python -m tests.test_labels
"""

import logging
import os
import tempfile
from pathlib import Path

import numpy as np

from glance.events import LabelEvent
from glance.labels import MODEL_FILES, LabelsPlugin, parse_labels, preprocess, scores
from glance.scene_plugin import describe
from glance.textout import TextOutput

logging.getLogger("glance").setLevel(logging.CRITICAL)


class FakeLabeler:
    device = "CPU"

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0

    def classify(self, img):
        self.calls += 1
        name, score = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return [(name, score), ("其他", 1 - score)]


class FakeCtx:
    def __init__(self):
        self.events = []
        self.image = np.zeros((90, 160, 3), np.uint8)
        self.grabs = []
        self.log = logging.getLogger("glance.test")

    def slower(self):
        return 1

    def emit(self, type, **fields):
        self.events.append({"type": type, **fields})

    def grab(self, bbox=None, screen=None, window_at=None):
        self.grabs.append(screen)
        return None if self.image is None else self.image.copy()


def make(answers, **options):
    labeler = FakeLabeler(answers)
    p = LabelsPlugin({"labels": ["菜单", "战斗", "其他"], **options}, labeler_factory=lambda: labeler, start_thread=False)
    ctx = FakeCtx()
    p.setup(ctx)
    p.labeler = labeler
    return p, ctx, labeler


def new_frame(ctx, value):
    ctx.image = np.full((90, 160, 3), value, np.uint8)


def test_text_vectors_are_saved_and_a_broken_file_is_redone(tmp_path, monkeypatch):
    import onnxruntime
    import tokenizers

    from glance.labels import text_vectors

    runs = []

    class Session:
        def __init__(self, *a, **kw): ...

        def run(self, names, feeds):
            runs.append(len(feeds["input_ids"]))
            return [np.ones((len(feeds["input_ids"]), 4), np.float32)]

    class Tok:
        from_file = staticmethod(lambda path: Tok())
        enable_padding = enable_truncation = lambda self, *a, **kw: None

        def encode_batch(self, texts):
            return [type("E", (), {"ids": [1, 2]}) for _ in texts]

    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    monkeypatch.setattr(tokenizers, "Tokenizer", Tok)
    (tmp_path / "text_model_quantized.onnx").write_bytes(b"model")
    texts = [f"a photo of a {i}" for i in range(40)]
    assert text_vectors(texts, tmp_path).shape == (40, 4) and runs == [32, 8]
    assert text_vectors(texts, tmp_path).shape == (40, 4) and runs == [32, 8]  # 第二次直接用存下的
    next(tmp_path.glob("text-*.npy")).write_bytes(b"broken")
    assert text_vectors(texts, tmp_path).shape == (40, 4) and len(runs) == 4


def test_parse_labels():
    assert parse_labels(["a", {"name": "菜单", "text": "a game menu"}, {"text": "b"},
                         {"name": "网页", "text": ["a web page", " a website ", ""]}]) == [
        ("a", ["a"]), ("菜单", ["a game menu"]), ("b", ["b"]), ("网页", ["a web page", "a website"])]
    for bad in (None, ["only one"], ["a", ""], ["a", "a"], ["a", {"name": ""}], ["a", {"text": [""]}]):
        try:
            parse_labels(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_scores_and_preprocess():
    texts = np.eye(3, dtype=np.float32)
    s = scores(np.array([0, 1, 0], np.float32), texts)
    assert abs(s.sum() - 1) < 1e-6 and s.argmax() == 1
    x = preprocess(np.full((40, 70, 3), 255, np.uint8))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32 and abs(x.max() - 1) < 1e-6
    assert preprocess(np.zeros((10, 10), np.uint8)).min() == -1


def test_label_needs_confirm_then_emits_once():
    p, ctx, _ = make([("菜单", 0.9)])
    for v in (10, 20, 30, 40):
        new_frame(ctx, v)
        p.step()
    assert [e["name"] for e in ctx.events] == ["菜单"]  # 第二次确认后发一次，之后不重复
    e = ctx.events[0]
    assert e["score"] == 0.9 and e["previous"] is None and e["model"] == "siglip2-base-patch16-224"
    assert e["text"] == "画面：菜单（90%）"


def test_label_change_and_flicker():
    p, ctx, _ = make([("菜单", 0.9), ("菜单", 0.9), ("战斗", 0.8), ("菜单", 0.9), ("战斗", 0.8), ("战斗", 0.8)])
    for v in range(6):
        new_frame(ctx, v * 40)
        p.step()
    assert [(e["name"], e["previous"]) for e in ctx.events] == [("菜单", None), ("战斗", "菜单")]


def test_still_screen_still_confirms():
    p, ctx, labeler = make([("战斗", 0.8)])
    new_frame(ctx, 10)
    p.step()
    p.step()  # 画面没变：不跑模型，但新标签照样确认
    assert labeler.calls == 1 and [e["name"] for e in ctx.events] == ["战斗"]
    p.step()
    assert len(ctx.events) == 1


def test_low_score_and_unchanged_frame_skipped():
    p, ctx, labeler = make([("菜单", 0.3)])
    for v in (10, 60, 110):
        new_frame(ctx, v)
        p.step()
    assert ctx.events == []  # 把握太低
    p.step()
    assert labeler.calls == 3  # 画面没变：不跑模型
    ctx.image = None
    p.step()
    assert labeler.calls == 3


def test_confirm_one_and_focus_screen():
    p, ctx, _ = make([("战斗", 0.7)], confirm=1)
    p.on_event({"type": "focus", "app": "game.exe", "screen": 2})
    new_frame(ctx, 5)
    p.step()
    assert ctx.grabs == [2] and ctx.events[0]["app"] == "game.exe"
    assert p._wake.is_set()


def test_apps_only_and_relabel_on_return():
    p, ctx, labeler = make([("战斗", 0.7)], confirm=1, apps=["Game.exe"])
    p.on_event({"type": "focus", "app": "claude.exe", "screen": 1})
    new_frame(ctx, 5)
    p.step()
    assert labeler.calls == 0 and ctx.events == []  # 不在 apps 里：不看
    p.on_event({"type": "focus", "app": "game.exe", "screen": 1})
    p.step()
    p.on_event({"type": "focus", "app": "claude.exe", "screen": 1})
    p.step()
    p.on_event({"type": "focus", "app": "game.exe", "screen": 1})
    p.step()  # 回到游戏：同一个标签再发一次
    assert [e["name"] for e in ctx.events] == ["战斗", "战斗"]


def test_missing_model_without_download():
    with tempfile.TemporaryDirectory() as tmp:
        p = LabelsPlugin({"labels": ["a", "b"], "model_dir": tmp, "download": False}, start_thread=False)
        p.setup(FakeCtx())
        assert p.load() is False


def test_broken_model_does_not_crash():
    with tempfile.TemporaryDirectory() as tmp:
        for name in MODEL_FILES:
            (Path(tmp) / name).write_bytes(b"not a model")
        p = LabelsPlugin({"labels": ["a", "b"], "model_dir": tmp}, start_thread=False)
        p.setup(FakeCtx())
        assert p.load() is False


def test_event_class_console_and_scene_text():
    e = LabelEvent(name="菜单", score=0.92, app="game.exe", model="m", latency_ms=30).to_dict()
    assert e["type"] == "label" and e["source"] == "builtin:labels" and e["text"] == "画面：菜单（92%）"
    lines = []
    out = TextOutput(console=False)
    out._write = lines.append
    out({**e, "ts": 0})
    assert lines and lines[0].endswith("画面：菜单（92%）")
    assert describe(e) == "画面像：菜单"


def test_real_model_if_available():
    folder = os.environ.get("GLANCE_LABELS_MODEL")
    if not folder:
        return
    from glance.labels import Labeler

    lab = Labeler(parse_labels(["a black screen", {"name": "a white screen", "text": ["a white screen", "an empty white image"]}]),
                  Path(folder))
    assert lab.classify(np.zeros((200, 300, 3), np.uint8))[0][0] == "a black screen"
    assert lab.classify(np.full((200, 300, 3), 255, np.uint8))[0][0] == "a white screen"


def test_open_session_falls_back_to_cpu():
    import onnxruntime as ort

    from glance import labels

    tried = []

    class Session:
        def __init__(self, path, opts, providers):
            self.names = [p if isinstance(p, str) else p[0] for p in providers]
            tried.append(self.names[0])

        def get_providers(self):
            return self.names

    def check(session):
        if session.names[0] != "CPUExecutionProvider":
            raise RuntimeError("no memory on the GPU")

    old = ort.InferenceSession, ort.get_available_providers
    ort.InferenceSession, ort.get_available_providers = Session, lambda: ["DmlExecutionProvider", "CPUExecutionProvider"]
    try:
        assert labels.open_session(Path("m.onnx"), check=check).names == ["CPUExecutionProvider"]
        assert tried == ["DmlExecutionProvider", "CPUExecutionProvider"]
        tried.clear()
        labels.open_session(Path("m.onnx"), "cpu", check=check)
        assert tried == ["CPUExecutionProvider"]
    finally:
        ort.InferenceSession, ort.get_available_providers = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
