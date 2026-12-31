"""下载模型：先告诉用户多大、断了接着下、AI 不能自己开始下载；以及按显存选模型。不联网，用本机的小服务器。"""

import http.server
import json
import logging
import ssl
import threading
from collections import namedtuple
from pathlib import Path

import pytest

from glance import background, gpu, gui, labels, objects, ocr, second_look
from glance.features import AutoFeatures

DATA = bytes(range(256)) * 9000  # 约 2.3 MB


@pytest.fixture
def server():
    """能接着下的服务器；cuts：前几次请求各给多少字节就断开。"""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1]) if srv.ranges else 0
            srv.asked.append(start)
            if srv.busy:
                srv.busy -= 1
                self.send_response(429)
                self.send_header("Retry-After", "7")
                return self.end_headers()
            if self.path == "/missing":
                return self.send_error(404)
            if start >= len(DATA):
                return self.send_error(416)
            body = DATA[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:srv.cuts.pop(0)] if srv.cuts else body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.asked, srv.cuts, srv.ranges, srv.busy = [], [], True, 0
    srv.url = f"http://127.0.0.1:{srv.server_port}/"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(labels.time, "sleep", lambda s: None)


def get(server, folder, name="model", **kw):
    labels.download(folder, server.url, files={"m.onnx": name}, **kw)


def test_download_goes_on_where_it_was_cut(server, tmp_path):
    server.cuts = [1_200_000, 100_000]
    seen = []
    get(server, tmp_path, progress=lambda path, size: seen.append(size))
    assert (tmp_path / "m.onnx").read_bytes() == DATA and not list(tmp_path.glob("*.part"))
    assert server.asked == [0, 1_200_000, 1_300_000]
    assert seen == sorted(seen) and seen[-1] == len(DATA)


def test_download_goes_on_after_a_restart_of_glance(server, tmp_path):
    (tmp_path / "m.onnx.part").write_bytes(DATA[:5000])
    get(server, tmp_path)
    assert server.asked == [5000] and (tmp_path / "m.onnx").read_bytes() == DATA


def test_server_that_always_starts_over(server, tmp_path):
    (tmp_path / "m.onnx.part").write_bytes(b"x" * 5000)
    server.ranges = False
    get(server, tmp_path)
    assert (tmp_path / "m.onnx").read_bytes() == DATA


def test_complete_part_is_fetched_again(server, tmp_path):
    (tmp_path / "m.onnx.part").write_bytes(DATA)
    get(server, tmp_path)
    assert (tmp_path / "m.onnx").read_bytes() == DATA


def test_cut_download_never_becomes_the_model(server, tmp_path):
    server.cuts = [1000] + [0] * 20
    with pytest.raises(Exception):
        get(server, tmp_path)
    assert not (tmp_path / "m.onnx").exists() and len(server.asked) == 1 + labels.TRIES
    server.asked.clear()
    with pytest.raises(Exception):  # 网址不对：再试也没用
        get(server, tmp_path / "b", "missing")
    assert len(server.asked) == 1


def test_waits_when_the_server_is_busy(server, tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(labels.time, "sleep", waits.append)
    server.busy = 2
    get(server, tmp_path)
    assert (tmp_path / "m.onnx").read_bytes() == DATA and waits == [7, 7]


def test_broken_secure_connection_is_tried_again(server, tmp_path, monkeypatch):
    """加密连接读到一半断开时，抛的是 SSLError，不是 ConnectionError。"""
    fetch, broken = labels._fetch, [1]

    def flaky(*args):
        if broken:
            broken.pop()
            raise ssl.SSLEOFError("EOF occurred in violation of protocol")
        fetch(*args)

    monkeypatch.setattr(labels, "_fetch", flaky)
    get(server, tmp_path)
    assert (tmp_path / "m.onnx").read_bytes() == DATA


# ---- 按电脑的配置选模型 ----

def card(monkeypatch, mb, works=True):
    monkeypatch.setattr(gpu, "available", lambda: works)
    monkeypatch.setattr(gpu, "memory_mb", lambda: mb)


def plugin(tmp_path, **options):
    folders = {"model_dir": tmp_path / "m", "siglip_dir": tmp_path / "s", "background_dir": tmp_path / "b"}
    return objects.ObjectsPlugin({**folders, **options}, start_thread=False)


@pytest.mark.parametrize("mb, works, model, total", [
    (8192, True, "dfine-l", 126 + 689 + 96), (5980, True, "dfine-l", 911), (None, True, "dfine-l", 911),  # 读不到显存：和以前一样
    (4018, True, "nano", 108), (128, True, "nano", 108), (None, False, "nano", 108)])
def test_model_fits_the_card(monkeypatch, tmp_path, mb, works, model, total):
    card(monkeypatch, mb, works)
    p = plugin(tmp_path)
    assert (p.model, sum(p.missing().values())) == (model, total)


def test_written_settings_win_on_a_small_card(monkeypatch, tmp_path):
    card(monkeypatch, 128)
    assert plugin(tmp_path, model="dfine-l").missing() == {"dfine-l": 126}
    assert sum(plugin(tmp_path, model="dfine-l", recheck=True, background=True).missing().values()) == 911  # SigLIP 只算一次
    assert plugin(tmp_path, download=False).missing() == {}


def test_missing_counts_only_what_is_not_there(monkeypatch, tmp_path):
    card(monkeypatch, 8192)
    for folder, files in (("m", objects.MODEL_FILES), ("b", background.MODEL_FILES), ("s", ["vision_model.onnx"])):
        (tmp_path / folder).mkdir()
        for n in files:
            (tmp_path / folder / n).touch()
    assert plugin(tmp_path).missing() == {labels.MODEL_NAME: 283 + 34}


@pytest.mark.parametrize("mb, device, gpu_used", [(8192, "auto", True), (4018, "auto", True), (128, "auto", False), (128, "gpu", True), (8192, "cpu", False)])
def test_text_on_the_gpu_needs_memory(monkeypatch, mb, device, gpu_used):
    card(monkeypatch, mb)
    monkeypatch.setattr("rapidocr.RapidOCR", lambda params: None)
    assert ocr.OCR.from_settings(ocr.settings({"ocr_device": device})).gpu is gpu_used


# ---- 告诉用户 ----

class Ctx:
    log = logging.getLogger("glance.test")

    def __init__(self):
        self.events = []

    def slower(self):
        return 1

    def emit(self, type, **fields):
        self.events.append((type, fields))


def test_download_events(monkeypatch, tmp_path):
    card(monkeypatch, None, works=False)
    p = plugin(tmp_path)
    p.ctx = Ctx()
    p.factory = lambda: type("D", (), {"device": "CPU"})()

    def fake(folder, *where, log, progress, files):
        folder.mkdir()
        p._told_at = 0
        progress(folder / "model.onnx", 54_000_000)
        for n in files:
            (folder / n).touch()

    monkeypatch.setattr(objects, "download", fake)
    assert p.load()
    assert [(k, e["state"], e["done_mb"], e["total_mb"]) for k, e in p.ctx.events] == [
        ("download", "downloading", 0, 108), ("download", "downloading", 54, 108), ("download", "done", 108, 108)]
    p.ctx.events.clear()
    assert p.load() and not p.ctx.events  # 已经有了：不说


def test_failed_and_stopped_downloads(monkeypatch, tmp_path):
    card(monkeypatch, None, works=False)

    def broken(*a, **kw):
        raise OSError("no network")

    monkeypatch.setattr(objects, "download", broken)
    p = plugin(tmp_path)
    p.ctx = Ctx()
    assert not p.load()
    assert p.ctx.events[-1][1]["state"] == "failed" and "no network" in p.ctx.events[-1][1]["error"]

    def stopped(folder, *where, log, progress, files):
        p._stop.set()
        progress(folder / "model.onnx", 1)
        raise AssertionError("still downloading")

    monkeypatch.setattr(objects, "download", stopped)
    p.ctx.events.clear()
    assert not p.load() and [e["state"] for _, e in p.ctx.events] == ["downloading"]


def test_ai_cannot_start_a_download():
    f = AutoFeatures({"uia": True})
    turned = []
    f.turn, f.download_mb = lambda name, on: turned.append(name) or True, lambda: 911
    assert f.needs_download("objects") == 911 and f.needs_download("motion") == 0
    assert f.set({"objects": True, "motion": True}) == ["objects"] and turned == ["motion"]
    f.download_mb = lambda: 0  # 用户下载过了
    assert f.set({"objects": True}) == [] and f.on["objects"]
    chosen = AutoFeatures({"objects": True})  # 人自己选的开
    chosen.turn, chosen.download_mb = f.turn, lambda: 911
    assert chosen.set({"objects": False}) == [] and chosen.set({"objects": True}) == []


def test_ai_is_told_to_ask_the_user():
    from tests.test_mcp import with_features

    m, f, turned, _ = with_features()
    f.download_mb = lambda: 911
    out = m.call("features", {"objects": True, "motion": True})
    assert "911 MB" in out and "ask" in out.lower() and "could not change" not in out and turned == [("motion", True)]


def test_second_look_size(monkeypatch):
    monkeypatch.setattr(second_look.providers.Ollama, "have", lambda self: [])
    assert second_look.download_mb({}) == second_look.MODEL_MB
    assert second_look.download_mb({"second_look": {"model": "mine"}}) == 0
    monkeypatch.setattr(second_look.providers.Ollama, "have", lambda self: [second_look.MODEL])
    assert second_look.download_mb({"second_look": True}) == 0


def test_window_asks_a_separate_process(monkeypatch, tmp_path):
    Usage = namedtuple("Usage", "free")
    monkeypatch.chdir(tmp_path)
    Path("glance-config.json").write_text(json.dumps({"plugins": [{"name": "builtin:objects", "enabled": False, "options": {"second_look": True}}]}), encoding="utf-8")
    card(monkeypatch, 128)
    monkeypatch.setattr(objects.shutil, "disk_usage", lambda p: Usage(5 * 10**9))
    lines = []
    monkeypatch.setattr("builtins.print", lines.append)
    assert objects.download_size(["objects"]) == 0
    assert json.loads(lines[0]) == {"mb": 108, "small": True, "free_mb": 5000}
    asked = []
    monkeypatch.setattr(gui, "download_size", lambda names: asked.append(names))
    api = gui.Api.__new__(gui.Api)
    api._path = Path("glance-config.json")
    api.download_size("objects")
    api.download_size("second_look")
    assert asked == [["objects", "second_look"], ["second_look"]]


def test_download_size_for_real(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", str(Path(gui.__file__).parents[1]))
    monkeypatch.chdir(tmp_path)
    assert gui.download_size(["objects"])["mb"] == 108
    monkeypatch.setattr(gui, "child_command", lambda: ["no-such-python", "-m", "glance"])
    assert gui.download_size(["objects"])["mb"] is None
