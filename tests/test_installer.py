"""installer/：不联网、不打包，只查打包脚本和它的清单有没有和 Glance 对不上。"""

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"installer_{name}", ROOT / "installer" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load("build")


def names(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {re.match(r"[A-Za-z0-9._-]+", x)[0].lower() for x in lines if x and not x.startswith("#")}


def test_same_libraries_as_requirements_txt():
    """requirements.txt 加了库，安装包也得带上。"""
    normal = names(ROOT / "requirements.txt") - {"onnxruntime"} | {"onnxruntime-directml", "msvc-runtime"}
    assert names(ROOT / "installer" / "requirements.in") == normal


def test_lock_has_every_library_with_hashes():
    lock = build.requirements((ROOT / "installer" / "requirements.lock").read_text(encoding="utf-8"))
    assert names(ROOT / "installer" / "requirements.in") <= set(lock)
    assert build.UNUSED | build.SOURCE_ONLY <= set(lock)  # 名字写错、或者已经不需要了
    assert all("--hash=sha256:" in text for text in lock.values())


def test_gpu_runtime_is_the_one_gpu_bat_uses():
    wanted = re.search(r"onnxruntime-directml==(\S+)", (ROOT / "gpu.bat").read_text(encoding="utf-8"))[1]
    lock = build.requirements((ROOT / "installer" / "requirements.lock").read_text(encoding="utf-8"))
    assert f"=={wanted} " in lock["onnxruntime-directml"]


def test_uninstaller_removes_every_file_it_installed():
    script = (ROOT / "installer" / "glance.nsi").read_text(encoding="utf-8")
    for name in (*build.FILES, "glance.ico", "connect_ai.py", "THIRD-PARTY-NOTICES.txt"):
        assert f'Delete "$INSTDIR\\{name}"' in script


def test_version():
    from glance import __version__

    assert build.version() == __version__


def test_connect_ai_text(tmp_path):
    root = tmp_path / "有 空格" / "Glance"
    text = load("connect_ai").text(root)
    server = json.loads(text[text.index("{\n"):text.index("\n}\n") + 2])["mcpServers"]["glance"]
    assert server == {"command": str(root / "python" / "python.exe"), "args": [str(root / "run.py"), "mcp"]}
    assert f'claude mcp add -s user glance -- "{server["command"]}" "{server["args"][0]}" mcp' in text
