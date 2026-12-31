"""打包：做出 Windows 安装程序 GLANCE-Setup-<版本>.exe。装的人不需要 Python 和 Git。

    python installer/build.py            （在 Windows 或 Linux 上都能打，要联网；说明见 README.zh-CN.md）

做法：不把代码编译成一个 exe，而是带上一份官方的 Python（python.org 发布在 NuGet 上的那份，python.exe 有它们的签名）
和所有的库，放进一个文件夹，再用 NSIS 做成安装程序。Glance 的代码原样放进去，运行方式和 start.bat 一样。
下载的东西都核对 SHA-256，对不上就停下。
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from email.parser import HeaderParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PYTHON = "3.13.17"
PYTHON_SHA256 = "dce409744b088f94c6e37ba41f8100c384c27e029e843237364c602d30d475e5"
PYTHON_URL = f"https://api.nuget.org/v3-flatcontainer/python/{PYTHON}/python.{PYTHON}.nupkg"
TAG = "".join(PYTHON.split(".")[:2])  # 313

# requirements.lock 里有、但 Glance 用不到的，不装进去。
# opencv-python-headless 和 opencv-python 是同一个 cv2，只能留一个。
# sympy 只有 onnxruntime 改模型的工具用；huggingface-hub 只有 tokenizers 从网上取词表时用（Glance 自己下载模型）。
UNUSED = {"opencv-python-headless", "sympy", "mpmath", "huggingface-hub", "hf-xet", "httpx2", "httpcore2", "anyio", "h11",
          "truststore", "fsspec", "filelock", "click"}
SOURCE_ONLY = {"proxy-tools"}  # 没有现成的 wheel，先在这台电脑上做一个（纯 Python，和系统无关）
CPP_RUNTIME = ("msvcp140", "vcruntime140", "concrt140")  # onnxruntime 等要用的微软 C++ 运行库，放到 python.exe 旁边
PYTHON_EXTRA = ("include", "libs", "Lib/ensurepip", "Lib/test", "Lib/idlelib", "Lib/turtledemo", "Lib/site-packages")  # 运行时用不到
FILES = ("run.py", "LICENSE", "README.md", "README.zh-CN.md")


def version() -> str:
    text = (ROOT / "glance" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'^__version__ = "([^"]+)"', text, re.M)[1]


def requirements(text: str) -> dict[str, str]:
    """requirements.lock 的内容 -> {库名: 它那几行（版本和哈希）}。"""
    out, name = {}, None
    for line in text.splitlines():
        if m := re.match(r"([A-Za-z0-9._-]+)==", line):
            name = m[1].lower()
            out[name] = ""
        if name and line.strip():
            out[name] += line + "\n"
    return out


def fetch(url: str, sha256: str, path: Path) -> Path:
    if not path.is_file():
        print("downloading", url)
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        part.replace(path)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != sha256:
        raise SystemExit(f"{path.name}: SHA-256 is {got}, expected {sha256}")
    return path


def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", *args], check=True)


def add_python(cache: Path, python: Path) -> None:
    package = fetch(PYTHON_URL, PYTHON_SHA256, cache / f"python-{PYTHON}.nupkg")
    skip = tuple(f"tools/{p}/" for p in PYTHON_EXTRA)
    with zipfile.ZipFile(package) as z:
        for info in z.infolist():
            if info.filename.startswith("tools/") and not info.filename.startswith(skip) and not info.is_dir():
                path = python / info.filename.removeprefix("tools/")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(info))
    # 有这个文件时，Python 只认这里写的几个文件夹（都相对于它自己），不看电脑上别的 Python、环境变量和用户自己装的库。
    # 「..」= 安装文件夹，glance 就在那里。不要写 import site：写了就会把用户自己装的库也加进来（而且排在前面）。
    (python / f"python{TAG}._pth").write_text("Lib\nDLLs\nLib/site-packages\n..\n", encoding="utf-8")


def add_libraries(cache: Path, python: Path) -> None:
    lock = requirements((HERE / "requirements.lock").read_text(encoding="utf-8"))
    site = python / "Lib" / "site-packages"
    wheels = cache / "wheels"
    shutil.rmtree(wheels, ignore_errors=True)
    source, ready = cache / "source.txt", cache / "ready.txt"
    source.write_text("".join(v for k, v in lock.items() if k in SOURCE_ONLY), encoding="utf-8")
    ready.write_text("".join(v for k, v in lock.items() if k not in SOURCE_ONLY | UNUSED), encoding="utf-8")
    pip("wheel", "-q", "--no-deps", "--require-hashes", "-w", str(wheels), "-r", str(source))
    target = ["install", "-q", "--no-deps", "--no-compile", "--target", str(site), "--platform", "win_amd64",
              "--python-version", PYTHON.rpartition(".")[0], "--implementation", "cp", "--only-binary=:all:"]
    pip(*target, "--require-hashes", "-r", str(ready))
    pip(*target, "--no-index", *map(str, wheels.glob("*.whl")))
    shutil.rmtree(site / "bin", ignore_errors=True)  # 命令行小程序，里面写死了打包电脑的路径
    for dll in site.rglob("*.dll"):  # msvc-runtime 把 DLL 放在 site-packages 和它的 Scripts 里
        if dll.parent in (site, site / "Scripts"):
            if dll.stem.startswith(CPP_RUNTIME):
                shutil.copyfile(dll, python / dll.name)
            dll.unlink()
    shutil.copyfile(HERE / "no_tkinter.py", site / "tkinter.py")


def notices(site: Path, python: Path) -> str:
    """第三方组件清单：名字、版本、许可证、网址，后面是各自的许可证全文。"""
    head, body = [], [("Python", (python / "LICENSE.txt").read_text(encoding="utf-8", errors="replace"))]
    for info in sorted(site.glob("*.dist-info"), key=lambda p: p.name.lower()):
        meta = HeaderParser().parsestr((info / "METADATA").read_text(encoding="utf-8"))
        kinds = [c.rpartition(" :: ")[2] for c in meta.get_all("Classifier", []) if c.startswith("License ::")]
        text = meta["License-Expression"] or ", ".join(kinds) or (meta["License"] or "see below").strip().splitlines()[0]
        links = [meta["Home-page"], *(u.partition(", ")[2] for u in meta.get_all("Project-URL", []))]
        head.append(f"- {meta['Name']} {meta['Version']}: {text}  {next((u for u in links if u), '')}".rstrip())
        files = [p for p in info.rglob("*") if p.is_file() and re.match(r"(?i)(licen[sc]e|copying|notice|authors)", p.name)]
        if not files:  # 有的库把许可证放在自己的文件夹里
            tops = {n.partition("/")[0] for n in (info / "RECORD").read_text(encoding="utf-8").splitlines()}
            files = [p for t in tops if (site / t).is_dir() and not t.endswith(".dist-info") for p in (site / t).glob("*")
                     if p.is_file() and re.match(r"(?i)(licen[sc]e|copying|notice|thirdparty)", p.name)]
        body += [(f"{meta['Name']} {p.name}", p.read_text(encoding="utf-8", errors="replace")) for p in sorted(files)]
    intro = (HERE / "notices.txt").read_text(encoding="utf-8")
    texts = "".join(f"\n\n{'=' * 80}\n{name}\n{'=' * 80}\n\n{text.strip()}\n" for name, text in body)
    return f"{intro}\n- Python {PYTHON}: PSF-2.0  https://www.python.org/\n" + "\n".join(head) + "\n" + texts


def make_app(cache: Path, app: Path) -> None:
    """装好以后的文件夹。"""
    shutil.rmtree(app, ignore_errors=True)
    python = app / "python"
    python.mkdir(parents=True)
    add_python(cache, python)
    add_libraries(cache, python)
    shutil.copytree(ROOT / "glance", app / "glance", ignore=shutil.ignore_patterns("__pycache__"))
    for name in FILES:
        shutil.copy2(ROOT / name, app / name)
    for name in ("glance.ico", "connect_ai.py"):
        shutil.copy2(HERE / name, app / name)
    (app / "THIRD-PARTY-NOTICES.txt").write_text(notices(python / "Lib" / "site-packages", python), encoding="utf-8")


def make_setup(app: Path, dist: Path) -> Path:
    exe = shutil.which("makensis") or next((str(p) for p in [Path(r"C:\Program Files (x86)\NSIS\makensis.exe")] if p.is_file()), None)
    if not exe:
        raise SystemExit("NSIS is missing (Ubuntu: apt install nsis; Windows: https://nsis.sourceforge.io)")
    out = dist / f"GLANCE-Setup-{version()}.exe"
    size_kb = sum(p.stat().st_size for p in app.rglob("*") if p.is_file()) // 1024
    subprocess.run([exe, "-V2", "-INPUTCHARSET", "UTF8", f"-DVERSION={version()}", f"-DAPP={app}", f"-DOUT={out}", f"-DSIZE_KB={size_kb}",
                    str(HERE / "glance.nsi")], check=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the GLANCE installer for Windows")
    parser.add_argument("--no-setup", action="store_true", help="only make the folder build/installer/app, not the setup exe")
    args = parser.parse_args()
    cache, dist = ROOT / "build" / "installer", ROOT / "dist"
    cache.mkdir(parents=True, exist_ok=True)
    dist.mkdir(exist_ok=True)
    app = cache / "app"
    make_app(cache, app)
    if args.no_setup:
        print(app)
        return
    out = make_setup(app, dist)
    print(f"{out}  {out.stat().st_size / 2**20:.0f} MB\nSHA-256 {hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
