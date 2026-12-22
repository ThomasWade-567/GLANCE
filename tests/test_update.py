"""检查更新：用两个临时的 git 仓库，不联网。

运行：python -m tests.test_update
"""

import subprocess
import tempfile
from pathlib import Path

from glance import update


def git(folder: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args],
                   cwd=folder, check=True, capture_output=True)


def release(folder: Path, version: str) -> None:
    (folder / "glance").mkdir(exist_ok=True)
    (folder / "glance" / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    git(folder, "add", "-A")
    git(folder, "commit", "-m", version)


def repos(d: str) -> tuple[Path, Path]:
    """(GitHub 上的, 本机的)"""
    theirs, mine = Path(d) / "theirs", Path(d) / "mine"
    theirs.mkdir()
    git(theirs, "init", "-b", "main")
    release(theirs, "0.6.0")
    git(Path(d), "clone", str(theirs), str(mine))
    return theirs, mine


def version(folder: Path) -> str:
    return (folder / "glance" / "__init__.py").read_text(encoding="utf-8")


def test_check_then_install():
    with tempfile.TemporaryDirectory() as d:
        theirs, mine = repos(d)
        u = update.Updater(mine)
        u.check()
        assert u.status == update.LATEST and not u.install()
        release(theirs, "0.7.0")
        u.check()
        assert (u.status, u.version) == (update.AVAILABLE, "0.7.0")
        assert "0.6.0" in version(mine)  # 只检查，不动文件
        assert u.install() and "0.7.0" in version(mine)


def test_changed_code_and_other_branch_are_left_alone():
    with tempfile.TemporaryDirectory() as d:
        theirs, mine = repos(d)
        release(theirs, "0.7.0")
        u = update.Updater(mine)
        (mine / "glance" / "__init__.py").write_text("my change", encoding="utf-8")
        u.check()
        assert u.status == update.AVAILABLE and not u.install()
        assert u.status == update.FAILED and u.error and version(mine) == "my change"
        git(mine, "checkout", "--", ".")
        git(mine, "checkout", "-b", "test")
        u.check()
        assert not u.install() and "0.6.0" in version(mine)


def test_offline_and_not_a_clone():
    with tempfile.TemporaryDirectory() as d:
        theirs, mine = repos(d)
        theirs.rename(Path(d) / "gone")
        u = update.Updater(mine)
        u.check()
        assert u.status == update.FAILED and u.error
        plain = update.Updater(Path(d))
        plain.check()
        assert plain.status == update.UNSUPPORTED


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
