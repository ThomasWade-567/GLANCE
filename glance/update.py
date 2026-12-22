"""检查和安装新版本（v0.6，图形界面用）。

Glance 是用 git clone 装的，所以就用 git：看 GitHub 上的 main 比本机新多少，更新 = 快进到最新的 main。
检查时只和 GitHub 说话，不发送屏幕内容。
只检查不会改动任何文件；安装要人点一下。改过代码、或者不在 main 分支上时不更新，免得弄丢东西。
"""

import os
import shutil
import subprocess
import threading
from pathlib import Path

from .i18n import tr

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "main"
IDLE, CHECKING, LATEST, AVAILABLE, INSTALLING, FAILED, UNSUPPORTED = (
    "idle", "checking", "latest", "available", "installing", "failed", "unsupported")


class UpdateError(Exception):
    """给人看的原因。"""


class Updater:
    def __init__(self, root: Path = ROOT, on_change=lambda: None):
        self.root = root
        self.on_change = on_change
        self.status = IDLE if (root / ".git").exists() and shutil.which("git") else UNSUPPORTED
        self.version = ""  # GitHub 上那一版的版本号
        self.error = ""
        self._lock = threading.Lock()  # 一次只做一件事

    def state(self) -> dict:
        return {"status": self.status, "version": self.version, "error": self.error}

    def _git(self, *args: str, timeout: float = 60.0) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}  # 没登录就算失败，不弹登录窗口
        try:
            out = subprocess.run(["git", *args], cwd=self.root, env=env, capture_output=True, text=True, encoding="utf-8",
                                 errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as e:
            raise UpdateError(str(e)) from e
        if out.returncode:
            raise UpdateError(out.stderr.strip()[-300:])
        return out.stdout.strip()

    def _set(self, status: str, error: str = "") -> None:
        self.status, self.error = status, error
        self.on_change()

    def check(self) -> None:
        """看有没有新版本。要联网，几秒钟；在自己的线程里叫它。"""
        if self.status == UNSUPPORTED or not self._lock.acquire(blocking=False):
            return
        try:
            self._set(CHECKING)
            try:
                self._git("fetch", "--quiet", "origin", BRANCH)
            except UpdateError as e:
                raise UpdateError(tr("无法连接 GitHub：{e}", "Can't reach GitHub: {e}", e=e)) from e
            behind = int(self._git("rev-list", "--count", f"HEAD..origin/{BRANCH}"))
            text = self._git("show", f"origin/{BRANCH}:glance/__init__.py")
            self.version = text.partition('__version__ = "')[2].partition('"')[0]
            self._set(AVAILABLE if behind else LATEST)
        except UpdateError as e:
            self._set(FAILED, str(e))
        finally:
            self._lock.release()

    def install(self) -> bool:
        """换成最新的代码。成功返回 True，之后要重新启动 Glance。"""
        if self.status != AVAILABLE or not self._lock.acquire(blocking=False):
            return False
        try:
            self._set(INSTALLING)
            branch = self._git("rev-parse", "--abbrev-ref", "HEAD")
            if branch != BRANCH:
                raise UpdateError(tr("当前是测试分支（{b}），不能自动更新", "This is a test branch ({b}); it can't update itself", b=branch))
            if self._git("status", "--porcelain", "--untracked-files=no"):
                raise UpdateError(tr("本机的 Glance 代码有改动，为避免丢失，未更新", "The GLANCE code here was changed; not updated, so nothing gets lost"))
            self._git("merge", "--ff-only", "--quiet", f"origin/{BRANCH}")
            return True
        except UpdateError as e:
            self._set(FAILED, str(e))
            return False
        finally:
            self._lock.release()
