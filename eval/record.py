"""录测试录像：双击 record.bat（或 python -m eval.record）。

菜单里选一段，按回车，照着步骤做，听到「嘀」就录好了。录像存在 eval/clips/，只留在本机（.gitignore 里排除了）。
用的是 Glance 自己的截屏线程，所以屏蔽的软件在存盘之前就已经涂黑，窗口标题也不存。
"""

import ctypes
import dataclasses
import shutil
import sys
import time
from pathlib import Path

from glance import backends, selection
from glance.backends.mss_backend import monitors
from glance.pipeline import POLL, Pipeline, RateControl

from .clip import ClipWriter

CLIPS = Path(__file__).resolve().parent / "clips"
FPS = 10  # Glance 要等画面停稳才读字，10 帧够用，文件小很多
MAX_BYTES = 1_000_000_000  # 一段最多 1 GB，到了就提前停
COUNTDOWN = 3

# (编号, 名字, 秒数, 步骤)。都是不含隐私的内容
SCENES = [
    ("01-calculator", "计算器", 40, ["打开计算器", "随便算两道题", "关掉计算器"]),
    ("02-settings", "系统设置", 45, ["打开 Windows 设置", "点进「系统」里的「显示」，再点进「声音」", "关掉设置"]),
    ("03-article", "中文网页", 45, ["先在浏览器的无痕窗口打开一篇百科文章，再开始录", "停几秒，往下滚一屏，再停几秒，重复几次"]),
    ("04-english", "英文网页", 45, ["先在无痕窗口打开一篇英文维基百科，再开始录", "停几秒，往下滚一屏，再停几秒，重复几次"]),
    ("05-tabs", "切换网页", 40, ["先在无痕窗口开好三个公开网页，再开始录", "每隔 5 秒左右切到另一个网页"]),
    ("06-windows", "来回切窗口", 45, ["先开好计算器、文件资源管理器和浏览器无痕窗口，再开始录", "每隔 5 秒左右切一个窗口", "最后很快地连切几下"]),
    ("07-files", "整理文件", 45, ["打开文件资源管理器，进一个空文件夹", "新建文件夹，改名叫「测试一」", "删掉它，关掉窗口"]),
    ("08-subtitle", "带字幕的视频", 45, ["先在无痕窗口打开一个有字幕的视频，再开始录", "全屏播放，不用动"]),
    ("09-danmaku", "带弹幕的视频", 45, ["先在无痕窗口打开一个弹幕多的视频，再开始录", "全屏播放，中间暂停一次再继续"]),
    ("10-photos", "看图片", 45, ["先在无痕窗口搜一些猫、狗、车、杯子的图片，再开始录", "一张张点开大图，每张停 5 秒"]),
    ("11-street", "街景视频", 45, ["先在无痕窗口打开一个街道或开车的视频，再开始录", "全屏播放，不用动"]),
    ("12-game", "单机游戏", 60, ["先打开一个单机游戏，进到画面里，再开始录", "玩一会儿，中间打开一次菜单再关掉"]),
    ("13-still", "什么都不做", 40, ["停在一个网页上，再开始录", "只动动鼠标，不点东西（看 Glance 会不会乱报）"]),
]


class Recorder(Pipeline):
    """只用 Pipeline 的截屏线程（涂黑也在那里做），把每一帧存下来，不做识别。"""

    def __init__(self, sel, sources, monitor, screens, clip: ClipWriter, **kw):
        super().__init__(sel, sources, monitor, screens, lambda: None, lambda e: None,
                         rate=RateControl(fixed=1 / FPS), full_ocr=False, **kw)
        self.clip = clip
        self.t0: float | None = None  # 第一帧的时刻

    def _analyze_loop(self) -> None:
        while not self._stop.is_set():
            item = self.slot.take(POLL)
            if item is None and self.t0 is None:
                continue
            if self.t0 is None:
                self.t0 = item.ts
            t = (item.ts if item else time.monotonic()) - self.t0
            # 画面没变时窗口也可能变了（标题、前台），所以没有新帧也查一次
            windows = item.windows if item else self.win.list_windows()
            self.clip.windows(t, self.win.foreground_hwnd(), [self._public(w) for w in windows if self.sel.keeps(w.app) or not w.click_through])
            if item:
                self.clip.frame(t, item.pixels)

    def _public(self, w):
        return w if self.sel.keeps(w.app) else dataclasses.replace(w, title="")


def record(folder: Path, seconds: float, sel, sources, monitor, screens, **kw) -> int:
    """录 seconds 秒，返回字节数。先写进临时文件夹，录完才换掉旧的那一段。"""
    tmp = folder.with_name(folder.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    clip = ClipWriter(tmp, {"version": 1, "seconds": seconds, "monitor": monitor, "screens": screens, "apps": sel.apps})
    pipe = Recorder(sel, sources, monitor, screens, clip, **kw)
    try:
        pipe.start()
        end = time.monotonic() + seconds
        while time.monotonic() < end and clip.size < MAX_BYTES:
            pipe.check()
            time.sleep(POLL)
        if pipe.t0 is None:
            raise RuntimeError("没有截到画面")
    finally:
        pipe.stop()
        clip.close()
    if folder.exists():
        shutil.rmtree(folder)  # 只会是上次录的同一段
    tmp.rename(folder)
    return clip.size


def _beep(freq: int, ms: int) -> None:
    if sys.platform == "win32":
        import winsound

        winsound.Beep(freq, ms)


def _show(hwnd: int, how: int) -> None:
    if sys.platform == "win32" and hwnd:
        ctypes.windll.user32.ShowWindow(hwnd, how)


def main() -> None:
    sel = selection.load() or selection.Selection()
    if sel.mode != selection.DENY:
        print("现在是「只看选中的软件」模式，录像只支持「屏蔽选中的软件」模式。")
        return
    print("屏蔽的软件会涂黑：" + ("、".join(sel.apps) or "（没有）"))
    print("录像只存在这台电脑上：" + str(CLIPS))
    while True:
        print()
        todo = None
        for i, (name, title, seconds, _) in enumerate(SCENES, 1):
            done = (CLIPS / name).exists()
            todo = todo or (None if done else i)
            print(f"  {i:>2}. {'[已录]' if done else '[    ]'} {title}（{seconds} 秒）")
        if todo is None:
            print("全部录完了，谢谢！")
        answer = input(f"\n按回车录第 {todo} 段，或输入编号（重录也行），q 退出：" if todo else "\n输入编号可以重录，q 退出：").strip()
        if answer.lower() == "q" or (not answer and todo is None):
            return
        if answer and not (answer.isdigit() and 1 <= int(answer) <= len(SCENES)):
            print("没有这个编号")
            continue
        name, title, seconds, steps = SCENES[int(answer or todo) - 1]
        print(f"\n【{title}】录 {seconds} 秒，到时间自动停：")
        for n, step in enumerate(steps, 1):
            print(f"  {n}. {step}")
        if input("准备好了按回车开始（输入 b 返回）：").strip().lower() == "b":
            continue
        from glance.windows import foreground_hwnd

        me = foreground_hwnd() if sys.platform == "win32" else 0  # 刚按了回车，前台就是这个黑窗口
        for n in range(COUNTDOWN, 0, -1):
            print(f"{n}…", end=" ", flush=True)
            time.sleep(1)
        print()
        _show(me, 6)  # 最小化，不录进去
        time.sleep(0.5)
        _beep(880, 150)
        try:
            monitor, screens = monitors(sel.monitor)
            sources, _ = backends.make_sources(False, monitor=sel.monitor)
            size = record(CLIPS / name, seconds, sel, sources, monitor, screens,
                          overlay_grabbers=backends.make_sources(True)[0] if sel.apps else None)
            note = f"录好了（{size / 1e6:.0f} MB）" + ("，画面太多，提前停了" if size >= MAX_BYTES else "")
        except Exception as e:
            note = f"没录成：{e}"
        _beep(660, 400)
        _show(me, 9)
        print(note)


if __name__ == "__main__":
    main()
