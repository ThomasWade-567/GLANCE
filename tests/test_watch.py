"""长期盯着（watch / watches）的测试：假的窗口和 OCR，不需要屏幕。最后几个真的走本机接口和推送。

运行：python -m pytest tests/test_watch.py
"""

import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from glance import mcp, watch
from glance.layout import Line
from glance.mcp import McpPlugin
from glance.pipeline import Captured, Pipeline
from glance.selection import ALLOW, DENY, Selection
from glance.watch import Watcher, nearly, pattern
from glance.windows import Window

T0 = 1_766_000_000.0
AREA = {"x": 300, "y": 250, "width": 200, "height": 100}


class Screen:
    """一块假屏幕：窗口里写着字，字画成各不相同的像素；OCR 按像素认回来。"""

    def __init__(self):
        self.t = T0
        self.log = logging.getLogger("glance.test")
        self.list = [win(1, "chrome.exe", (100, 100, 700, 500), "Downloads")]
        self.texts = {1: [("下载中 45%", 250, 240, 0.99)]}  # 窗口编号 -> [(字, x, y, 把握)]
        self.reads = 0
        self.misread = {}
        self.emitted = []

    def now(self):
        return self.t

    def windows(self):
        return [dict(w) for w in self.list]

    def emit(self, type, **fields):
        self.emitted.append((type, fields))

    def grab(self, bbox=None, screen=None, window_at=None):
        img = np.zeros((1000, 1600, 3), np.uint8)
        for w in reversed(self.list):
            if w["minimized"]:
                continue
            l, t, r, b = w["rect"]
            img[t:b, l:r] = 10
            for text, x, y, score in self.texts.get(w["id"], []):
                i = TABLE.setdefault((text, score), len(TABLE))
                code = (20 + i, (i * 37) % 256, 0)
                img[max(t, y):min(b, y + 20), max(l, x):min(r, x + 100)] = code
        x, y, w, h = bbox
        return img[max(y, 0):y + h, max(x, 0):x + w].copy()

    def read(self, img):
        self.reads += 1
        out = []
        for (text, score), i in TABLE.items():
            ys, xs = np.nonzero(img[:, :, 0] == 20 + i)
            if len(ys) >= 20 * 100:  # 被挡了一部分的认不出来
                out.append(Line(self.misread.get(text, text), int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, score=score))
        return out


TABLE: dict = {}


def win(id, app, rect, title="", minimized=False, layered=False, seen=True):
    return {"id": id, "app": app, "title": title, "rect": rect, "minimized": minimized, "layered": layered, "seen": seen}


@pytest.fixture
def make():
    TABLE.clear()
    s = Screen()
    done = []
    w = Watcher(s, s.read, done.append)

    def run(seconds):
        for _ in range(int(seconds)):
            s.t += 1
            w.tick()
        return [d.result for d in done]

    return s, w, run


def say(s, *texts, window=1, score=0.99):
    s.texts[window] = [(t, 250, 210 + 30 * i, score) for i, t in enumerate(texts)]


def test_words_match_whole_words_only():
    assert pattern("下载完成").search("下载 完成！") and pattern("Download complete").search("File DOWNLOADCOMPLETE.")
    assert pattern("download complete").search("(Downloadcomplete)")
    for word, text in [("完成", "未完成"), ("complete", "incomplete"), ("complete", "Not complete"), ("done", "undone"), ("100%", "1100%"),
                       ("成功", "不成功")]:
        assert not pattern(word).search(text), (word, text)
    assert nearly("正在下载", "正在下裁 45%") and not nearly("正在下载", "下载完成") and not nearly("Downloading", "Downloaded a.zip")


def test_appears_once_and_only_after_a_second_look(make):
    s, w, run = make
    item, text = w.add({"words": ["下载完成", "Download complete"], "goal": "告诉用户下载好了", **AREA}, "c1")
    assert item.id == 1 and "must stay visible" in text
    assert run(30) == [] and s.reads == 1  # 画面没变：不重新认字
    say(s, "下载完成")
    assert run(1) == [] and s.reads == 2
    out = run(3)
    assert len(out) == 1 and 'done: "下载完成" appeared in chrome.exe at (300,220)' in out[0]
    assert out[0].endswith("goal: 告诉用户下载好了")
    say(s, "x")
    run(5)
    say(s, "下载完成")
    assert len(run(10)) == 1  # 只提醒一次


def test_flash_low_confidence_and_other_windows_do_not_fire(make):
    s, w, run = make
    w.add({"words": "下载完成", "goal": "", **AREA})
    say(s, "下载完成")
    run(1)
    say(s, "下载中 46%")  # 闪了一下就没了
    assert run(10) == []
    say(s, "下载完成", score=0.7)
    assert run(10) == [] and "low confidence" in w.describe()
    say(s, "下载中 47%")
    s.list.insert(0, win(2, "chat.exe", (240, 200, 360, 240), "chat"))  # 聊天窗口盖在上面，里面正好写着这几个字
    s.texts[2] = [("下载完成", 250, 210, 0.99)]
    assert run(10) == []
    s.list[0]["rect"] = (0, 0, 900, 900)
    assert run(10) == [] and "covered" in w.describe()


def test_already_there_is_said_at_once(make):
    s, w, run = make
    say(s, "下载完成")
    item, text = w.add({"words": ["下载完成"], "goal": "", **AREA})
    assert item is None and "ALREADY there now, at (300,220)" in text
    item, text = w.add({"words": ["下载完成"], "goal": "", "again": True, **AREA})
    assert item is not None and "waiting for another one" in text
    assert run(10) == []
    s.list.insert(0, win(2, "chat.exe", (0, 0, 900, 900)))  # 挡一下再露出来：不算新的
    run(5)
    s.list.pop(0)
    assert run(10) == []
    say(s, "下载中 1%")
    run(10)
    say(s, "下载完成")
    assert len(run(5)) == 1


def test_gone_needs_a_full_view(make):
    s, w, run = make
    assert "can't disappear" in w.add({"words": ["正在安装"], "goal": "", "gone": True, **AREA})[1]
    item, _ = w.add({"words": ["下载中"], "goal": "", "gone": True, **AREA})
    s.list[0]["minimized"] = True
    assert run(30) == [] and "minimized" in w.describe()
    s.list[0]["minimized"] = False
    s.list.insert(0, win(2, "", (240, 230, 360, 260), seen=False))
    assert run(10) == [] and "partly covered" in w.describe()
    s.list.pop(0)
    s.list[0]["title"] = "News"  # 换了标签页
    say(s, "别的网页")
    assert run(10) == [] and "another page" in w.describe()
    s.list[0]["title"] = "(45%) Downloads"
    say(s, "下载中 80%")
    assert run(10) == []
    s.misread = {"下载中 80%": "乱七八糟"}  # 认错了，但那里的画面没变
    s.texts[1].append(("别处变了", 250, 270, 0.99))
    assert run(10) == []
    s.misread = {}
    say(s, "全部好了")
    out = run(5)
    assert len(out) == 1 and "no longer visible in chrome.exe, was at (300,220)" in out[0] and "does NOT say it went well" in out[0]


def test_window_moves_resizes_and_closes(make):
    s, w, run = make
    w.add({"words": ["完成"], "goal": "", **AREA})
    s.list[0]["rect"] = (300, 200, 900, 600)  # 挪了 (200, 100)
    s.texts[1] = [("完成", 450, 320, 0.99)]
    assert "at (500,330)" in run(4)[0]
    s.texts[1] = []
    w.add({"words": ["完成"], "goal": "", "x": 500, "y": 350})
    s.list[0]["rect"] = (300, 200, 1000, 600)
    assert len(run(10)) == 1
    assert "NOT seen: the window changed size" in run(15)[-1]
    w.add({"words": ["完成"], "goal": "", "app": "Chrome.exe"})
    s.list = [win(3, "a.exe", (0, 0, 50, 50))]
    assert "closed or hidden" in run(25)[-1]


def test_whole_app_title_filter_and_page_note(make):
    s, w, run = make
    w.add({"words": ["完成"], "goal": "", "app": "chrome.exe", "title": "downloads"})
    s.list[0]["title"] = "News"
    say(s, "完成")
    assert run(10) == [] and "title asked for" in w.describe()
    w.add({"words": ["完成了"], "goal": "", "app": "chrome.exe"})
    s.list.insert(0, win(5, "chrome.exe", (720, 100, 1200, 500), "Save as"))  # 同一个软件弹出的新窗口也看
    s.texts[5] = [("完成了", 800, 200, 0.99)]
    out = run(5)
    assert len(out) == 1 and 'now "Save as": check it is the right page' in out[0]


def test_refusals_cancel_limit_and_timeout(make):
    s, w, run = make
    for bad in ({}, {"words": ["a"]}, {"words": ["a"], "x": 1}, {"words": [" "], "app": "a.exe"}):
        with pytest.raises(ValueError):
            w.add(bad)
    assert "not started" in w.add({"words": ["a"], "app": "other.exe"})[1]
    assert "belongs to chrome.exe" in w.add({"words": ["a"], "app": "other.exe", **AREA})[1]
    s.list.insert(0, win(2, "", (0, 0, 900, 900), seen=False))
    assert "hidden from GLANCE" in w.add({"words": ["a"], **AREA})[1]
    s.list.pop(0)
    for _ in range(watch.MAX_ACTIVE):
        w.add({"words": ["a"], "goal": "g", "minutes": 1, **AREA})
    assert "already watching" in w.add({"words": ["a"], **AREA})[1]
    assert w.cancel(1) == "watch 1 cancelled" and "no active" in w.cancel(1)
    out = run(70)
    assert len(out) == watch.MAX_ACTIVE - 1 and "gave up: not seen in 1 min" in out[0]  # 取消的不提醒


def test_slow_reads_leave_time_to_rest(make):
    s, w, run = make
    fast = s.read
    s.read = w.read = lambda img: (time.sleep(0.05), fast(img))[1]
    w.add({"words": ["完成"], **AREA})
    w.items[0].next_read = 0
    before = s.reads
    for i in range(20):  # 画面一直在变：最少隔 READ_GAP_S 秒认一次
        say(s, f"下载中 {i}")
        run(1)
    assert s.reads - before <= 11


def test_secrets_in_titles_are_masked(make):
    s, w, run = make
    w.add({"words": ["完成"], "goal": "", "app": "chrome.exe"})
    s.list[0]["title"] = "你的验证码：482913"
    say(s, "完成")
    assert "482913" not in run(5)[0]


def test_pipeline_windows_hide_denied_apps():
    wins = [Window("secret", "chat.exe", (0, 0, 10, 10), hwnd=1), Window("t", "a.exe", (0, 0, 20, 20), hwnd=2),
            Window("o", "o.exe", (0, 0, 20, 20), click_through=True, hwnd=3)]
    p = Pipeline.__new__(Pipeline)
    p._latest = None
    assert p.windows() == []
    p.sel, p._latest = Selection(DENY, ["chat.exe"]), Captured(1, None, 0, wins, None, None, 0)
    assert [(w["app"], w["title"], w["seen"]) for w in p.windows()] == [("", "", False), ("a.exe", "t", True)]
    p.sel = Selection(ALLOW, ["a.exe"])
    p._latest = Captured(1, None, 0, wins, p.sel.keeps, None, 0)
    assert [w["app"] for w in p.windows()] == ["a.exe"]


# ---- 走真的本机接口 ----

@pytest.fixture
def live(tmp_path, monkeypatch):
    TABLE.clear()
    monkeypatch.setattr(mcp, "TICK_S", 0.05)
    monkeypatch.setattr(watch, "HOLD_S", 0.1)
    monkeypatch.setattr(watch, "READ_GAP_S", 0.0)
    s = Screen()
    s.now, s.recent, s.scene = time.time, lambda *a: [], lambda: None
    p = McpPlugin({}, tmp_path, ocr_factory=lambda: s)
    p.setup(s)
    yield s, p, tmp_path
    p.shutdown()


def tool(log_dir, name, **args):
    reply = mcp.handle({"id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}, log_dir)
    return reply["result"]["content"][0]["text"]


def until(check, seconds=5):
    end = time.time() + seconds
    while time.time() < end and not check():
        time.sleep(0.02)
    return check()


def test_alert_goes_only_to_the_assistant_that_asked(live):
    s, p, log_dir = live
    sent, stop = [], threading.Event()
    threading.Thread(target=mcp.push_loop, args=(log_dir, sent.append, stop, 1.0, 0.1), daemon=True).start()
    out = tool(log_dir, "watch", words=["下载完成"], goal="告诉用户", **AREA)
    assert out.startswith("watch 1 started") and 'run.py" watch-wait 1 --log-dir' in out
    p.start_watch({"words": ["下载完成"], "goal": "别人的", **AREA}, "someone else")
    say(s, "下载完成")
    assert until(lambda: sent)
    assert "running watch" not in tool(log_dir, "watches", wait_s=5)
    time.sleep(0.3)
    stop.set()
    assert [m["params"]["meta"]["kind"] for m in sent] == ["watch"] and "告诉用户" in sent[0]["params"]["content"]
    assert {(t, f["watch"]) for t, f in s.emitted if t == "watch"} == {("watch", 1), ("watch", 2)}  # 记录文件里两件都有
    assert json.loads(p.changes(-1, client=mcp.CLIENT))["changes"] == []  # 已经收到的，重连不再推


def test_alert_missed_while_disconnected_comes_later(live):
    s, p, log_dir = live
    p.start_watch({"words": ["下载完成"], **AREA}, "c")
    assert json.loads(p.changes(0, 0, "c"))["watching"] == 1
    say(s, "下载完成")
    assert until(lambda: p._pushes)
    assert len(json.loads(p.changes(-1, client="c"))["changes"]) == 1


def test_closing_glance_is_said(live, monkeypatch):
    monkeypatch.setattr(mcp, "GONE_S", 0.5)
    s, p, log_dir = live
    sent, stop = [], threading.Event()
    threading.Thread(target=mcp.push_loop, args=(log_dir, sent.append, stop, 25.0, 0.05), daemon=True).start()
    until(lambda: mcp.CLIENT in p._got)  # 已经在等推送了，这一等最长 25 秒
    tool(log_dir, "watch", words=["下载完成"], goal="", **AREA)
    time.sleep(0.5)
    p.shutdown()
    assert until(lambda: sent)
    time.sleep(0.3)
    stop.set()
    assert len(sent) == 1 and "are saved and go on" in sent[0]["params"]["content"]


def test_watch_wait_command(live):
    s, p, log_dir = live
    p.start_watch({"words": ["下载完成"], "goal": "看下载", **AREA}, "c")
    command = [sys.executable, str(Path(mcp.__file__).parent.parent / "run.py"), "watch-wait"]
    run = {"stdout": subprocess.PIPE, "cwd": Path(__file__).parent.parent, "encoding": "utf-8"}
    good = subprocess.Popen([*command, "1", "--log-dir", str(log_dir)], **run)
    bad = subprocess.Popen([*command, "9", "--log-dir", str(log_dir)], **run)
    assert "NOT being watched" in bad.communicate(timeout=30)[0] and bad.returncode == 1
    assert good.poll() is None
    say(s, "下载完成")
    assert "watch 1 done" in good.communicate(timeout=30)[0] and good.returncode == 0
