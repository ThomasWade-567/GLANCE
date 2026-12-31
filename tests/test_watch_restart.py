"""盯着的事在 Glance 或电脑重启后接着盯：存到硬盘、接回来、把结果送到助手那里。

运行：python -m pytest tests/test_watch_restart.py
"""

import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from tests.test_watch import AREA, TABLE, Screen, live, say, tool, until, win  # noqa: F401（live 是 fixture）

from glance import mask, mcp, watch
from glance.mcp import McpPlugin
from glance.watch import Watcher


@pytest.fixture
def pc(tmp_path):
    """run(秒)：往前走；restart(关多久, 窗口…)：Glance 关掉再开，窗口换成给的这些（不给 = 原样）。"""
    TABLE.clear()

    class Pc:
        file = tmp_path / "watches.json"

        def __init__(self):
            self.s = Screen()
            self.start()

        def start(self):
            self.done = []
            self.w = Watcher(self.s, self.s.read, self.done.append, self.file)
            self.w.load()

        def run(self, seconds):
            for _ in range(int(seconds)):
                self.s.t += 1
                self.w.tick()
            return [d.result for d in self.done]

        def restart(self, off=10, *windows):
            self.s.t += off
            if windows:
                self.s.list = list(windows)
            self.start()

        def saved(self):
            return json.loads(self.file.read_text(encoding="utf-8"))

    yield Pc()
    mask.setup({})


def test_goes_on_after_glance_restarts(pc):
    item, _ = pc.w.add({"words": ["下载完成"], "goal": "告诉用户", **AREA}, "c1", "claude-code")
    pc.run(30)
    pc.restart()
    again = pc.w.find(1)
    assert (again.words, again.area, again.client, again.who) == (item.words, item.area, "c1", "claude-code")
    assert "set before GLANCE restarted" in pc.w.describe()
    assert pc.run(30) == []
    say(pc.s, "下载完成")
    out = pc.run(5)
    assert len(out) == 1 and 'done: "下载完成" appeared' in out[0] and "after a restart" not in out[0] and "告诉用户" in out[0]
    pc.restart()
    assert pc.run(30) == [] and "done" in pc.w.describe()  # 等到过的不再提醒，但还查得到
    assert pc.w.add({"words": ["别的"], **AREA})[0].id == 2  # 编号接着往下


def test_happened_while_closed(pc):
    pc.w.add({"words": ["下载完成"], **AREA})
    say(pc.s, "下载完成")
    pc.restart(60)
    assert "it may have happened earlier" in pc.run(5)[0]


def test_after_the_pc_restarts_waits_for_the_same_window(pc):
    pc.w.add({"words": ["下载完成"], **AREA})
    pc.restart(120, win(9, "explorer.exe", (0, 0, 1600, 1000)))
    assert pc.run(300) == [] and "waiting since GLANCE restarted" in pc.w.describe()  # 软件还没开：不当成关了
    say(pc.s, "下载完成", window=20)
    pc.s.list.insert(0, win(20, "chrome.exe", (100, 100, 700, 500), "News"))  # 别的网页
    assert pc.run(30) == []
    pc.s.list[0] = win(20, "chrome.exe", (100, 100, 900, 500), "Downloads")  # 大小不一样
    assert pc.run(30) == []
    pc.s.list[0] = win(20, "chrome.exe", (100, 100, 700, 500), "(3) Downloads")
    out = pc.run(5)
    assert len(out) == 1 and "at (300,220)" in out[0]


def test_two_windows_that_look_the_same_are_not_guessed(pc):
    pc.w.add({"words": ["完成"], **AREA})
    a, b = win(20, "chrome.exe", (110, 100, 710, 500), "Downloads"), win(21, "chrome.exe", (120, 100, 720, 500), "Downloads")
    say(pc.s, "完成", window=20)
    pc.restart(60, a, b)
    assert pc.run(30) == []
    pc.s.list.remove(b)
    assert len(pc.run(5)) == 1


def test_whole_app_after_the_pc_restarts(pc):
    pc.w.add({"words": ["完成"], "app": "chrome.exe"})
    pc.restart(60, win(9, "explorer.exe", (0, 0, 1600, 1000)))
    assert pc.run(100) == [] and "no window of chrome.exe is open" in pc.w.describe()
    pc.s.list.insert(0, win(20, "chrome.exe", (100, 100, 700, 500), "News"))
    pc.run(5)
    say(pc.s, "完成", window=20)
    assert len(pc.run(5)) == 1
    pc.w.add({"words": ["别的"], "app": "chrome.exe"})
    pc.restart()
    pc.run(5)
    pc.s.list.pop(0)
    assert "closed or hidden" in pc.run(30)[-1]  # 看到过以后再关，和平时一样


@pytest.mark.parametrize("area", [AREA, {"app": "chrome.exe"}])
def test_gone_after_restart_is_slow_and_careful(pc, area):
    pc.w.add({"words": ["下载中"], "gone": True, **area})
    pc.restart(60, win(20, "chrome.exe", (100, 100, 700, 500), "Downloads"))
    pc.s.texts = {20: []}  # 软件刚打开，字还没显示
    assert pc.run(30) == []
    say(pc.s, "下载中 50%", window=20)
    assert pc.run(100) == []
    say(pc.s, "好了", window=20)
    assert "was at (300,220)" in pc.run(5)[0]  # 再看到过：和平时一样

    pc.s.texts[20] = [("下载中 60%", 250, 240, 0.99)]
    pc.w.add({"words": ["下载中"], "gone": True, **area})
    pc.s.texts[20] = []
    pc.restart(60)
    out = pc.run(watch.BACK_S + 5)
    assert len(out) == 1 and "when it went away is not known" in out[0] and "does NOT say it went well" in out[0]


def test_time_while_closed_does_not_count_but_a_week_is_too_long(pc):
    pc.w.add({"words": ["完成"], "minutes": 10, **AREA})
    pc.run(300)
    pc.restart(8 * 3600)
    assert pc.run(280) == []
    assert "gave up: not seen in 10 min" in pc.run(90)[0]
    pc.w.add({"words": ["完成"], **AREA})
    pc.restart(8 * 86400)
    out = pc.run(1)
    assert len(out) == 1 and "GLANCE was closed for 8 days" in out[0]
    pc.restart()
    assert [i.id for i in pc.w.items] == [2]  # 8 天前结束的那件不留


def test_saved_regularly_so_a_power_cut_is_noticed(pc):
    pc.w.add({"words": ["完成"], **AREA})
    before = pc.saved()["saved"]
    pc.run(130)
    assert pc.saved()["saved"] - before >= 120
    pc.w.cancel(1)
    at = pc.saved()["saved"]
    pc.run(130)
    assert pc.saved()["saved"] == at  # 没有在盯的就不写


def test_only_what_is_needed_is_saved_and_masked(pc):
    pc.s.list[0]["title"] = "你的验证码：482913"
    say(pc.s, "屏幕上别的字", "下载中")
    pc.w.add({"words": ["完成"], "goal": "密码：hunter2abc", "app": "chrome.exe"})
    pc.w.add({"words": ["下载中"], "gone": True, **AREA})
    pc.w.add({"words": ["sk-abcdefghijklmnopqrstuv"], "app": "chrome.exe"})  # 要找的字本身是密钥：整件不存
    text = pc.file.read_text(encoding="utf-8")
    assert "482913" not in text and "hunter2abc" not in text and "sk-abc" not in text and "屏幕上别的字" not in text
    assert [w["id"] for w in pc.saved()["watches"]] == [1, 2]
    pc.restart()
    assert pc.run(5) == [] and len(pc.w.active()) == 2 and not pc.w.find(2).back  # 遮过的标题照样对得上
    mask.setup({"text_mode": "full"})
    pc.w.add({"words": ["sk-abcdefghijklmnopqrstuv"], "app": "chrome.exe"})
    assert "sk-abc" in pc.file.read_text(encoding="utf-8")  # 完整模式：什么都不遮


@pytest.mark.parametrize("text", ["", "{", "[]", '{"saved": 1, "next_id": 1, "watches": 3}'])
def test_broken_file_does_not_stop_glance(pc, text):
    pc.file.write_text(text, encoding="utf-8")
    pc.start()
    assert pc.w.items == [] and pc.w.add({"words": ["完成"], **AREA})[0]


def test_item_from_a_newer_version_is_dropped_alone(pc):
    pc.w.add({"words": ["a"], **AREA})
    pc.w.add({"words": ["b"], **AREA})
    data = pc.saved()
    data["watches"][0]["something_new"] = 1
    del data["watches"][0]["goal"]
    pc.file.write_text(json.dumps(data), encoding="utf-8")
    pc.start()
    assert [w.id for w in pc.w.items] == [2]


def test_disk_trouble_only_warns_and_is_retried(pc, monkeypatch):
    warned = []
    monkeypatch.setattr(pc.s, "log", SimpleNamespace(warning=lambda text, *a: warned.append(text % a)))

    def full(*a):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(watch.os, "replace", full)
        assert pc.w.add({"words": ["完成"], **AREA})[0]
        pc.run(5)
    assert len(warned) == 1 and "disk full" in warned[0] and not pc.file.exists()
    pc.run(2)
    assert len(pc.saved()["watches"]) == 1


# ---- 走真的本机接口 ----

def reopen(s, p, log_dir):
    p.shutdown()
    p = McpPlugin({}, log_dir, ocr_factory=lambda: s)
    p.setup(s)
    return p


def test_the_same_assistant_is_told_after_glance_restarts(live):  # noqa: F811
    s, p, log_dir = live
    sent, stop = [], threading.Event()
    threading.Thread(target=mcp.push_loop, args=(log_dir, sent.append, stop, 1.0, 0.1), daemon=True).start()
    tool(log_dir, "watch", words=["下载完成"], goal="告诉用户", **AREA)
    p = reopen(s, p, log_dir)
    try:
        assert "run it again" in tool(log_dir, "watches")
        assert until(lambda: mcp.CLIENT in p._got) and sent == []  # 很快就回来了：不用吓人
        say(s, "下载完成")
        assert until(lambda: sent) and "告诉用户" in sent[0]["params"]["content"]
        assert until(lambda: p.watcher.find(1).told)
        p = reopen(s, p, log_dir)
        time.sleep(0.5)
        assert len(sent) == 1  # 送到过的，再重启也不送第二遍
    finally:
        stop.set()
        p.shutdown()


def test_result_nobody_got_reaches_the_next_session(live, monkeypatch):  # noqa: F811
    s, p, log_dir = live
    with p.present("old", "claude-code"):
        p.start_watch({"words": ["下载完成"], **AREA}, "old")
        p.start_watch({"words": ["还没有"], **AREA}, "old")
    say(s, "下载完成")
    assert until(lambda: p.watcher.find(1).result)
    p = reopen(s, p, log_dir)
    try:
        def changes(client, name):
            with p.present(client, name):
                return json.loads(p.changes(-1, 0, client))

        assert changes("new", "claude-code")["changes"] == []  # 原来的助手可能马上回来，先等等
        monkeypatch.setattr(mcp, "ADOPT_S", 0.0)
        assert changes("other", "another-ai")["changes"] == []
        out = changes("new", "claude-code")
        assert [e["watch"] for e in out["changes"]] == [1] and out["watching"] == 1
        assert changes("third", "claude-code")["changes"] == []  # 只给一个
    finally:
        p.shutdown()


def test_watch_wait_command_survives_a_restart(live, capsys, monkeypatch):  # noqa: F811
    s, p, log_dir = live
    p.start_watch({"words": ["下载完成"], **AREA}, "c")
    t = threading.Thread(target=mcp.wait_main, args=(["1", "--log-dir", str(log_dir)],), daemon=True)
    monkeypatch.setattr(sys.stdout, "reconfigure", lambda **k: None, raising=False)
    t.start()
    time.sleep(0.3)
    p = reopen(s, p, log_dir)
    try:
        say(s, "下载完成")
        t.join(10)
        assert not t.is_alive() and "watch 1 done" in capsys.readouterr().out
        assert p.watcher.find(1).told
    finally:
        p.shutdown()
