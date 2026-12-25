"""长期记忆（builtin:memory）和 search_history 的测试。真的写 SQLite 文件，不需要屏幕。

运行：python -m tests.test_memory
"""

import logging
import sqlite3
from datetime import datetime
from types import SimpleNamespace

import pytest

from glance import mask as mask_module
from glance import memory
from glance.events import Emitter, FocusEvent, TextEvent, UiaEvent
from glance.mask import HIDDEN
from glance.mcp import McpPlugin
from glance.memory import MemoryPlugin

NOON = datetime(2026, 12, 22, 12, 0).timestamp()
HOUR = 3600.0


@pytest.fixture
def make(tmp_path):
    """建一个插件；事件经过真的 Emitter（会遮验证码）。"""
    mask_module._known.clear()
    made = []

    def build(options=None, keeps=lambda app: True, live=True, now=NOON):
        p = MemoryPlugin(options or {}, tmp_path, keeps=lambda: keeps)
        clock = SimpleNamespace(now=now)
        p.setup(SimpleNamespace(bus=SimpleNamespace(live=live), now=lambda: clock.now, log=logging.getLogger("glance.test")))
        p.clock, p.emit = clock, Emitter(p.on_event)
        made.append(p)
        return p

    yield build
    for p in made:
        p.shutdown()
    mask_module._known.clear()


def text(words, ts, app="chrome.exe", **more):
    return TextEvent(text=words, ts=ts, screen=1, bbox=[0, 0, 10, 10], region="center", app=app, **more)


def focus(app, title, ts):
    return FocusEvent(app=app, title=title, ts=ts, screen=1)


def results(out):
    return out.split("\n")[1:]


def test_find_this_mornings_error(make):
    p = make()
    p.emit(focus("code.exe", "main.py - app", NOON - 3 * HOUR))
    p.emit(text("ModuleNotFoundError: No module named 'foo'", NOON - 3 * HOUR + 5, "code.exe", confidence=0.7))
    p.emit(text("天气不错", NOON - 2 * HOUR))
    p.flush()
    out = p.search(["报错", "error"], since="08:00", until="11:00")
    assert "1 found" in out and "now 2026-12-22 12:00" in out
    (line,) = results(out)
    assert line == "[2026-12-22 09:00:05] text code.exe \"main.py - app\": ModuleNotFoundError: No module named 'foo' (ocr 70%)"


def test_filters(make):
    p = make()
    p.emit(focus("chrome.exe", "GitHub", NOON - HOUR))
    p.emit(text("a page", NOON - HOUR + 1))
    p.emit(text("a note", NOON - 30 * HOUR, "notepad.exe"))
    p.flush()
    assert len(results(p.search())) == 3
    assert results(p.search(types=["focus"])) == ["[2026-12-22 11:00:00] focus chrome.exe: GitHub"]
    assert "a note" in p.search(app="Notepad.exe") and "a page" not in p.search(app="Notepad.exe")
    assert "a note" in p.search(until="2026-12-21") and "a page" not in p.search(until="2026-12-21")
    assert "2 found" in p.search(since="2026-12-22")
    assert "3 found, showing the 1 most recent" in p.search(limit=1) and "a page" in p.search(limit=1)
    with pytest.raises(ValueError):
        p.search(since="this morning")


def test_spaces_case_and_wildcards(make):
    p = make()
    p.emit(text("NPM ERR! 100% done", NOON))
    p.emit(text("连接 超时", NOON))
    p.flush()
    assert "NPM" in p.search(["npmerr"]) and "NPM" in p.search("npm err!") and "NPM" in p.search(["100%"])
    assert "超时" in p.search(["连接超时"])
    assert "0 found" in p.search(["n_m"]) and "0 found" in p.search(["1%done"])


def test_same_text_is_one_entry(make):
    p = make()
    for minutes in (0, 5, 12, 40):  # 前三次隔得近，最后一次隔了 28 分钟
        p.emit(text("Build failed", NOON + minutes * 60))
        p.flush()
    p.clock.now = NOON + HOUR
    lines = results(p.search(["build"]))
    assert len(lines) == 2 and "12:00:00 to 12:12:00, seen 3 times" in lines[0], lines


def test_typing_keeps_the_last(make):
    p = make()
    for i, words in enumerate(("我", "我想", "我想吃饭")):
        p.emit(UiaEvent(app="notepad.exe", role="edit", name="", value=words, bbox=[0, 0, 9, 9], screen=1, region="top", ts=NOON + i))
    p.emit(UiaEvent(app="notepad.exe", role="button", name="保存", bbox=[0, 0, 9, 9], screen=1, region="top", ts=NOON))
    p.flush()
    (line,) = results(p.search())
    assert line.endswith("我想吃饭 (uia)")


def test_codes_are_masked(make, tmp_path):
    p = make()
    p.emit(text("482913", NOON))  # 第一次只读到数字
    p.emit(text("您的验证码是 482913", NOON + 1))
    p.flush()
    stored = sqlite3.connect(tmp_path / memory.DB_FILE).execute("SELECT text FROM seen").fetchall()
    assert stored and not any("482913" in t for (t,) in stored), stored
    # 规则变好以前存下的：搜出来再遮，也不能靠搜数字来猜
    with p._db:
        p._db.execute("INSERT INTO seen VALUES (99, ?, ?, 1, 'text', 'a.exe', '密码: hunter22', '密码: hunter22', '')", (NOON, NOON))
    out = p.search(["密码"])
    assert HIDDEN in out and "hunter22" not in out
    assert "0 found" in p.search(["hunter22"])


def test_hidden_apps_are_left_out(make):
    p = make()
    p.emit(text("secret talk", NOON, "chat.exe"))
    p.emit(text("other talk", NOON, "a.exe"))
    p.flush()
    p.keeps = lambda: lambda app: app != "chat.exe"  # 后来才屏蔽
    out = p.search(["talk"])
    assert "1 found" in out and "secret" not in out


def test_closed_window_title_is_not_kept_under_another_app(make):
    p = make()
    p.emit(FocusEvent(app="b.exe", title=None, closed="chat.exe — secret talk", ts=NOON, screen=1))
    p.flush()
    assert results(p.search()) == ["[2026-12-22 12:00:00] focus b.exe: b.exe"]


def test_hidden_apps_are_not_stored(make):
    p = make(keeps=lambda app: app != "chat.exe")
    p.emit(FocusEvent(app="chat.exe", title=None, ts=NOON, screen=1))
    p.flush()
    assert p._db.execute("SELECT COUNT(*) FROM seen").fetchone() == (0,)


def test_old_and_too_big_are_deleted(make, tmp_path):
    p = make({"days": 2, "max_mb": 0.2})
    p.emit(text("three days ago", NOON - 72 * HOUR))
    p.emit(text("yesterday", NOON - 24 * HOUR))
    p.flush()
    p.clean()
    assert "yesterday" in p.search() and "three" not in p.search()
    for i in range(3000):
        p.emit(text(f"line {i} " + "x" * 200, NOON - 3000 + i))
    p.flush()
    p.clean()
    assert p.path.stat().st_size < 0.25 * 1024 * 1024
    assert "0 found" in p.search(["yesterday"]) and "1 found" in p.search(["line 2999"])
    p.emit(text("line 2999 " + "x" * 200, NOON))  # 清理以后还能接着写
    p.flush()
    assert "line 2999" in p.search()


def test_survives_restart(make):
    p = make()
    p.emit(text("before restart", NOON))
    p.shutdown()  # 没等到定时写，退出时也要写进去
    assert "before restart" in make().search()


def test_replay_is_not_remembered(make, tmp_path):
    p = make(live=False)
    p.emit(text("old recording", NOON))
    p.shutdown()
    assert not (tmp_path / memory.DB_FILE).exists()


def test_bad_options(tmp_path):
    for bad in ({"days": 0}, {"max_mb": "big"}, {"days": True}):
        with pytest.raises(ValueError):
            MemoryPlugin(bad, tmp_path)


def test_mcp_tool(make, tmp_path):
    p = make()
    p.emit(text("Error 0x80070005", NOON))
    p.flush()
    mcp = McpPlugin({}, tmp_path, start_server=False, memory=lambda: p)
    assert "0x80070005" in mcp.call("search_history", {"words": ["error"], "since": "09:00"})
    off = McpPlugin({}, tmp_path, start_server=False)
    assert "memory is off" in off.call("search_history", {"words": ["error"]})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
