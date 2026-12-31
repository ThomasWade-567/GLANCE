"""日志自动清理和「清空记录」的测试。文件全是编造的，放在临时文件夹里。

运行：python -m tests.test_logstore
"""

import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from glance import builtin_plugins, gui, logstore, selection
from glance.logstore import Settings
from glance.memory import DB_FILE, MemoryPlugin
from glance.selection import Selection

DAY = 86400.0
NOW = datetime(2026, 12, 26, 12, 0).timestamp()


def put(folder, name, days_old=0.0, size=10, now=NOW):
    p = folder / name
    p.write_bytes(b"x" * size)
    os.utime(p, (now - days_old * DAY,) * 2)
    return p


def names(folder):
    return sorted(p.name for p in folder.iterdir())


def test_nothing_is_deleted_unless_days_is_set(tmp_path):
    put(tmp_path, "glance-20200101-000000.log", 2000, 3 * 2**20)
    for config in ({}, {"logs": {}}, {"logs": {"days": 0, "max_mb": 1}}, {"logs": {"max_mb": 1}}):
        assert logstore.clean(tmp_path, logstore.settings(config), NOW) == 0
    assert len(names(tmp_path)) == 1


def test_only_old_logs_of_its_own_are_deleted(tmp_path):
    for name in ("glance-20260901-090000.log", "glance-20260901-090000.jsonl", "perf-20260901-090000.jsonl", "glance-20260902-090000.log.deleting"):
        put(tmp_path, name, 100)
    kept = [put(tmp_path, n, 100).name for n in ("events.jsonl", "glance-notes.log", "memory.db", "model-usage.jsonl", "glance-mcp.json", "my.txt")]
    kept.append(put(tmp_path, "glance-20261220-090000.log", 6).name)
    busy = put(tmp_path, "glance-20260903-090000.log", 100)  # 开着很久没写过东西
    assert logstore.clean(tmp_path, Settings(90), NOW, keep=[busy]) == 4
    assert names(tmp_path) == sorted([*kept, busy.name])


def test_too_big_deletes_the_oldest_first(tmp_path):
    for day in (1, 2, 3, 4):
        put(tmp_path, f"glance-2026122{day}-090000.log", 26 - 20 - day, 2**20)
    logstore.clean(tmp_path, Settings(90, 2.5), NOW)
    assert names(tmp_path) == ["glance-20261223-090000.log", "glance-20261224-090000.log"]
    logstore.clean(tmp_path, Settings(90, 1), NOW, keep=[tmp_path / "glance-20261223-090000.log"])
    assert names(tmp_path) == ["glance-20261223-090000.log"]


def test_content_is_overwritten_before_deleting(tmp_path):
    p = put(tmp_path, "glance-20260901-090000.log")
    p.write_bytes(b"password 1234" * 100000)
    other = tmp_path / "same-disk-space"
    os.link(p, other)  # 另一个名字指着同一块内容，删掉以后还能看到它变成了什么
    assert logstore.erase(p) and names(tmp_path) == ["same-disk-space"]
    assert set(other.read_bytes()) == {0} and other.stat().st_size == 1300000


def test_bad_settings():
    for bad in ({"logs": 5}, {"logs": {"days": -1}}, {"logs": {"days": "30"}}, {"logs": {"days": True}}, {"logs": {"days": 3, "max_mb": 0}}):
        with pytest.raises(ValueError):
            logstore.settings(bad)


def test_only_a_new_install_gets_a_limit(tmp_path):
    logs, path = tmp_path / "logs", tmp_path / "c.json"
    for before, old_log, limited in (({}, False, True), ({"text_mode": "full"}, False, True), ({"mode": "deny"}, False, False),
                                     ({}, True, False), ({"logs": {"days": 7}}, False, False)):
        logs.mkdir(exist_ok=True)
        if old_log:
            put(logs, "glance-20200101-000000.log")
        after = {**before, "mode": "deny"}
        logstore.first_setup(before, after, logs)
        assert (after.get("logs") == {"days": 90}) == limited, before
        for p in logs.iterdir():
            p.unlink()
    path.write_text('{"mode": "deny", "apps": []}', encoding="utf-8")  # 黑窗口的老用户重新选一次软件
    selection.save(Selection("deny", ["a.exe"]), path)
    assert "logs" not in json.loads(path.read_text(encoding="utf-8"))


def test_long_run_gets_a_new_file_each_day(tmp_path, monkeypatch):
    clock = SimpleNamespace(now=datetime(2026, 12, 25, 23, 59))

    class Clock(datetime):
        @classmethod
        def now(cls):
            return clock.now

    monkeypatch.setattr(builtin_plugins, "datetime", Clock)
    screens = [{"screen": 1, "left": 0, "top": 0, "width": 100, "height": 100, "scale": None}]
    for daily, files in ((True, 2), (False, 1)):
        folder = tmp_path / str(daily)
        clock.now = datetime(2026, 12, 25, 23, 59)
        log = builtin_plugins.LogFile({}, folder, clock.now, daily)
        log.setup(None)
        log.on_event({"type": "lifecycle", "state": "start", "screens": screens})
        for words in ("before", "after"):
            log.on_event({"type": "motion", "ts": NOW, "text": words})
            clock.now += timedelta(minutes=2)
        log.shutdown()
        texts = [p.read_text(encoding="utf-8").splitlines() for p in sorted(folder.iterdir())]
        assert len(texts) == files and "before" in texts[0][1] and "after" in texts[-1][-1]
        assert texts[-1][0] == texts[0][0]  # 新文件开头也有屏幕信息
    named = builtin_plugins.LogFile({"path": "my.log"}, tmp_path, clock.now, True)
    assert named._day is None


def test_clear_removes_logs_and_memory_and_says_what_is_left(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    for name in ("glance-20261201-090000.log", "perf-20261201-090000.jsonl", "events.jsonl", "memory.db", "memory.db-journal",
                 "memory.db-wal.deleting", "watches.json", "model-usage.jsonl", "old-name.log"):
        put(logs, name)
    out = put(tmp_path, "elsewhere.jsonl")
    config = {"plugins": [{"name": "builtin:logfile", "options": {"path": p}} for p in ("events.jsonl", str(out), "model-usage.jsonl", "none.log")]}
    seen = logstore.survey(config, logs)
    assert (seen["logs"], seen["log_bytes"], seen["memory"], seen["memory_bytes"]) == (3, 30, True, 30)
    assert seen["watches"]
    assert seen["others"] == ["old-name.log"] and seen["outside"] == [str(out)]
    assert logstore.clear(config, logs) == {"logs": 3, "memory": True, "watches": True, "failed": []}
    assert names(logs) == ["model-usage.jsonl", "old-name.log"] and out.exists()
    assert logstore.clear({}, tmp_path / "nothing here") == {"logs": 0, "memory": False, "watches": False, "failed": []}


def test_a_file_in_use_is_left_alone_and_reported(tmp_path, monkeypatch):
    put(tmp_path, "memory.db")
    put(tmp_path, "glance-20261201-090000.log")
    real = os.replace

    def busy(a, b):  # Windows 上别的程序正开着它时就是这样
        if a.name == "memory.db":
            raise PermissionError("in use")
        real(a, b)

    monkeypatch.setattr(os, "replace", busy)
    assert logstore.clear({}, tmp_path) == {"logs": 1, "memory": False, "watches": False, "failed": ["memory.db"]}
    assert (tmp_path / "memory.db").read_bytes() == b"x" * 10


# 假的「看屏幕的进程」：一直开着日志和长期记忆，退出时还会再写一次
CHILD = r'''
import logging, sys, time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from glance.builtin_plugins import LogFile
from glance.gui import child_sink, stop_when_closed
from glance.memory import MemoryPlugin
gone = stop_when_closed()
folder = Path(sys.argv[1])
log = LogFile({}, folder, datetime.now())
log.setup(None)
memory = MemoryPlugin({}, folder, keeps=lambda: lambda app: True)
memory.setup(SimpleNamespace(bus=None, now=time.time, log=logging.getLogger("x")))
def publish(e):
    log.on_event(e)
    memory.on_event(e)
send = child_sink(publish)
send({"type": "lifecycle", "state": "start", "ts": time.time(), "screens": []})
send({"type": "model", "trigger": "t", "app": "a.exe", "text": sys.argv[2], "ts": time.time()})
gone.wait(20)
memory.shutdown()
log.shutdown()
'''


def test_clear_while_watching(tmp_path, monkeypatch):
    """清空时进程还开着文件、内存里还攒着没写的：先停，再删，再接着看。"""
    logs, config = tmp_path / "logs", tmp_path / "c.json"
    monkeypatch.setattr(gui, "LOG_DIR", logs)
    config.write_text('{"mode": "deny"}', encoding="utf-8")
    e = gui.Engine([sys.executable, "-c", CHILD, str(logs), "madeupsecret"], settle_s=0.1)
    api = gui.Api(e, config)

    def until(ok):
        end = time.monotonic() + 15
        while time.monotonic() < end and not ok():
            time.sleep(0.02)
        return ok()

    try:
        e.start()
        assert until(lambda: e.recent.lines) and api.storage()["memory"]
        first = e._proc.pid
        e.command = [*e.command[:-1], "newthing"]
        out = api.clear_records()
        assert out["cleared"] == {"logs": 1, "memory": True, "watches": False, "failed": []}
        assert until(lambda: e.status == gui.ON and e.recent.lines) and e._proc.pid != first  # 又接着看了
        assert "madeupsecret" not in str(e.recent.lines)
        e.stop()
        assert until(lambda: e.status == gui.OFF)
        everything = b"".join(p.read_bytes() for p in logs.iterdir())
        assert b"newthing" in everything and b"madeupsecret" not in everything
        db = sqlite3.connect(logs / DB_FILE)
        rows = db.execute("SELECT text FROM seen").fetchall()
        db.close()  # 不关的话 Windows 不让删
        assert rows == [("newthing",)]
        assert api.clear_records()["cleared"]["memory"] and not e._want  # 暂停时清空，清完仍然暂停
        assert names(logs) == [] and e.status == gui.OFF
    finally:
        e.close()
    with pytest.raises(RuntimeError):
        api.clear_records()


def test_days_setting_warns_first(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "LOG_DIR", tmp_path)
    config = tmp_path / "c.json"
    config.write_text('{"mode": "deny", "logs": {"max_mb": 500}}', encoding="utf-8")
    put(tmp_path, "glance-20200101-000000.log", 40, now=time.time())
    e = gui.Engine([sys.executable, "-c", ""])
    api = gui.Api(e, config)
    try:
        assert api.state()["settings"]["log_days"] == 0
        assert api.storage(30)["old"] == 1 and api.storage(90)["old"] == 0 and api.storage(0)["old"] == 0
        assert api.set_option("log_days", 30)["settings"]["log_days"] == 30
        assert json.loads(config.read_text(encoding="utf-8"))["logs"] == {"max_mb": 500, "days": 30}
        with pytest.raises(ValueError):
            api.set_option("log_days", 1)
    finally:
        e.close()


def test_background_cleaning_starts_right_away(tmp_path):
    old = put(tmp_path, "glance-20200101-000000.log", now=NOW - 5000 * DAY)
    busy = put(tmp_path, "glance-20200102-000000.log", now=NOW - 5000 * DAY)
    logstore.clean_in_background(tmp_path, Settings(0), lambda: [])
    time.sleep(0.2)
    assert old.exists()
    logstore.clean_in_background(tmp_path, Settings(7), lambda: [busy])
    end = time.monotonic() + 5
    while names(tmp_path) != [busy.name] and time.monotonic() < end:  # 先改名再删，中间那一刻 old 已经不在了
        time.sleep(0.02)
    assert names(tmp_path) == [busy.name]


def test_memory_can_start_again_after_clearing(tmp_path):
    for _ in range(2):
        p = MemoryPlugin({}, tmp_path, keeps=lambda: lambda app: True)
        p.setup(SimpleNamespace(bus=None, now=lambda: NOW, log=logging.getLogger("x")))
        assert "memory is still empty" in p.search()
        p.on_event({"type": "rule", "text": "hello", "ts": NOW})
        p.shutdown()
        assert logstore.clear({}, tmp_path)["memory"] and names(tmp_path) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
