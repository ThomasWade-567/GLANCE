"""长期记忆（builtin:memory）和 search_history 的测试。真的写 SQLite 文件，不需要屏幕。

运行：python -m tests.test_memory
"""

import logging
import random
import sqlite3
from datetime import datetime
from types import SimpleNamespace

import pytest

from glance import mask as mask_module
from glance import memory
from glance.events import Emitter, FocusEvent, TextEvent, UiaEvent
from glance.fuzzy import Word, quick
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


def test_misread_characters_are_found(make):
    p = make()
    p.emit(text("系统已更新完成", NOON - 3))
    p.emit(text("系统己更新完成", NOON - 2))
    p.emit(text("ERR0R in rn0dule", NOON - 1))
    p.emit(text("显卡驱功程序安装失败", NOON))
    p.flush()
    out = results(p.search(["已更新"]))
    assert [line[:2] for line in out] == ["[2", "~ "], out  # 认对的在前面算找到，认错的标上 ~
    assert "1 only similar" in p.search(["error"]) and "ERR0R" in p.search(["error"])
    assert "驱功" in p.search(["显卡驱动程序"])
    assert "0 found" in p.search(["驱动"]), "两个字的词错一个就不算"


def test_numbers_must_match(make):
    p = make()
    p.emit(text("Error 0x80070005", NOON))
    p.flush()
    assert "0 found" in p.search(["0x80070057"]) and "1 found" in p.search(["Ox80070005"])


def test_wrong_characters_only_when_little_is_found(make):
    p = make()
    p.emit(text("下载完戌了", NOON - 100))
    p.emit(text("下载完全部", NOON - 99))
    p.flush()
    assert "2 found" in p.search(["下载完成"])
    for i in range(memory.CLOSE_BELOW):
        p.emit(text(f"下载完成 第{'一' * (i + 1)}个", NOON + i))
    p.flush()
    out = p.search(["下载完成"])
    assert "戌" not in out and "全部" not in out and "10 found" in out


def test_common_words_stop_early_but_rare_ones_go_on(make, monkeypatch):
    monkeypatch.setattr(memory, "HITS_MAX", 30)
    p = make()
    p.emit(text("罕见的词", NOON - HOUR))
    for i in range(60):
        p.emit(text(f"第{i}次 保存", NOON + i))
    p.flush()
    out = p.search(["保存", "罕见"], limit=10)
    assert "31+ found" in out and "保存 30+, 罕见 1" in out and "第59次" in out


def test_similar_ones_are_not_pushed_out(make):
    p = make()
    p.emit(text("己经保存", NOON - HOUR))
    for i in range(20):
        p.emit(text(f"第{i}次 已经保存", NOON + i))
    p.flush()
    out = p.search(["已经保存"], limit=6)
    assert "己经保存" in out and len(results(out)) == 6 and "21 found (1 only similar" in out


def test_same_line_from_uia_and_ocr_is_one(make):
    p = make()
    p.emit(focus("a.exe", "Doc", NOON - 1))
    p.emit(text("保存 失败", NOON, "a.exe"))
    p.emit(UiaEvent(app="a.exe", role="text", name="保存失败", bbox=[0, 0, 9, 9], screen=1, region="top", ts=NOON + 1))
    p.flush()
    out = p.search(["保存"])
    assert "1 found" in out and len(results(out)) == 1 and "保存失败 (uia)" in out


def test_page_gives_the_rest_of_the_page(make):
    p = make()
    day = NOON - 24 * HOUR
    p.emit(focus("chrome.exe", "显卡选购指南 - Chrome", day))
    for i, words in enumerate(("预算两千元", "首选八吉显存", "电源要留余量")):
        p.emit(text(words, day + 1 + i))
    p.emit(focus("chrome.exe", "(1) 显卡选购指南 - Chrome", day + 10))
    p.emit(text("别买矿卡", day + 11))
    p.emit(focus("chrome.exe", "天气 - Chrome", day + 20))
    p.emit(text("明天有雨", day + 21))
    p.flush()
    for words in (["显卡"], ["显存"]):  # 标题对上、正文对上都行
        out = p.search(words, since="yesterday", until="yesterday", page=True)
        assert out.count("--- page") == 1 and "预算两千元\n首选八吉显存\n电源要留余量\n别买矿卡" in out and "明天有雨" not in out, out
    assert "--- page" not in p.search(["显卡"])
    p.keeps = lambda: lambda app: app != "chrome.exe"
    assert "--- page" not in p.search(["显卡"], page=True)


def test_long_page_is_cut_around_the_hit(make):
    p = make()
    p.emit(focus("a.exe", "Book", NOON - 1))
    for i in range(200):
        p.emit(text(f"line {i:03} " + "abcdefgh " * 5, NOON + i, "a.exe"))
    p.flush()
    p.clock.now = NOON + HOUR
    out = p.search(["line 150"], page=True)
    page = out.split("--- page")[1]
    assert "line 149" in page and "line 160" in page and "line 010" not in page and len(page) < memory.PAGE_CHARS + 300
    rest = p.search(app="a.exe", since="12:00", until="12:00", types=["text"], page=True)  # 缩小时间能看别的部分
    assert "line 010" in rest and "line 070" not in rest


def test_text_is_filed_under_the_title_it_belongs_to(make):
    """换页：新标题比字晚一秒多才报；识别慢时，上一页的字又会比新标题晚到。"""
    p = make()
    p.emit(focus("a.exe", "Page A", NOON - 20))
    p.emit(text("words of A", NOON - 19, "a.exe"))
    p.emit(text("words of B", NOON - 10, "a.exe"))
    p.clock.now = NOON - 9.5
    p.flush(memory.HOLD_S)  # 正好在标题报出来之前写硬盘
    p.emit(FocusEvent(app="a.exe", title="Page B", ts=NOON - 8.9, screen=1, retitled=True))
    p.emit(text("late words of A", NOON - 12, "a.exe"))
    p.emit(focus("b.exe", "Other", NOON - 5))
    p.emit(text("late words of B", NOON - 6, "a.exe"))
    p.emit(text("A in the background", NOON - 4, "a.exe"))
    p.clock.now = NOON
    p.flush(memory.HOLD_S)
    titles = dict(p._db.execute("SELECT text, title FROM seen WHERE kind = 'text'"))
    assert titles == {"words of A": "Page A", "late words of A": "Page A", "words of B": "Page B", "late words of B": "Page B",
                      "A in the background": ""}


def test_retitle_right_after_a_switch(make):
    p = make()
    p.emit(focus("b.exe", "Other", NOON - 10))
    p.emit(text("before", NOON - 5.5, "b.exe"))
    p.emit(focus("a.exe", "New tab", NOON - 5))
    p.emit(text("page", NOON - 4.8, "a.exe"))
    p.emit(FocusEvent(app="a.exe", title="Page", ts=NOON - 3.9, screen=1, retitled=True))
    p.flush()
    assert dict(p._db.execute("SELECT text, title FROM seen WHERE kind = 'text'")) == {"before": "Other", "page": "Page"}


def test_retitle_delay_matches_the_pipeline():
    from glance import pipeline
    assert pipeline.TITLE_SETTLE + pipeline.WINDOW_REFRESH <= memory.RETITLE_S < memory.HOLD_S


def test_page_is_masked(make):
    p = make()
    p.emit(focus("a.exe", "Notes", NOON - 1))
    p.emit(text("my notes", NOON, "a.exe"))
    p.flush()
    with p._db:
        p._db.execute("INSERT INTO seen VALUES (99, ?, ?, 1, 'text', 'a.exe', 'Notes', '密码: hunter22', '')", (NOON, NOON))
    out = p.search(["my notes"], page=True)
    assert HIDDEN in out and "hunter22" not in out


def test_times_in_words():
    t = memory.parse_time
    day = NOON - 12 * HOUR
    assert t("yesterday", NOON) == day - 24 * HOUR and t("yesterday", NOON, end=True) == day
    assert t("Yesterday 9:30", NOON) == day - 14.5 * HOUR and t("昨天 14:00", NOON) == day - 10 * HOUR
    assert t("3 days ago", NOON) == day - 72 * HOUR and t("2 hours ago", NOON) == NOON - 2 * HOUR
    for bad in ("yesterday morning", "999999999999 days ago"):
        with pytest.raises(ValueError):
            t(bad, NOON)


def test_word_errors_against_plain_edit_distance():
    """位并行的算法和最直白的写法比：随机的词和句子，结果一样。"""
    def least(word, line):
        row = [0] * (len(line) + 1)
        for i, a in enumerate(word, 1):
            new = [i]
            for j, b in enumerate(line, 1):
                new.append(min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (a != b)))
            row = new
        return min(row)

    rng = random.Random(1)
    for _ in range(3000):
        word = "".join(rng.choices("abcd", k=rng.choice((6, 7, 12, 13))))
        line = "".join(rng.choices("abcd", k=rng.randint(0, 25)))
        w = Word(word.replace("b", "e"))  # b 有长得像的，换成没有的
        line = line.replace("b", "e")
        found = w.find(line)[0]
        assert (found > 0) == (least(w.word, line) <= w.errors), (w.word, line)
        assert not found or quick([w]).search(line), (w.word, line)


def test_mcp_tool(make, tmp_path):
    p = make()
    p.emit(text("Error 0x80070005", NOON))
    p.flush()
    mcp = McpPlugin({}, tmp_path, start_server=False, memory=lambda: p)
    assert "0x80070005" in mcp.call("search_history", {"words": ["error"], "since": "09:00"})
    assert "--- page" in mcp.call("search_history", {"words": ["error"], "page": True})
    off = McpPlugin({}, tmp_path, start_server=False)
    assert "memory is off" in off.call("search_history", {"words": ["error"]})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
