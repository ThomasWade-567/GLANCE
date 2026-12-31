"""盯数字到线（watch 的 number）的测试：假的窗口和 OCR，不需要屏幕。

运行：python -m pytest tests/test_watch_number.py
"""

import pytest

from glance import mask
from glance.layout import Line
from glance.watch import Watcher
from glance.watch_number import convert, find, limit
from tests.test_watch import AREA, make, say, win  # noqa: F401  make 是 fixture

HP = {"number": "< 20", "words": ["HP"], "goal": "提醒吃药", "app": "chrome.exe"}


def line(text, left=0, top=0, width=None, score=0.99):
    return Line(text, left, top, left + (width or 10 * len(text)), top + 20, score=score)


def shown(lines, *words):
    return [n.shown for n in find(lines, list(words))]


def test_limit():
    assert limit("< 20") == ("<", 20) and limit(">=1,000.5%") == (">=", 1000.5) and limit("≤ -3") == ("<=", -3)
    for bad in ("20", "below 20", "< 20 or > 80", "<", "= 3"):
        with pytest.raises(ValueError):
            limit(bad)


def test_numbers_in_a_line():
    assert shown([line("45/100")]) == ["45"] and shown([line("¥1,234.5")]) == ["1234.5"] and shown([line("-5°C")]) == ["-5"]
    assert shown([line("12:34 2026/12/29")]) == [] and shown([line("10-20")]) == ["10", "20"]
    assert shown([line("粉丝 1.2万")]) == ["1.2万"] and shown([line("3 GB")]) == ["3gb"] and shown([line("45 items")]) == ["45"]


def test_the_number_next_to_the_words():
    assert shown([line("HP 45/100 MP 60")], "mp") == ["60"] and shown([line("HP45")], "HP") == ["45"]
    assert shown([line("120 km/h")], "km/h") == ["120"] and shown([line("SHP 45")], "HP") == []
    row = [line("温度"), line("61°C", left=400), line("湿度", top=30), line("48", left=400, top=30)]
    assert shown(row, "温度") == ["61"] and shown(row, "湿度") == ["48"]
    assert shown([line("CPU"), line("48", top=25), line("99", top=200)], "CPU") == ["48"]
    assert shown([line("CPU"), line("48", top=100)], "CPU") == []


def test_codes_are_left_alone(monkeypatch):
    assert shown([line("482913")]) == [] and shown([line("粉丝 482913")], "粉丝") == ["482913"]
    assert shown([line("验证码 " + mask.HIDDEN)], "验证码") == []
    monkeypatch.setattr(mask, "_masking", False)
    assert shown([line("482913")]) == ["482913"]


def test_convert():
    assert convert(900, "mb", "gb") == 0.9 and convert(1.2, "万", "") == 12000 and convert(3, "", "") == 3
    assert convert(900, "mb", "km") is None and convert(3, "", "gb") is None


def test_alerts_once_after_two_looks(make):
    s, w, run = make
    say(s, "HP 57")
    item, text = w.add(HP, "c")
    assert "It" not in text and 'the number next to "HP" in chrome.exe is < 20' in text and "The number is 57 now" in text
    run(3)
    reads = s.reads
    assert run(30) == [] and s.reads == reads  # 画面没变：不重新认字
    say(s, "HP 24")
    assert run(3) == [] and "it is 24 now" in w.describe()
    say(s, "HP 18")
    assert run(1) == []
    out = run(5)
    assert len(out) == 1 and "is < 20: 18 (was 24)" in out[0] and out[0].endswith("goal: 提醒吃药")
    assert len(run(20)) == 1


def test_a_short_dip_and_low_confidence_do_not_fire(make):
    s, w, run = make
    say(s, "HP 57")
    w.add(HP)
    say(s, "HP 18")
    run(1)
    say(s, "HP 58")
    assert run(10) == []
    say(s, "HP 17", score=0.7)
    assert run(10) == [] and "low confidence" in w.describe()


def test_misreads_do_not_fire(make):
    s, w, run = make
    say(s, "HP 120")
    w.add(HP)
    run(3)
    say(s, "HP 121")
    s.misread = {"HP 121": "HP 12"}  # 漏了一位，下一次又读对了
    run(2)
    s.misread = {}
    assert run(10) == []
    say(s, "HP 19.5")
    w.add({**HP, "number": "> 100", "again": True})
    s.misread = {"HP 19.5": "HP 195"}
    assert not [x for x in run(10) if "> 100" in x]


def test_lost_digits_need_a_third_look_but_real_drops_are_told(make):
    s, w, run = make
    say(s, "HP 100")
    w.add(HP)
    run(3)
    say(s, "HP 10")
    assert run(3) == []
    assert "read 3 times" in run(5)[0]


def test_already_past_and_again(make):
    s, w, run = make
    say(s, "HP 12")
    item, text = w.add(HP)
    assert item is None and "ALREADY < 20: it is 12" in text
    item, text = w.add({**HP, "again": True})
    assert "waiting for it to go back" in text
    say(s, "HP 11")
    assert run(10) == []
    say(s, "HP 80")
    assert run(10) == []
    say(s, "HP 13")
    assert len(run(10)) == 1


def test_which_number(make):
    s, w, run = make
    say(s, "HP 57", "HP 80", "MP 30")
    assert "2 numbers" in w.add(HP)[1] and "57 at" in w.add(HP)[1]
    assert "no number found" in w.add({**HP, "words": ["XP"]})[1]
    item, text = w.add({"number": "< 20", "goal": "", "x": 300, "y": 280, "width": 120, "height": 30})
    assert item is not None and "The number is 30 now" in text
    say(s, "HP 10", "HP 9", "MP 25")
    assert run(10) == []
    say(s, "HP 10", "HP 9", "MP 5")
    assert len(run(10)) == 1
    for bad in ({"number": "< 20", "app": "chrome.exe"}, {**HP, "gone": True}, {**HP, "number": "low"}):
        with pytest.raises(ValueError):
            w.add(bad)


def test_covered_moved_resized_and_replaced(make):
    s, w, run = make
    say(s, "HP 57")
    w.add(HP)
    run(2)
    s.list.insert(0, win(2, "chat.exe", (240, 200, 262, 240), "chat"))  # 盖住一点：剩下的可能只是半个数
    s.misread = {"HP 57": "HP 7"}
    say(s, "HP 57", "x")
    assert run(10) == []
    s.misread = {}
    s.list.pop(0)
    s.texts[1] = [("HP 56", 500, 400, 0.99)]  # 在窗口里挪了地方
    run(10)
    assert "it is 56 now" in w.describe()
    s.list[0]["rect"] = (100, 100, 900, 500)
    s.texts[1] = [("HP 55", 700, 300, 0.99)]
    run(30)
    assert "it is 55 now" in w.describe()
    s.texts[1] = [("HP 5", 700, 300, 0.99)]
    assert "at (" in run(10)[0]


def test_covered_while_checking_is_checked_again(make):
    s, w, run = make
    say(s, "HP 57")
    w.add(HP)
    run(2)
    say(s, "HP 18")
    run(1)
    s.list.insert(0, win(2, "chat.exe", (0, 0, 900, 900), "chat"))
    assert run(10) == []
    s.list.pop(0)
    assert len(run(12)) == 1


def test_another_page_or_other_content_does_not_count(make):
    s, w, run = make
    place = {"number": "< 20", "goal": "", **AREA}
    say(s, "Downloaded 90%")
    w.add(place)
    say(s, "车速 12")
    assert run(10) == [] and "something else" in w.describe()
    s.list[0]["title"] = "News"
    say(s, "Downloaded 3%")
    assert run(10) == [] and "another page" in w.describe()


def test_units(make):
    s, w, run = make
    say(s, "剩余 1.5 GB")
    item, text = w.add({**HP, "words": ["剩余"], "number": "< 1"})
    assert "the limit means 1gb" in text
    say(s, "剩余 1100 MB")
    assert run(10) == []
    say(s, "剩余 900 MB")
    assert "900mb" in run(10)[0]
    say(s, "关注 9999")
    w.add({**HP, "words": ["关注"], "number": "< 20"})
    say(s, "关注 1.2万")
    assert len(run(10)) == 1


def test_goes_on_after_a_restart(make, tmp_path):
    s, _, _ = make
    done = []

    def start():
        w = Watcher(s, s.read, done.append, tmp_path / "watches.json")
        w.load()
        return w

    def run(w, seconds):
        for _ in range(seconds):
            s.t += 1
            w.tick()

    say(s, "HP 57", "MP 40")
    w = start()
    w.add({**HP, "again": True}, "c")
    w.add({"number": ">= 100", "goal": "", "x": 300, "y": 250, "width": 120, "height": 28}, "c")
    run(w, 5)
    w.save()
    assert "57" not in (tmp_path / "watches.json").read_text(encoding="utf-8")  # 屏幕上读到的不存
    s.list = [win(9, "chrome.exe", (100, 100, 700, 500), "Downloads")]  # 电脑重启了：窗口编号变了
    s.texts = {9: s.texts[1]}
    w = start()
    run(w, 5)
    assert not done and "it is 57 now" in w.describe() and "it is 40 now" in w.describe()
    say(s, "HP 57", "MP 100", window=9)
    run(w, 5)
    assert [d.id for d in done] == [2] and "may have happened earlier" not in done[0].result
    w = start()
    s.list = [win(11, "chrome.exe", (100, 100, 800, 600), "Downloads")]  # 大小也变了：旁边有字的照样找得到
    say(s, "HP 9", window=11)
    run(w, 5)
    assert [d.id for d in done] == [2, 1] and "may have happened earlier" in done[1].result


def test_starts_when_the_number_is_only_read_in_a_later_frame(make, monkeypatch):
    s, w, run = make
    seen = {"HP": 0}

    def views(*a, real=w._views):  # 背景在动：每一帧认出来的都不一样
        seen["HP"] += 1
        say(s, *[["HP 4,"], ["HP"], ["HP 4,120"]][min(seen["HP"] - 1, 2)])
        return real(*a)
    monkeypatch.setattr(w, "_views", views)
    monkeypatch.setattr("glance.watch_number.AGAIN_S", 0.0)
    item, text = w.add(HP)
    assert item is not None and "The number is 4120 now" in text


def test_a_number_far_away_or_behind_other_words_is_not_taken():
    assert shown([line("下载进度"), line("4120", left=1800)], "下载进度") == []
    assert shown([line("下载进度"), line("金币", left=150), line("4120", left=200)], "下载进度") == []
    assert shown([line("温度"), line("61", left=400)], "温度") == ["61"]


def test_a_number_read_in_two_pieces_is_not_trusted():
    torn = find([line("金币 4", width=60), line(",120", left=62)], ["金币"])
    assert [n.sure for n in torn] == [False] and find([line("金币 4", width=60), line("88", left=200)], ["金币"])[0].sure


def test_an_unreadable_check_does_not_start_over(make):
    s, w, run = make
    say(s, "HP 57")
    w.add(HP)
    run(3)
    say(s, "HP 18")
    run(1)
    s.misread = {"HP 18": "~"}
    assert run(2) == []
    s.misread = {}
    assert len(run(1)) == 1
