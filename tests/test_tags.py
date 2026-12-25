"""内容标签：哪个软件用哪一套、每种判断方式、在不在播放。不需要屏幕。

运行：python -m pytest tests/test_tags.py
"""

import json

import numpy as np
import pytest

from glance import gui, tags, windows
from glance.confirm import Confirmer
from glance.tags import Item, Playing, Tagger, tag

WINDOW = (100, 100, 1100, 700)  # 1000 x 600


def at(x, y, text="一行普通的字", role=None, h=30):
    """中心在窗口 (x, y) 处（0~1）的一行字。"""
    cx, cy = 100 + int(x * 1000), 100 + int(y * 600)
    return Item(text, (cx - 60, cy - h // 2, cx + 60, cy + h // 2), role)


def find(name, app="player.exe"):
    return Tagger.from_config({"tag_apps": [{"app": app, "set": name}]}).find(app, "")


def test_which_set_an_app_uses():
    assert Tagger.from_config({}) is None
    t = Tagger.from_config({"tag_apps": [{"app": "Chrome.exe", "set": "web"}, {"app": "chrome.exe", "title": "Video", "set": "video"}]})
    assert t.find("chrome.exe", "some video - chrome").name == "video"  # 写了标题的先看
    assert t.find("chrome.exe", "news").name == "web"
    assert t.find("other.exe", "video") is None


@pytest.mark.parametrize("bad", [{"tag_apps": [{"app": "a.exe", "set": "nope"}]}, {"tag_apps": "a"}, {"tag_apps": [{"set": "web"}]},
                                 {"tag_sets": {"x": {"labels": [{"name": "a", "where": "moon"}]}}}, {"tag_sets": {"x": {}}}, {"tag_sets": [1]}])
def test_wrong_config_is_refused(bad):
    with pytest.raises(ValueError):
        Tagger.from_config(bad)


def test_video_labels():
    video = find("video")
    items = [at(0.5, 0.9), at(0.8, 0.3), at(0.1, 0.95, "12:30 / 24:00"), at(0.9, 0.95, "1080P")]
    assert tag(video, WINDOW, items) == ["字幕", "画面内文字", "播放器界面", "播放器界面"]
    assert tag(video, WINDOW, items, playing=False) == [None] * 4  # 没在播放：不标
    assert video.sliding == "弹幕"


def test_web_labels_leave_unsure_text_alone():
    items = [at(0.3, 0.2, "大标题", h=60), at(0.3, 0.4, "一" * 30), at(0.3, 0.5), at(0.3, 0.6), at(0.9, 0.3, "更多", "hyperlink"), at(0.9, 0.5, "登录", "button")]
    assert tag(find("web"), WINDOW, items) == ["标题", "正文", None, None, "链接", "按钮"]


def test_text_outside_the_window_is_not_labelled():
    assert tag(find("video"), WINDOW, [at(1.5, 0.5)]) == [None]


def test_playing_needs_a_few_seconds_and_then_holds():
    p = Playing()
    assert not p.update(1, 0.5, 0) and not p.update(1, 0.5, 2)
    assert p.update(1, 0.5, 3.1)
    assert p.update(1, 0, 12) and not p.update(1, 0, 14)
    assert not p.update(2, 0.5, 20) and not p.update(2, 0, 21) and not p.update(2, 0.5, 24)  # 中间停过，重新算


def test_sliding_text_is_confirmed_by_moving_left():
    crop, hit = np.zeros((20, 100, 3), np.uint8), []
    c = Confirmer(2)
    read = lambda x, y, now, slid=hit.append: c.read((0, 0, 1000, 500), [("哈哈哈", (x, y, x + 100, y + 20), crop, f"{x}")], now, slid)
    assert read(800, 50, 0) == [] and read(700, 52, 0.7) == ["700"] and hit == ["700"]
    c = Confirmer(2)
    assert read(500, 50, 0) == [] and read(600, 50, 1) == []  # 往右不算
    c = Confirmer(2)
    assert read(500, 50, 0, None) == [] and read(400, 50, 1, None) == []  # 没选「横向飘过」的软件：和以前一样


def test_editing_from_the_window(tmp_path, monkeypatch):
    monkeypatch.setattr(windows, "list_windows", lambda: [])
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"apps": ["chat.exe"], "keep": 1}), encoding="utf-8")
    e = gui.Engine(["none"])
    try:
        api = gui.Api(e, path)
        out = api.add_tag_app("Player.exe", "", "video")
        assert out["rows"] == [{"app": "player.exe", "title": "", "set": "video"}]
        assert api.add_tag_app("player.exe", "", "game")["rows"][0]["set"] == "game"  # 换一套，不是多一条
        with pytest.raises(ValueError):
            api.add_tag_app("player.exe", "", "nope")
        out = api.save_tag_set("", "我的", True, [{"name": "任务", "where": "left"}])
        mine = next(s for s in out["sets"] if s["title"] == "我的")
        assert mine["moving"] and not mine["builtin"]
        api.add_tag_app("a.exe", "", mine["key"])
        assert [r["app"] for r in api.drop_tag_set(mine["key"])["rows"]] == ["player.exe"]
        out = api.save_tag_set("video", "", False, [{"name": "台词", "where": "bottom"}])
        video = next(s for s in out["sets"] if s["key"] == "video")
        assert video["changed"] and video["moving"] and [r["name"] for r in video["labels"]] == ["台词"]
        assert not next(s for s in api.drop_tag_set("video")["sets"] if s["key"] == "video")["changed"]
        assert api.drop_tag_app(0)["rows"] == []
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["keep"] == 1 and saved["apps"] == ["chat.exe"]
    finally:
        e.close()
