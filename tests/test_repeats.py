"""同一行字只给 AI 一次（glance/repeats.py）的测试：假的事件和像素，不需要屏幕。

运行：python -m tests.test_repeats
"""

import numpy as np

from glance.repeats import MOST, Painted, once
from glance.state import state_line

T0 = 1_800_000_000.0


def ocr(ts, text, bbox=(30, 100, 200, 25), sure=0.99, app="a.exe"):
    return {"type": "text", "ts": T0 + ts, "app": app, "text": text, "bbox": list(bbox), "confidence": sure}


def ui(ts, name, bbox=(30, 100, 200, 25), value=None, role="text", state=None, app="a.exe"):
    return {"type": "uia", "ts": T0 + ts, "app": app, "role": role, "name": name, "value": value, "state": state, "bbox": list(bbox),
            "text": f"{app} 的文字：" + (f"{name}: {value}" if name and value else value or name)}


def left(events, **kw):
    return [events.index(e) if e in events else e for e in once(events, **kw)]


def test_windows_text_wins_over_ocr():
    assert left([ocr(0, "本周完成了登录页面的改版"), ui(0.2, "本周完成了登录页面的改版")]) == [1]
    assert left([ui(0, "价格 a - b 元"), ocr(1, "价格 a- b 元", sure=0.9)]) == [0]  # 空格不算
    assert left([ui(0, "古筝入门"), ocr(1, "古箏入门")]) == [0]  # OCR 分不清的字
    # 一行 OCR 由几个控件拼成
    row = [ui(0, "姓名", (30, 100, 44, 25)), ui(0, "张晓明", (104, 100, 66, 25)), ocr(0.5, "姓名张晓明", (28, 98, 144, 30))]
    assert left(row) == [0, 1]
    assert left(row[1:]) == [0, 1]  # 少了一个控件：OCR 那行里还有别处看不到的字
    # 整篇文字在一个控件里
    assert left([ui(0, "", (0, 0, 800, 600), value="第一行\n第二行", role="document"), ocr(1, "第二行", (10, 40, 60, 20))]) == [0]


def test_real_changes_are_kept():
    for a, b in (("价格公式是 a - b", "价格公式是 a * b"), ("蓝牙：开", "蓝牙：关"), ("第 12 章", "第 13 章"), ("可以删除", "不可删除"), ("共 20 个", "共 120 个")):
        assert left([ui(0, a), ocr(1, b)]) == [0, 1], (a, b)
        assert left([ocr(0, a), ocr(1, b)]) == [0, 1], (a, b)
        assert left([ocr(0, a), ui(1, b)]) == [0, 1], (a, b)
    # 失败又变回来：三条都留
    assert left([ocr(0, "设置已保存"), ui(2, "设置保存失败"), ui(4, "设置已保存")]) == [0, 1, 2]
    # 删短了：是真的改了
    assert left([ocr(0, "要删除全部旧照片吗"), ocr(3, "要删除", (30, 100, 66, 25))]) == [0, 1]
    # 开关每次变化都留
    assert left([ui(t, "蓝牙", role="toggle", state=s) for t, s in enumerate(("on", "off", "on"))]) == [0, 1, 2]


def test_other_places_apps_and_times_are_kept():
    assert left([ui(0, "好的"), ocr(1, "好的", (30, 300, 50, 25))]) == [0, 1]
    assert left([ui(0, "好的", app="b.exe"), ocr(1, "好的")]) == [0, 1]
    assert left([ui(0, "好的", app="ApplicationFrameHost.exe"), ocr(1, "好的")]) == [0]
    assert left([ui(0, "好的"), ocr(40, "好的")]) == [0, 1]
    no_box = [{"type": "text", "ts": T0, "text": "好的"}, {"type": "uia", "ts": T0, "text": "好的"}]
    assert once(no_box) == no_box


def test_halves_then_the_whole_line():
    whole = "天先写到这里明天再继续"
    assert left([ocr(0, "天先写到", (30, 100, 80, 25)), ocr(0.4, "这里明天", (110, 100, 80, 25)), ocr(3, whole)]) == [2]
    assert left([ocr(0, "20", (30, 100, 30, 25)), ocr(1, "120 辆", (25, 100, 60, 25))]) == [0, 1]  # 20 变成 120 是真的变了


def test_same_line_misread_once():
    good, bad = ocr(0, "未完成的任务"), ocr(1, "末完成的任务", sure=0.93)
    assert left([good, bad]) == [0]
    assert left([bad | {"ts": T0}, good | {"ts": T0 + 1}]) == [1]


def test_running_number_keeps_both_ends():
    events = [ui(t, f"下载 {t * 10}%") for t in range(8)]
    out = once(events)
    assert [e["name"] for e in out] == ["下载 0%", "下载 70%"] and out[1]["between"] == 6
    assert "between" not in events[-1]  # 原来的事件没被改
    jumpy = [ui(t, f"血量 {v}") for t, v in enumerate((100, 80, 60, 40, 90, 95))]
    assert [e["name"] for e in once(jumpy)] == ["血量 100", "血量 40", "血量 90", "血量 95"]  # 掉到最低的那一下还在
    assert left(events[:3]) == [0, 1, 2]
    assert left(events, now=True) == [7]


def test_state_line_shows_each_line_once():
    class Ctx:
        def now(self):
            return T0

        def recent(self, kind, seconds):
            return [e for e in events if e["type"] == kind]

    events = [ocr(-6, "下载 10%"), ui(-5, "下载 20%"), ui(-4, "下载 30%"), ocr(-3, "全部完成", (30, 200, 90, 25)), ui(-2, "全部完成", (30, 200, 90, 25))]
    line = state_line(Ctx(), {"app": "a.exe"}, None)
    assert line.endswith("text: a.exe 的文字：下载 30% (uia) / a.exe 的文字：全部完成 (uia)"), line
    # 长文章在状态行里只显示开头：后面那行 OCR 读到的不能去掉
    events = [ui(-2, "", (0, 0, 800, 600), value="很长的开头" * 20 + "最后一句话", role="document"), ocr(-1, "最后一句话", (10, 400, 90, 20)),
              ocr(-1, "很长的开头很长的开头", (10, 10, 90, 20))]
    line = state_line(Ctx(), {"app": "a.exe"}, None)
    assert "/ 最后一句话 (ocr)" in line and line.count("很长的开头很长的开头") <= 6 and "/ 很长" not in line, line


def test_many_events_are_fast():
    import time

    events = [ocr(i / 50, f"第 {i} 行 字", (30, 30 * (i % 40), 200, 25)) for i in range(3 * MOST)]
    t = time.perf_counter()
    assert len(once(events)) > 2 * MOST
    assert time.perf_counter() - t < 3


def picture():
    return np.random.default_rng(1).integers(0, 255, (60, 300, 3), dtype=np.uint8)


def test_same_pixels_read_differently_is_not_a_change():
    p, px, box = Painted(), picture(), (50, 20, 200, 40)
    assert not p.misread("要删除全部旧照片吗", 0.977, Painted.cut(px, 0, 0, box), 0)
    # 换一块区域再读：框差几个像素，把握也低一些
    assert p.misread("要删除全部日照片吗", 0.945, Painted.cut(px[10:55, 20:260], 20, 10, (52, 21, 199, 39)), 1)
    assert not p.misread("要删除全部旧照片吗", 0.98, Painted.cut(px, 0, 0, box), 2)  # 字一样的不归这里管
    assert not p.misread("要删除全部旧照片嘛", 0.99, Painted.cut(px, 0, 0, box), 3)  # 把握更高：这次的才可能是对的
    assert not p.misread("别的字", 0.5, Painted.cut(px, 0, 0, box), 100)  # 太久了


def test_changed_pixels_are_always_reported():
    p, px, box = Painted(), picture(), (50, 20, 200, 40)
    p.misread("a - b", 0.99, Painted.cut(px, 0, 0, box), 0)
    new = px.copy()
    new[30, 120] ^= 1
    assert not p.misread("a * b", 0.6, Painted.cut(new, 0, 0, box), 1)
    # 变了又变回来，也是变化
    assert not p.misread("a = b", 0.5, Painted.cut(px, 0, 0, box), 2)
    p.forget(box)
    assert not p.misread("a + b", 0.4, Painted.cut(px, 0, 0, box), 3)
    # 行尾多出来的字正好在上次裁的外面：看不出变没变，照报
    assert not p.misread("a + b.", 0.3, Painted.cut(px, 0, 0, (50, 20, 212, 40)), 4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
