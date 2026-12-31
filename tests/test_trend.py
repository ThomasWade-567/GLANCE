"""数字在升、在降、掉得很快（trend.py）：该报的报一次，抖动、秒表、读错、滚动、输入验证码都不报。"""

import random

import numpy as np
import pytest

from glance import mask
from glance.events import TextEvent, TrendEvent
from glance.trend import DROP, FALL, RISE, Series, Trends, english, numbers

T0 = 1000.0


@pytest.fixture(params=["privacy", "full"], autouse=True)
def mode(request):
    mask.setup({"text_mode": request.param})
    yield request.param
    mask.setup({})


def run(value, seconds, every=0.25, **kw):
    """每 every 秒看一次 value(t)，返回报了什么。"""
    s, out = Series(**kw), []
    for i in range(int(seconds / every)):
        t = i * every
        s.add(T0 + t, float(value(t)))
        move = s.ask(T0 + t)
        if move:
            out.append(move)
    return out


def test_speed_up_and_brake():
    moves = run(lambda t: round(min(max((t - 5) * 18, 0), 124)) if t < 20 else round(max(124 - (t - 20) * 30, 31)), 30)
    assert [m.change for m in moves] == [RISE, DROP]  # 刹车只报「掉得很快」，不先报一句「在降」
    assert moves[0].start == 0 and moves[1].start == 124
    assert moves[0].seconds < 5  # 从离开 0 的时候算起，不是从看到 0 的时候


def test_real_drive():
    """一段真实赛车录像里的车速：明显的加速、减速各报一次，平稳开时不报。"""
    t = [0, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 27, 27.5, 28, 28.5, 29, 29.5, 30, 30.5,
         31, 31.5, 33, 36, 39, 41, 41.5, 42, 42.5, 43, 43.5, 44, 44.5, 45]
    v = [0, 0, 12, 40, 59, 75, 89, 103, 116, 124, 118, 102, 111, 104, 97, 86, 71, 53, 31, 12, 0, 0, 11, 34, 56, 77, 92, 105, 118,
         126, 136, 127, 134, 128, 136, 130, 117, 104, 89, 72, 47, 24, 0]
    moves = run(lambda s: round(np.interp(s, t, v)), 48)
    assert [m.change for m in moves] == [RISE, FALL, DROP, RISE, DROP]


def test_uneven_readings_of_a_real_drive():
    """真实回放里实际收到的读数（时刻:车速），隔 0.3 到 1.3 秒才读到一次：匀速时的小幅上下，不能挡住后面的急刹车。"""
    seen = ("25.16:0 25.52:0 25.93:0 26.25:0 26.62:0 27.00:0 27.35:6 27.69:22 28.03:34 28.30:53 28.65:62 28.97:75 29.30:85 29.58:92 "
            "29.92:101 30.24:112 30.56:118 30.83:123 31.16:128 31.95:135 32.28:128 32.65:132 32.91:130 33.25:126 33.61:132 33.95:134 34.22:132 34.56:133 "
            "34.88:132 35.21:130 35.48:133 35.85:134 36.32:129 37.11:130 37.57:131 37.98:131 38.60:127 39.25:128 39.59:129 39.94:132 40.46:136 40.80:133 "
            "41.13:134 41.46:130 41.87:121 42.36:108 43.62:69 44.05:47 44.77:11 45.13:0 45.41:0 45.78:0 46.12:0 46.52:0 48.04:0 48.93:0 "
            "49.79:0 50.43:0 51.94:0 52.70:9 53.62:47 54.10:44 54.64:38 55.03:32 55.81:25 56.98:16 57.33:15 58.11:41 59.16:75 "
            "59.50:86 59.99:99 60.38:104 61.10:104")
    s, out = Series(), []
    for t, v in (x.split(":") for x in seen.split()):
        s.add(T0 + float(t), float(v))
        move = s.ask(T0 + float(t))
        if move:
            out.append(move.change)
    assert out == [RISE, DROP, DROP, RISE]


def test_wobbling_up_and_down_is_quiet():
    assert run(lambda t: 120 + 4 * [0, 1, 2, 1, 0, -1, -2, -1][int(t) % 8], 60) == []


def test_losing_health_in_a_few_hits():
    moves = run(lambda t: 100 if t < 8 else 82 if t < 9 else 61 if t < 10 else 28, 20)
    assert [(m.start, m.end) for m in moves] == [(100, 28)]


def test_reported_once_while_it_keeps_going():
    assert len(run(lambda t: int(t * 2.5), 40)) == 1


@pytest.mark.parametrize("value", [
    lambda t: int(t),  # 秒表
    lambda t: 90 - int(t),  # 倒计时
    lambda t: 120,
    lambda t: 119 + int(t) % 2,
    lambda t: 12 if 9 <= t < 12 else 120,  # 有一阵漏读了一位
    lambda t: 40 if 9 <= t < 9.25 else 100,  # 只读错一次
    lambda t: 500 if t < 10 else 35,  # 换成了别的数：以前没动过
    lambda t: int("483921"[:min(int(t / 0.6) + 1, 6)]),  # 一位一位打出来
    lambda t: 1 + int(t / 2) % 6 if t < 12 else 6,  # 档位
    lambda t: int("5820"[:min(int(t / 2.5) + 1, 4)]),
], ids=["stopwatch", "countdown", "still", "wobble", "lost digit", "one misread", "replaced", "typed", "gear", "typed slowly"])
def test_quiet(value):
    assert run(value, 30) == []


def test_numbers_that_jump_around_are_almost_never_reported():
    total = 0
    for seed in range(100):
        r = random.Random(seed)
        values = [r.randint(1, 500) for _ in range(61)]
        total += len(run(lambda t: values[int(t)], 60))
    assert total <= 20  # 每个地方盯一分钟，一百个地方加起来


def test_numbers_in_a_line():
    assert numbers("HP 85/100") == [85, 100]
    assert numbers("已处理 1,083 个，-3.5") == [1083, -3.5]
    assert numbers("12:34 2026/12/26") == []


# ---- 屏幕上的一处一处 ----

def line(text, y=100, x=100, score=0.99, app="demo.exe"):
    return TextEvent(ts=T0, text=text, screen=1, bbox=[x, y, 60, 30], region="top", confidence=score, app=app)


def watch(rows, seconds=12, **see):
    """rows(t) = 那一刻屏幕上的各行；每 0.5 秒整个读一遍。"""
    trends, out = Trends(), []
    for i in range(int(seconds * 2)):
        t = T0 + i / 2
        trends.see(rows(i / 2), t, **see)
        out += trends.found(t)
    return out


def test_says_what_is_written_next_to_it():
    found = watch(lambda t: [line(str(10 + int(t * 8))), line("km/h", x=175), line("Lap", y=400)])
    assert [(f.move.change, f.label) for f in found] == [(RISE, "km/h")]
    found = watch(lambda t: [line(f"HP {200 - int(t * 9)}/200")])
    assert [(f.move.change, f.label) for f in found][:1] == [(FALL, "HP")]


def test_not_the_noisy_ones():
    assert not watch(lambda t: [line(str(10 + int(t * 8))), line("FPS", x=175)])
    assert not watch(lambda t: [line(f"{10 + int(t * 8)} MB/s")])
    assert not watch(lambda t: [line(str(10 + int(t * 8)), score=0.6)])
    assert not watch(lambda t: [line(str(10 + int(t * 8)), app="calculatorapp.exe")])
    assert not watch(lambda t: [line(str(10 + int(t * 8)))], cut=lambda box: True)


def test_a_half_hidden_frame_rate_line_stays_quiet():
    assert not watch(lambda t: [line(f"{80 + int(t * 6)} " + ("帧率" if t < 2 else "+ 生"))])


def test_big_number_with_small_ones_around_it():
    """车速、它上面的档位、偶尔只框出其中一个 0：还是同一个地方，也不算一列。"""
    def rows(t):
        speed = min(max(int((t - 6) * 20), 0), 120)
        big = TextEvent(ts=T0, text=f"{speed:03d}", screen=1, bbox=[100, 200, 250, 180], region="top", confidence=0.99)
        part = TextEvent(ts=T0, text="0", screen=1, bbox=[130, 240, 110, 100], region="top", confidence=0.99)
        return [part if t == 5 else big, line(str(1 + int(t) % 6), y=150, x=140)]
    assert [f.move.change for f in watch(rows, 14)] == [RISE]


def box(text, x, y, w, h):
    return TextEvent(ts=T0, text=text, screen=1, bbox=[x, y, w, h], region="top", confidence=0.99)


def test_unit_whose_box_touches_the_number():
    """单位的框和车速的框叠了一点：不能当成车速那里换成了别的字。"""
    def rows(t):
        return [box(f"{min(20 + int(t * 12), 120):03d}", 100, 190, 250, 180), box("KM/H", 176, 355, 120, 44)]
    assert [f.move.change for f in watch(rows)] == [RISE]


def test_one_bad_reading_does_not_lose_the_number():
    assert [f.move.change for f in watch(lambda t: [line("C" if t == 1 else "12 7" if t == 2 else str(10 + int(t * 12)))], 8)] == [RISE]


def test_coordinates_and_overlay_rows_stay_quiet():
    assert not watch(lambda t: [line(f"11, {605 + int(t * 20)}, 233")])
    assert not watch(lambda t: [line(f"{10605285 + int(t * 600000):,}")])
    assert not watch(lambda t: [line(str(60 + int(t * 8))), line("GPU : 98%", x=220)])
    assert not watch(lambda t: [line(str(232 + int(t * 8))), line("180|平均175|最大", x=20)])


def test_countdown_read_at_uneven_times():
    s = Series()
    for t in [0, 0.9, 2.1, 2.4, 3.6, 4.9, 5.1, 6.7]:
        s.add(T0 + t, 40 - int(t + 0.05))
        assert s.ask(T0 + t) is None


def test_scrolling_list_is_not_a_trend():
    assert not watch(lambda t: [line(str(1 + int(t * 6) + i), y=100 + 50 * i) for i in range(6)])


def test_a_scrolling_log_is_not_a_trend():
    """终端往上滚：几行里的行号一起变，变得一样多。只盯到其中三行，左右又不对齐，也不能报。"""
    def rows(t):
        n = int(t * 10)
        return [line(f"part_{2 + n:02d}.py ok", x=700, y=100), line(f"[{8 + n:02d}] build step {8 + n:02d}", x=200, y=260), line(f"part_{14 + n:02d}.py ok", x=700, y=420)]
    assert not watch(rows, 4)
    assert [f.move.change for f in watch(lambda t: [line(f"[{8 + int(t * 10)}] build step {8 + int(t * 10)}")], 4)] == [RISE]  # 一行里同一个数只报一次


def test_codes_are_not_shown_in_privacy_mode(mode):
    codes = [1482, 2918, 4052, 5113, 6904, 7522, 8310]
    assert not watch(lambda t: [line(str(codes[int(t / 3) % 7]))], seconds=21)
    long = watch(lambda t: [line(str(482000 + int(t * 9000)))])
    assert bool(long) == (mode == "full")
    assert not watch(lambda t: [line(str(10 + int(t * 8)))], risky=lambda text, box: True)
    assert not watch(lambda t: [line(mask.HIDDEN if t % 2 else str(10 + int(t * 8)))])


def test_only_the_small_area_is_read_again():
    trends = Trends()
    trends.see([line("20")], T0)
    assert trends.due(1.0, T0) and not trends.due(9.0, T0 + 6)  # 刚出现的先盯几秒，一直没变就不盯了
    trends.see([line("24")], T0 + 7)
    [(place, box)] = trends.due(20.0, T0 + 7)
    assert box[0] < 100 and box[2] > 160
    assert trends.due(20.05, T0 + 7) == []
    trends.took(20.1, 1.0)  # 读得慢就多歇一会儿
    assert trends.due(23.0, T0 + 7) == [] and trends.due(27.0, T0 + 7)


def test_unchanged_pixels_are_not_read_again():

    trends, calls = Trends(), []
    trends.see([line("20")], T0)
    trends.see([line("24")], T0 + 1)
    place = trends.due(2.0, T0 + 1)[0][0]

    def ocr(img):
        calls.append(1)
        return "28", 0.99

    img = np.zeros((30, 60, 3), np.uint8)
    trends.read(place, img, T0 + 1.3, ocr)
    trends.read(place, img, T0 + 1.6, ocr)
    assert len(calls) == 1 and place.values == [28]


def small_reads(value, seconds, back=lambda t: 0):
    """整屏只在开头读到一次；之后只靠比像素和单独重读那一小块。返回报了什么、读了几次。"""
    trends, out, reads = Trends(), [], []

    def ocr(img):
        reads.append(1)
        return str(img[15, 30, 0]), 0.99

    for i in range(int(seconds * 10)):
        t = i / 10
        screen = np.full((400, 400, 3), back(t), np.uint8)  # 一个数或一整幅图
        screen[100:130, 100:160] = value(t)  # 数字写成一块灰色，灰度就是那个数
        if i == 0:
            trends.see([line(str(value(0)))], T0)
        trends.watch(lambda b: screen[b[1]:b[3], b[0]:b[2]], T0 + t)
        for place, _ in trends.due(t, T0 + t):
            trends.read(place, screen[100:130, 100:160], T0 + t, ocr)
        out += trends.found(T0 + t)
    return out, len(reads)


def test_a_number_that_stood_still_and_drops_within_two_seconds():
    """停了很久、早就不盯着读了：画面一变马上接着读，不等整屏识别。"""
    found, _ = small_reads(lambda t: round(np.interp(t, [15, 17], [200, 40])), 20)
    assert [(f.move.change, f.move.start) for f in found] == [(DROP, 200)]
    assert small_reads(lambda t: 200 if t < 15 else 40, 20)[0] == []  # 一下子换掉的，可能是另一个数


def test_a_still_number_over_a_moving_background():
    r = np.random.default_rng(0)
    noise = [r.integers(0, 90, (400, 400, 3), np.uint8) for _ in range(7)]
    found, _ = small_reads(lambda t: round(np.interp(t, [30, 32], [200, 100])), 35, lambda t: noise[int(t * 10) % 7])
    assert [f.move.change for f in found] == [DROP]


def test_a_still_number_costs_no_reading():
    assert small_reads(lambda t: 200, 30)[1] <= 1


def test_one_short_sentence():
    e = TrendEvent(what="number", change=DROP, start=100, end=28, seconds=1.5, label="HP", bbox=[0, 0, 10, 10], screen=1, region="bottom_left").to_dict()
    assert english(e) == 'The bottom-left number (next to "HP") is dropping fast: 100 → 28 in 1.5 s'
    assert "100 → 28" in e["text"]
    bar = TrendEvent(what="bar", change=RISE, start=10, end=40, seconds=3, bbox=[0, 0, 10, 10], screen=1, region="top").to_dict()
    assert english(bar) == "The top bar is rising: 10% → 40% in 3 s"


def test_another_page_is_not_a_drop():
    """下载页的「已下载 100%」换成了仪表盘页的「20」：是另一个数，不是掉得很快；后面 20 往上走照样报。"""
    def rows(t):
        return [line(f"已下载 {min(40 + int(t * 8), 100)}%")] if t < 10 else [line(str(20 + max(int((t - 12) * 10), 0)), x=90)]
    assert [(f.move.change, f.move.start) for f in watch(rows, 18)] == [(RISE, 40), (RISE, 20)]


def test_another_page_seen_by_the_small_reads_first():
    trends, out = Trends(), []
    img = lambda t: np.full((30, 60, 3), t, np.uint8)
    for i in range(24):  # 换页以后，单独重读那一小块比整屏识别早
        trends.see([line(f"已下载 {40 + i * 2}%")], T0 + i / 2)
        out += trends.found(T0 + i / 2)
    [(place, _)] = trends.due(100.0, T0 + 12)
    for i in range(4):
        trends.read(place, img(i), T0 + 12 + i / 4, lambda _: ("20", 0.99))
        out += trends.found(T0 + 12 + i / 4)
    assert [f.move.change for f in out] == [RISE]


def test_health_lost_in_one_hit_is_still_a_drop():
    found = watch(lambda t: [line(f"HP {min(40 + int(t * 8), 100) if t < 9 else 20}")], 11)
    assert [f.move.change for f in found] == [RISE, DROP]


# ---- 整条管线：假的屏幕和假的 OCR ----

def test_pipeline_says_when_a_number_goes_up_and_survives_errors(capsys):
    import time


    from glance.backends import Frame
    from glance.layout import Line
    from tests.test_pipeline import EDITOR, FakeBackend, fake_win, make
    from glance.selection import DENY, Selection

    began = time.monotonic()
    value = lambda: 20 + 8 * min(int((time.monotonic() - began) / 0.3), 8)  # 停在 84，之后不再有新画面

    class Screen(FakeBackend):
        signals_change, last = True, None

        def latest(self):
            v = value()
            if v == self.last:
                return None
            self.last = v
            img = np.zeros((100, 200, 3), np.uint8)
            img[30:60, 40:100] = v  # 数字写成一块灰色，灰度就是那个数
            return Frame(img, time.monotonic())

    class Reader:
        def read(self, img):
            ys, xs = np.nonzero(img[..., 0])
            return [Line(str(img.max()), int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, score=0.99)] if len(ys) else []

        def read_roi(self, img):
            return str(img.max()), 0.99

    def go(broken):
        got = []
        pipe = make([Screen()], Selection(DENY, []), Reader, got.append, fake_win([EDITOR]), trends=True)
        if broken:
            pipe.bars.look = lambda img, ts: 1 / 0
        pipe.start()
        time.sleep(3.5)
        pipe.stop()
        pipe.check()
        return [e for e in got if e.type == "trend"]

    assert make([Screen()], Selection(DENY, []), Reader, [].append, fake_win([EDITOR]), trends=True).colors is None  # 变色默认不看
    [e] = go(False)
    assert (e.what, e.change, e.app) == ("number", RISE, "notepad.exe") and e.end > e.start
    assert go(True) == []  # 出错了只停这一项，管线照常
    assert "division" in capsys.readouterr().out


def test_a_new_number_in_an_empty_place_is_not_a_drop():
    """分数涨到 200 停住、消失了一阵，那里又出现 100：是新的一次，不是掉了。"""
    trends, out = Trends(), []
    img = lambda t: np.full((30, 60, 3), int(t * 10) % 250, np.uint8)
    trends.see([line("120")], T0)
    for i in range(1, 60):
        t = i / 4
        text = str(min(120 + i * 10, 200)) if t < 5 else "" if t < 7.5 else "100"
        for place, _ in trends.due(t, T0 + t):
            trends.read(place, img(t), T0 + t, lambda _: (text, 0.99))
        out += trends.found(T0 + t)
    assert all(f.move.change == RISE for f in out)
