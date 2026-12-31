"""电脑忙时自动放慢（pace.py）和量「别的程序有多忙」（perf.others_gpu）的测试。"""

import pytest

from glance.pace import DOWN, REST_MAX, Pace
from glance.perf import others_gpu
from glance.pipeline import RateControl


def test_slows_down_when_others_are_busy_and_back_again():
    p = Pace()
    assert not p.feed([(90, 0)]) and p.slower == 1  # 忙一下子不算
    assert p.feed([(90, 0)]) and p.slower == 2
    for _ in range(20):
        p.feed([(75, 0)])  # 稍微降一点：还不算不忙，不来回跳
    assert p.slower == 2
    p.feed([(99, 0)]), p.feed([(99, 0)])
    assert p.slower == 4
    for _ in range(DOWN):
        p.feed([(10, 0)])
    assert p.slower == 2  # 一档一档地恢复
    for _ in range(DOWN):
        p.feed([(10, 0)])
    assert p.slower == 1


def test_short_peaks_and_unknown_load_change_nothing():
    p = Pace()
    for v in (99, 10) * 10 + (None, None, None):
        p.feed(v if v is None else [(v, 0)])
    assert p.slower == 1


def test_fixed_modes_and_bad_config():
    full = Pace.from_config({"pace": "full"})
    full.feed(100), full.feed(100)
    assert full.slower == 1 and full.rest(0.5) == 0
    slowest = Pace.from_config({"pace": "slowest"})
    assert slowest.slower == 4 and slowest.rest(0.1) == pytest.approx(0.3) and slowest.rest(9) == REST_MAX
    for bad in ("fast", 1, True, None):
        with pytest.raises(ValueError):
            Pace.from_config({"pace": bad})


def test_capture_rate_follows_the_pace():
    pace = Pace("slowest")
    rate = RateControl(max_fps=60, pace=pace)
    rate.note_change(10.0)
    assert rate.fps(10.0) == 15 and rate.poll_interval() == 1 / 15 and rate.fps(99.0) == 2
    pace.level = 0
    assert rate.fps(10.0) == 60
    assert RateControl(fixed=0.5, pace=Pace("slowest")).fps(0) == 2  # 用户自己定死的快慢不改


def test_full_graphics_card_counts_as_busy_although_glance_uses_part_of_it():
    p = Pace()
    p.feed([(10, 5), (70, 30)]), p.feed([(10, 5), (70, 30)])
    assert p.slower == 4


def test_does_not_swing_when_glance_itself_needs_less_after_slowing_down():
    p = Pace()
    p.feed([(60, 30)]), p.feed([(60, 30)])
    assert p.slower == 2
    for _ in range(50):
        p.feed([(60, 12)])  # 60 / 88 不到 70%，但一恢复又会挤满
    assert p.slower == 2
    for _ in range(DOWN):
        p.feed([(40, 12)])
    assert p.slower == 1


def test_glance_alone_does_not_slow_itself_down():
    p = Pace()
    for _ in range(10):
        p.feed([(5, 40), (15, 85)])
    assert p.slower == 1


def test_others_gpu_leaves_out_glance_and_video_decoding():
    engines = [("pid_7_luid_0x0_0x1_phys_0_eng_0_engtype_3D", 60.0), ("pid_8_luid_0x0_0x1_phys_0_eng_0_engtype_3D", 30.0),
               ("pid_9_luid_0x0_0x1_phys_0_eng_0_engtype_3D", 15.0), ("pid_9_luid_0x0_0x1_phys_0_eng_5_engtype_VideoDecode", 99.0),
               ("pid_77_luid_0x0_0x1_phys_0_eng_2_engtype_Compute_0", 20.0)]
    assert others_gpu(engines, 7) == (45.0, 60.0)
    assert others_gpu([], 7) == (0.0, 0.0)


@pytest.mark.parametrize("engine", ["Graphics_1", "graphics_1", "High Priority 3D", "High Priority Compute", "Cuda"])
def test_others_gpu_knows_the_engine_names_of_other_drivers(engine):
    assert others_gpu([(f"pid_8_luid_0x0_0x1_phys_0_eng_1_engtype_{engine}", 90.0)], 7) == (90.0, 0.0)
