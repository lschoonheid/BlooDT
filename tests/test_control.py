import math

from digital_twin_engineering.live.control import _finite, episodes, face_changes, rising, score
from digital_twin_engineering.live.replayer import Pacer


def test_episodes_need_60_s_below_65():
    t = list(range(0, 200, 10))
    m = [80] * 5 + [60] * 6 + [80] * 3 + [60] * 5 + [80]  # 60 s low, then 50 s low
    assert episodes(t, m) == [(50, 110)]


def test_episode_at_the_end_counts():
    t = list(range(0, 100, 10))
    m = [80] * 3 + [50] * 7
    assert episodes(t, m) == [(30, 100)]


def test_episodes_ignore_nan():
    assert episodes([0, 10, 20], [math.nan, math.nan, math.nan]) == []


def test_rising_edges():
    assert rising([0, 30, 60, 90, 120], [False, True, True, False, True]) == [30, 120]


def test_face_change_holds_60_s():
    t = list(range(0, 200, 10))
    codes = [1] * 7 + [3] * 3 + [1] * 2 + [3] * 8   # 30 s of 3 is a flicker
    assert face_changes(t, codes) == [(0, 1), (120, 3)]


def test_score_counts_early_alerts_and_false_alarms():
    s = score(onsets=[1000, 5000], alerts=[900, 3000, 5010])
    assert s == {"episodes": 2, "early": 1, "mean_lead_s": 100, "alerts": 3, "false_alarms": 2}


def test_pacer_keeps_case_time_on_speed_change():
    p = Pacer(10, now=0)
    assert p.due(100) == 10                         # 100 case s at 10x: 10 wall s
    p.command({"cmd": "speed", "speed": 20}, t=100, now=10)
    assert p.due(300) == 20                         # 200 case s more at 20x
    p.command({"cmd": "pause"}, t=300, now=20)
    assert p.due(301) == math.inf
    p.command({"cmd": "play"}, t=300, now=50)
    assert p.due(400) == 55


def test_pacer_ignores_bad_commands():
    p = Pacer(10, now=0)
    p.command({"cmd": "speed", "speed": 0}, t=5, now=1)
    p.command({"cmd": "jump"}, t=5, now=1)
    assert (p.speed, p.paused, p.due(100)) == (10, False, 10)


def test_finite_makes_json_safe():
    assert _finite({"a": math.nan, "b": [1.0, math.inf], "c": "x"}) == {"a": None, "b": [1.0, None], "c": "x"}


def test_pacer_stop_ends_the_replay():
    p = Pacer(10, now=0)
    p.command({"cmd": "stop"}, t=50, now=5)
    assert p.stopped and p.due(60) == 6             # "stop" keeps the pace; the replay loop ends
