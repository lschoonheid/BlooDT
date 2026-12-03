"""The anaesthesia status face (live/status.py)."""

import math

import pytest

from digital_twin_engineering.live.status import STATES, StatusTracker, classify

NAN = math.nan


@pytest.mark.parametrize(
    "bis, code",
    [(95, 1), (81, 1), (80, 2), (61, 2), (60, 3), (40, 3), (39, 4), (20, 4), (19, 5), (5, 5)],
)
def test_bis_bands(bis, code):
    assert classify({"bis": bis, "map": 80, "hr": 70, "spo2": 99}, no_drug=False) == code


@pytest.mark.parametrize("signal, value", [("map", 39), ("hr", 29), ("spo2", 79)])
def test_critical_overrides_bis(signal, value):
    v = {"bis": 50, "map": 80, "hr": 70, "spo2": 99} | {signal: value}
    assert classify(v, no_drug=False) == 6


def test_without_bis_the_drug_decides():
    assert classify({"bis": NAN, "map": 80}, no_drug=True) == 1
    assert classify({"bis": NAN, "map": 80}, no_drug=False) == 0


def test_every_code_has_a_face():
    assert set(STATES) == set(range(7))


def row(bis=NAN, map_=NAN, hr=NAN, spo2=NAN, sqi=90.0, propofol=NAN, remi=NAN, stale=0.0):
    r = {"bis": bis, "map": map_, "hr": hr, "spo2": spo2, "sqi": sqi,
         "propofol_ce_pump": propofol, "remifentanil_ce_pump": remi}
    return r | {f"{s}__staleness": stale for s in ("bis", "map", "hr", "spo2")}


def test_one_artefact_does_not_change_the_face():
    tracker = StatusTracker()
    for _ in range(29):
        tracker.update(row(bis=50, map_=80, hr=70, spo2=99, propofol=3.0))
    fields = tracker.update(row(bis=50, map_=25, hr=70, spo2=99, propofol=3.0))  # one flush artefact
    assert fields["code"] == 3 and not fields["hypotension"]


def test_stale_or_poor_quality_bis_is_not_used():
    tracker = StatusTracker()
    assert tracker.update(row(bis=50, sqi=20, propofol=3.0))["code"] == 0
    assert tracker.update(row(bis=50, stale=60, propofol=3.0))["code"] == 0


def test_awake_baseline_collects_only_awake_seconds():
    tracker = StatusTracker()
    fields = tracker.update(row(bis=50, map_=75, hr=60, propofol=3.0))
    assert math.isnan(fields["awake_map"]) and fields["awake_s"] == 0
    tracker = StatusTracker()
    for _ in range(10):  # before induction: no BIS yet, no drug
        fields = tracker.update(row(map_=95, hr=80))
    assert fields["code"] == 1 and fields["awake_map"] == 95 and fields["awake_s"] == 10


def test_hypotension_is_a_badge_not_a_state():
    fields = StatusTracker().update(row(bis=50, map_=60, hr=70, propofol=3.0))
    assert fields["code"] == 3 and fields["hypotension"]


def test_low_map_of_a_new_arterial_line_is_not_critical():
    tracker = StatusTracker()
    for _ in range(60):  # line just connected: 25 mmHg while it is zeroed
        fields = tracker.update(row(bis=50, map_=25, hr=70, spo2=99, propofol=3.0))
    assert fields["code"] == 3
    for _ in range(300):
        tracker.update(row(bis=50, map_=80, hr=70, spo2=99, propofol=3.0))
    for _ in range(30):  # the same value later, with the line in place
        fields = tracker.update(row(bis=50, map_=25, hr=70, spo2=99, propofol=3.0))
    assert fields["code"] == 6
