"""Sensor fault rules on hand-made grids."""

import numpy as np
import pandas as pd

from digital_twin_engineering import faults
from digital_twin_engineering.channels import STALENESS


def grid(n: int, **channels) -> pd.DataFrame:
    """A 1 s grid with fresh readings of each channel (a constant or an array)."""
    cols = {}
    for name, values in channels.items():
        cols[name] = np.broadcast_to(np.asarray(values, float), n).copy()
        cols[name + STALENESS] = np.zeros(n)
    return pd.DataFrame(cols, index=pd.Index(np.arange(n, dtype=float), name="t"))


def wobble(n: int, mean: float, seed: int = 0) -> np.ndarray:
    return mean + np.random.default_rng(seed).integers(-3, 4, n)


def test_quiet_signals_raise_nothing():
    n = 600
    frame = grid(n, map=wobble(n, 80), sbp=wobble(n, 120, 1), dbp=wobble(n, 60, 2),
                 hr=wobble(n, 70, 3), bis=wobble(n, 45, 4), sqi=90, spo2=100, etco2=35)
    assert not faults.detect(frame).to_numpy().any()


def test_signal_lost_only_after_a_first_reading():
    frame = grid(60, hr=70.0)
    frame.loc[:, "hr" + STALENESS] = np.r_[np.full(10, np.nan), np.zeros(20), np.arange(1.0, 31)]
    lost = faults.detect(frame)["hr.signal_lost"]
    assert not lost.iloc[:40].any()  # never seen, then fresh, then up to 10 s old
    assert lost.iloc[40:].all()


def test_frozen_needs_the_full_duration_of_fresh_identical_readings():
    frame = grid(400, map=80.0, hr=70.0)
    flags = faults.detect(frame)
    assert flags["map.frozen"].iloc[120:].all() and not flags["map.frozen"].iloc[:120].any()
    assert flags["hr.frozen"].iloc[300:].all() and not flags["hr.frozen"].iloc[:300].any()
    # a dropout restarts the clock
    frame.loc[200:215, "map" + STALENESS] = 15.0
    assert not faults.detect(frame)["map.frozen"].loc[200:335].any()


def test_arterial_line_damped_and_jump():
    n = 120
    sbp, dbp, map_ = wobble(n, 120), wobble(n, 60, 1), wobble(n, 80, 2)
    sbp[30:50] = dbp[30:50] = map_[30:50] = 45.0  # closed line: no pulse pressure
    map_[80:84] = 190.0  # flush
    flags = faults.detect(grid(n, map=map_, sbp=sbp, dbp=dbp))["map.arterial_line"]
    assert flags.iloc[30:50].all()
    assert flags.iloc[80:89].all()  # onto the spike, on it, and off it (5 s after its last reading)
    assert not flags.iloc[:30].any() and not flags.iloc[56:80].any() and not flags.iloc[89:].any()


def test_poor_bis_signal():
    sqi = np.r_[np.full(10, 90.0), np.full(10, 30.0)]
    flags = faults.detect(grid(20, bis=45.0, sqi=sqi))["bis.poor_signal"]
    assert not flags.iloc[:10].any() and flags.iloc[10:].all()


def test_summary_pools_cases():
    frame = grid(3600, map=wobble(3600, 80), sbp=120.0, dbp=60.0)
    frame.loc[1000:1019, ["sbp", "dbp"]] = 45.0
    per_case = pd.concat(
        [faults.counts(faults.detect(frame), frame).assign(caseid=i) for i in range(2)]
    )
    row = faults.summary(per_case).set_index(["channel", "fault"]).loc[("map", "arterial_line")]
    assert row.monitored_h == 2 and row.episodes_per_h == 1 and row.cases_with == 1
    assert np.isclose(row.share, 20 / 3600)
