"""Sensor faults: rules that flag readings not to trust, one grid step at a time.

`FaultDetector.step` looks only at the past, so the live twin and `detect` on an
offline case frame flag exactly the same seconds. The rules, with how often they
fire on the 314 test cases of run `lean` (`dte faults`: share of the time the
channel was monitored, episodes per monitored hour):

- signal_lost: a channel that has reported in this case has had no valid reading
  for over SIGNAL_LOST_S (MAP 5.7%, 1.4/h; mostly before the arterial line is in
  and after it is out; values outside the channel's valid range count as no reading)
- frozen: fresh readings identical for FROZEN_S (under 0.1% for every channel; in
  1-3% of cases). SpO2 and EtCO2 are left out: SpO2 sits at 100% and EtCO2 is
  steady under ventilation for minutes on end
- arterial_line (MAP): pulse pressure (SBP - DBP) under MIN_PULSE_PRESSURE, or MAP
  moving more than MAX_MAP_JUMP within JUMP_S (0.7%, 5.0/h). The first is a closed
  or damped line, e.g. while blood is drawn: SBP = DBP = MAP sinking towards
  40 mmHg, which would otherwise read as hypotension; the second mostly flushes,
  MAP spiking to ~200 and back
- poor_signal (BIS): signal quality index under MIN_SQI, below which the BIS
  monitor's maker says not to trust the value (3.1%, 5.1/h; mostly electrocautery)

Flags only: the forecasters see the channels as before.
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from . import dataset
from .channels import STALENESS
from .config import Config

SIGNAL_LOST_S = 10.0
FRESH_S = 10.0  # a reading this old still counts as current
FROZEN_S = {"map": 120.0, "sbp": 120.0, "dbp": 120.0, "bis": 120.0, "hr": 300.0}
MIN_PULSE_PRESSURE = 5.0
MAX_MAP_JUMP = 40.0
JUMP_S = 5
MIN_SQI = 50.0
MONITORED = ("map", "sbp", "dbp", "hr", "bis", "spo2", "etco2")

# every flag the detector can raise, as (channel, fault)
FAULTS = (
    [(c, "signal_lost") for c in MONITORED]
    + [(c, "frozen") for c in FROZEN_S]
    + [("map", "arterial_line"), ("bis", "poor_signal")]
)


def column(channel: str, fault: str) -> str:
    return f"{channel}.{fault}"


class FaultDetector:
    def __init__(self, step_s: float = 1.0):
        self.step_s = step_s
        self.run_start: dict[str, tuple[float, float]] = {}  # channel -> (value, since t)
        self.recent_map: deque[float] = deque(maxlen=round(JUMP_S / step_s) + 1)

    def step(self, t: float, row: dict[str, float]) -> dict[str, bool]:
        """The flags at grid time `t`, from that time's grid row (channel values and
        their staleness, as the twin and channels.to_grid make them)."""
        fresh = {c: row.get(c + STALENESS, np.nan) <= FRESH_S for c in MONITORED}
        flags = {}
        for c in MONITORED:
            # staleness is NaN until the channel's first reading
            flags[column(c, "signal_lost")] = bool(row.get(c + STALENESS, np.nan) > SIGNAL_LOST_S)
        for c, duration in FROZEN_S.items():
            value = row.get(c, np.nan)
            if not fresh[c]:
                self.run_start.pop(c, None)
            elif c not in self.run_start or self.run_start[c][0] != value:
                self.run_start[c] = (value, t)
            flags[column(c, "frozen")] = c in self.run_start and t - self.run_start[c][1] >= duration

        map_ = row.get("map", np.nan) if fresh["map"] else np.nan
        self.recent_map.append(map_)
        # any reading in the last JUMP_S this far off: onto a spike and off it again
        recent = np.array(self.recent_map)
        recent = recent[np.isfinite(recent)]
        jump = bool(len(recent)) and np.abs(map_ - recent).max() > MAX_MAP_JUMP  # False while map_ is NaN
        pulse_pressure = row.get("sbp", np.nan) - row.get("dbp", np.nan)
        damped = fresh["sbp"] and fresh["dbp"] and pulse_pressure < MIN_PULSE_PRESSURE
        flags[column("map", "arterial_line")] = bool(jump or damped)
        sqi_fresh = row.get("sqi" + STALENESS, np.nan) <= FRESH_S
        flags[column("bis", "poor_signal")] = bool(
            fresh["bis"] and sqi_fresh and row.get("sqi", np.nan) < MIN_SQI
        )
        return flags


def detect(frame: pd.DataFrame) -> pd.DataFrame:
    """The flags at every second of a case frame (index t), one bool column per
    entry of FAULTS."""
    step_s = float(frame.index[1] - frame.index[0]) if len(frame) > 1 else 1.0
    detector = FaultDetector(step_s)
    rows = frame.to_dict("records")
    flags = [detector.step(t, row) for t, row in zip(frame.index, rows)]
    return pd.DataFrame(flags, index=frame.index, columns=[column(*f) for f in FAULTS])


def counts(flags: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Per flag of one case: seconds its channel was monitored (had reported in the
    case), seconds it was raised then, and its episodes (runs of raised seconds)."""
    step_s = float(frame.index[1] - frame.index[0]) if len(frame) > 1 else 1.0
    out = []
    for channel, fault in FAULTS:
        on = flags[column(channel, fault)]
        monitored = frame.get(channel + STALENESS, pd.Series(np.nan, frame.index)).notna()
        out.append({
            "channel": channel, "fault": fault,
            "monitored_s": monitored.sum() * step_s,
            "raised_s": (on & monitored).sum() * step_s,
            "episodes": int((on & ~on.shift(fill_value=False)).sum()),
        })
    return pd.DataFrame(out)


def case_counts(caseid: int, config: Config, perturbed: bool = False) -> pd.DataFrame:
    """`counts` of one case's grid (as cached for the dataset)."""
    frame = dataset.case_channels(caseid, config, perturbed)
    return counts(detect(frame), frame).assign(caseid=caseid)


def summary(per_case: pd.DataFrame) -> pd.DataFrame:
    """Per flag over many cases' `counts`: share of monitored time raised, episodes
    per monitored hour, and the share of cases with at least one episode."""
    g = per_case.groupby(["channel", "fault"], sort=False)
    total = g[["monitored_s", "raised_s", "episodes"]].sum()
    hours = total.monitored_s / 3600
    return pd.DataFrame({
        "monitored_h": hours,
        "share": total.raised_s / total.monitored_s,
        "episodes_per_h": total.episodes / hours,
        "cases_with": g.episodes.apply(lambda e: (e > 0).mean()),
    }).reset_index()


def run(caseids: list[int], config: Config, perturbed: bool = False, jobs: int = 16) -> pd.DataFrame:
    """`case_counts` of every case, in parallel."""
    with ProcessPoolExecutor(jobs) as pool:
        parts = pool.map(partial(case_counts, config=config, perturbed=perturbed), caseids)
        return pd.concat(list(parts), ignore_index=True)
