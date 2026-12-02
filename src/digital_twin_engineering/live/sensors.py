"""Sensor states of the vitals, and the demo sensor faults that the replayer can inject.

1. Sensor state (the twin service writes it each second, measurement `sensor`, fields `<sensor>_state`
   and `<sensor>_age_s`; the clinician view and Grafana show it):

    0  OK            a valid record in the last LATE_S seconds
    1  late          the newest valid record is LATE_S to LOST_S old (records come every 1-2 s)
    2  poor quality  BIS only: signal quality index below SQI_MIN (the status face ignores such BIS)
    3  out of range  records arrive, but the twin drops them (outside the channel's valid range)
    4  no signal     no valid record for more than LOST_S, or none yet

2. Demo faults (the clinician view sends {"cmd": "fault", "fault": <name>} on control/replay; the
   replayer changes the records of the affected tracks for `duration_s` of case time):

    unplug_bis  the BIS sensor is unplugged: no BIS and SQI records
    flush_art   the arterial line is flushed: the line reads the pressure bag (FLUSH_MMHG)
    delay_map   the arterial line data comes DELAY_S late (with its original time stamps)

The twin does not know about the faults. It sees only the records, as it would from a real monitor.
"""

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

from ..channels import CHANNELS, STALENESS
from .status import SQI_MIN

# ---------------------------------------------------------------- 1. sensor state
SENSORS = ("map", "bis", "hr", "spo2")
STATES = {0: "OK", 1: "late", 2: "poor quality", 3: "out of range", 4: "no signal"}
LATE_S = 5.0
LOST_S = 30.0


def state(sensor: str, row: Mapping[str, float], last_good_t: float | None, rejected_t: float | None, t: float) -> int:
    """The state code of `sensor` at case time `t`, from the twin's grid row, the time of its newest
    valid record and the time of its newest dropped (out of range) record."""
    if rejected_t is not None and t - rejected_t <= LOST_S and (last_good_t is None or rejected_t > last_good_t):
        return 3
    age = row.get(sensor + STALENESS, math.nan)
    if not age <= LOST_S:
        return 4
    if sensor == "bis" and row.get("sqi", math.inf) < SQI_MIN:
        return 2
    if age > LATE_S:
        return 1
    return 0


def fields(twin, row: Mapping[str, float], t: float) -> dict[str, float]:
    """The fields of the `sensor` point: state and data age of each sensor."""
    out = {}
    for s in SENSORS:
        last = twin.last.get(s)
        out[f"{s}_state"] = float(state(s, row, last[0] if last else None, twin.rejected.get(s), t))
        out[f"{s}_age_s"] = row.get(s + STALENESS, math.nan)
    return out


# ---------------------------------------------------------------- 2. demo faults
ART_TRACKS = tuple(track for name in ("map", "sbp", "dbp") for track, _ in CHANNELS[name].tracks)
FLUSH_MMHG = 320.0   # a flushed line reads the pressure bag (about 300 mmHg): above every valid range
DELAY_S = 10.0


@dataclass(frozen=True)
class Fault:
    label: str
    tracks: tuple[str, ...]
    duration_s: float   # case seconds
    kind: str           # "drop" | "flush" | "delay"


FAULTS = {
    "unplug_bis": Fault("unplug BIS 60 s", ("BIS/BIS", "BIS/SQI"), 60, "drop"),
    "flush_art": Fault("flush arterial line 30 s", ART_TRACKS, 30, "flush"),
    "delay_map": Fault(f"delay MAP {DELAY_S:.0f} s (for 2 min)", ART_TRACKS, 120, "delay"),
}


class Faults:
    """The active demo faults of one replay. `route` gets each message in publishing order and
    returns the messages to publish now: none (dropped or held), the message, or a changed message."""

    def __init__(self) -> None:
        self.until: dict[str, float] = {}           # fault -> case time of its end
        self.held: deque = deque()                  # (due case time, topic, payload) of delayed records

    def start(self, name: str, t: float) -> bool:
        if name not in FAULTS:
            return False
        self.until[name] = t + FAULTS[name].duration_s
        return True

    def clear(self) -> None:
        self.until.clear()

    def state(self, t: float) -> dict[str, float]:
        """Active fault -> case seconds left."""
        return {name: round(end - t) for name, end in self.until.items() if end > t}

    def route(self, t: float, topic: str, payload: dict) -> list[tuple[str, dict]]:
        self.until = {name: end for name, end in self.until.items() if end > t}
        delaying = any(FAULTS[name].kind == "delay" for name in self.until)
        out = []
        while self.held and (self.held[0][0] <= t or not delaying):   # no delay left: send all held, in order
            out.append(self.held.popleft()[1:])
        track = topic.split("/", 3)[3] if topic.count("/") >= 3 and topic.split("/")[2] == "track" else None
        for name in self.until:
            fault = FAULTS[name]
            if track not in fault.tracks:
                continue
            if fault.kind == "drop":
                return out
            if fault.kind == "flush":
                payload = {**payload, "v": FLUSH_MMHG}
            if fault.kind == "delay":
                self.held.append((t + DELAY_S, topic, payload))
                return out
        out.append((topic, payload))
        return out
