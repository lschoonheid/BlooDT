"""Anaesthesia status as a face: one state per second from what the monitors show now.

The main signal is BIS (depth of hypnosis). MAP, HR and SpO2 can override it with
"critical". MAP below 65 mmHg adds a hypotension badge, but does not change the face.

States (`code` in InfluxDB; the Grafana panels map it to the face and the name):

    0  ❔  Unknown      no valid BIS, and the pumps' models show anaesthetic in the patient
    1  😀  Awake        BIS > 80, or no BIS and no anaesthetic (before induction, after the case)
    2  😌  Sedated      60 < BIS <= 80
    3  😴  Anaesthetised (target)   40 <= BIS <= 60
    4  😵  Too deep     20 <= BIS < 40
    5  🥶  Very deep    BIS < 20 (burst suppression is likely)
    6  ☠️  Critical     MAP < 40 mmHg, HR < 30 /min or SpO2 < 80 %
                        (MAP only after LINE_SETTLED_S of arterial line: a new line reads
                        20-30 mmHg while it is connected and zeroed, see task03 of evaluation-01)

Each signal is the median of its fresh values (staleness <= FRESH_S) over the last
SMOOTH_S seconds, so single artefacts and BIS jitter do not make the face flicker.

Baseline of the healthy, awake patient:
- population norms (NORMS) are always available;
- the patient's own awake values are the medians of MAP, HR and BIS over all seconds
  in state "Awake" so far: before induction and after the anaesthesia ends.
  Most VitalDB cases start after induction, so this is often empty (NaN) until the end.
"""

import math
from collections import deque
from collections.abc import Mapping
from statistics import median

from ..channels import STALENESS

# code -> (face, name); the same table is in the value mappings of grafana/dashboards/twin.json
STATES = {
    0: ("❔", "Unknown"),
    1: ("😀", "Awake"),
    2: ("😌", "Sedated"),
    3: ("😴", "Anaesthetised (target)"),
    4: ("😵", "Too deep"),
    5: ("🥶", "Very deep"),
    6: ("☠️", "Critical"),
}

BIS_AWAKE = 80      # above: awake
BIS_SEDATED = 60    # above: sedated
BIS_TARGET = 40     # from here to BIS_SEDATED: target range of general anaesthesia
BIS_TOO_DEEP = 20   # from here to BIS_TARGET: too deep; below: very deep
SQI_MIN = 50        # BIS with a lower signal quality index (%) is not used

CRITICAL_BELOW = {"map": 40.0, "hr": 30.0, "spo2": 80.0}
HYPOTENSION_MAP = 65.0
LINE_SETTLED_S = 300  # seconds of fresh MAP before a low MAP can mean "critical"
# Pump TCI models (Ce) below both values: no anaesthetic in the patient (ug/mL, ng/mL)
NO_DRUG_BELOW = {"propofol_ce_pump": 0.2, "remifentanil_ce_pump": 0.2}

# Healthy awake adult, at rest (population reference ranges)
NORMS = {"bis": (90.0, 100.0), "map": (70.0, 105.0), "hr": (60.0, 100.0), "spo2": (95.0, 100.0)}

FRESH_S = 10.0
SMOOTH_S = 30
SIGNALS = ("bis", "map", "hr", "spo2")
BASELINE_SIGNALS = ("bis", "map", "hr")


def classify(v: Mapping[str, float], no_drug: bool, line_settled: bool = True) -> int:
    """The state code from smoothed values `v` (NaN: not observed), whether the
    patient has no anaesthetic on board, and whether the arterial line has settled."""
    for signal, limit in CRITICAL_BELOW.items():
        if signal == "map" and not line_settled:
            continue
        if v.get(signal, math.nan) < limit:
            return 6
    bis = v.get("bis", math.nan)
    if not math.isfinite(bis):
        return 1 if no_drug else 0
    if bis > BIS_AWAKE:
        return 1
    if bis > BIS_SEDATED:
        return 2
    if bis >= BIS_TARGET:
        return 3
    if bis >= BIS_TOO_DEEP:
        return 4
    return 5


class StatusTracker:
    """Feed it every grid row of one case (`update`); it returns the status fields."""

    def __init__(self, step_s: float = 1.0) -> None:
        n = max(1, round(SMOOTH_S / step_s))
        self.recent = {s: deque(maxlen=n) for s in SIGNALS}
        self.awake = {s: [] for s in BASELINE_SIGNALS}
        self.awake_steps = 0
        self.map_steps = 0  # grid steps with a fresh MAP so far (the arterial line in use)
        self.step_s = step_s

    def _fresh(self, row: Mapping[str, float], signal: str) -> float:
        value = row.get(signal, math.nan)
        if not (value == value) or row.get(signal + STALENESS, math.inf) > FRESH_S:
            return math.nan
        if signal == "bis" and row.get("sqi", math.inf) < SQI_MIN:  # no SQI channel: keep BIS
            return math.nan
        return value

    def update(self, row: Mapping[str, float]) -> dict[str, float | bool]:
        for s in SIGNALS:
            value = self._fresh(row, s)
            if math.isfinite(value):
                self.recent[s].append(value)
                self.map_steps += s == "map"
            elif self.recent[s]:
                self.recent[s].popleft()  # a gap empties the window, so old values age out
        smoothed = {s: median(q) if q else math.nan for s, q in self.recent.items()}
        no_drug = all(not (row.get(c, math.nan) >= limit) for c, limit in NO_DRUG_BELOW.items())
        code = classify(smoothed, no_drug, self.map_steps * self.step_s >= LINE_SETTLED_S)
        if code == 1:
            self.awake_steps += 1
            for s in BASELINE_SIGNALS:
                if math.isfinite(smoothed[s]):
                    self.awake[s].append(smoothed[s])
        fields: dict[str, float | bool] = {
            "code": float(code),
            "hypotension": bool(smoothed["map"] < HYPOTENSION_MAP),
            "no_drug": no_drug,
        }
        fields |= {s: smoothed[s] for s in SIGNALS}
        fields |= {f"awake_{s}": median(self.awake[s]) if self.awake[s] else math.nan for s in BASELINE_SIGNALS}
        fields["awake_s"] = self.awake_steps * self.step_s
        return fields
