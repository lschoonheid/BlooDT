"""The fake patient: a recorded case whose pumps you control, to test how the twin reacts.

It is a hybrid patient (option A of the discussion on 2026-12-03):

    fake vital = recorded vital + (patient model with the fake pumps - patient model with the recorded pumps)

So the fake patient keeps the recording's noise, surgery events and hypotension episodes, and adds the
drug effect of the difference between your TCI targets and the anaesthetist's. Before your first
command for a drug, its fake pump follows the recording, and the difference is zero.

The patient model is AnestheSIM with the Bouillon BIS surface and the separable (turnover) MAP model.
The twin's what-ifs use AnestheSIM with the Greco surface and the unified MAP model, so the twin does
not check itself against its own model. Both use the same PK models (Schnider, Minto) and the same TCI.

The replayer runs it (`dte publish <case> --fake`) and publishes under the case id FAKE_OFFSET + case,
so the fake and the recorded data never mix. The fake patient page (/fake) sends the pump commands:
{"cmd": "pump", "drug": "propofol" | "remifentanil", "target": ug/mL or ng/mL} on control/replay.

What changes in the records it sends:
- BIS: + the BIS difference; MAP, SBP, DBP and NIBP: + the MAP difference; HR: + the HR difference
- the pump's TCI target (CT): your target; its Ce (CE): + the Ce difference
- the pump's volume (VOL): + the extra volume of the fake pump (can be negative: less drug)
"""

import math

from ..channels import CHANNELS, DoseCounter
from ..experts.anesthesim import AnestheSimExpert
from ..patients import Covariates

FAKE_OFFSET = 900_000           # fake case id = FAKE_OFFSET + recorded case id
DRUGS = ("propofol", "remifentanil")
PATIENT_MODEL = dict(bis_model="bouillon", map_model="separable")


def tracks(*channels: str) -> set[str]:
    return {track for name in channels for track, _ in CHANNELS[name].tracks}


BIS_TRACKS = tracks("bis")
PRESSURE_TRACKS = tracks("map", "sbp", "dbp", "nibp_map")
HR_TRACKS = tracks("hr")
PUMP = {d: {"target": tracks(f"{d}_target"), "ce": tracks(f"{d}_ce_pump"), "volume": dict(CHANNELS[f"{d}_dose"].tracks)}
        for d in DRUGS}   # volume: track -> drug amount per mL


class FakePatient:
    def __init__(self, covariates: Covariates, step_s: float = 1.0):
        self.step_s = step_s
        self.kept = AnestheSimExpert("fake_kept", **PATIENT_MODEL)        # the recorded pumps
        self.steered = AnestheSimExpert("fake_steered", **PATIENT_MODEL)  # the fake pumps
        self.kept.reset(covariates, step_s)
        self.steered.reset(covariates, step_s)
        self.counters = {d: DoseCounter() for d in DRUGS}
        self.total = dict.fromkeys(DRUGS, math.nan)     # recorded volume so far (mL), as resolved
        self.counted: dict[str, float | None] = dict.fromkeys(DRUGS)   # recorded volume that the models got (mL)
        self.target: dict[str, float | None] = dict.fromkeys(DRUGS)   # None: the fake pump follows the recording
        self.extra_ml = dict.fromkeys(DRUGS, 0.0)       # fake pump volume minus recorded volume
        self.delta = {"bis": 0.0, "map": 0.0, "hr": 0.0, "propofol_ce": 0.0, "remifentanil_ce": 0.0}

    def command(self, drug: str, target: float) -> bool:
        """Set the fake pump's TCI target from now on."""
        if drug not in DRUGS or not (0 <= target <= CHANNELS[f"{drug}_target"].valid[1]):
            return False
        self.target[drug] = float(target)
        return True

    def state(self) -> dict:
        return {"targets": dict(self.target), "delta": {k: round(v, 2) for k, v in self.delta.items()}}

    def step(self) -> None:
        """One grid step: both models get the recorded doses, except where a fake target is set."""
        recorded = {}
        for d in DRUGS:
            total, counted = self.total[d], self.counted[d]
            if not math.isfinite(total):
                recorded[d] = 0.0
                continue
            # the first resolved total is what the pump gave before the replay: not a dose of this step
            dose_ml = 0.0 if counted is None else total - counted
            self.counted[d] = total
            recorded[d] = max(dose_ml, 0.0) * self._per_ml(d)
        inputs = {"propofol_dose": 0.0, "remifentanil_dose": 0.0, "norepinephrine_dose": 0.0,
                  "sevoflurane_et": 0.0, "desflurane_et": 0.0}
        kept = self.kept._advance(inputs | {f"{d}_dose": recorded[d] for d in DRUGS})
        steered_doses = {}
        for d in DRUGS:
            target = self.target[d]
            steered_doses[d] = recorded[d] if target is None else self.steered._tci_rate(d, target) * self.step_s
            self.extra_ml[d] += (steered_doses[d] - recorded[d]) / self._per_ml(d)
        steered = self.steered._advance(inputs | {f"{d}_dose": steered_doses[d] for d in DRUGS})
        self.delta = {k: steered[k] - kept[k] for k in self.delta}

    def _per_ml(self, drug: str) -> float:
        return next(iter(PUMP[drug]["volume"].values()))

    def record(self, track: str, t: float, v: float) -> float:
        """The value of a recorded record that the fake patient sends instead."""
        for d in DRUGS:
            if track in PUMP[d]["volume"]:
                for _, total, _ in self.counters[d].add(t, v):
                    self.total[d] = total
                return v + self.extra_ml[d]
            if track in PUMP[d]["target"] and self.target[d] is not None:
                return self.target[d]
            if track in PUMP[d]["ce"]:
                return max(v + self.delta[f"{d}_ce"], 0.0)
        if track in BIS_TRACKS:
            return min(max(v + self.delta["bis"], 0.0), 100.0)
        if track in PRESSURE_TRACKS:
            return v + self.delta["map"]
        if track in HR_TRACKS:
            return v + self.delta["hr"]
        return v

    def route(self, t: float, topic: str, payload: dict) -> list[tuple[str, dict]]:
        """A message of the recorded stream -> the message of the fake patient (a clock steps the models)."""
        parts = topic.split("/", 3)
        if parts[2] == "clock":
            self.step()
        if parts[2] == "track" and payload:
            payload = {**payload, "v": self.record(parts[3], payload["t"], payload["v"])}
        return [(topic, payload)]
