"""Replays a VitalDB case's raw records into a twin as if live.

`replay` drives a Twin in-process, as fast as it can: each second of case time it
delivers every record up to that second, then ticks. `replay_mqtt` publishes the
same stream to an MQTT broker (see messages.py) for the twin service, each second
of case time at its own time divided by a speed factor.
The game page can pause the replay and change its speed (topic control/replay, see Pacer),
and inject demo sensor faults (see sensors.Faults). With `fake`, it sends the fake patient of the case
instead (see fake_patient.py), whose pumps the fake patient page controls.
"""

import heapq
import json
import math
import os
import queue
import signal
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .. import vitaldb_cache as vdb
from ..channels import CHANNELS
from ..config import Config
from ..patients import clinical, covariates
from ..pipeline import MODELS_DIR
from . import messages
from .fake_patient import FAKE_OFFSET, FakePatient
from .sensors import FAULTS, Faults
from .twin import Phases, Twin


def load_run(run: str) -> tuple[Config, dict]:
    """A training run's config and models."""
    out = MODELS_DIR / run
    config = Config.from_dict(json.loads((out / "config.json").read_text())["config"])
    return config, joblib.load(out / "models.joblib")


def records(caseid: int, channels: list[str]) -> tuple[list[str], list[tuple[float, str, float]], float]:
    """The case's available tracks, every record of the channels' tracks as
    (t from case start, track, value) in time order, and the case's duration."""
    tracks = sorted({t for n in channels for t, _ in CHANNELS[n].tracks})
    vf = vdb.load_vital(caseid, tracks)
    available = list(vf.get_track_names())
    streams = []
    for track in available:
        recs = vf.find_track(track).recs
        t = np.array([r["dt"] for r in recs], float) - vf.dtstart
        v = np.array([r["val"] for r in recs], float)
        order = np.argsort(t, kind="stable")
        streams.append([(float(t[i]), track, float(v[i])) for i in order])
    return available, list(heapq.merge(*streams, key=lambda r: r[0])), vf.dtend - vf.dtstart


def phases(caseid: int) -> dict[str, float]:
    row = clinical().loc[caseid]
    return {name: float(row[name]) for name in messages.PHASES}


def make_twin(caseid: int, config: Config, models: dict, tracks: list[str]) -> Twin:
    return Twin(config, models, covariates(caseid), tracks, Phases(**phases(caseid)))


def replay(caseid: int, config: Config, models: dict, until: float | None = None) -> pd.DataFrame:
    """The twin's decisions over a case, one row per decision point."""
    tracks, recs, duration = records(caseid, list(config.all_channels))
    twin = make_twin(caseid, config, models, tracks)
    decisions, i = [], 0
    for t in np.arange(0, duration if until is None else until, config.step_s):
        while i < len(recs) and recs[i][0] <= t:
            twin.observe(recs[i][1], recs[i][0], recs[i][2])
            i += 1
        decision = twin.tick(t)
        if decision is not None:
            decisions.append(decision)
    return pd.DataFrame(decisions).set_index("t")


def stream(
    caseid: int, config: Config, start: float, until: float | None = None, out_case: int | None = None
) -> list[tuple[float, str, dict]]:
    """The case's messages for the twin service (see messages.stream), up to case
    time `until` if given; with `out_case`, under that case id (the fake patient)."""
    tracks, recs, duration = records(caseid, list(config.all_channels))
    duration = duration if until is None else min(duration, until)
    return list(
        messages.stream(caseid if out_case is None else out_case, tracks, recs, duration, covariates(caseid),
                        phases(caseid), start, config.step_s)
    )


class Pacer:
    """When each case second goes out: at wall0 + (t - case0) / speed, unless paused.
    A pause or a new speed starts a new segment at the current case time, so the
    case time never jumps."""

    def __init__(self, speed: float, now: float):
        self.speed, self.paused, self.stopped = speed, False, False
        self.wall0, self.case0 = now, 0.0

    def due(self, t: float) -> float:
        return math.inf if self.paused else self.wall0 + (t - self.case0) / self.speed

    def command(self, cmd: dict, t: float, now: float) -> None:
        """Apply a command of the game page; `t` is the case time sent last."""
        match cmd.get("cmd"):
            case "pause":
                self.paused = True
            case "play":
                self.paused = False
            case "speed" if float(cmd.get("speed", 0)) > 0:
                self.speed = float(cmd["speed"])
            case "stop":  # the game page restarts the replay (control.Control.restart)
                self.stopped = True
                return
            case _:
                return
        self.wall0, self.case0 = now, t

    def state(self, caseid: int, t: float) -> dict:
        return {"case": caseid, "t": t, "speed": self.speed, "paused": self.paused}


def replay_mqtt(
    caseid: int,
    config: Config,
    host: str,
    port: int = 1883,
    speed: float = 30.0,
    start: float | None = None,
    until: float | None = None,
    fake: bool = False,
) -> float:
    """Publish a case to an MQTT broker, `speed` times faster than real time (inf:
    as fast as possible). `start` is the epoch time of case time 0 (default now,
    whole seconds). With `fake`, publish the case's fake patient under case id
    FAKE_OFFSET + caseid. Returns `start`."""
    import paho.mqtt.client as mqtt

    start = math.floor(time.time()) if start is None else start
    patient = FakePatient(covariates(caseid), config.step_s) if fake else None
    recorded, caseid = caseid, FAKE_OFFSET + caseid if fake else caseid
    msgs = stream(recorded, config, start, until, out_case=caseid)
    from .control import CONTROL_TOPIC, STATE_TOPIC

    commands: queue.Queue = queue.Queue()
    # a unique id: with one id per case, a second replayer makes the broker drop the first, and the two
    # then take turns on the connection (a "stop" reaches only one of them)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"replayer-{caseid}-{os.getpid()}")
    client.on_connect = lambda c, userdata, flags, rc, props: c.subscribe(CONTROL_TOPIC, qos=1)
    client.on_message = lambda c, userdata, m: commands.put(json.loads(m.payload or b"{}"))
    client.connect(host, port)
    client.loop_start()
    pacer, sent, faults = Pacer(speed, time.monotonic()), 0.0, Faults()
    state = lambda: (pacer.state(caseid, sent) | {"faults": faults.state(sent)}  # noqa: E731
                     | ({"fake": patient.state()} if patient else {}))
    tell = lambda: client.publish(STATE_TOPIC, json.dumps(state()), qos=1, retain=True)  # noqa: E731

    def command(cmd: dict) -> None:
        """A command of the game page: a demo sensor fault, or a command for the Pacer."""
        if cmd.get("cmd") == "pump":   # the fake patient page: a new TCI target for a fake pump
            if patient:
                patient.command(cmd.get("drug", ""), float(cmd.get("target", -1)))
        elif cmd.get("cmd") != "fault":
            pacer.command(cmd, sent, time.monotonic())
        elif cmd.get("fault") == "clear":
            faults.clear()
        elif faults.start(cmd.get("fault", ""), sent):
            fault = FAULTS[cmd["fault"]]
            payload = {"t": start + sent, "fault": cmd["fault"], "label": fault.label, "duration_s": fault.duration_s}
            client.publish(messages.topic(caseid, "fault"), messages.encode(payload), qos=1)

    tell()
    told = time.monotonic()
    # A killed replay must clear its retained meta too: else a twin that starts later opens the
    # case with the old start time, and its case time and phases shift (demo-ui-note, D6).
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
    try:
        for t, topic, payload in msgs:
            while True:  # wait for the due time; check the commands at least every 0.2 s
                while not commands.empty():
                    command(commands.get())
                    tell()
                if pacer.stopped:
                    break
                wait = pacer.due(t) - time.monotonic()
                if wait <= 0:
                    break
                time.sleep(min(wait, 0.2))
            if pacer.stopped:
                break
            changed = patient.route(t, topic, payload) if patient else [(topic, payload)]
            for out_topic, out_payload in (m for c in changed for m in faults.route(t, *c)):
                client.publish(out_topic, messages.encode(out_payload), qos=1, retain=out_topic.endswith("/meta"))
            sent = t
            if time.monotonic() - told > 1:
                tell()
                told = time.monotonic()
    finally:
        # the replay is over (or killed): clear the retained state and meta; QoS 1 keeps the order
        client.publish(STATE_TOPIC, b"", qos=1, retain=True)
        client.publish(messages.topic(caseid, "meta"), b"", qos=1, retain=True).wait_for_publish(timeout=10)
        client.loop_stop()
        client.disconnect()
    return start
