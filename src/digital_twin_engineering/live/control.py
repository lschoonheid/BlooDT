"""The clinician view of the twin (also called the game page): an HTTP API and two static pages,
served by the twin service (`dte serve --game-port`). The engineer view is the Grafana dashboard.

    GET  /                      the clinician view (live/game/index.html)
    GET  /fake                  the fake patient view: the same page, whose pump buttons control the fake patient
    GET  /api/info              the run, its alert threshold, the smallest target change, the Grafana URL
    GET  /api/cases             cases in InfluxDB, and the cases the twin runs now
    GET  /api/window?case=&at=  the last 15 min and the next 10 min around the anchor, in case seconds
    GET  /api/events?case=&at=  the events from the case start to the anchor, and the score
    POST /api/whatif            {"case", "drug", "factor"}: the twin's forecast with a changed TCI target
    POST /api/replay            {"cmd": "pause" | "play" | "speed", "speed"}: sent to the replayer over MQTT
                                {"cmd": "restart", "case", "speed"}: replay the case again from case time 0
                                {"cmd": "fault", "fault": <name in sensors.FAULTS> | "clear"}: a demo sensor fault
                                {"cmd": "pump", "drug", "target"}: a TCI target for the fake patient's pump
                                {"cmd": "restart", "case", "speed", "fake": true}: start the fake patient of the case
    GET  /api/replay            the last state that the replayer published
    GET  /flow                  the dataflow page (live/game/flow.html): the architecture with live rates
    GET  /api/flow              counters of the dataflow since the start of the service (see Counters)

The anchor is the newest case second in InfluxDB (at=live), or case minute `at`.
All times in the answers are case seconds (time since the start of the recording).
The what-if runs in the service loop (see service.serve), so it never races the replay.
"""

import csv
import io
import json
import math
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import messages
from .fake_patient import DRUGS, FAKE_OFFSET
from .sensors import FAULTS, SENSORS, STATES

GAME = Path(__file__).parent / "game" / "index.html"
FLOW = Path(__file__).parent / "game" / "flow.html"
CONTROL_TOPIC = "control/replay"          # page -> replayer
STATE_TOPIC = "control/replay/state"      # replayer -> page (retained)
BEFORE_S, AFTER_S = 900, 600              # the window around the anchor
HYPOTENSION_MAP, HYPOTENSION_S = 65.0, 60  # MAP below 65 for at least 60 s
EARLY_S = 300                             # an alert counts as early within 5 min before the onset
FACE_HOLD_S = 60                          # a face change counts after it holds 60 s
SENSOR_HOLD_S = 20                        # a sensor state change counts after it holds 20 s


# ---------------------------------------------------------------- InfluxDB (Flux over HTTP, no client library)
@dataclass
class Influx:
    url: str
    token: str
    org: str
    bucket: str

    def query(self, flux: str, timed: bool = True) -> list[dict]:
        request = urllib.request.Request(
            f"{self.url.rstrip('/')}/api/v2/query?org={self.org}", flux.encode(),
            {"Authorization": f"Token {self.token}", "Accept": "application/csv", "Content-type": "application/vnd.flux"})
        with urllib.request.urlopen(request, timeout=30) as response:
            text = response.read().decode()
        return [r for r in csv.DictReader(io.StringIO(text)) if r.get("_time") or (not timed and r.get("_value"))]

    def rows(self, case: str, measurement: str, start: float, stop: float, where: str = "", every: str = "") -> list[dict]:
        """One row per time (fields pivoted), between epoch `start` and `stop`."""
        extra = f" and ({where})" if where else ""
        window = f" |> aggregateWindow(every: {every}, fn: last, createEmpty: false)" if every else ""
        flux = (f'from(bucket: "{self.bucket}") |> range(start: {_rfc3339(start)}, stop: {_rfc3339(stop)})\n'
                f'  |> filter(fn: (r) => r._measurement == "{measurement}" and r.case == "{case}"{extra}){window}\n'
                '  |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value") |> group() |> sort(columns: ["_time"])')
        return [{k: _value(v) for k, v in r.items() if not k.startswith("_") or k == "_time"} | {"_t": _epoch(r["_time"])}
                for r in self.query(flux)]

    def delete(self, case: str) -> None:
        """Delete all points of a case: two replays of one case must not mix (demo-ui-note, D5)."""
        body = json.dumps({"start": "1970-01-01T00:00:00Z", "stop": "2100-01-01T00:00:00Z", "predicate": f'case="{case}"'})
        request = urllib.request.Request(
            f"{self.url.rstrip('/')}/api/v2/delete?org={self.org}&bucket={self.bucket}", body.encode(),
            {"Authorization": f"Token {self.token}", "Content-Type": "application/json"})
        urllib.request.urlopen(request, timeout=60).close()

    def queries_by_client(self) -> dict[str, float]:
        """Flux queries that InfluxDB answered since its start, by client (its /metrics, Prometheus text).
        Grafana's Flux data source is "influxdb-client-go"; the twin and the scripts are "Python-urllib"."""
        with urllib.request.urlopen(f"{self.url.rstrip('/')}/metrics", timeout=5) as response:
            text = response.read().decode()
        out: dict[str, float] = {}
        for line in text.splitlines():
            if line.startswith("http_api_requests_total{") and 'path="/api/v2/query"' in line:
                agent = line.split('user_agent="', 1)[1].split('"', 1)[0] if 'user_agent="' in line else "?"
                out[agent] = out.get(agent, 0) + float(line.rsplit(" ", 1)[1])
        return out

    def edge(self, case: str, fn: str) -> float | None:
        """Epoch of the first or last status point of the case."""
        flux = (f'from(bucket: "{self.bucket}") |> range(start: 0, stop: 2100-01-01T00:00:00Z)\n'
                f'  |> filter(fn: (r) => r._measurement == "status" and r.case == "{case}" and r._field == "code") |> {fn}()')
        rows = self.query(flux)
        return _epoch(rows[0]["_time"]) if rows else None

    def cases(self) -> list[str]:
        flux = f'import "influxdata/influxdb/schema"\nschema.tagValues(bucket: "{self.bucket}", tag: "case")'
        return sorted({r["_value"] for r in self.query(flux, timed=False)}, key=int)


def _rfc3339(epoch: float) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _epoch(iso: str) -> float:
    from datetime import datetime
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def _value(v: str):
    if v == "":
        return math.nan
    if v in ("true", "false"):
        return v == "true"
    try:
        return float(v)
    except ValueError:
        return v


# ---------------------------------------------------------------- window and events (pure functions, tested)
def episodes(times: list[float], maps: list[float], step_s: float = 10) -> list[tuple[float, float]]:
    """(onset, end) of each run of MAP < 65 that lasts at least HYPOTENSION_S; rows are `step_s` apart."""
    out, start, last = [], None, None
    for t, m in zip(times, maps):
        if m == m and m < HYPOTENSION_MAP:
            start = t if start is None else start
            last = t
            continue
        if start is not None and last + step_s - start >= HYPOTENSION_S:
            out.append((start, last + step_s))
        start = None
    if start is not None and last + step_s - start >= HYPOTENSION_S:
        out.append((start, last + step_s))
    return out


def rising(times: list[float], flags: list[bool]) -> list[float]:
    """Times where a flag goes from off to on."""
    out, before = [], False
    for t, f in zip(times, flags):
        if f and not before:
            out.append(t)
        before = bool(f)
    return out


def face_changes(times: list[float], codes: list[float], hold_s: float = FACE_HOLD_S) -> list[tuple[float, int]]:
    """(time, new code) of each face (or sensor state) change that holds at least `hold_s`."""
    out, shown, candidate, since = [], None, None, None
    for t, c in zip(times, codes):
        if c != c:
            continue
        c = int(round(c))
        if c != candidate:
            candidate, since = c, t
        if candidate != shown and t - since >= hold_s:
            shown = candidate
            out.append((since, shown))
    return out


def score(onsets: list[float], alerts: list[float]) -> dict:
    """Early warnings: an alert within EARLY_S before an onset. Lead time = onset - first such alert.
    A false alarm: an alert with no onset in the EARLY_S after it."""
    early, leads = 0, []
    for onset in onsets:
        before = [a for a in alerts if onset - EARLY_S <= a < onset]
        if before:
            early += 1
            leads.append(onset - min(before))
    false = sum(1 for a in alerts if not any(a <= o <= a + EARLY_S for o in onsets))
    return {"episodes": len(onsets), "early": early, "mean_lead_s": sum(leads) / len(leads) if leads else None,
            "alerts": len(alerts), "false_alarms": false}


# ---------------------------------------------------------------- counters of the dataflow page
@dataclass
class Counters:
    """Counts since the start of the service; the dataflow page turns them into rates."""
    started: float = field(default_factory=time.time)
    mqtt: dict = field(default_factory=dict)     # message kind (meta, track, event, clock, end, control) -> n
    influx: dict = field(default_factory=dict)   # measurement -> points written
    api: dict = field(default_factory=dict)      # API path (and what-if, restart) -> requests
    flushes: int = 0

    def add(self, table: dict, key: str, n: int = 1) -> None:
        table[key] = table.get(key, 0) + n


class CountingSink:
    """Wraps the twin's InfluxDB sink and counts the points per measurement."""

    def __init__(self, sink, counters: Counters):
        self.sink, self.counters = sink, counters

    def write(self, points) -> None:
        for p in points:
            self.counters.add(self.counters.influx, p.measurement)
        self.sink.write(points)

    def flush(self) -> None:
        self.counters.flushes += 1
        self.sink.flush()


# ---------------------------------------------------------------- the API
@dataclass
class Control:
    influx: Influx
    call: object                    # call(fn) runs fn in the service loop and returns its result
    publish: object                 # publish(topic, payload dict or None, retain=False)
    replay_state: dict = field(default_factory=dict)
    replayer: list[str] = field(default_factory=list)   # "dte publish --run ... --host ... --port ..." (no case)
    info: dict = field(default_factory=dict)            # GET /api/info: run, alert threshold, min change, Grafana URL
    child: subprocess.Popen | None = None               # the replayer that the restart button started
    counters: Counters = field(default_factory=Counters)

    def flow(self) -> dict:
        """The counters, the twin's cases and the run's set-up, for the dataflow page."""
        def setup(svc):
            c = svc.config
            return {"cases": {str(k): round(v.twin.t or 0, 1) for k, v in svc.cases.items()},
                    "experts": [e["name"] for e in c.experts], "targets": list(c.targets), "horizons_s": list(c.horizons_s),
                    "decision_every_s": c.decision_every_s, "channels": list(c.channels), "alert": svc.alert_threshold}
        try:
            twin = self.call(setup, timeout=3)
        except Exception:  # noqa: BLE001  (the page still shows the counters)
            twin = {}
        run = self.replayer[self.replayer.index("--run") + 1] if "--run" in self.replayer else None
        try:
            queries = self.influx.queries_by_client()
        except Exception:  # noqa: BLE001  (an InfluxDB without /metrics: the page shows no Grafana rate)
            queries = {}
        k = self.counters
        return {"t": time.time(), "uptime_s": round(time.time() - k.started, 1), "run": run, "mqtt": k.mqtt,
                "influx": k.influx, "api": k.api, "flushes": k.flushes, "replay": self.replay_state, "twin": twin,
                "influx_queries": queries}

    def restart(self, case: str, speed: float, fake: bool = False) -> dict:
        """Replay `case` again from case time 0: stop the replayer, close the case in the twin,
        delete its points, clear its retained meta, and start a new replayer.
        With `fake`, start the case's fake patient (case id FAKE_OFFSET + case) instead."""
        if not self.replayer:
            raise ValueError("the twin service has no replayer command")
        self.publish(CONTROL_TOPIC, {"cmd": "stop"})       # any replayer of this broker (new code)
        for _ in range(50):                                 # its last act: clear the retained state
            if not self.replay_state:
                break
            time.sleep(0.1)
        if self.child and self.child.poll() is None:       # an old replayer without "stop"
            self.child.terminate()
            self.child.wait(timeout=10)
        time.sleep(1.5)                                     # a running replayer sends its state each second
        if self.replay_state:
            raise ValueError("a replayer still runs and does not stop (old code?): stop it, then restart")
        out = str(FAKE_OFFSET + int(case)) if fake else case
        self.call(lambda svc: svc.close(int(out)))         # writes out the buffer first
        self.influx.delete(out)
        self.publish(messages.topic(int(out), "meta"), None, retain=True).wait_for_publish(timeout=5)
        command = [*self.replayer, case, "--speed", str(speed), *(["--fake"] if fake else [])]
        self.child = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        return {"restarted": int(out), "speed": speed, "pid": self.child.pid}

    def live_cases(self) -> list[str]:
        """The cases that the twin runs now (empty if the twin loop does not answer)."""
        try:
            return self.call(lambda svc: sorted(map(str, svc.cases)))
        except Exception:  # noqa: BLE001
            return []

    def anchor(self, case: str, at: str) -> tuple[float, float]:
        """(case start, anchor) in epoch s."""
        first = self.influx.edge(case, "first")
        if first is None:
            raise LookupError(f"no data for case {case}")
        last = self.influx.edge(case, "last")
        if at in ("", "live"):
            return first, last
        return first, min(first + float(at) * 60, last)  # not past the newest data

    def window(self, case: str, at: str) -> dict:
        first, anchor = self.anchor(case, at)
        lo, hi = anchor - BEFORE_S, anchor + AFTER_S
        status = self.influx.rows(case, "status", lo, anchor + 1, every="10s",
                                  where='r._field == "code" or r._field == "map" or r._field == "bis" or r._field == "hr" or r._field == "spo2"')
        warning = self.influx.rows(case, "warning", lo, anchor + 1)
        forecast = self.influx.rows(case, "forecast", lo, hi + 1, where='(r._field == "map_1min" or r._field == "bis")')
        flags = self.influx.rows(case, "deviation", lo, anchor + 1, where='r._field == "flagged" and r._value == true')
        pumps = self.influx.rows(case, "vitals", anchor - 120, anchor + 1,
                                 where='r._field == "propofol_target" or r._field == "remifentanil_target"')
        fidelity = self.influx.query(
            f'from(bucket: "{self.influx.bucket}") |> range(start: {_rfc3339(first)}, stop: {_rfc3339(anchor + 1)})\n'
            f'  |> filter(fn: (r) => r._measurement == "forecast_fidelity" and r.case == "{case}" and r.horizon == "300"'
            ' and (r._field == "rmse_case" or r._field == "rmse_case_persistence")) |> last()')
        suggestion = self.suggestion(case, anchor)
        sensor = (self.influx.rows(case, "sensor", anchor - 10, anchor + 1) or [{}])[-1]
        rel = lambda r: round(r["_t"] - first, 1)  # noqa: E731
        decided = [rel(r) for r in warning]
        last_decision = decided[-1] if decided else None
        # the newest forecast path: one point per horizon from the last decision; "past" = made 5 min earlier
        path = [{"t": rel(r), "map": r.get("map_1min"), "bis": r.get("bis")} for r in forecast
                if last_decision is not None and abs(rel(r) - last_decision - float(r.get("horizon", "nan"))) < 0.5]
        trust = {}
        for r in fidelity:
            trust.setdefault(r["signal"].removesuffix("_1min").upper(), {})[r["_field"]] = float(r["_value"])
        return {
            "case": case, "at": at, "start": first, "now": round(anchor - first, 1), "live": at in ("", "live"),
            "status": [{"t": rel(r), **{k: r.get(k) for k in ("code", "map", "bis", "hr", "spo2")}} for r in status],
            "risk": [{"t": rel(r), "p": r.get("p@300"), "alert": r.get("alert")} for r in warning],
            "forecast": path,
            "flags": [{"t": rel(r), "signal": r.get("signal")} for r in flags],
            "targets": {d: next((r[f"{d}_target"] for r in reversed(pumps) if r.get(f"{d}_target") == r.get(f"{d}_target")), None)
                        for d in ("propofol", "remifentanil")},
            "trust": {s: round(100 * (1 - v["rmse_case"] / v["rmse_case_persistence"]), 1)
                      for s, v in trust.items() if len(v) == 2 and v["rmse_case_persistence"] > 0},
            "suggestion": suggestion,
            "sensors": {s: {"state": sensor.get(f"{s}_state"), "age_s": sensor.get(f"{s}_age_s")} for s in SENSORS},
        }

    SUGGESTION_FIELDS = ("p_decrease", "p_hold", "p_increase", "setting", "setting_decrease", "setting_increase",
                         "effect_decrease.map@300", "effect_increase.map@300", "effect_decrease.bis@300", "effect_increase.bis@300")

    def suggestion(self, case: str, anchor: float) -> dict:
        """The twin's last suggestion per drug (within 2 min before the anchor), for the simulated TCI panel
        of the clinician view: drug -> {field: value, "t": epoch}. Read only: nothing goes to a pump."""
        rows = self.influx.query(
            f'from(bucket: "{self.influx.bucket}") |> range(start: {_rfc3339(anchor - 120)}, stop: {_rfc3339(anchor + 1)})\n'
            f'  |> filter(fn: (r) => r._measurement == "suggestion" and r.case == "{case}") |> last()')
        out: dict = {}
        for r in rows:
            if r["_field"] in self.SUGGESTION_FIELDS:
                out.setdefault(r["drug"], {})[r["_field"]] = _value(r["_value"])
                out[r["drug"]]["t"] = _epoch(r["_time"])
        return out

    def events(self, case: str, at: str) -> dict:
        first, anchor = self.anchor(case, at)
        status = self.influx.rows(case, "status", first, anchor + 1, every="10s", where='r._field == "code" or r._field == "map"')
        warning = self.influx.rows(case, "warning", first, anchor + 1, where='r._field == "alert"')
        flags = self.influx.rows(case, "deviation", first, anchor + 1, where='r._field == "flagged" and r._value == true')
        t = [r["_t"] - first for r in status]
        onsets = [on for on, _ in episodes(t, [r.get("map", math.nan) for r in status])]
        alerts = rising([r["_t"] - first for r in warning], [bool(r.get("alert")) for r in warning])
        events = [{"t": on, "kind": "hypotension", "text": "MAP below 65"} for on in onsets]
        events += [{"t": a, "kind": "alert", "text": "ALERT: hypotension likely within 5 min"} for a in alerts]
        events += [{"t": s, "kind": "face", "code": c} for s, c in face_changes(t, [r.get("code", math.nan) for r in status])]
        events += [{"t": round(r["_t"] - first, 1), "kind": "flag", "text": f"unexplained change: {r.get('signal', '').upper()}"} for r in flags]
        faults = self.influx.rows(case, "fault", first, anchor + 1)
        events += [{"t": round(r["_t"] - first, 1), "kind": "fault",
                    "text": f"injected: {FAULTS[r['fault']].label if r.get('fault') in FAULTS else r.get('fault')}"} for r in faults]
        sensor = self.influx.rows(case, "sensor", first, anchor + 1, every="10s", where='r._field =~ /_state$/')
        ts = [r["_t"] - first for r in sensor]
        for s in SENSORS:
            changes = face_changes(ts, [r.get(f"{s}_state", math.nan) for r in sensor], SENSOR_HOLD_S)
            changes = changes[1:] if changes and changes[0][1] == 0 else changes   # the first state, if OK, is no news
            events += [{"t": round(at, 1), "kind": "sensor", "code": c, "text": f"{s.upper()} sensor: {STATES[c]}"} for at, c in changes]
        return {"now": round(anchor - first, 1), "events": sorted(events, key=lambda e: e["t"]), "score": score(onsets, alerts)}


def handler(control: Control):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet: the twin log stays readable
            pass

        def _send(self, code: int, body, kind: str = "application/json") -> None:
            data = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _try(self, fn) -> None:
            try:
                self._send(200, _finite(fn()))
            except LookupError as e:
                self._send(404, {"error": str(e)})
            except ValueError as e:
                self._send(409, {"error": str(e)})

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path.startswith("/api/") and url.path != "/api/flow":
                control.counters.add(control.counters.api, url.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            match url.path:
                case "/" | "/index.html" | "/fake":   # /fake: the page reads its path and runs as the fake patient view
                    self._send(200, GAME.read_bytes(), "text/html; charset=utf-8")
                case "/flow" | "/flow.html":
                    self._send(200, FLOW.read_bytes(), "text/html; charset=utf-8")
                case "/api/info":
                    self._send(200, _finite(control.info))
                case "/api/flow":
                    self._try(control.flow)
                case "/api/cases":
                    self._try(lambda: {"cases": control.influx.cases(), "live": control.live_cases()})
                case "/api/window":
                    self._try(lambda: control.window(q.get("case", ""), q.get("at", "live")))
                case "/api/events":
                    self._try(lambda: control.events(q.get("case", ""), q.get("at", "live")))
                case "/api/replay":
                    self._send(200, control.replay_state)
                case _:
                    self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            path = urlparse(self.path).path
            control.counters.add(control.counters.api, path + (f" {body['cmd']}" if "cmd" in body else ""))
            match path:
                case "/api/whatif":
                    case, drug, factor = int(body["case"]), body["drug"], float(body["factor"])
                    self._try(lambda: control.call(lambda svc: svc.whatif(case, drug, factor)))
                case "/api/replay" if body.get("cmd") == "restart":
                    case, speed = str(int(body["case"])), float(body.get("speed", 10))
                    self._try(lambda: control.restart(case, speed, bool(body.get("fake"))))
                case "/api/replay":
                    command = {k: body[k] for k in ("cmd", "speed", "fault", "drug", "target") if k in body}
                    if command.get("cmd") == "pump" and (command.get("drug") not in DRUGS
                                                         or not 0 <= float(command.get("target", -1)) <= 20):
                        self._send(409, {"error": "a pump command needs a drug and a target from 0 to 20"})
                        return
                    if command.get("cmd") == "fault" and command.get("fault") not in (*FAULTS, "clear"):
                        self._send(409, {"error": f"unknown fault {command.get('fault')!r}"})
                        return
                    control.publish(CONTROL_TOPIC, command)
                    self._send(200, {"sent": command})
                case _:
                    self._send(404, {"error": "not found"})

    return Handler


def _finite(x):
    """JSON has no NaN: NaN and inf become null."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


class _Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        """A browser that closes the connection early is no error: keep the twin log readable."""
        import sys
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            super().handle_error(request, client_address)


def start(control: Control, host: str, port: int) -> ThreadingHTTPServer:
    """Serve the clinician view, the dataflow page and the API in a background thread."""
    server = _Server((host, port), handler(control))
    threading.Thread(target=server.serve_forever, daemon=True, name="game-http").start()
    return server
