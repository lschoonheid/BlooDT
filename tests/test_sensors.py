from digital_twin_engineering import stages
from digital_twin_engineering.live import influx, messages, replayer, service
from digital_twin_engineering.live.control import face_changes
from digital_twin_engineering.live.sensors import FAULTS, FLUSH_MMHG, Faults, state
from test_service import CASE, NO_MODELS, START, small_config

ROW = {"bis": 50.0, "bis__staleness": 1.0, "sqi": 90.0}


# ---------------------------------------------------------------- sensor state
def test_state_ok_late_lost():
    assert state("bis", ROW, 99.0, None, 100.0) == 0
    assert state("bis", ROW | {"bis__staleness": 12.0}, 88.0, None, 100.0) == 1
    assert state("bis", ROW | {"bis__staleness": 45.0}, 55.0, None, 100.0) == 4
    assert state("bis", {}, None, None, 100.0) == 4   # no record yet


def test_state_poor_quality_only_for_bis():
    assert state("bis", ROW | {"sqi": 20.0}, 99.0, None, 100.0) == 2
    assert state("hr", {"hr": 70.0, "hr__staleness": 1.0, "sqi": 20.0}, 99.0, None, 100.0) == 0


def test_state_out_of_range_while_dropped_records_are_newer():
    row = {"map": 80.0, "map__staleness": 20.0}
    assert state("map", row, 80.0, 99.0, 100.0) == 3
    assert state("map", row | {"map__staleness": 0.0}, 100.0, 99.0, 100.0) == 0   # a valid record again


def test_sensor_changes_hold_20_s():
    t = list(range(0, 100, 10))
    codes = [0, 0, 4, 0, 0, 1, 1, 1, 0, 0]   # 10 s of "no signal" is a flicker; "late" from 50 to 70 s holds
    assert face_changes(t, codes, hold_s=20) == [(50, 1)]


# ---------------------------------------------------------------- demo faults
def track(name, t, v=1.0):
    return messages.topic(CASE, "track", name), {"t": START + t, "v": v}


def test_unplug_drops_bis_only_for_its_duration():
    f = Faults()
    assert f.start("unplug_bis", 100)
    assert f.route(100, *track("BIS/BIS", 100)) == []
    assert f.route(101, *track("Solar8000/HR", 101)) == [track("Solar8000/HR", 101)]
    assert f.state(130) == {"unplug_bis": 30}
    assert f.route(160, *track("BIS/BIS", 160)) == [track("BIS/BIS", 160)]   # 60 s later: plugged in again
    assert f.state(160) == {}


def test_flush_sets_the_line_to_the_pressure_bag():
    f = Faults()
    f.start("flush_art", 0)
    assert f.route(1, *track("Solar8000/ART_MBP", 1, 80.0)) == [track("Solar8000/ART_MBP", 1, FLUSH_MMHG)]
    assert f.route(1, *track("Solar8000/NIBP_MBP", 1, 80.0)) == [track("Solar8000/NIBP_MBP", 1, 80.0)]


def test_delay_holds_records_and_keeps_their_order():
    f = Faults()
    f.start("delay_map", 0)
    assert f.route(0, *track("Solar8000/ART_MBP", 0)) == []
    assert f.route(2, *track("Solar8000/ART_MBP", 2)) == []
    out = f.route(10, messages.topic(CASE, "clock"), {"t": START + 10})
    assert out == [track("Solar8000/ART_MBP", 0), (messages.topic(CASE, "clock"), {"t": START + 10})]
    f.clear()   # the delay ends: the held records go out first, in order
    assert f.route(11, *track("Solar8000/ART_MBP", 11)) == [track("Solar8000/ART_MBP", 2), track("Solar8000/ART_MBP", 11)]


def test_unknown_fault_is_ignored():
    f = Faults()
    assert not f.start("unplug_everything", 0)
    assert f.state(0) == {}


# ---------------------------------------------------------------- the twin service sees the faults
def test_service_writes_sensor_states_and_fault_marks(tmp_path, monkeypatch):
    """Case 45 with the BIS unplugged at case second 600: the twin's BIS sensor goes late, then
    no signal, and is OK again after the fault; the fault message becomes a `fault` point."""
    monkeypatch.setattr(stages, "DERIVED_DIR", tmp_path)
    config = small_config()
    sink = influx.MemorySink()
    svc = service.TwinService(config, NO_MODELS, sink, {}, alert_threshold=0.5)
    faults = Faults()
    for t, topic, payload in replayer.stream(CASE, config, START, until=780)[:-1]:
        if t == 600 and topic.endswith("/clock"):
            faults.start("unplug_bis", t)
            fault = FAULTS["unplug_bis"]
            svc.handle(messages.topic(CASE, "fault"),
                       {"t": START + t, "fault": "unplug_bis", "label": fault.label, "duration_s": fault.duration_s})
        for out_topic, out_payload in faults.route(t, topic, payload):
            svc.handle(out_topic, out_payload)
    bis = {round(p.t - START): p.fields["bis_state"] for p in sink.points if p.measurement == "sensor"}
    assert bis[590] == 0 and bis[610] == 1 and bis[650] == 4 and bis[700] == 0
    marks = [p for p in sink.points if p.measurement == "fault"]
    assert len(marks) == 1 and marks[0].tags["fault"] == "unplug_bis" and marks[0].t == START + 600
    age = {round(p.t - START): p.fields["bis_age_s"] for p in sink.points if p.measurement == "sensor"}
    assert 49 <= age[650] <= 51   # the data age grows while the sensor is unplugged
