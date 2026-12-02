from digital_twin_engineering import stages
from digital_twin_engineering.live import replayer
from digital_twin_engineering.live.fake_patient import FAKE_OFFSET, FakePatient
from digital_twin_engineering.patients import covariates
from test_service import CASE, START, small_config

FAKE = FAKE_OFFSET + CASE


def fake_stream(tmp_path, monkeypatch, commands: dict[float, tuple[str, float]], until: float):
    """Case 45 through a fake patient; `commands`: case second -> (drug, target). Returns the patient,
    the recorded messages and the fake messages."""
    monkeypatch.setattr(stages, "DERIVED_DIR", tmp_path)
    config = small_config()
    recorded = replayer.stream(CASE, config, START, until=until, out_case=FAKE)
    patient = FakePatient(covariates(CASE), config.step_s)
    sent = []
    for t, topic, payload in recorded:
        if t in commands and topic.endswith("/clock"):
            assert patient.command(*commands.pop(t))
        sent += patient.route(t, topic, payload)
    return patient, recorded, sent


def values(messages, track: str) -> list[float]:
    return [p["v"] for topic, p in messages if topic.endswith("/" + track)]


def test_without_commands_the_fake_patient_is_the_recording(tmp_path, monkeypatch):
    patient, recorded, sent = fake_stream(tmp_path, monkeypatch, {}, until=900)
    assert all(topic.startswith(f"twin/{FAKE}/") for _, topic, _ in recorded)
    assert [p for _, p in sent] == [p for _, _, p in recorded]
    assert patient.delta == dict.fromkeys(patient.delta, 0.0)


def test_more_propofol_lowers_bis_and_map(tmp_path, monkeypatch):
    patient, recorded, sent = fake_stream(tmp_path, monkeypatch, {600: ("propofol", 6.0)}, until=1200)
    assert patient.delta["bis"] < -3 and patient.delta["map"] < 0 and patient.delta["propofol_ce"] > 0.5
    assert patient.extra_ml["propofol"] > 0
    targets = [p["v"] for topic, p in sent if topic.endswith("/PPF20_CT") and p["t"] > START + 601]
    assert targets and set(targets) == {6.0}   # the fake pump runs your target
    bis_rec, bis_fake = values([(t, p) for _, t, p in recorded], "BIS"), values(sent, "BIS")
    assert bis_fake[-1] < bis_rec[-1]


def test_stop_propofol_raises_bis(tmp_path, monkeypatch):
    patient, _, _ = fake_stream(tmp_path, monkeypatch, {600: ("propofol", 0.0)}, until=1200)
    assert patient.delta["bis"] > 3 and patient.extra_ml["propofol"] < 0


def test_command_checks_drug_and_range():
    patient = FakePatient(covariates(CASE))
    assert not patient.command("ketamine", 2.0)
    assert not patient.command("propofol", 50.0)
    assert patient.command("remifentanil", 4.0) and patient.state()["targets"]["remifentanil"] == 4.0
