"""What a stranger on the internet can and cannot do (A3, B7, B9)."""

import pytest
from fastapi.testclient import TestClient

import alerts
import main

KEY = "test-key"
WRITES = [
    ("/calculate", {"json": {"reading": {"voltage": 230}, "save": True}}),
    ("/trigger", {"json": {}}),
    ("/retrain/table_fan", {}),
    ("/archive/table_fan", {}),
    ("/models/upload", {"files": {"file": ("anomaly_table_fan.pt", b"x")}}),
]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "ADMIN_API_KEY", KEY, raising=False)
    monkeypatch.setattr(main, "MODEL_UPLOAD_DIR", str(tmp_path))
    monkeypatch.setattr(main, "DEVICE_ID", "table_fan")
    monkeypatch.setattr(main.sched, "_registry", {})
    return TestClient(main.app, raise_server_exceptions=False)


def upload(client, name, data=b"model"):
    return client.post("/models/upload", files={"file": (name, data)}, headers={"X-API-Key": KEY})


@pytest.mark.parametrize("path, kw", WRITES)
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": "clé".encode("latin-1")}])
def test_writes_need_the_key(client, path, kw, headers):
    assert client.post(path, headers=headers, **kw).status_code == 401


@pytest.mark.parametrize("path, kw", WRITES)
def test_writes_are_off_when_no_key_is_configured(client, monkeypatch, path, kw):
    monkeypatch.setattr(main, "ADMIN_API_KEY", "", raising=False)
    assert client.post(path, headers={"X-API-Key": ""}, **kw).status_code == 503


def test_every_write_route_is_covered_above():
    """A new POST route must be added to WRITES, so it cannot ship unprotected."""
    paths = main.app.openapi()["paths"]
    writes = {p for p, ops in paths.items() if set(ops) - {"get"}}
    assert writes == {p.replace("table_fan", "{device_id}") for p, _ in WRITES}


def test_correct_key_is_accepted(client):
    r = client.post("/calculate", json={"reading": {"voltage": 230}}, headers={"X-API-Key": KEY})
    assert r.status_code == 200


def test_reads_stay_open(client):
    assert client.get("/health").status_code == 200
    assert client.get("/summary/table_fan").status_code == 200


@pytest.mark.parametrize("name", ["anomaly_table_fan.pkl", "evil.pt", "anomaly_a b.pt", "anomaly_x.pt.exe"])
def test_only_model_files_are_accepted(client, tmp_path, name):
    """.pkl is refused because loading one can run any code."""
    assert upload(client, name).status_code == 400
    assert not list(tmp_path.iterdir())


def test_failed_upload_keeps_the_working_model(client, monkeypatch, tmp_path):
    live = tmp_path / "anomaly_table_fan.pt"
    live.write_bytes(b"good")
    monkeypatch.setattr(main, "MAX_MODEL_UPLOAD_BYTES", 10)
    assert upload(client, live.name, b"x" * 100).status_code == 413
    assert [(p.name, p.read_bytes()) for p in tmp_path.iterdir()] == [(live.name, b"good")]
    assert upload(client, live.name, b"new").status_code == 200
    assert live.read_bytes() == b"new"


def test_unknown_devices_are_refused_and_use_no_memory(client):
    for path in ("/summary/{}", "/health/{}", "/forecast/{}", "/models/{}/status", "/predictions/{}"):
        assert client.get(path.format("random123")).status_code == 404
    assert main.sched.registry_devices() == []


@pytest.mark.parametrize("bad", ["../../evil", "a/b", "", "x" * 65])
def test_device_id_cannot_be_a_path(client, bad):
    r = client.post("/trigger", json={"device_id": bad}, headers={"X-API-Key": KEY})
    assert r.status_code == 422


def test_internal_errors_are_hidden(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret-host:5432")
    monkeypatch.setattr(main.db, "get_alerts", boom)
    r = client.get("/alerts/table_fan")
    assert r.status_code == 500
    assert "secret-host" not in r.text


def test_failed_forecast_hides_the_reason(client, monkeypatch):
    models = main.sched.get_models("table_fan")
    monkeypatch.setattr(models.forecast, "is_trained", lambda: True)
    monkeypatch.setattr(models.forecast, "predict_24h", lambda r: {"status": "error", "message": "secret-path"})
    r = client.get("/forecast/table_fan")
    assert r.status_code == 503
    assert "secret-path" not in r.text


def test_contact_details_are_hidden(client, monkeypatch):
    monkeypatch.setattr(alerts, "ALERT_WHATSAPP_TO", "whatsapp:+910000000000")
    monkeypatch.setattr(alerts, "ALERT_EMAIL_TO", "someone@example.com")
    text = client.get("/alerts/table_fan").text
    assert "910000000000" not in text and "someone@example.com" not in text


@pytest.mark.parametrize("origin, allowed", [("http://localhost:5173", True), ("https://evil.example", False)])
def test_cors(client, origin, allowed):
    r = client.get("/health", headers={"Origin": origin})
    assert (r.headers.get("access-control-allow-origin") == origin) is allowed
