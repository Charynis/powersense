"""The system must notice and admit when it is blind (A1, B4, B12)."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

import alerts
import db as real_db
import main
import scheduler as s


def ago(**kw):
    return (datetime.now(timezone.utc) - timedelta(**kw)).isoformat()


class FakeDB:
    """The alerts table and the newest reading, in memory."""

    def __init__(self):
        self.last = ago(seconds=10)
        self.rows, self.predictions = [], []

    def latest(self, device_id, limit=1):
        if self.last is None:
            return []
        return [{"device_id": device_id, "created_at": self.last, "voltage": 230, "current": 0.034,
                 "active_power": 4.7, "power_factor": 0.6, "frequency": 50}]

    def open(self, device_id, code):
        return any(a["code"] == code and not a["resolved"] for a in self.rows)

    def recent(self, device_id, code, within_minutes=30):
        since = datetime.now(timezone.utc) - timedelta(minutes=within_minutes)
        return any(a["code"] == code and a["at"] > since for a in self.rows)

    def insert(self, device_id, level, code, message, action=""):
        self.rows.append({"code": code, "level": level, "message": message, "resolved": False,
                          "at": datetime.now(timezone.utc)})
        return True

    def resolve(self, device_id, code):
        for a in self.rows:
            a["resolved"] |= a["code"] == code
        return True

    def an_hour_passes(self):
        for a in self.rows:
            a["at"] -= timedelta(hours=1)
        alerts.reset_cooldowns()


@pytest.fixture
def world(monkeypatch):
    fake, sent = FakeDB(), []
    fake.sent = sent
    fake.whatsapp = {"sent": True}
    for name, fn in {"get_latest_readings": fake.latest, "open_alert_exists": fake.open,
                     "recent_alert_exists": fake.recent, "insert_alert": fake.insert,
                     "resolve_alerts_by_code": fake.resolve, "get_alerts": lambda *a, **k: [],
                     "insert_prediction": lambda **k: fake.predictions.append(k)}.items():
        monkeypatch.setattr(real_db, name, fn, raising=False)
    monkeypatch.setattr(alerts, "send_whatsapp_alert",
                        lambda **k: sent.append(k["fault_type"]) or fake.whatsapp)
    monkeypatch.setattr(s, "_registry", {})
    alerts.reset_cooldowns()
    return fake


# --- A1: offline device -----------------------------------------------------
def test_silent_device_raises_exactly_one_alert(world):
    world.last = ago(minutes=10)
    for _ in range(5):
        s.run_device_watch("d")
    world.an_hour_passes()              # and the server restarted meanwhile
    s.run_device_watch("d")
    assert [a["code"] for a in world.rows] == ["DEVICE_OFFLINE"]
    assert world.sent == ["DEVICE_OFFLINE"]


def test_alert_closes_when_the_device_returns_and_reopens_later(world):
    world.last = ago(minutes=10)
    s.run_device_watch("d")
    world.last = ago(seconds=5)
    s.run_device_watch("d")
    assert world.rows[0]["resolved"]
    world.an_hour_passes()
    world.last = ago(minutes=10)
    s.run_device_watch("d")
    assert world.sent == ["DEVICE_OFFLINE"] * 2


@pytest.mark.parametrize("last", [ago(seconds=60), None])
def test_no_alert_when_online_or_when_the_database_gives_nothing(world, last):
    world.last = last
    s.run_device_watch("d")
    assert world.rows == []


def test_old_readings_are_not_scored_as_live(world):
    world.last = ago(minutes=10)
    assert s.run_fault_job("d")["status"] == "stale"
    assert s.run_forecast_job("d")["status"] == "stale"
    assert s.run_anomaly_job("d")["status"] == "stale"
    assert world.predictions == []


# --- B12: one open row per problem ------------------------------------------
def raise_fault():
    return alerts.raise_alert("d", "OVERLOAD", "critical", "too much", "stop")


def test_lasting_fault_keeps_one_open_alert(world):
    raise_fault()
    world.an_hour_passes()
    raise_fault()
    assert len(world.rows) == 1 and len(world.sent) == 1


def test_fault_that_returns_quickly_is_open_again_without_a_second_message(world):
    raise_fault()
    world.resolve("d", "OVERLOAD")
    raise_fault()
    assert world.open("d", "OVERLOAD")
    assert len(world.sent) == 1


def test_failed_message_is_retried_until_it_goes_out(world):
    world.whatsapp = {"sent": False, "error": "network"}
    raise_fault()
    world.whatsapp = {"sent": True}
    raise_fault()
    raise_fault()
    assert len(world.sent) == 2 and len(world.rows) == 1


# --- B4: honest /health -----------------------------------------------------
@pytest.mark.parametrize("db_ok, last, status, problems", [
    (True, ago(seconds=20), "healthy", []),
    (True, ago(days=59), "degraded", ["device_offline"]),
    (True, None, "degraded", ["no_device_data"]),
    (False, None, "degraded", ["database_unreachable"]),
])
def test_health_reports_problems(world, monkeypatch, db_ok, last, status, problems):
    world.last = last
    monkeypatch.setattr(real_db, "is_connected", lambda: db_ok)
    r = TestClient(main.app).get("/health")
    assert r.status_code == 200          # Render restarts the service on anything else
    assert (r.json()["status"], r.json()["problems"]) == (status, problems)


def test_connection_check_really_asks_the_database(monkeypatch):
    class Down:
        def table(self, name):
            raise ConnectionError("no route")
    monkeypatch.setattr(real_db, "_client", Down())
    monkeypatch.setattr(real_db, "_ping", (0.0, True), raising=False)
    assert real_db.is_connected() is False


def test_failed_first_connection_is_retried(monkeypatch):
    import supabase
    results = [ConnectionError("boot too early"), "client"]

    def create(*a, **k):
        r = results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(supabase, "create_client", create)
    monkeypatch.setattr(real_db, "SUPABASE_URL", "https://x.supabase.co")
    monkeypatch.setattr(real_db, "SUPABASE_SERVICE_KEY", "k")
    monkeypatch.setattr(real_db, "_client", None)
    monkeypatch.setattr(real_db, "_retry_at", 0.0, raising=False)
    assert real_db.get_client() is None
    assert real_db.get_client() is None and len(results) == 1      # waits before trying again
    monkeypatch.setattr(real_db, "_retry_at", 0.0, raising=False)
    assert real_db.get_client() == "client"
