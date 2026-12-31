"""Jobs: alert closing (B2) and what feeds the health trend (A8)."""

from datetime import datetime, timezone

import pytest

import scheduler as s

GOOD = {"device_id": "d", "created_at": datetime.now(timezone.utc).isoformat(), "voltage": 230, "current": 0.034,
        "active_power": 4.7, "active_energy": 1, "frequency": 50, "power_factor": 0.60}
DEAD = {**GOOD, **dict.fromkeys(("voltage", "current", "active_power", "frequency", "power_factor"), 0)}


@pytest.fixture
def db(monkeypatch):
    """Fake database holding two open alerts."""
    state = {"readings": [GOOD] * 20, "resolved": []}
    monkeypatch.setattr(s, "_registry", {})
    monkeypatch.setattr(s.db, "get_latest_readings", lambda *a, **k: state["readings"])
    monkeypatch.setattr(s.db, "insert_prediction", lambda **k: True)
    monkeypatch.setattr(s.db, "insert_derived_values", lambda *a: True)
    monkeypatch.setattr(s.db, "get_alerts", lambda *a, **k: [
        {"id": 1, "code": "VOLTAGE_SAG"}, {"id": 2, "code": "POWER_FACTOR_LOW"}])
    monkeypatch.setattr(s.db, "resolve_alert", state["resolved"].append)
    monkeypatch.setattr(s.alerts_mod, "check_and_send_alerts", lambda *a: {})
    return state


def test_cleared_alert_closes_while_another_fault_continues(db):
    db["readings"] = [{**GOOD, "voltage": 195}] * 20
    s.run_fault_job("d")
    assert db["resolved"] == [2]


def test_everything_closes_when_normal(db):
    s.run_fault_job("d")
    assert db["resolved"] == [1, 2]


def test_lost_signal_closes_nothing(db):
    """No data is not proof that a fault went away."""
    db["readings"] = [DEAD] * 20
    s.run_fault_job("d")
    assert db["resolved"] == []


def test_engine_trend_ignores_repeats_and_dropouts(db):
    for _ in range(3):
        s.run_engine_job("d")
    db["readings"] = [DEAD] * 20
    s.run_engine_job("d")
    history = s.get_models("d").health.get_history("d")
    assert len(history) == 1
    assert history[0]["timestamp"] == GOOD["created_at"]
