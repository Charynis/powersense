"""Remaining-life projection needs real evidence (A8)."""

from datetime import datetime, timedelta, timezone

import pytest

from models.health import MotorHealthModel

NOW = datetime.now(timezone.utc)


def row(when, score, **kw):
    return {"timestamp": when.isoformat(), "motor_health_score": score,
            "machine_state": "normal", "voltage": 230, **kw}


def daily(days, score_at, **kw):
    """Four samples a day, oldest first."""
    n = days * 4
    return [row(NOW - timedelta(hours=6 * (n - i)), score_at(i / 4), **kw) for i in range(n)]


def test_one_hour_of_data_gives_no_prediction():
    m = MotorHealthModel()
    for i in range(120):
        m.update_trend("d", 80 - i * 0.02, NOW + timedelta(seconds=30 * i))
    assert m.compute_rul("d")["rul_days"] is None


def test_many_points_in_a_short_span_give_no_prediction():
    m = MotorHealthModel()
    m.seed_history("d", daily(3, lambda d: 90 - 3 * d))
    rul = m.compute_rul("d")
    assert (rul["status"], rul["rul_days"]) == ("insufficient_data", None)
    assert "7" in rul["message"]


def test_steady_decline_is_projected():
    m = MotorHealthModel()
    m.seed_history("d", daily(20, lambda d: 90 - d))           # about 70 now, 1 point a day
    rul = m.compute_rul("d")
    assert rul["trend_direction"] == "degrading"
    assert rul["rul_days"] == pytest.approx(30, abs=1.5)       # end of life is 40


def test_noise_is_not_a_trend():
    m = MotorHealthModel()
    m.seed_history("d", daily(20, lambda d: 80 - 0.05 * d + (8 if int(d * 4) % 2 else -8)))
    rul = m.compute_rul("d")
    assert (rul["trend_direction"], rul["rul_days"]) == ("uncertain", None)


def test_off_and_dropout_rows_do_not_count_as_wear():
    m = MotorHealthModel()
    m.seed_history("d", daily(20, lambda d: 80) +
                   [row(NOW, 30, machine_state="off"), row(NOW, 20, voltage=0)])
    status = m.get_status("d")
    assert status["trend_direction"] == "stable"
    assert status["current_health_score"] == 80


def test_reseeding_keeps_older_history():
    """The 6-hourly job loads only recent rows; it must not erase the rest."""
    m = MotorHealthModel()
    rows = daily(20, lambda d: 90 - d)
    m.seed_history("d", rows)
    before = m.history_points("d")
    m.seed_history("d", rows[-4:])
    assert m.history_points("d") == before


def test_repeated_reading_is_counted_once():
    m = MotorHealthModel()
    for score in (80, 80, 80):
        m.update_trend("d", score, NOW)
    m.update_trend("d", 60, NOW + timedelta(microseconds=1))
    assert m.get_history("d")[-1]["health_score"] == 70
