"""Daily energy from the meter's cumulative kWh counter (A7)."""

import pytest

from engine import summarize_readings


def total(*counter):
    return summarize_readings([{"voltage": 230, "active_energy": e} for e in counter])["total_energy"]


@pytest.mark.parametrize("counter, expected", [
    ((10.0, 10.2, 10.5), 0.5),                 # ordinary day
    ((10.0, 10.5, 0.0, 0.3), 0.8),             # reset: 0.5 before + 0.3 after
    ((10.0, 10.5, 0.3, 0.4), 0.9),             # reset whose zero was never sampled
    ((0.250, 0.0, 0.0, 0.251), 0.001),         # dropout to zero and back (seen on the fan)
    ((0.0, 0.250, 0.251), 0.001),              # day that starts on a dropout
    ((10.0, 10.5, 0.0), 0.5),                  # day that ends on a dropout
    ((10.0, None, 10.5), 0.5),                 # missing field
    ((0.0, 0.0), 0.0),
])
def test_total_energy(counter, expected):
    assert total(*counter) == pytest.approx(expected)


def test_dropouts_do_not_drag_down_the_averages():
    good = {"voltage": 230, "current": 1, "active_power": 200, "power_factor": 0.9, "frequency": 50}
    dead = dict.fromkeys(good, 0)
    s = summarize_readings([good, dead, good])
    assert (s["avg_voltage"], s["min_pf"], s["avg_frequency"]) == (230, 0.9, 50)
    assert s["reading_count"] == 3


def test_all_dropouts_is_safe():
    assert summarize_readings([{"voltage": 0}])["avg_voltage"] == 0
