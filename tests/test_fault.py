"""Fault rules must respect the machine's own ratings (A5, A6, B3)."""

import pytest

from engine import MachineConfig, calculate_derived_values
from models.fault import classify_fault

FAN = MachineConfig(rated_current=0.036, rated_power=5.0, rated_pf=0.60, idle_threshold_pct=20.0)
MOTOR = MachineConfig(rated_current=10.0, rated_power=2000.0, rated_pf=0.85)
ZEROS = dict(voltage=0, current=0, active_power=0, active_energy=0, frequency=0, power_factor=0)


def fan(**kw):
    return {**dict(voltage=225, current=0.025, active_power=3.0, frequency=50, power_factor=0.53), **kw}


def motor(**kw):
    return {**dict(voltage=230, current=8.0, active_power=1500, frequency=50, power_factor=0.82), **kw}


def run(reading, config, history=None):
    derived = calculate_derived_values(reading, config, history or [reading] * 20)
    return classify_fault(reading, derived), derived


# --- A5: power factor -------------------------------------------------------
@pytest.mark.parametrize("pf", [0.47, 0.53, 0.60])      # range measured on the healthy fan
def test_healthy_fan_is_normal(pf):
    fault, derived = run(fan(power_factor=pf), FAN)
    assert fault["fault_type"] == "NORMAL"
    assert "PF_LOW" not in derived["alert_flags"]


def test_fan_with_really_bad_pf_is_flagged():
    fault, derived = run(fan(power_factor=0.35), FAN)
    assert fault["fault_type"] == "POWER_FACTOR_LOW"
    assert "PF_LOW" in derived["alert_flags"]


@pytest.mark.parametrize("pf, expected", [(0.71, "NORMAL"), (0.69, "POWER_FACTOR_LOW")])
def test_industrial_motor_limit_is_unchanged(pf, expected):
    assert run(motor(power_factor=pf), MOTOR)[0]["fault_type"] == expected


# --- A6: no signal ----------------------------------------------------------
@pytest.mark.parametrize("reading", [ZEROS, {}, fan(voltage=0), fan(voltage=None)])
def test_lost_signal_is_never_normal(reading):
    fault, _ = run(reading, FAN)
    assert fault["fault_type"] == "NO_SIGNAL"
    assert fault["severity"] == "medium"


def test_single_dropout_is_reported_but_does_not_alert():
    fault, _ = run(ZEROS, FAN, [fan()] * 19 + [ZEROS])
    assert (fault["fault_type"], fault["severity"]) == ("NO_SIGNAL", "none")


def test_machine_off_with_mains_present_is_normal():
    fault, derived = run(fan(current=0, active_power=0, power_factor=0), FAN)
    assert (fault["fault_type"], derived["machine_state"]) == ("NORMAL", "off")


# --- B3: nominal voltage ----------------------------------------------------
@pytest.mark.parametrize("nominal, volts, expected", [
    (230, 225, "NORMAL"), (230, 200, "VOLTAGE_SAG"), (230, 260, "VOLTAGE_SWELL"),
    (120, 120, "NORMAL"), (120, 100, "VOLTAGE_SAG"), (120, 140, "VOLTAGE_SWELL"),
])
def test_voltage_limits_follow_nominal(nominal, volts, expected):
    cfg = MachineConfig(rated_current=10, rated_power=2000, nominal_voltage=nominal)
    assert run(motor(voltage=volts), cfg)[0]["fault_type"] == expected


def test_classifier_works_without_config():
    assert classify_fault({}, {"voltage": 230, "machine_state": "normal", "power_factor": 0.8})["fault_type"] == "NORMAL"


def test_dropouts_in_history_do_not_look_like_bearing_wear():
    history = [fan(), ZEROS, fan(), fan(), ZEROS, fan()] * 3
    assert run(fan(), FAN, history)[0]["fault_type"] == "NORMAL"


# --- B11: switching the machine is not a mechanical fault -------------------
OFF, SLOW, FAST = fan(current=0, active_power=0, power_factor=0), fan(), fan(current=0.035, active_power=4.7, power_factor=0.59)


@pytest.mark.parametrize("history", [
    [OFF] * 10 + [FAST] * 10, [SLOW] * 10 + [FAST] * 10, [FAST] * 17 + [SLOW] * 3,
    [OFF] * 6 + [SLOW] * 7 + [FAST] * 7, [OFF, FAST],
])
def test_switching_on_or_changing_speed_is_normal(history):
    fault, derived = run(history[-1], FAN, history)
    assert fault["fault_type"] == "NORMAL"
    assert "UNSTABLE_LOAD" not in derived["alert_flags"]


@pytest.mark.parametrize("swing", [(1000, 1900), (900, 1500, 2000, 1200)])
def test_sustained_fluctuation_is_still_caught(swing):
    history = [motor(active_power=swing[i % len(swing)]) for i in range(20)]
    fault, _ = run(history[-1], MOTOR, history)
    assert "BEARING_WEAR" in {f["fault_type"] for f in fault["all_faults"]}


def test_starting_up_is_not_winding_damage():
    """The PZEM reports a power factor of 1.0 while no current flows."""
    idle = fan(current=0, active_power=1.6, power_factor=1.0)
    history = [idle] * 15 + [fan()] * 5
    assert run(fan(), FAN, history)[0]["fault_type"] == "NORMAL"


def test_sudden_pf_collapse_while_running_is_caught():
    history = [motor(power_factor=0.90)] * 19 + [motor(power_factor=0.72)]
    assert run(history[-1], MOTOR, history)[0]["fault_type"] == "WINDING_DEGRADATION"
