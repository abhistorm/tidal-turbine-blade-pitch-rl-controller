import math

import pytest

from tidal_pitch_rl import physics


def test_cp_peak_near_lambda_opt():
    lam_opt = physics.lambda_opt(0.0, 0.0)
    cp_opt = physics.power_coefficient(lam_opt, 0.0, 0.0)
    assert cp_opt > physics.power_coefficient(lam_opt - 2.0, 0.0, 0.0)
    assert cp_opt > physics.power_coefficient(lam_opt + 2.0, 0.0, 0.0)
    assert 0.40 < cp_opt < 0.48


def test_cp_below_betz_limit():
    for lam in [x * 0.5 for x in range(1, 24)]:
        for pitch in (-3, 0, 5, 15):
            assert 0.0 <= physics.power_coefficient(lam, pitch, 0.3) < 0.593


def test_feathering_reduces_cp_and_ct():
    lam = physics.lambda_opt(0.0, 0.0)
    assert physics.power_coefficient(lam, 10.0, 0.0) < \
        physics.power_coefficient(lam, 0.0, 0.0)
    assert physics.thrust_coefficient(lam, 10.0, 0.0) < \
        physics.thrust_coefficient(lam, 0.0, 0.0)


def test_fine_pitch_buys_cp_but_raises_thrust():
    lam = physics.lambda_opt(-2.0, 0.0)
    assert physics.cp_peak(-2.0, 0.0) > physics.cp_peak(0.0, 0.0)
    assert physics.thrust_coefficient(lam, -2.0, 0.0) > \
        physics.thrust_coefficient(lam, 0.0, 0.0)


def test_biofouling_reduces_cp_and_lambda_opt():
    assert physics.cp_peak(0.0, 0.8) < physics.cp_peak(0.0, 0.0)
    assert physics.lambda_opt(0.0, 0.8) < physics.lambda_opt(0.0, 0.0)


def test_cp_zero_at_zero_lambda_and_stall():
    assert physics.power_coefficient(0.0, 0.0, 0.0) == 0.0
    assert physics.power_coefficient(1.0, 0.0, 0.0) < 0.05


def test_ct_bounds():
    for lam in (0.5, 3.0, 5.6, 9.0):
        for pitch in (-3, 0, 15):
            assert 0.0 <= physics.thrust_coefficient(lam, pitch, 0.0) <= 1.1
    assert physics.thrust_coefficient(0.0, 0.0, 0.0) == 0.0


def test_cavitation_margin_falls_with_tip_speed():
    slow = physics.cavitation_margin(10.0, 0.0)
    fast = physics.cavitation_margin(20.0, 0.0)
    assert slow > fast
    assert fast < 0 < slow


def test_feathering_improves_cavitation_margin():
    assert physics.cavitation_margin(18.0, 8.0) > \
        physics.cavitation_margin(18.0, -2.0)


def test_cavitation_number_deeper_is_safer():
    assert physics.cavitation_number(18.0, hub_depth_m=40.0) > \
        physics.cavitation_number(18.0, hub_depth_m=15.0)
    assert physics.cavitation_number(0.0) == math.inf


def test_mppt_torque_constant_positive_and_scales_with_radius():
    k8 = physics.mppt_torque_constant(8.0)
    k4 = physics.mppt_torque_constant(4.0)
    assert k8 > k4 > 0
    # k ~ R^5 (area R^2 times R^3)
    assert k8 / k4 == pytest.approx(32.0, rel=0.01)
