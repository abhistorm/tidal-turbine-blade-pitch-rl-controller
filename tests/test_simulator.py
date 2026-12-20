import numpy as np
import pytest

from tidal_pitch_rl.config import EVAL_REGIMES, EnvConfig, RegimeConfig
from tidal_pitch_rl.simulator import (
    N_ACTIONS, PITCH_DELTAS, TORQUE_FACTORS, TidalTurbineEnv, decode_action)


def test_action_space_shape():
    assert N_ACTIONS == len(PITCH_DELTAS) * len(TORQUE_FACTORS) == 15
    seen = {decode_action(i) for i in range(N_ACTIONS)}
    assert len(seen) == N_ACTIONS
    assert (0.0, 1.0) in seen


def test_episode_length():
    env = TidalTurbineEnv()
    assert env.cfg.steps_per_episode == 864  # 6 days x 144 ten-minute steps
    env.reset(seed=1, regime=EVAL_REGIMES[0])
    done, steps = False, 0
    while not done:
        _, _, done, _ = env.step((0.0, 1.0))
        steps += 1
    assert steps == 864


def test_reset_is_deterministic_per_seed():
    env = TidalTurbineEnv()
    traces = []
    for _ in range(2):
        env.reset(seed=42, regime=EVAL_REGIMES[0])
        traces.append([env.step((0.0, 1.0))[3]["current_speed"]
                       for _ in range(50)])
    assert traces[0] == traces[1]


def test_different_seeds_differ():
    env = TidalTurbineEnv()
    speeds = []
    for seed in (1, 2):
        env.reset(seed=seed, regime=EVAL_REGIMES[0])
        speeds.append([env.step((0.0, 1.0))[3]["current_speed"]
                       for _ in range(50)])
    assert speeds[0] != speeds[1]


def test_pitch_rate_and_range_limits():
    env = TidalTurbineEnv()
    env.reset(seed=3, regime=EVAL_REGIMES[0])
    for _ in range(30):
        obs, _, _, info = env.step((10.0, 1.0))  # request beyond actuator
        assert info["pitch_travel_deg"] <= 2.0 + 1e-9
    assert obs.pitch_deg <= env.t.pitch_max_deg
    for _ in range(30):
        obs, _, _, _ = env.step((-10.0, 1.0))
    assert obs.pitch_deg >= env.t.pitch_min_deg


def test_power_never_exceeds_rated():
    env = TidalTurbineEnv()
    env.reset(seed=5, regime=EVAL_REGIMES[0])
    for _ in range(864):
        _, _, _, info = env.step((0.0, 1.0))
        assert 0.0 <= info["power_kw"] <= env.t.rated_power_kw + 1e-9


def test_slack_water_parks_turbine():
    calm = RegimeConfig("calm", mean_amplitude=0.3, turbulence_intensity=0.0)
    env = TidalTurbineEnv()
    env.reset(seed=0, regime=calm)
    total = sum(env.step((0.0, 1.0))[3]["energy_kwh"] for _ in range(200))
    assert total == 0.0


def test_tidal_cycle_has_slack_and_peak():
    env = TidalTurbineEnv()
    env.reset(seed=7, regime=EVAL_REGIMES[0])
    speeds = [env.tidal_speed(s)[0] for s in range(864)]
    assert min(speeds) < 0.3
    assert max(speeds) > 2.5
    trends = {env.tidal_speed(s)[1] for s in range(864)}
    assert trends == {-1, 0, 1}


def test_spring_amplitude_exceeds_neap():
    peaks = {}
    for regime in EVAL_REGIMES[:2]:
        env = TidalTurbineEnv()
        env.reset(seed=11, regime=regime)
        peaks[regime.name] = max(env.tidal_speed(s)[0] for s in range(864))
    assert peaks["spring_tide"] > peaks["neap_tide"]


def test_biofouling_grows_and_caps():
    regime = RegimeConfig("foul", fouling_initial=0.9,
                          fouling_rate_per_day=0.1)
    env = TidalTurbineEnv()
    env.reset(seed=0, regime=regime)
    for _ in range(864):
        obs, _, _, _ = env.step((0.0, 1.0))
    assert obs.fouling == pytest.approx(1.0)


def test_feathering_reduces_thrust_at_high_current():
    results = {}
    for label, action in [("fixed", (0.0, 1.0)), ("feather", (2.0, 1.0))]:
        env = TidalTurbineEnv()
        env.reset(seed=200, regime=EVAL_REGIMES[0])
        thrusts = [env.step(action)[3]["thrust_kn"] for _ in range(864)]
        results[label] = max(thrusts)
    assert results["feather"] < results["fixed"]


def test_reward_penalties_can_be_disabled():
    rewards = {}
    for penalties in (True, False):
        env = TidalTurbineEnv(reward_penalties=penalties)
        env.reset(seed=200, regime=EVAL_REGIMES[0])
        rewards[penalties] = sum(env.step((0.0, 1.0))[1] for _ in range(864))
    assert rewards[False] > rewards[True]


def test_equilibrium_lambda_near_opt_at_unit_torque():
    env = TidalTurbineEnv()
    env.reset(seed=0, regime=EVAL_REGIMES[0])
    env.pitch, env.fouling = 0.0, 0.0
    assert env._equilibrium_lambda(1.0) == pytest.approx(5.6, abs=0.35)
    # More generator torque -> rotor settles slower.
    assert env._equilibrium_lambda(1.14) < env._equilibrium_lambda(0.88)


def test_random_regime_within_bounds():
    env = TidalTurbineEnv()
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = env.random_regime(rng)
        assert 1.7 <= r.mean_amplitude <= 2.55
        assert 0.0 <= r.fouling_initial <= 0.55


def test_short_episode_config():
    env = TidalTurbineEnv(EnvConfig(episode_days=1.0))
    assert env.cfg.steps_per_episode == 144
