import numpy as np
import pytest

from tidal_pitch_rl.agent import SarsaLambdaAgent, encode_state, n_states
from tidal_pitch_rl.baselines import (
    FixedPitch, GreedyOracleLookup, MpptPitchSchedule, RandomController)
from tidal_pitch_rl.config import EVAL_REGIMES, EnvConfig
from tidal_pitch_rl.evaluate import evaluate_controller, run_episode, train_agent
from tidal_pitch_rl.simulator import Observation, TidalTurbineEnv


def make_obs(**overrides):
    base = dict(current_speed=2.0, tidal_speed=2.0, trend=1, omega=1.4,
                pitch_deg=0.0, lam=5.6, power_kw=300.0, fouling=0.1,
                yaw_deg=3.0, thrust_kn=300.0, cavitation_margin=1.0, step=0)
    base.update(overrides)
    return Observation(**base)


def test_state_encoding_bounds():
    for trend in (-1, 0, 1):
        for speed in (0.0, 1.0, 2.0, 3.5):
            s = encode_state(make_obs(trend=trend, tidal_speed=speed))
            assert 0 <= s < n_states()
    assert n_states() == 2160
    assert n_states(use_trend=False) == 720
    assert n_states(use_fouling_yaw=False) == 540


def test_state_encoding_feature_masks_collapse():
    a = make_obs(trend=1)
    b = make_obs(trend=-1)
    assert encode_state(a) != encode_state(b)
    assert encode_state(a, use_trend=False) == encode_state(b, use_trend=False)
    c = make_obs(fouling=0.9, yaw_deg=15.0)
    assert encode_state(a, use_fouling_yaw=False) == \
        encode_state(c, use_fouling_yaw=False)


def test_agent_greedy_action_is_argmax():
    agent = SarsaLambdaAgent()
    obs = make_obs()
    state = agent.encode(obs)
    agent.q[state, 7] = 5.0
    assert agent.greedy_action(obs) == 7


def test_sarsa_update_moves_q_toward_reward():
    agent = SarsaLambdaAgent()
    agent.start_episode()
    agent.update(0, 0, reward=2.0, next_state=1, next_action=0,
                 done=True, alpha=0.5)
    assert agent.q[0, 0] == pytest.approx(1.0)
    assert agent.traces == {}  # cleared at episode end


def test_eligibility_traces_credit_earlier_actions():
    agent = SarsaLambdaAgent()
    agent.start_episode()
    agent.update(0, 0, 0.0, 1, 0, False, alpha=0.1)
    agent.update(1, 0, 10.0, 2, 0, True, alpha=0.1)
    assert agent.q[0, 0] > 0  # trace carried the later reward back


def test_schedule_decays():
    agent = SarsaLambdaAgent()
    a0, e0 = agent.schedule(0, 100)
    a1, e1 = agent.schedule(99, 100)
    assert a1 < a0 and e1 < e0
    assert e1 == pytest.approx(agent.cfg.epsilon_end)


def test_fixed_pitch_controller():
    assert FixedPitch()(make_obs(pitch_deg=5.0)) == (-2.0, 1.0)
    assert FixedPitch()(make_obs(pitch_deg=0.0)) == (0.0, 1.0)


def test_mppt_schedule_feathers_above_rated_only():
    mppt = MpptPitchSchedule()
    assert mppt.target_pitch(1.5, omega=1.0) == 0.0
    assert mppt.target_pitch(3.2, omega=2.1) > 3.0
    # Speed feedback: slow rotor feathers less at the same current.
    assert mppt.target_pitch(3.2, omega=1.2) < mppt.target_pitch(3.2, omega=2.1)


def test_greedy_oracle_respects_rate_limit():
    greedy = GreedyOracleLookup()
    for speed in (0.5, 1.5, 2.5, 3.5):
        dp, tf = greedy(make_obs(current_speed=speed, tidal_speed=speed))
        assert -2.0 <= dp <= 2.0
        assert tf in (0.88, 1.0, 1.14)


def test_greedy_feathers_more_at_high_current():
    greedy = GreedyOracleLookup()
    low = greedy(make_obs(current_speed=1.5, tidal_speed=1.5, omega=1.05,
                          lam=5.6))
    high = greedy(make_obs(current_speed=3.4, tidal_speed=3.4, omega=2.3,
                           lam=5.4, thrust_kn=700.0))
    assert high[0] > low[0]


def test_random_controller_valid_actions():
    rng = RandomController(seed=1)
    for _ in range(20):
        dp, tf = rng(make_obs())
        assert dp in (-2.0, -1.0, 0.0, 1.0, 2.0)
        assert tf in (0.88, 1.0, 1.14)


def test_run_episode_metrics_sane():
    env = TidalTurbineEnv()
    m = run_episode(env, MpptPitchSchedule(), seed=200, regime=EVAL_REGIMES[0])
    assert m.energy_mwh > 5
    assert 0 < m.capacity_factor < 1
    assert 0 <= m.overload_frac_steps <= 1
    assert m.fatigue_proxy > 0


def test_mppt_safer_than_fixed_pitch():
    fixed = evaluate_controller(FixedPitch(), regimes=EVAL_REGIMES[:1],
                                seeds=range(200, 204))["overall"]
    mppt = evaluate_controller(MpptPitchSchedule(), regimes=EVAL_REGIMES[:1],
                               seeds=range(200, 204))["overall"]
    assert mppt["overload_pct_steps"] < fixed["overload_pct_steps"]
    assert mppt["fatigue_proxy"] < fixed["fatigue_proxy"]


def test_short_training_improves_validation():
    agent, history = train_agent(
        episodes=40, env_config=EnvConfig(episode_days=2.0),
        checkpoint_every=20, log=None)
    assert len(history["episode_energy_mwh"]) == 40
    assert history["validation"]
    assert np.all(np.isfinite(agent.q))
    # Trained agent captures real energy on a held-out regime.
    env = TidalTurbineEnv()
    m = run_episode(env, agent.greedy_action, seed=200, regime=EVAL_REGIMES[0])
    assert m.energy_mwh > 10
