"""Training loop and held-out evaluation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .agent import SarsaLambdaAgent
from .config import EVAL_REGIMES, AgentConfig, EnvConfig, RegimeConfig
from .simulator import Observation, TidalTurbineEnv, decode_action


@dataclass
class EpisodeMetrics:
    energy_mwh: float
    capacity_factor: float
    overload_frac_steps: float
    cavitation_frac_steps: float
    fatigue_proxy: float
    pitch_travel_deg: float
    mean_power_kw: float
    reward: float


def run_episode(env: TidalTurbineEnv, controller, seed: int,
                regime: RegimeConfig, record: bool = False):
    """Run one episode. controller: obs -> action index or (dpitch, torque)."""
    obs = env.reset(seed=seed, regime=regime)
    totals = dict(energy_kwh=0.0, overload=0, cavitation=0, fatigue=0.0,
                  pitch_travel=0.0, reward=0.0, steps=0)
    history = []
    done = False
    while not done:
        action = controller(obs)
        obs, reward, done, info = env.step(action)
        totals["energy_kwh"] += info["energy_kwh"]
        totals["overload"] += int(info["overload"])
        totals["cavitation"] += int(info["cavitation"])
        totals["fatigue"] += info["fatigue_proxy"]
        totals["pitch_travel"] += info["pitch_travel_deg"]
        totals["reward"] += reward
        totals["steps"] += 1
        if record:
            history.append(info)
    steps = max(totals["steps"], 1)
    hours = steps * env.cfg.dt_hours
    metrics = EpisodeMetrics(
        energy_mwh=totals["energy_kwh"] / 1000.0,
        capacity_factor=(totals["energy_kwh"] / hours) / env.t.rated_power_kw,
        overload_frac_steps=totals["overload"] / steps,
        cavitation_frac_steps=totals["cavitation"] / steps,
        fatigue_proxy=totals["fatigue"],
        pitch_travel_deg=totals["pitch_travel"],
        mean_power_kw=totals["energy_kwh"] / hours,
        reward=totals["reward"],
    )
    return (metrics, history) if record else metrics


def evaluate_controller(controller, regimes=None, seeds=range(200, 208),
                        env_config: EnvConfig | None = None) -> dict:
    """Mean metrics per regime plus an overall mean, on held-out seeds."""
    regimes = regimes or EVAL_REGIMES
    env = TidalTurbineEnv(env_config)
    per_regime = {}
    all_metrics = []
    for regime in regimes:
        ms = [run_episode(env, controller, seed=int(s), regime=regime)
              for s in seeds]
        all_metrics.extend(ms)
        per_regime[regime.name] = _summarise(ms)
    return {"per_regime": per_regime, "overall": _summarise(all_metrics)}


def _summarise(ms: list[EpisodeMetrics]) -> dict:
    def mean(key):
        return float(np.mean([getattr(m, key) for m in ms]))

    def std(key):
        return float(np.std([getattr(m, key) for m in ms]))

    return {
        "energy_mwh": mean("energy_mwh"), "energy_mwh_std": std("energy_mwh"),
        "capacity_factor": mean("capacity_factor"),
        "overload_pct_steps": 100 * mean("overload_frac_steps"),
        "cavitation_pct_steps": 100 * mean("cavitation_frac_steps"),
        "fatigue_proxy": mean("fatigue_proxy"),
        "pitch_travel_deg": mean("pitch_travel_deg"),
        "mean_power_kw": mean("mean_power_kw"),
        "reward": mean("reward"), "n_episodes": len(ms),
    }


def train_agent(episodes: int = 600, agent_config: AgentConfig | None = None,
                env_config: EnvConfig | None = None,
                use_trend: bool = True, use_fouling_yaw: bool = True,
                reward_penalties: bool = True,
                checkpoint_every: int = 50, log=print):
    """Train SARSA(lambda) under domain-randomised tidal regimes.

    Returns (agent, history) where history holds per-episode energy/reward
    and periodic greedy validation energy on fixed validation seeds.
    """
    cfg = agent_config or AgentConfig()
    env = TidalTurbineEnv(env_config, reward_penalties=reward_penalties)
    agent = SarsaLambdaAgent(cfg, use_trend=use_trend,
                             use_fouling_yaw=use_fouling_yaw)
    rng = np.random.default_rng(cfg.seed + 1000)
    history = {"episode_energy_mwh": [], "episode_reward": [],
               "validation": []}  # (episode, mean energy MWh)
    val_regimes = EVAL_REGIMES[:2]

    for ep in range(episodes):
        alpha, epsilon = agent.schedule(ep, episodes)
        regime = env.random_regime(rng)
        obs = env.reset(seed=int(rng.integers(0, 10**6)), regime=regime)
        state = agent.encode(obs)
        action = agent.act(state, epsilon)
        agent.start_episode()
        ep_energy, ep_reward, done = 0.0, 0.0, False
        while not done:
            obs, reward, done, info = env.step(decode_action(action))
            next_state = agent.encode(obs)
            next_action = agent.act(next_state, epsilon) if not done else action
            agent.update(state, action, reward, next_state, next_action,
                         done, alpha)
            state, action = next_state, next_action
            ep_energy += info["energy_kwh"]
            ep_reward += reward
        history["episode_energy_mwh"].append(ep_energy / 1000.0)
        history["episode_reward"].append(ep_reward)
        if (ep + 1) % checkpoint_every == 0 or ep == 0:
            val_env = TidalTurbineEnv(env_config)
            energies = []
            for regime_v in val_regimes:
                for s in (900, 901):
                    m = run_episode(val_env, agent.greedy_action,
                                    seed=s, regime=regime_v)
                    energies.append(m.energy_mwh)
            history["validation"].append((ep + 1, float(np.mean(energies))))
            if log:
                log(f"  ep {ep + 1:4d}/{episodes}  eps={epsilon:.3f} "
                    f"alpha={alpha:.3f}  trainE={ep_energy / 1000:.2f} MWh  "
                    f"valE={np.mean(energies):.2f} MWh")
    return agent, history
