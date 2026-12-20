"""Tabular SARSA(lambda) with sparse accumulating eligibility traces.

State abstraction (2160 states): current-speed bin (6) x tip-speed-ratio
bin (5) x pitch bin (6) x tidal trend (3) x fouling level (2) x yaw
level (2). Feature-mask flags support the ablations (drop trend, drop
fouling/yaw) by collapsing those bins to a single value.
"""
from __future__ import annotations

import numpy as np

from .config import AgentConfig
from .simulator import N_ACTIONS, Observation

SPEED_EDGES = (0.7, 1.3, 1.8, 2.2, 2.6)       # -> 6 bins
LAMBDA_EDGES = (3.5, 4.8, 5.8, 6.8)           # -> 5 bins
PITCH_EDGES = (-0.5, 1.0, 3.0, 6.0, 10.0)      # -> 6 bins
N_STATES = 6 * 5 * 6 * 3 * 2 * 2               # 2160


def encode_state(obs: Observation, use_trend: bool = True,
                 use_fouling_yaw: bool = True) -> int:
    v = int(np.searchsorted(SPEED_EDGES, obs.tidal_speed))
    lam = int(np.searchsorted(LAMBDA_EDGES, obs.lam))
    pitch = int(np.searchsorted(PITCH_EDGES, obs.pitch_deg))
    trend = (obs.trend + 1) if use_trend else 0
    trend_dim = 3 if use_trend else 1
    if use_fouling_yaw:
        fouling = 1 if obs.fouling > 0.35 else 0
        yaw = 1 if abs(obs.yaw_deg) > 8.0 else 0
        fy_dim = 4
        fy = fouling * 2 + yaw
    else:
        fy, fy_dim = 0, 1
    return ((((v * 5 + lam) * 6 + pitch) * trend_dim + trend) * fy_dim + fy)


def n_states(use_trend: bool = True, use_fouling_yaw: bool = True) -> int:
    return 6 * 5 * 6 * (3 if use_trend else 1) * (4 if use_fouling_yaw else 1)


class SarsaLambdaAgent:
    def __init__(self, config: AgentConfig | None = None,
                 use_trend: bool = True, use_fouling_yaw: bool = True):
        self.cfg = config or AgentConfig()
        self.use_trend = use_trend
        self.use_fouling_yaw = use_fouling_yaw
        self.n_states = n_states(use_trend, use_fouling_yaw)
        self.q = np.zeros((self.n_states, N_ACTIONS), dtype=np.float64)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.traces: dict[tuple[int, int], float] = {}

    def encode(self, obs: Observation) -> int:
        return encode_state(obs, self.use_trend, self.use_fouling_yaw)

    def act(self, state: int, epsilon: float) -> int:
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return int(np.argmax(self.q[state]))

    def greedy_action(self, obs: Observation) -> int:
        return int(np.argmax(self.q[self.encode(obs)]))

    def start_episode(self) -> None:
        self.traces.clear()

    def update(self, state: int, action: int, reward: float,
               next_state: int, next_action: int, done: bool,
               alpha: float) -> float:
        """One SARSA(lambda) update; returns the TD error."""
        gamma = 0.0 if done else self.cfg.gamma
        target = reward + gamma * self.q[next_state, next_action]
        delta = target - self.q[state, action]
        self.traces[(state, action)] = self.traces.get((state, action), 0.0) + 1.0
        decay = gamma * self.cfg.lam
        dead = []
        for (s, a), e in self.traces.items():
            self.q[s, a] += alpha * delta * e
            e *= decay
            if e < 1e-3:
                dead.append((s, a))
            else:
                self.traces[(s, a)] = e
        for key in dead:
            del self.traces[key]
        if done:
            self.traces.clear()
        return float(delta)

    def schedule(self, episode: int, total: int) -> tuple[float, float]:
        """Linear alpha / epsilon decay across training."""
        frac = min(episode / max(total - 1, 1), 1.0)
        alpha = self.cfg.alpha_start + frac * (self.cfg.alpha_end - self.cfg.alpha_start)
        # Exploration decays over the first 80% so the last fifth of
        # training consolidates the greedy policy.
        efrac = min(frac / 0.8, 1.0)
        eps = self.cfg.epsilon_start + efrac * (self.cfg.epsilon_end - self.cfg.epsilon_start)
        return alpha, eps
