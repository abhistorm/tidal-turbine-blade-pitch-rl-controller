"""Baseline pitch/torque controllers.

Every controller is a callable obs -> (pitch_delta_deg, torque_factor),
the same interface the RL agent's decoded actions use.
"""
from __future__ import annotations

import math

from . import physics
from .config import TurbineConfig
from .simulator import Observation

RATE = 2.0  # deg per step, matches the actuator limit


def _toward(obs: Observation, target_pitch: float, torque_factor: float):
    delta = max(-RATE, min(RATE, target_pitch - obs.pitch_deg))
    return delta, torque_factor


class FixedPitch:
    """Pitch locked at 0 deg, classical MPPT torque law. No load shedding."""

    name = "fixed_pitch"

    def __call__(self, obs: Observation):
        return _toward(obs, 0.0, 1.0)


class MpptPitchSchedule:
    """Classical controller: MPPT torque + pitch schedule above rated speed.

    Below rated current the pitch stays at 0 and torque tracks the
    optimal tip-speed ratio; above rated, pitch feathers linearly with
    current speed to shed power/load. This is the industry-standard
    structure the RL agent has to beat.
    """

    name = "mppt_schedule"

    def __init__(self, turbine: TurbineConfig | None = None):
        self.t = turbine or TurbineConfig()

    def target_pitch(self, speed: float, omega: float | None = None) -> float:
        if speed <= self.t.rated_speed:
            return 0.0
        pitch = 4.0 * (speed - self.t.rated_speed)
        if omega is not None:
            # Speed feedback: feather more only if the rotor is actually
            # running fast; back off if feathering has slowed it down.
            omega_rated = physics.LAMBDA_OPT_CLEAN * self.t.rated_speed \
                / self.t.rotor_radius_m
            pitch += 3.0 * (omega - omega_rated)
        return max(0.0, min(12.0, pitch))

    def __call__(self, obs: Observation):
        # Reacts to the measured (turbulent) current, like a real controller.
        return _toward(obs, self.target_pitch(obs.current_speed, obs.omega), 1.0)


class GreedyOracleLookup:
    """Greedy one-step lookahead with the true physics model (oracle-ish).

    Each step it grid-searches reachable pitch targets x torque factors,
    scoring predicted energy minus the same constraint penalties the RL
    reward uses, using the *current* measured current and rotor speed.
    It knows the model exactly but has no foresight beyond one step and
    no notion of fatigue accumulation, so it is a strong but beatable
    reference.
    """

    name = "greedy_oracle"

    def __init__(self, turbine: TurbineConfig | None = None):
        self.t = turbine or TurbineConfig()
        self.k_mppt = physics.mppt_torque_constant(self.t.rotor_radius_m,
                                                   self.t.water_density)

    def _score(self, obs: Observation, pitch: float, torque_factor: float) -> float:
        v_eff = max(obs.current_speed
                    * max(math.cos(math.radians(obs.yaw_deg)), 0.5), 0.05)
        if obs.current_speed < self.t.cut_in_speed:
            return -0.02 * abs(pitch - obs.pitch_deg)
        lam = obs.omega * self.t.rotor_radius_m / v_eff
        cp = physics.power_coefficient(lam, pitch, obs.fouling)
        area = self.t.swept_area_m2
        p_mech = 0.5 * self.t.water_density * area * cp * v_eff**3 / 1000.0
        p_elec = min(self.t.rated_power_kw, self.t.drivetrain_efficiency * p_mech)
        ct = physics.thrust_coefficient(lam, pitch, obs.fouling)
        yaw_load = 1.0 + 0.5 * math.sin(math.radians(obs.yaw_deg))**2
        thrust = 0.5 * self.t.water_density * area * ct * v_eff**2 * yaw_load / 1000.0
        cav = physics.cavitation_margin(obs.omega * self.t.rotor_radius_m,
                                        pitch, self.t.hub_depth_m)
        energy_kwh = p_elec / 6.0  # 10-minute step
        score = energy_kwh / 40.0
        score -= 12.0 * max(0.0, thrust / self.t.max_thrust_kn - 1.0)
        score -= 6.0 * max(0.0, -cav)
        score -= 0.12 * abs(pitch - obs.pitch_deg)
        # One-step rotor-speed foresight: penalise choices that would push
        # lambda far from optimal next step (stall / overspeed trap). This
        # is still greedy -- no multi-step planning.
        lam_opt = physics.lambda_opt(pitch, obs.fouling)
        t_aero = p_mech * 1000.0 / max(obs.omega, 0.2)
        t_gen = min(self.k_mppt * torque_factor * obs.omega**2,
                    self.t.max_gen_torque_nm)
        omega_next = obs.omega + (t_aero - t_gen) / self.t.rotor_inertia * 600.0
        lam_next = omega_next * self.t.rotor_radius_m / v_eff
        score -= 0.06 * min(abs(lam_next - lam_opt), 4.0)
        return score

    def __call__(self, obs: Observation):
        best, best_score = (0.0, 1.0), -1e18
        for dp in (-2.0, -1.0, 0.0, 1.0, 2.0):
            pitch = max(self.t.pitch_min_deg,
                        min(self.t.pitch_max_deg, obs.pitch_deg + dp))
            for tf in (0.88, 1.0, 1.14):
                s = self._score(obs, pitch, tf)
                if s > best_score:
                    best, best_score = (pitch - obs.pitch_deg, tf), s
        return best


class RandomController:
    name = "random"

    def __init__(self, seed: int = 0):
        import numpy as np

        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: Observation):
        from .simulator import PITCH_DELTAS, TORQUE_FACTORS

        return (float(self.rng.choice(PITCH_DELTAS)),
                float(self.rng.choice(TORQUE_FACTORS)))
