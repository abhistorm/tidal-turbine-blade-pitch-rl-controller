"""Tidal-stream turbine environment.

One episode = 6 days at 10-minute control steps (864 steps), roughly twelve
semi-diurnal tidal cycles. The current follows an M2 tide (12.42 h period)
with spring/neap amplitude modulation (14.77 d), a shallow-water M4
harmonic, Ornstein-Uhlenbeck turbulence gusts, slowly drifting yaw
misalignment and growing biofouling. Rotor speed integrates the
aerodynamic/hydrodynamic vs generator torque balance in substeps.

Actions are (pitch_delta_deg, torque_factor): pitch moves are rate-limited
by the actuator, and the generator torque setpoint is a multiple of the
classical MPPT optimal-torque law T = k * omega^2.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import physics
from .config import EnvConfig, RegimeConfig

M2_PERIOD_H = 12.42
SPRING_NEAP_PERIOD_D = 14.77

# Discrete action set for the RL agent: pitch move x torque factor.
PITCH_DELTAS = (-2.0, -1.0, 0.0, 1.0, 2.0)
TORQUE_FACTORS = (0.88, 1.0, 1.14)
N_ACTIONS = len(PITCH_DELTAS) * len(TORQUE_FACTORS)


def decode_action(index: int) -> tuple[float, float]:
    i, j = divmod(int(index), len(TORQUE_FACTORS))
    return PITCH_DELTAS[i], TORQUE_FACTORS[j]


@dataclass
class Observation:
    current_speed: float      # m/s, magnitude incl. turbulence
    tidal_speed: float        # m/s, smooth tidal component only
    trend: int                # -1 falling, 0 slack, +1 rising
    omega: float              # rad/s
    pitch_deg: float
    lam: float                # tip-speed ratio
    power_kw: float           # last electrical power
    fouling: float            # 0..1 (estimated by the controller)
    yaw_deg: float
    thrust_kn: float
    cavitation_margin: float
    step: int


class TidalTurbineEnv:
    def __init__(self, config: EnvConfig | None = None,
                 reward_penalties: bool = True):
        self.cfg = config or EnvConfig()
        self.t = self.cfg.turbine
        self.reward_penalties = reward_penalties
        self.k_mppt = physics.mppt_torque_constant(self.t.rotor_radius_m,
                                                   self.t.water_density)
        self.regime = RegimeConfig()
        self._lam_eq_cache: dict = {}
        self._tidal_cache: dict = {}
        self.rng = np.random.default_rng(0)
        self._reset_state()

    # -- regime / reset ----------------------------------------------------
    def _reset_state(self) -> None:
        self.step_count = 0
        self.omega = 1.0
        self.pitch = 0.0
        self.fouling = self.regime.fouling_initial
        self.yaw = self.regime.yaw_mean_deg
        self.gust = 0.0
        self.phase = 0.0
        self.spring_phase = 0.0
        self.last_power_kw = 0.0
        self.last_thrust_kn = 0.0
        self.last_cav_margin = 5.0
        self.last_speed = 0.0

    def reset(self, seed: int | None = None,
              regime: RegimeConfig | None = None) -> Observation:
        if regime is not None:
            self.regime = regime
        self.rng = np.random.default_rng(seed)
        self._tidal_cache.clear()
        self._reset_state()
        self.phase = float(self.rng.uniform(0, 2 * math.pi))
        self.spring_phase = float(self.rng.uniform(0, 2 * math.pi))
        self.yaw = float(self.rng.normal(self.regime.yaw_mean_deg,
                                         self.regime.yaw_sigma_deg * 0.5))
        return self._observe()

    def random_regime(self, rng: np.random.Generator) -> RegimeConfig:
        """Domain randomisation for training (held-out regimes differ)."""
        return RegimeConfig(
            name="train_random",
            mean_amplitude=float(rng.uniform(1.7, 2.55)),
            spring_neap_frac=float(rng.uniform(0.20, 0.40)),
            turbulence_intensity=float(rng.uniform(0.04, 0.16)),
            fouling_initial=float(rng.uniform(0.0, 0.55)),
            fouling_rate_per_day=float(rng.uniform(0.01, 0.045)),
            yaw_mean_deg=float(rng.uniform(-12, 12)),
            yaw_sigma_deg=float(rng.uniform(3, 7)),
            m4_frac=float(rng.uniform(0.05, 0.2)),
        )

    # -- tidal current ------------------------------------------------------
    def tidal_speed(self, step: int) -> tuple[float, int]:
        """Smooth tidal speed magnitude and rising/falling/slack trend."""
        if step in self._tidal_cache:
            return self._tidal_cache[step]
        hours = step * self.cfg.step_minutes / 60.0
        days = hours / 24.0
        amp = self.regime.mean_amplitude * (
            1.0 + self.regime.spring_neap_frac
            * math.cos(2 * math.pi * days / SPRING_NEAP_PERIOD_D + self.spring_phase))
        theta = 2 * math.pi * hours / M2_PERIOD_H + self.phase
        signed = amp * (math.sin(theta)
                        + self.regime.m4_frac * math.sin(2 * theta + 0.7))
        # Numerical derivative for the trend the controller can observe.
        eps_h = 0.5
        theta2 = 2 * math.pi * (hours + eps_h) / M2_PERIOD_H + self.phase
        signed2 = amp * (math.sin(theta2)
                         + self.regime.m4_frac * math.sin(2 * theta2 + 0.7))
        deriv = (abs(signed2) - abs(signed)) / eps_h
        if abs(signed) < 0.8 or abs(deriv) < 0.05:
            trend = 0
        else:
            trend = 1 if deriv > 0 else -1
        result = (abs(signed), trend)
        self._tidal_cache[step] = result
        return result

    def _observe(self) -> Observation:
        tidal, trend = self.tidal_speed(self.step_count)
        v_eff = max(self.last_speed, 0.05)
        return Observation(
            current_speed=self.last_speed, tidal_speed=tidal, trend=trend,
            omega=self.omega, pitch_deg=self.pitch,
            lam=self.omega * self.t.rotor_radius_m / v_eff,
            power_kw=self.last_power_kw, fouling=self.fouling, yaw_deg=self.yaw,
            thrust_kn=self.last_thrust_kn, cavitation_margin=self.last_cav_margin,
            step=self.step_count)

    # -- dynamics -----------------------------------------------------------
    def _equilibrium_lambda(self, torque_factor: float) -> float:
        """Lambda where aero torque = generator torque (bisection).

        T_aero = T_gen  <=>  Cp(lam) = Cp_max * torque_factor * (lam/lam_opt)^3
        for the MPPT torque law T_gen = k * torque_factor * omega^2.
        """
        key = (round(self.pitch, 1), round(self.fouling, 2), round(torque_factor, 2))
        if key in self._lam_eq_cache:
            return self._lam_eq_cache[key]
        lo, hi = 2.0, 12.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            g = (physics.power_coefficient(mid, self.pitch, self.fouling)
                 - physics.CP_PEAK_CLEAN * torque_factor
                 * (mid / physics.LAMBDA_OPT_CLEAN) ** 3)
            if g > 0:
                lo = mid
            else:
                hi = mid
        result = 0.5 * (lo + hi)
        self._lam_eq_cache[key] = result
        return result

    def step(self, action) -> tuple[Observation, float, bool, dict]:
        """action: discrete index, or (pitch_delta_deg, torque_factor)."""
        if isinstance(action, (int, np.integer)):
            pitch_delta, torque_factor = decode_action(int(action))
        else:
            pitch_delta, torque_factor = float(action[0]), float(action[1])
        pitch_delta = float(np.clip(pitch_delta,
                                    -self.t.pitch_rate_deg_per_step,
                                    self.t.pitch_rate_deg_per_step))
        old_pitch = self.pitch
        self.pitch = float(np.clip(self.pitch + pitch_delta,
                                   self.t.pitch_min_deg, self.t.pitch_max_deg))
        pitch_moved = abs(self.pitch - old_pitch)

        tidal, trend = self.tidal_speed(self.step_count)
        # OU turbulence gust (correlation time ~30 min).
        dt_h = self.cfg.dt_hours
        decay = math.exp(-dt_h / 0.5)
        self.gust = (decay * self.gust
                     + self.regime.turbulence_intensity
                     * math.sqrt(max(1 - decay**2, 0.0))
                     * float(self.rng.normal()))
        # Yaw misalignment drifts as an OU process around its mean.
        yaw_decay = math.exp(-dt_h / 6.0)
        self.yaw = (self.regime.yaw_mean_deg
                    + yaw_decay * (self.yaw - self.regime.yaw_mean_deg)
                    + self.regime.yaw_sigma_deg * math.sqrt(max(1 - yaw_decay**2, 0.0))
                    * float(self.rng.normal()) * 0.4)
        speed = max(0.0, tidal * (1.0 + self.gust))
        v_eff = speed * max(math.cos(math.radians(self.yaw)), 0.5)
        self.fouling = min(1.0, self.fouling
                           + self.regime.fouling_rate_per_day * dt_h / 24.0)

        parked = speed < self.t.cut_in_speed or speed > self.t.cut_out_speed
        area = self.t.swept_area_m2
        rho = self.t.water_density
        # Rotor-speed dynamics as a first-order lag (time constant from
        # rotor inertia) toward the torque-balance equilibrium speed.
        # Above rated power the generator braking torque saturates, so
        # the equilibrium speed rises unless the blades feather -- this
        # is what makes pitch control matter at spring-tide peaks.
        tau_s = 360.0
        lag = 1.0 - math.exp(-self.cfg.step_minutes * 60.0 / tau_s)
        if parked:
            self.omega += (self.t.idle_omega - self.omega) * lag
            power_kw = 0.0
            thrust_kn = 0.05 * 0.5 * rho * area * speed**2 / 1000.0
            cav_margin = physics.cavitation_margin(
                self.omega * self.t.rotor_radius_m, self.pitch, self.t.hub_depth_m)
        else:
            lam_eq = self._equilibrium_lambda(torque_factor)
            omega_eq = lam_eq * v_eff / self.t.rotor_radius_m
            cp_eq = physics.power_coefficient(lam_eq, self.pitch, self.fouling)
            p_mech_eq = 0.5 * rho * area * cp_eq * v_eff**3 / 1000.0
            p_cap = self.t.rated_power_kw / self.t.drivetrain_efficiency
            if p_mech_eq > p_cap:
                omega_target = min(3.1, omega_eq * math.sqrt(p_mech_eq / p_cap))
            else:
                omega_target = omega_eq
            self.omega = float(np.clip(
                self.omega + (omega_target - self.omega) * lag, 0.15, 3.2))
            lam = self.omega * self.t.rotor_radius_m / max(v_eff, 0.05)
            cp = physics.power_coefficient(lam, self.pitch, self.fouling)
            p_mech_kw = 0.5 * rho * area * cp * v_eff**3 / 1000.0
            power_kw = min(self.t.rated_power_kw,
                           self.t.drivetrain_efficiency * p_mech_kw)
            ct = physics.thrust_coefficient(lam, self.pitch, self.fouling)
            yaw_load = 1.0 + 0.5 * math.sin(math.radians(self.yaw))**2
            thrust_kn = 0.5 * rho * area * ct * v_eff**2 * yaw_load / 1000.0
            cav_margin = physics.cavitation_margin(
                self.omega * self.t.rotor_radius_m, self.pitch, self.t.hub_depth_m)

        self.last_speed = speed
        self.last_power_kw = power_kw
        self.last_thrust_kn = thrust_kn
        self.last_cav_margin = cav_margin
        self.step_count += 1
        done = self.step_count >= self.cfg.steps_per_episode

        energy_kwh = power_kw * dt_h
        overload_frac = max(0.0, thrust_kn / self.t.max_thrust_kn - 1.0)
        cav_severity = max(0.0, -cav_margin)
        overspeed = max(0.0, self.omega - self.t.max_omega)
        reward = energy_kwh / 40.0
        if self.reward_penalties:
            reward -= 12.0 * overload_frac
            reward -= 6.0 * cav_severity
            reward -= 4.0 * overspeed
            reward -= 0.12 * pitch_moved
        info = {
            "energy_kwh": energy_kwh,
            "power_kw": power_kw,
            "current_speed": speed,
            "tidal_speed": tidal,
            "pitch_deg": self.pitch,
            "omega": self.omega,
            "thrust_kn": thrust_kn,
            "overload": bool(thrust_kn > self.t.max_thrust_kn),
            "overload_frac": overload_frac,
            "cavitation": bool(cav_margin < 0 and not parked),
            "cavitation_margin": cav_margin,
            "fatigue_proxy": (thrust_kn / self.t.max_thrust_kn) ** 4 * dt_h,
            "pitch_travel_deg": pitch_moved,
            "fouling": self.fouling,
            "yaw_deg": self.yaw,
            "parked": parked,
        }
        return self._observe(), float(reward), done, info
