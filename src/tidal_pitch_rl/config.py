"""Configuration dataclasses for the tidal turbine simulator and agent."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TurbineConfig:
    """Physical parameters of a (synthetic) 550 kW tidal-stream turbine."""

    rotor_radius_m: float = 8.0
    water_density: float = 1025.0          # kg/m^3, seawater
    rated_power_kw: float = 550.0
    drivetrain_efficiency: float = 0.92
    cut_in_speed: float = 0.6              # m/s
    cut_out_speed: float = 4.2             # m/s (park above this)
    rated_speed: float = 2.35              # m/s, approx. where rated power is hit
    pitch_min_deg: float = -3.0
    pitch_max_deg: float = 15.0
    pitch_rate_deg_per_step: float = 2.0   # actuator limit per 10-min step
    max_thrust_kn: float = 520.0           # blade-root / support load limit proxy
    hub_depth_m: float = 25.0
    rotor_inertia: float = 8.0e5           # kg m^2
    max_gen_torque_nm: float = 460_000.0
    idle_omega: float = 0.30               # rad/s when parked / slack water
    max_omega: float = 2.6                 # rad/s overspeed limit

    @property
    def swept_area_m2(self) -> float:
        import math

        return math.pi * self.rotor_radius_m**2


@dataclass
class RegimeConfig:
    """One tidal regime: the environment the turbine sits in for an episode."""

    name: str = "mixed"
    mean_amplitude: float = 2.35       # m/s, mean peak tidal current
    spring_neap_frac: float = 0.30     # fractional spring/neap modulation
    turbulence_intensity: float = 0.09  # OU gust sigma (fraction of current)
    fouling_initial: float = 0.15      # 0 clean .. 1 heavily biofouled
    fouling_rate_per_day: float = 0.025
    yaw_mean_deg: float = 4.0          # mean yaw misalignment
    yaw_sigma_deg: float = 5.0
    m4_frac: float = 0.08              # shallow-water M4 harmonic fraction


@dataclass
class EnvConfig:
    turbine: TurbineConfig = field(default_factory=TurbineConfig)
    step_minutes: float = 10.0
    episode_days: float = 6.0
    substeps: int = 4                  # rotor-dynamics integration substeps

    @property
    def steps_per_episode(self) -> int:
        return int(round(self.episode_days * 24 * 60 / self.step_minutes))

    @property
    def dt_hours(self) -> float:
        return self.step_minutes / 60.0


@dataclass
class AgentConfig:
    alpha_start: float = 0.15
    alpha_end: float = 0.02
    gamma: float = 0.985
    lam: float = 0.65                  # eligibility-trace decay (SARSA(lambda))
    epsilon_start: float = 0.70
    epsilon_end: float = 0.02
    train_episodes: int = 800
    seed: int = 7


# Held-out evaluation regimes (never used verbatim for training; training
# randomises regime parameters continuously around these ranges).
EVAL_REGIMES = [
    RegimeConfig("spring_tide", mean_amplitude=2.45, turbulence_intensity=0.07,
                 fouling_initial=0.10, yaw_mean_deg=3.0),
    RegimeConfig("neap_tide", mean_amplitude=1.65, turbulence_intensity=0.06,
                 fouling_initial=0.10, yaw_mean_deg=3.0),
    RegimeConfig("turbulent_channel", mean_amplitude=2.20, turbulence_intensity=0.17,
                 fouling_initial=0.20, yaw_mean_deg=6.0),
    RegimeConfig("heavy_biofouling", mean_amplitude=2.10, turbulence_intensity=0.09,
                 fouling_initial=0.65, fouling_rate_per_day=0.04, yaw_mean_deg=4.0),
    RegimeConfig("yaw_misaligned", mean_amplitude=2.15, turbulence_intensity=0.10,
                 fouling_initial=0.20, yaw_mean_deg=14.0, yaw_sigma_deg=7.0),
]
