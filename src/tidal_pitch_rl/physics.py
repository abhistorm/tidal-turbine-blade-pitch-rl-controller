"""Physics-lite hydrodynamics: Cp / Ct surfaces, loads and cavitation.

All curves are analytic, synthetic stand-ins for blade-element-momentum
tables. They encode the qualitative trade-offs a pitch controller faces:

* Cp peaks near a tip-speed ratio lambda_opt that shifts down as blades
  feather (positive pitch) or biofouling grows.
* Feathering sheds power and thrust fast; fine (negative) pitch buys a
  little extra Cp at low current but raises thrust and cavitation risk.
* Cavitation risk rises with tip speed and with negative pitch (higher
  angle of attack -> lower pressure on the suction side).
"""
from __future__ import annotations

import math

CP_PEAK_CLEAN = 0.45
LAMBDA_OPT_CLEAN = 5.6


def lambda_opt(pitch_deg: float, fouling: float) -> float:
    """Tip-speed ratio at which Cp peaks, given pitch and biofouling."""
    return LAMBDA_OPT_CLEAN - 0.15 * pitch_deg - 0.8 * fouling


def cp_peak(pitch_deg: float, fouling: float) -> float:
    peak = CP_PEAK_CLEAN * (1.0 - 0.20 * fouling)
    if pitch_deg < 0:
        peak *= 1.0 + 0.015 * (-pitch_deg)
    else:
        peak *= math.exp(-0.055 * pitch_deg)
    return min(peak, 0.48)


def power_coefficient(lam: float, pitch_deg: float, fouling: float) -> float:
    """Cp(lambda, pitch, fouling), clipped to [0, 0.48] (Betz is 0.593)."""
    if lam <= 0:
        return 0.0
    peak = cp_peak(pitch_deg, fouling)
    width = 2.3 + 0.04 * max(pitch_deg, 0.0)
    cp = peak * math.exp(-0.5 * ((lam - lambda_opt(pitch_deg, fouling)) / width) ** 2)
    # Stall at very low tip-speed ratio.
    cp *= 1.0 / (1.0 + math.exp(-(lam - 1.6) / 0.35))
    return max(0.0, min(cp, 0.48))


def thrust_coefficient(lam: float, pitch_deg: float, fouling: float) -> float:
    """Ct(lambda, pitch, fouling): rotor thrust coefficient proxy."""
    if lam <= 0:
        return 0.0
    ct = 0.85 * math.exp(-0.05 * pitch_deg) * (lam / (lam + 2.0))
    ct *= 1.0 - 0.10 * fouling
    if pitch_deg < 0:
        ct *= 1.0 + 0.04 * (-pitch_deg)
    return max(0.0, min(ct, 1.1))


def cavitation_number(tip_speed: float, hub_depth_m: float = 25.0,
                      density: float = 1025.0) -> float:
    """sigma = (p_atm + rho g h - p_vapour) / (0.5 rho U_tip^2)."""
    if tip_speed <= 0:
        return float("inf")
    numerator = 101_325.0 + density * 9.81 * hub_depth_m - 1_700.0
    return numerator / (0.5 * density * tip_speed**2)


def cavitation_critical_sigma(pitch_deg: float) -> float:
    """Inception threshold: fine pitch cavitates earlier (higher sigma_crit)."""
    return 1.9 - 0.12 * pitch_deg


def cavitation_margin(tip_speed: float, pitch_deg: float,
                      hub_depth_m: float = 25.0) -> float:
    """Positive = safe, negative = cavitating."""
    return cavitation_number(tip_speed, hub_depth_m) - cavitation_critical_sigma(pitch_deg)


def mppt_torque_constant(rotor_radius_m: float = 8.0, density: float = 1025.0) -> float:
    """k in T_gen = k * omega^2 for classical optimal-torque MPPT.

    k = 0.5 * rho * A * R^3 * Cp_max / lambda_opt^3.
    """
    area = math.pi * rotor_radius_m**2
    return (0.5 * density * area * rotor_radius_m**3
            * CP_PEAK_CLEAN / LAMBDA_OPT_CLEAN**3)
