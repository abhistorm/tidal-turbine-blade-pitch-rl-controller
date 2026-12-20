"""Plots generated from actual run data (saved under docs/images/)."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import physics


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_cp_surface(path: str) -> str:
    lam = np.linspace(1.5, 10, 120)
    pitch = np.linspace(-3, 15, 120)
    L, P = np.meshgrid(lam, pitch)
    cp = np.vectorize(lambda l, p: physics.power_coefficient(l, p, 0.1))(L, P)
    ct = np.vectorize(lambda l, p: physics.thrust_coefficient(l, p, 0.1))(L, P)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, data, title in zip(axes, (cp, ct),
                               ("Power coefficient Cp(lambda, pitch)",
                                "Thrust coefficient Ct(lambda, pitch)")):
        c = ax.contourf(L, P, data, levels=24, cmap="viridis")
        ax.plot([physics.lambda_opt(p, 0.1) for p in pitch], pitch,
                "w--", lw=1.2, label="lambda_opt(pitch)")
        ax.set_xlabel("tip-speed ratio lambda")
        ax.set_ylabel("blade pitch (deg)")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        fig.colorbar(c, ax=ax, shrink=0.9)
    fig.suptitle("Synthetic hydrodynamics at fouling = 0.1", fontsize=11)
    return _save(fig, path)


def plot_timeseries(path: str, histories: dict, step_minutes: float = 10.0) -> str:
    """histories: label -> list of step info dicts (same seed/regime)."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for label, hist in histories.items():
        t = np.arange(len(hist)) * step_minutes / 60.0
        axes[0].plot(t, [h["current_speed"] for h in hist], lw=1.0, label=label)
        axes[1].plot(t, [h["power_kw"] for h in hist], lw=1.0, label=label)
        axes[2].plot(t, [h["pitch_deg"] for h in hist], lw=1.2, label=label)
    axes[0].set_ylabel("current (m/s)")
    axes[0].set_title("Held-out spring-tide episode: RL vs classical MPPT schedule")
    axes[1].set_ylabel("power (kW)")
    axes[1].axhline(550, color="grey", ls="--", lw=0.8)
    axes[2].set_ylabel("pitch (deg)")
    axes[2].set_xlabel("hours")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=3)
    return _save(fig, path)


def plot_regime_bars(path: str, results: dict) -> str:
    """results: controller name -> evaluate_controller output."""
    regimes = list(next(iter(results.values()))["per_regime"].keys())
    names = list(results.keys())
    x = np.arange(len(regimes))
    width = 0.8 / len(names)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for i, name in enumerate(names):
        energy = [results[name]["per_regime"][r]["energy_mwh"] for r in regimes]
        viol = [results[name]["per_regime"][r]["overload_pct_steps"]
                + results[name]["per_regime"][r]["cavitation_pct_steps"]
                for r in regimes]
        axes[0].bar(x + i * width, energy, width, label=name)
        axes[1].bar(x + i * width, viol, width, label=name)
    for ax, title, ylab in zip(
            axes,
            ("Energy captured per 6-day episode (held-out)",
             "Constraint violations (% of steps, overload + cavitation)"),
            ("MWh", "% of steps")):
        ax.set_xticks(x + width * (len(names) - 1) / 2)
        ax.set_xticklabels([r.replace("_", "\n") for r in regimes], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylab)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    return _save(fig, path)


def plot_learning_curve(path: str, history: dict) -> str:
    energy = np.array(history["episode_energy_mwh"])
    window = 25
    smooth = np.convolve(energy, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(energy, alpha=0.25, lw=0.7, label="training episode energy")
    ax.plot(np.arange(window - 1, len(energy)), smooth, lw=2,
            label=f"{window}-episode moving average")
    if history.get("validation"):
        eps, vals = zip(*history["validation"])
        ax.plot(eps, vals, "o-", color="darkorange",
                label="greedy validation (spring+neap, fixed seeds)")
    ax.set_xlabel("training episode")
    ax.set_ylabel("energy per 6-day episode (MWh)")
    ax.set_title("SARSA(lambda) learning curve (domain-randomised regimes)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return _save(fig, path)
