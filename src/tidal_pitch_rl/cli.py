"""Command-line entry point: train, evaluate, plot, write results.json."""
from __future__ import annotations

import argparse
import json
import os
import time

from . import plotting
from .baselines import FixedPitch, GreedyOracleLookup, MpptPitchSchedule
from .config import EVAL_REGIMES
from .evaluate import evaluate_controller, run_episode, train_agent
from .simulator import TidalTurbineEnv


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=800,
                        help="RL training episodes")
    parser.add_argument("--ablation-episodes", type=int, default=300)
    parser.add_argument("--eval-seeds", type=int, default=8,
                        help="held-out seeds per regime")
    parser.add_argument("--out", default="results.json")
    parser.add_argument("--images", default=os.path.join("docs", "images"))
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args(argv)
    t0 = time.time()
    seeds = list(range(200, 200 + args.eval_seeds))

    print(f"Training SARSA(lambda) for {args.episodes} episodes ...")
    agent, history = train_agent(episodes=args.episodes)

    controllers = {
        "rl_sarsa_lambda": agent.greedy_action,
        "fixed_pitch": FixedPitch(),
        "mppt_schedule": MpptPitchSchedule(),
        "greedy_oracle": GreedyOracleLookup(),
    }
    results = {}
    for name, controller in controllers.items():
        print(f"Evaluating {name} on {len(EVAL_REGIMES)} held-out regimes "
              f"x {len(seeds)} seeds ...")
        results[name] = evaluate_controller(controller, seeds=seeds)
        o = results[name]["overall"]
        print(f"  {name}: {o['energy_mwh']:.2f} MWh/ep, CF={o['capacity_factor']:.3f}, "
              f"overload={o['overload_pct_steps']:.2f}% cav={o['cavitation_pct_steps']:.2f}% "
              f"fatigue={o['fatigue_proxy']:.3f}")

    ablations = {}
    if not args.skip_ablations:
        for name, kwargs in {
            "no_trend_feature": dict(use_trend=False),
            "no_fouling_yaw_features": dict(use_fouling_yaw=False),
            "energy_only_reward": dict(reward_penalties=False),
        }.items():
            print(f"Ablation {name}: training {args.ablation_episodes} episodes ...")
            ab_agent, _ = train_agent(episodes=args.ablation_episodes,
                                      checkpoint_every=10**9, log=None, **kwargs)
            ablations[name] = evaluate_controller(ab_agent.greedy_action,
                                                  seeds=seeds)
            o = ablations[name]["overall"]
            print(f"  {name}: {o['energy_mwh']:.2f} MWh/ep, "
                  f"overload={o['overload_pct_steps']:.2f}% "
                  f"cav={o['cavitation_pct_steps']:.2f}%")

    # Plots from actual run data.
    env = TidalTurbineEnv()
    spring = EVAL_REGIMES[0]
    _, hist_rl = run_episode(env, agent.greedy_action, seed=200,
                             regime=spring, record=True)
    _, hist_mppt = run_episode(env, MpptPitchSchedule(), seed=200,
                               regime=spring, record=True)
    _, hist_greedy = run_episode(env, GreedyOracleLookup(), seed=200,
                                 regime=spring, record=True)
    # First 48 hours keep the time series readable.
    n = 48 * 6
    plotting.plot_cp_surface(os.path.join(args.images, "cp_ct_surface.png"))
    plotting.plot_timeseries(
        os.path.join(args.images, "episode_timeseries.png"),
        {"RL SARSA(lambda)": hist_rl[:n], "MPPT schedule": hist_mppt[:n],
         "greedy oracle": hist_greedy[:n]})
    plotting.plot_regime_bars(os.path.join(args.images, "regime_comparison.png"),
                              results)
    plotting.plot_learning_curve(os.path.join(args.images, "learning_curve.png"),
                                 history)
    print(f"Plots written to {args.images}/")

    payload = {
        "synthetic": True,
        "train_episodes": args.episodes,
        "ablation_episodes": None if args.skip_ablations else args.ablation_episodes,
        "eval_seeds": seeds,
        "eval_regimes": [r.name for r in EVAL_REGIMES],
        "results": results,
        "ablations": ablations,
        "validation_curve": history["validation"],
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Results written to {args.out} in {payload['runtime_seconds']}s")
    return payload


if __name__ == "__main__":
    main()
