# Tidal Turbine Blade-Pitch RL Controller

A reinforcement-learning blade-pitch controller for a tidal-stream turbine,
built from scratch in NumPy: a physics-lite simulator (M2 tidal cycles with
spring/neap modulation, turbulence gusts, rotor-speed dynamics,
Cp(lambda, pitch) power curve, thrust and cavitation limits, biofouling
drift, yaw misalignment) and a tabular **SARSA(lambda)** agent that sets
blade pitch and generator torque to maximise energy capture while
respecting load and cavitation constraints.

> **Honest headline:** on held-out tidal regimes the RL policy captures
> about the same energy as the classical MPPT pitch schedule (20.28 vs
> 20.37 MWh per 6-day episode, -0.4%) with **fewer constraint violations**
> (overload 0.54% vs 0.63% of steps, cavitation 0.20% vs 0.28%), and it
> wins on energy in the neap-tide and heavy-biofouling regimes where
> adapting pitch/torque to conditions pays. But the classical MPPT
> schedule still earns the best overall constrained reward, mainly
> because its pitch moves are much smoother (83 deg of pitch travel per
> episode vs 237 deg for RL). Fixed pitch captures marginally the most
> raw energy and pays for it with 5-13x more violations. **All data is
> synthetic** — analytic Cp/Ct curves and a made-up tidal channel; no
> real turbine or site data is used anywhere.

![Regime comparison](docs/images/regime_comparison.png)

## Problem

A tidal turbine lives or dies by its pitch controller. Below rated current
you want the blades at the fine pitch and tip-speed ratio that maximise
Cp; above rated (spring-tide peaks) the generator cannot absorb more
power, so the blades must feather to shed energy — otherwise thrust
overloads the support structure, tip speed climbs into cavitation, and
fatigue damage accumulates. Biofouling slowly drags the optimal operating
point down, yaw misalignment steals effective current, and turbulence
gusts arrive faster than a pitch actuator can move. The controller must
trade energy against loads, cavitation, and actuator wear, ideally
feathering *before* the peak arrives rather than reacting to it.

## Simulator design

One episode = 6 days at 10-minute control steps (864 steps, ~12 tidal
cycles) for a synthetic 550 kW turbine (16 m rotor, hub 25 m deep).

- **Tidal current** (`simulator.py`): M2 tide (12.42 h) with spring/neap
  amplitude modulation (14.77 d) and a shallow-water M4 harmonic.
  Ornstein-Uhlenbeck turbulence gusts (correlation time ~30 min) ride on
  top. The controller observes the smooth tidal speed and its
  rising/falling/slack trend, not future gusts.
- **Hydrodynamics** (`physics.py`): analytic Cp(lambda, pitch, fouling)
  peaking at 0.45 near lambda_opt = 5.6 (shifting down as blades feather
  or foul), Ct thrust coefficient, and a cavitation number
  sigma = (p_atm + rho g h - p_v) / (0.5 rho U_tip^2) with a
  pitch-dependent inception threshold. Fine (negative) pitch buys a
  little Cp but raises thrust and cavitation risk.
- **Rotor dynamics**: rotor speed lags (tau = 360 s) toward the
  torque-balance equilibrium of hydrodynamic vs generator torque
  (T_gen = k * torque_factor * omega^2, the classical MPPT law). Above
  rated power the generator braking saturates, so equilibrium speed
  rises unless the blades feather — the mechanism that makes pitch
  control matter at spring peaks.
- **Degradation**: biofouling grows through the episode (Cp peak -20% at
  full fouling, lambda_opt shifts down); yaw misalignment drifts as an
  OU process and cuts effective current (power ~cos^3) while raising
  asymmetric loads.
- **Constraints**: thrust limit 520 kN (overload), cavitation margin < 0,
  overspeed, pitch range [-3, 15] deg with a 2 deg/step actuator rate
  limit, cut-in 0.6 m/s, cut-out 4.2 m/s, electrical power capped at
  550 kW.

![Cp and Ct surfaces](docs/images/cp_ct_surface.png)

### Actions

15 discrete actions: pitch move {-2, -1, 0, +1, +2} deg x generator
torque factor {0.88, 1.00, 1.14} relative to the MPPT torque law.

## RL formulation

- **State abstraction** (2,160 states): tidal-speed bin (6) x tip-speed
  ratio bin (5) x pitch bin (6) x tidal trend (3) x fouling level (2) x
  yaw level (2).
- **Reward**: `energy_kWh/40 - 12*overload_excess - 6*cavitation_severity
  - 4*overspeed - 0.12*|pitch move|`. The pitch-travel term prices
  actuator wear; it is also where the RL policy loses most reward to
  the smooth classical schedule.
- **Agent**: SARSA(lambda) from scratch (`agent.py`), sparse accumulating
  eligibility traces, gamma = 0.985, lambda = 0.65, epsilon 0.70 -> 0.02,
  alpha 0.15 -> 0.02, 800 training episodes under **domain
  randomisation** (mean amplitude, turbulence, fouling, yaw, harmonics
  resampled every episode), so held-out regimes are genuinely unseen
  combinations.

## Baselines

- **Fixed pitch**: pitch locked at 0 deg, MPPT torque, no load shedding.
- **MPPT schedule**: classical structure — MPPT torque, pitch feathers
  linearly above rated current (2.35 m/s) with rotor-speed feedback.
- **Greedy oracle lookup**: each step grid-searches reachable pitch x
  torque with the *true* physics model and the same penalty weights,
  plus one-step rotor-speed foresight. Strong on energy, myopic on
  constraints: it only feathers once penalties are already being paid.

## Results (held-out, synthetic)

5 regimes x 8 unseen seeds each (paired seeds across controllers),
6-day episodes. Full numbers in `results.json`.

| Controller | Energy (MWh/ep) | Capacity factor | Overload (% steps) | Cavitation (% steps) | Fatigue proxy* | Pitch travel (deg/ep) | Reward |
|---|---|---|---|---|---|---|---|
| **RL SARSA(lambda)** | 20.28 | 0.256 | **0.54** | **0.20** | 7.71 | 237 | 466.7 |
| Fixed pitch | **20.48** | 0.259 | 2.51 | 2.62 | 14.39 | 0 | 367.5 |
| MPPT schedule | 20.37 | 0.257 | 0.63 | 0.28 | **7.36** | 83 | **485.1** |
| Greedy oracle | 20.38 | 0.257 | 1.30 | 1.04 | 10.59 | 80 | 462.0 |

\*Fatigue proxy = sum of (thrust/limit)^4 * dt, i.e. equivalent hours at
the load limit; a relative comparison only, not a damage calculation.

Per regime, energy (MWh) / total violations (% of steps):

| Regime | RL | MPPT schedule | Greedy oracle | Fixed pitch |
|---|---|---|---|---|
| Spring tide | 27.89 / **0.45** | **28.77** / 1.56 | 28.37 / 4.37 | 28.86 / 13.85 |
| Neap tide | **11.32** / 0.00 | 11.04 / 0.00 | 11.32 / 0.00 | 11.04 / 0.00 |
| Turbulent channel | 22.46 / **2.11** | 22.68 / 2.50 | 22.30 / 3.79 | 22.89 / 7.23 |
| Heavy biofouling | **19.26** / 0.25 | 18.87 / **0.07** | 19.17 / 1.39 | 18.97 / 1.53 |
| Yaw misaligned | 20.49 / 0.88 | 20.50 / **0.42** | 20.72 / 2.18 | 20.61 / 3.01 |

Reading it honestly: RL is the safest controller overall and adapts best
when conditions drift (neap +2.5% energy vs MPPT, heavy biofouling
+2.1%), but in spring tides it feathers earlier/more than MPPT and gives
up ~3% energy there, and its pitch chatter costs actuator wear. A
production controller would likely keep the MPPT structure and use RL
(or gain scheduling) only for the adaptation layer.

![Episode time series](docs/images/episode_timeseries.png)

### Ablations (400 training episodes each, same held-out evaluation)

| Variant | Energy (MWh/ep) | Overload (%) | Cavitation (%) | Fatigue | Reward |
|---|---|---|---|---|---|
| Full RL (800 ep) | 20.28 | 0.54 | 0.20 | 7.71 | 466.7 |
| No trend feature | 20.28 | 0.38 | 0.22 | 7.09 | 463.1 |
| No fouling/yaw features | 20.61 | 0.92 | 0.34 | 9.85 | 448.2 |
| Energy-only reward (no penalties) | 20.81 | 4.32 | 2.99 | 28.26 | 270.7 |

The constraint penalties are doing the real work: removing them buys
+2.6% energy at 8x the overload rate and 3.7x the fatigue proxy.
Dropping fouling/yaw features also trades safety for energy. The trend
feature makes little difference at this state resolution — the speed and
pitch bins already imply most of it.

![Learning curve](docs/images/learning_curve.png)

## How to run

```bash
pip install -r requirements.txt
python run_experiment.py            # train 800 eps, evaluate, plot (~2.5 min)
python run_experiment.py --episodes 200 --skip-ablations   # quick run
pytest -q                           # 40 tests
```

`run_experiment.py` writes `results.json` and regenerates the four plots
in `docs/images/` from the actual run.

## Project layout

```
src/tidal_pitch_rl/
  config.py      turbine / regime / agent configuration, held-out regimes
  physics.py     Cp, Ct, cavitation, MPPT torque constant
  simulator.py   tidal current, rotor dynamics, env step/reset
  agent.py       tabular SARSA(lambda), state encoding
  baselines.py   fixed pitch, MPPT schedule, greedy oracle, random
  evaluate.py    training loop, held-out evaluation, metrics
  plotting.py    Cp/Ct surface, time series, regime bars, learning curve
  cli.py         end-to-end experiment entry point
tests/           40 pytest tests (physics, simulator, agent, baselines)
```

Pure Python + NumPy + matplotlib. No sklearn, no torch, no gym.

## Limitations

- Synthetic analytic hydrodynamics, not BEM/CFD tables; absolute numbers
  (capacity factor ~0.26, violation rates) describe this made-up channel,
  not any real site or turbine.
- Rotor dynamics are a first-order lag to torque equilibrium, not a full
  drivetrain/structural model; fatigue is a (load/limit)^4 proxy.
- Tabular state abstraction is coarse; pitch chatter suggests function
  approximation or action smoothing would help. Single turbine, no
  array/wake interaction, no grid or price signals, no maintenance
  (cleaning) decisions.
- Evaluation seeds vary the spring/neap phase, so per-episode energy
  variance is large; comparisons are paired by seed.

## License

MIT — see `LICENSE`.
