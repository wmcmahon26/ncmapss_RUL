# Turbofan Engine Health Monitoring — N-CMAPSS

An end-to-end system that answers three maintenance questions from engine
sensor data alone:

| Question | Output |
|---|---|
| **When** is maintenance needed? | Remaining useful life in cycles, with a calibrated confidence band |
| **Where** is maintenance needed? | Per-component degradation inferred from sensors that never observe the component directly |
| **How urgent?** | A ranked fleet report with GROUND / SCHEDULE / MONITOR actions |

Built on NASA's N-CMAPSS dataset (Arias Chao et al., 2021) — full flight
profiles at 1 Hz with labelled per-component health parameters.

```bash
python run_pipeline.py
```

## Results — subset DS02

| Metric | Value |
|---|---|
| RUL prediction, held-out engines | **8.98 cycles RMSE** |
| Leave-one-unit-out estimate | 7.58 cycles |
| HPT efficiency inferred from sensors | **R² 0.66** |
| Data reduction | 6,517,190 samples → 648 flights |

![Fleet report](Plots/phase5_fleet.png)

Three engines the model has never seen, ranked by conservative remaining life,
each with an inferred work scope.

![RUL tracking](Plots/phase3_trajectories.png)

## How it works

Six stages, one script each, run in order by `run_pipeline.py`.

**Phase 0 — Recon.** Survey the raw HDF5: array shapes, engines, and which of
the ten health parameters actually degrade. In DS02 only three do — HPT
efficiency, LPT efficiency and LPT flow. The other seven are identically zero,
and modelling them would score perfectly while learning nothing.

**Phase 1 — Aggregation.** N-CMAPSS samples at 1 Hz *within* flights, so one
subset is millions of rows. Both target questions are per-cycle quantities, so
each flight is collapsed to one feature row: seven statistics (mean, std, min,
max, p10, p50, p90) across 18 channels — 4 flight-condition descriptors and 14
measured sensors. 6.5M samples become 648 flights, and everything downstream
runs on CPU in seconds.

Sensor arrays are read in chunks *aligned to cycle boundaries*, so peak memory
is flat regardless of file size. Virtual sensors (`X_v`) are deliberately
excluded: they are simulator internals — station temperatures, mass flows,
stall margins — that no real engine instruments. Training on them produces a
model that cannot be deployed.

**Phase 2 — Condition-normalized residuals.** *The technical centerpiece.*

A sensor reading depends on both flight condition and engine health. At 40,000
ft a healthy engine looks nothing like the same engine at sea level, and that
variation swamps degradation. Because flight condition varies continuously
through climb, cruise and descent, simple grouping cannot separate them.

Instead, learn what each sensor *should* read given flight condition alone —
fit on healthy flights from training engines only — and use the error:

```
baseline:  sensor  ≈  f(alt, Mach, TRA, T2, flight class)
feature:   residual = actual − predicted
```

A healthy engine produces residuals near zero at any condition; a degrading one
drifts. Residuals are then smoothed over a 5-cycle window, since a single
flight is noisy and the trend is the signal.

**54 of 196 residuals shift more than 3σ by end of life; 21 exceed 5σ.** The
strongest are T50 and T48 — LPT exit and HPT exit temperatures. The active
faults in DS02 are HPT and LPT degradation. The method surfaced turbine-section
*temperatures* for turbine-section *faults* without being told which components
were failing.

![Residual trajectories](Plots/phase2_residual_trajectories.png)

**Phase 3 — When.** Gradient boosting on centered residuals, validated
leave-one-unit-out. Intervals come from conformal calibration on out-of-fold
errors rather than a nominal quantile level.

**Phase 4 — Where.** Multi-output regression predicting the active health
parameters. Scored per component, and at engine level: does the model pick the
same dominant failing component as ground truth?

**Phase 5 — Rank.** A rules layer, not a model. Timeline comes from the RUL
model's conservative *lower bound*, never the point estimate — overestimating
remaining life risks an in-flight failure while underestimating it costs an
early shop visit, and a priority list sorted on the mean pretends those errors
are symmetric. Work scope comes from the health model, gated on its measured R².

## Two failures worth more than the successes

**Condition-normalized is not engine-normalized.** The first working pipeline
scored 8.57 in cross-validation and **21.70** on held-out engines. The cause
was visible in one diagnostic — the mean residual over each engine's first five
cycles, which should be zero for a healthy engine:

| Engine | T50 residual | T48 residual |
|---|---|---|
| dev units (all six) | −0.27 … 1.44 | 0.52 … 4.81 |
| **test unit 14** | **+24.85** | **+13.03** |
| test unit 11 | −3.18 | −5.94 |

The Phase 2 baseline was fit on development units, so it never learned test
unit 14's manufacturing offset. The model read a residual of +24.8 on a
brand-new engine as catastrophic degradation. Centering each engine on its own
early-life residual fixed it:

| | Test RMSE |
|---|---|
| residuals, uncentered | 21.70 |
| residuals, centered per engine | 11.96 |
| centered + cycle count | **8.98** |

This only surfaced because validation held out whole engines. A random row
split would have hidden it completely and reported a flattering number.

**Two of three components are unlearnable here, and it is a data problem.**

| Target | Dev engines affected | Test R² |
|---|---|---|
| HPT_eff_mod | 6 / 6 | **0.66** |
| LPT_eff_mod | 3 / 6 | −1.78 |
| LPT_flow_mod | 3 / 6 | 0.25 |

Units 2, 5 and 10 put 100% of their damage in HPT efficiency; only units 16, 18
and 20 degrade the LPT at all. Under leave-one-unit-out that leaves as few as
two training engines exhibiting the mode being learned. Negative R² means worse
than predicting the mean — and no hyperparameter fixes two examples.

Consequently component identification is correct for 1 of 3 test engines: the
model calls HPT every time, because HPT is effectively all it has seen. The
pipeline reports this rather than hiding it — Phase 4 prints a thin-support
diagnosis, and Phase 5 refuses to attribute a component whose R² falls below a
threshold, reporting "undetermined" instead of a confident-looking label.

The remedy is more engines that fail that way. `ncmapss_aggregate.py --scan`
surveys fault coverage across all subsets cheaply, and pooling several files
gives every component enough engines to learn from.

![Component health](Plots/phase4_component_health.png)

## Honest weaknesses

- **Predictions skew unsafe.** 73% of test flights overestimate remaining life.
  The PHM08 competition scored this asymmetry explicitly; this model optimizes
  plain squared error. Retraining against an asymmetric objective is the
  clearest next step.
- **Intervals under-cover out of sample.** Conformal calibration on development
  engines gave a band of [−12.2, +15.3] cycles, but only 83% of test flights
  fell inside a nominally 90% interval, with 16% below the lower bound against
  5% expected. Test engines degrade differently from development engines, so
  errors estimated within the development set understate real error. The
  pipeline prints this warning rather than reporting the nominal figure.
- **Nine engines total.** Six development, three test. Per-unit RMSE ranges from
  7.6 to 10.6 and the leave-one-unit-out spread is 2.78 cycles — with a fleet
  this small, one unusual engine moves every aggregate number.
- **Per-flight aggregation trades accuracy for tractability.** Sequence models
  over raw 1 Hz windows are the standard route to better RMSE, at the cost of
  GPU training.
- **Simulated data.** No sensor dropout, no mid-life maintenance actions, no
  inconsistent operational reporting.

## Repository

| File | Phase |
|---|---|
| `run_pipeline.py` | runs everything in order |
| `ncmapss_recon.py` | 0 — inspect the raw HDF5 |
| `ncmapss_aggregate.py` | 1 — per-cycle aggregation (`--scan`, `--files`, `--all`) |
| `ncmapss_residuals.py` | 2 — condition-normalized residual features |
| `ncmapss_rul_model.py` | 3 — RUL model ("when") |
| `ncmapss_health_model.py` | 4 — component health ("where", `--diagnose-only`) |
| `ncmapss_fleet_report.py` | 5 — ranked fleet report ("how urgent") |

## Running it

```bash
pip install h5py numpy pandas scikit-learn matplotlib joblib pyarrow
```

Download N-CMAPSS from the
[NASA Prognostics Center of Excellence repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
and place the `.h5` files in `Data/`. The files are 2–4 GB each and are not
committed to this repository.

```bash
python run_pipeline.py                          # phases 1-5 on DS02
python ncmapss_aggregate.py --scan              # which subsets exercise which faults
python ncmapss_fleet_report.py --at-cycle 40    # fleet status mid-life
python ncmapss_fleet_report.py --unit 14        # one engine in detail
```

## Reference

Arias Chao, M., Kulkarni, C., Goebel, K., Fink, O. (2021). *Aircraft engine
run-to-failure dataset under real flight conditions for prognostics and
diagnostics.* Data, 6(1), 5.
#   n c m a p s s _ R U L  
 