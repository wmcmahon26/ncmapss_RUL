"""
Phase 3 — "When is maintenance needed?"  RUL model
==================================================
Predicts remaining useful life in cycles, with calibrated intervals.

    python ncmapss_rul_model.py
    python ncmapss_rul_model.py --in data/N-CMAPSS_DS02-006_residuals.parquet

Reads  ./data/*_residuals.parquet   (Phase 2 output)
Writes ./data/rul_model_<name>.joblib
       ./plots/phase3_*.png

THE CRITICAL FEATURE STEP — per-engine centering
------------------------------------------------
Phase 2 residuals are condition-normalized but NOT engine-normalized. Each unit
carries its own manufacturing offset that the baseline model (fit on training
units) never saw. On DS02 the test units' early-life residuals sit at -3.2,
+6.7 and +24.8 instead of zero, and a model reads that offset as degradation:

    residuals uncentered        test RMSE 21.70
    residuals centered          test RMSE 11.96
    centered + cycle count      test RMSE  8.98

Centering subtracts each engine's OWN early-life mean residual, so every engine
starts at zero and the model sees drift rather than identity.

VALIDATION
    Leave-one-unit-out on the development units. Never a random row split:
    flights within one engine are massively correlated and a row split leaks.

Requires: numpy, pandas, scikit-learn, matplotlib, joblib, pyarrow
"""

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

DATA_DIR = Path("data")
PLOT_DIR = Path("plots")

BASE_CYCLES = 5                 # cycles defining each engine's own zero point
QUANTILES = {"lo": 0.05, "mid": 0.50, "hi": 0.90}
META = {"split", "unit", "cycle", "Fc", "hs", "RUL", "n_samples"}


def find_input():
    c = sorted(DATA_DIR.glob("*_residuals.parquet"))
    if not c:
        sys.exit(f"No *_residuals.parquet in {DATA_DIR.resolve()} — run Phase 2 first.")
    return c[0]


def prepare(df):
    """Center residuals per engine. Returns (dataframe, feature column list)."""
    health = [c for c in df.columns if c.endswith("_mod")]
    res = [c for c in df.columns if "_res" in c]

    df = df.sort_values(["split", "unit", "cycle"]).reset_index(drop=True)
    g = df.groupby(["split", "unit"])
    centered = {}
    for c in res:
        base = g[c].transform(lambda s: s.iloc[:BASE_CYCLES].mean())
        centered[f"{c}_c"] = df[c] - base
    df = pd.concat([df, pd.DataFrame(centered, index=df.index)], axis=1)

    feats = list(centered) + ["cycle"]
    return df, feats, health


def phm_score(pred, truth):
    """PHM08 asymmetric score: late predictions penalised harder than early."""
    d = pred - truth
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--no-cycle", action="store_true",
                    help="drop the cycle-count feature (more honest for cross-fleet claims)")
    args = ap.parse_args()

    inp = Path(args.inp) if args.inp else find_input()
    PLOT_DIR.mkdir(exist_ok=True)
    t0 = time.time()
    print(f"Reading {inp.resolve()}\n")

    df, feats, health = prepare(pd.read_parquet(inp))
    if args.no_cycle:
        feats = [f for f in feats if f != "cycle"]

    dev, test = df[df.split == "dev"], df[df.split == "test"]
    print(f"dev  {len(dev):,} flights / {dev.unit.nunique()} units "
          f"{sorted(dev.unit.unique().astype(int))}")
    print(f"test {len(test):,} flights / {test.unit.nunique()} units "
          f"{sorted(test.unit.unique().astype(int))}")
    print(f"features: {len(feats)}\n")

    def fit(X, y, q=None):
        kw = dict(loss="quantile", quantile=q) if q else {}
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, min_samples_leaf=20,
            random_state=42, **kw).fit(X, y)

    # ---- leave-one-unit-out validation, keeping out-of-fold predictions -----
    # The OOF errors are what calibrate the prediction intervals below. Using
    # them (rather than a nominal quantile level) is what makes the coverage
    # claim honest -- see the FD001 project, where a nominal 10% quantile
    # actually left 22% of engines below its own bound.
    print("Leave-one-unit-out validation:")
    errs, oof_err = {}, []
    for u in sorted(dev.unit.unique()):
        tr, va = dev[dev.unit != u], dev[dev.unit == u]
        p = np.clip(fit(tr[feats], tr.RUL).predict(va[feats]), 0, None)
        errs[int(u)] = np.sqrt(mean_squared_error(va.RUL, p))
        oof_err.append(va.RUL.to_numpy() - p)          # truth - prediction
        print(f"  hold out unit {int(u):>3}: RMSE {errs[int(u)]:6.2f}")
    cv = np.mean(list(errs.values()))
    print(f"  mean {cv:.2f}  (spread {np.std(list(errs.values())):.2f})\n")

    # ---- final model --------------------------------------------------------
    # Point estimate uses squared-error loss (a median-quantile model optimises
    # MAE and measurably costs RMSE). Intervals come from conformal calibration
    # on the out-of-fold errors above -- no test data involved.
    point = fit(dev[feats], dev.RUL)
    mid = np.clip(point.predict(test[feats]), 0, None)
    oof = np.concatenate(oof_err)
    q_lo, q_hi = np.percentile(oof, [5, 95])
    lo = np.clip(mid + q_lo, 0, None)
    hi = mid + q_hi
    truth = test.RUL.to_numpy()

    rmse = float(np.sqrt(mean_squared_error(truth, mid)))
    print(f"TEST RMSE      : {rmse:.2f} cycles   (LOUO estimate was {cv:.2f})")
    print(f"PHM08 score    : {phm_score(mid, truth):.0f}")
    print(f"late (unsafe)  : {np.mean(mid > truth)*100:.0f}% of flights")
    print(f"conformal band : [{q_lo:+.1f}, {q_hi:+.1f}] cycles, from dev OOF errors")
    cover = np.mean((truth >= lo) & (truth <= hi)) * 100
    below = np.mean(truth < lo) * 100
    print(f"interval cover : {cover:.0f}% inside (nominal 90%), "
          f"{below:.0f}% below lower bound (nominal 5%)")
    if below > 10:
        print("  NOTE: bound is optimistic out-of-sample -- test units degrade")
        print("  differently from dev units. Widen before operational use.")
    models = {"point": point}

    print("\nPer-unit test performance:")
    per = pd.DataFrame({"unit": test.unit.values, "err": mid - truth})
    print(per.groupby("unit").err.agg(
        rmse=lambda e: np.sqrt((e**2).mean()), bias="mean",
        flights="size").round(2).to_string())

    # ---- plots ---------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].scatter(truth, mid, s=10, alpha=0.5)
    lim = [0, truth.max()]
    axes[0].plot(lim, lim, "k--", lw=1)
    axes[0].set_xlabel("True RUL (cycles)"); axes[0].set_ylabel("Predicted RUL")
    axes[0].set_title(f"Test predictions (RMSE {rmse:.2f})")

    axes[1].hist(mid - truth, bins=35, edgecolor="white")
    axes[1].axvline(0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("error (cycles)  [positive = overestimated life = unsafe]")
    axes[1].set_ylabel("flights"); axes[1].set_title("Error distribution")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "phase3_predictions.png", dpi=150)

    n = test.unit.nunique()
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 3.8), squeeze=False)
    for ax, u in zip(axes[0], sorted(test.unit.unique())):
        m = test.unit.to_numpy() == u
        o = np.argsort(test.cycle.to_numpy()[m])
        c = test.cycle.to_numpy()[m][o]
        ax.fill_between(c, lo[m][o], hi[m][o], alpha=0.25, label="90% band")
        ax.plot(c, mid[m][o], lw=1.5, label="predicted")
        ax.plot(c, truth[m][o], "k--", lw=1.2, label="true")
        ax.set_xlabel("cycle"); ax.set_title(f"unit {int(u)}", fontsize=10)
    axes[0][0].set_ylabel("RUL (cycles)"); axes[0][0].legend(fontsize=8)
    fig.suptitle("Phase 3 — RUL tracking on held-out test engines")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "phase3_trajectories.png", dpi=150)

    out = DATA_DIR / f"rul_model_{inp.stem.replace('_residuals','')}.joblib"
    joblib.dump({"models": models, "features": feats,
                 "base_cycles": BASE_CYCLES, "test_rmse": rmse,
                 "conformal_band": (float(q_lo), float(q_hi))}, out)
    print(f"\nSaved {out.resolve()}")
    print(f"Plots in {PLOT_DIR.resolve()}   elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
