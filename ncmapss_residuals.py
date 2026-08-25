"""
Phase 2 — Condition-normalized residual features
================================================
The problem: a sensor reading depends on BOTH flight condition and engine
health. At 40,000 ft a healthy engine looks nothing like the same engine at
sea level, and that variation swamps degradation.

The fix: learn what each sensor SHOULD read given the flight condition alone,
using only healthy flights, then use the error as the feature.

    baseline:  sensor  ~  f(alt, Mach, TRA, T2, flight class)     fit on healthy only
    feature:   residual = actual - predicted

A healthy engine produces residuals near zero at any condition. As a component
degrades, its residuals drift systematically. This is FD001's baseline-delta
idea generalized to continuously varying flight conditions.

    python ncmapss_residuals.py                    # reads DS02 parquet from Phase 1
    python ncmapss_residuals.py --in data/x.parquet

Reads  ./data/*_cycles.parquet      (Phase 1 output)
Writes ./data/*_residuals.parquet   (adds residual columns)
       ./plots/phase2_*.png         (verification figures)

CRITICAL: the baseline is fit on TRAINING units only, and only on their healthy
flights. Fitting on all data would let the baseline absorb the degradation it
is supposed to expose.

Requires: numpy, pandas, scikit-learn, matplotlib, pyarrow
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

DATA_DIR = Path("data")
PLOT_DIR = Path("plots")

CONDITION_CHANNELS = ["alt", "Mach", "TRA", "T2"]   # W variables
HEALTHY_HS = 0.99      # hs is the mean health flag over a flight; 1.0 = fully healthy
ROLL_CYCLES = 5        # smoothing window for residual trend features
STAT_SUFFIXES = ("_mean", "_std", "_min", "_max", "_p10", "_p50", "_p90")


def find_input():
    cands = sorted(DATA_DIR.glob("*_cycles.parquet"))
    if not cands:
        sys.exit(f"No *_cycles.parquet in {DATA_DIR.resolve()} — run Phase 1 first.")
    if len(cands) > 1:
        print(f"Multiple Phase 1 outputs found; using {cands[0].name}")
    return cands[0]


def split_columns(df):
    """Separate condition features from sensor features."""
    # 'dataset' and 'unit_orig' arrive from pooled Phase 1 output. Any
    # non-numeric column is excluded as a belt-and-braces guard, so new
    # bookkeeping columns can be added upstream without breaking this phase.
    meta = {"split", "dataset", "unit", "unit_orig", "cycle",
            "Fc", "hs", "RUL", "n_samples"}
    health = [c for c in df.columns if c.endswith("_mod")]
    numeric = set(df.select_dtypes(include="number").columns)
    feats = [c for c in df.columns
             if c not in meta and c not in health and c in numeric]
    cond = [c for c in feats
            if any(c.startswith(ch + s) or c == ch + s
                   for ch in CONDITION_CHANNELS for s in STAT_SUFFIXES)]
    sensor = [c for c in feats if c not in cond]
    return meta, health, cond, sensor


def main():
    ap = argparse.ArgumentParser(description="Build condition-normalized residual features.")
    ap.add_argument("--in", dest="inp", help="Phase 1 parquet")
    ap.add_argument("--out", help="output parquet")
    ap.add_argument("--max-iter", type=int, default=150,
                    help="baseline model capacity; lower = stiffer baseline")
    args = ap.parse_args()

    inp = Path(args.inp) if args.inp else find_input()
    out = Path(args.out) if args.out else DATA_DIR / inp.name.replace("_cycles", "_residuals")
    PLOT_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    print(f"Working directory : {Path.cwd()}")
    print(f"Reading           : {inp.resolve()}")
    print(f"Will write        : {out.resolve()}\n")

    df = pd.read_parquet(inp)
    meta, health, cond, sensor = split_columns(df)
    print(f"{len(df):,} flights | {len(cond)} condition features "
          f"| {len(sensor)} sensor features | {len(health)} health targets")

    # ---- define the healthy training population -----------------------------
    is_dev = df["split"] == "dev"
    is_healthy = df["hs"] >= HEALTHY_HS
    fit_mask = is_dev & is_healthy
    print(f"\nBaseline fit population: {fit_mask.sum():,} healthy dev flights "
          f"({fit_mask.sum()/is_dev.sum()*100:.0f}% of dev)")
    if fit_mask.sum() < 50:
        sys.exit("Too few healthy dev flights to fit a baseline — check the hs column.")

    X_cond = df[cond].copy()
    X_cond["Fc"] = df["Fc"]                      # flight class shapes the profile
    Xfit = X_cond[fit_mask]

    # ---- fit one baseline per sensor feature -------------------------------
    print(f"\nFitting {len(sensor)} baseline models...")
    resid = pd.DataFrame(index=df.index)
    quality = []
    for i, col in enumerate(sensor, 1):
        m = HistGradientBoostingRegressor(
            max_iter=args.max_iter, learning_rate=0.08,
            min_samples_leaf=20, random_state=42
        ).fit(Xfit, df.loc[fit_mask, col])
        pred = m.predict(X_cond)
        resid[f"{col}_res"] = df[col] - pred
        quality.append({
            "feature": col,
            "healthy_r2": r2_score(df.loc[fit_mask, col], pred[fit_mask.to_numpy()]),
        })
        if i % 20 == 0 or i == len(sensor):
            print(f"\r  {i}/{len(sensor)}", end="", flush=True)
    print()

    # ---- smooth residuals along each engine's life -------------------------
    # A single flight's residual is noisy; the TREND is the health signal.
    # Same reasoning as the rolling features that worked on FD001.
    order = df.sort_values(["split", "unit", "cycle"]).index
    grp = df.loc[order].groupby(["split", "unit"], sort=False)
    smoothed = {}
    for col in resid.columns:
        s = resid.loc[order, col]
        smoothed[f"{col}_roll"] = (
            s.groupby([df.loc[order, "split"], df.loc[order, "unit"]], sort=False)
             .transform(lambda x: x.rolling(ROLL_CYCLES, min_periods=1).mean())
             .reindex(df.index)
        )
    resid = pd.concat([resid, pd.DataFrame(smoothed, index=df.index)], axis=1)
    print(f"  added {len(smoothed)} rolling-mean residual features "
          f"(window {ROLL_CYCLES} cycles)")

    q = pd.DataFrame(quality)
    print(f"\nBaseline fit on healthy data: median R^2 = {q.healthy_r2.median():.3f}")
    print("  (high R^2 = flight condition explains the sensor well when healthy —")
    print("   that is what makes the residual a clean health signal)")

    # ---- does the residual actually respond to degradation? ----------------
    late = df["RUL"] <= df["RUL"].quantile(0.10)
    healthy_ref = fit_mask.to_numpy()
    sens = []
    for col in resid.columns:
        h = resid.loc[healthy_ref, col]
        l = resid.loc[late.to_numpy(), col]
        scale = h.std() if h.std() > 1e-12 else 1e-12
        sens.append({"feature": col,
                     "healthy_resid_std": h.std(),
                     "late_life_shift_sigma": abs(l.mean() - h.mean()) / scale})
    s = pd.DataFrame(sens).sort_values("late_life_shift_sigma", ascending=False)

    print("\nTop degradation-sensitive residuals "
          "(late-life shift, in healthy-noise sigmas):")
    print(s.head(10).to_string(index=False))
    n_strong = (s.late_life_shift_sigma > 3).sum()
    print(f"\n{n_strong}/{len(s)} residuals shift >3 sigma by end of life.")
    if n_strong == 0:
        print("  WARNING: no residual responds to degradation. Phase 3 will not work.")
        print("  Check: is hs correct? is the baseline overfitting (lower --max-iter)?")

    # ---- verification plots -------------------------------------------------
    top = s.feature.head(3).tolist()
    fig, axes = plt.subplots(1, len(top), figsize=(4.6 * len(top), 4), squeeze=False)
    for ax, col in zip(axes[0], top):
        for u, g in df[is_dev].groupby("unit"):
            gi = g.index
            ax.plot(df.loc[gi, "RUL"], resid.loc[gi, col], lw=0.9, label=f"u{int(u)}")
        ax.invert_xaxis()
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xlabel("RUL (cycles remaining)")
        ax.set_ylabel("residual")
        ax.set_title(col, fontsize=9)
    axes[0][0].legend(fontsize=7, ncol=2)
    fig.suptitle("Phase 2 check — residuals should sit near zero, then diverge as RUL falls")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase2_residual_trajectories.png", dpi=150)

    plt.figure(figsize=(7, 4))
    plt.hist(s.late_life_shift_sigma.clip(upper=30), bins=40, edgecolor="white")
    plt.axvline(3, color="r", ls="--", lw=1.2, label="3 sigma")
    plt.xlabel("late-life residual shift (healthy sigmas)")
    plt.ylabel("features"); plt.legend()
    plt.title("How many residuals carry a degradation signal?")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "phase2_sensitivity.png", dpi=150)

    # ---- write ---------------------------------------------------------------
    result = pd.concat([df, resid], axis=1)
    result.to_parquet(out, index=False)
    s.to_csv(DATA_DIR / "phase2_residual_sensitivity.csv", index=False)

    print(f"\nWrote {out.resolve()}  ({out.stat().st_size/1e6:.1f} MB)")
    print(f"  {len(result):,} flights x {len(result.columns)} columns "
          f"({len(resid.columns)} new residual features)")
    print(f"Plots in {PLOT_DIR.resolve()}")
    print(f"elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
