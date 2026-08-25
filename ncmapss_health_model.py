"""
Phase 4 — "Where is maintenance needed?"  Component health model
================================================================
Infers per-component degradation from measured sensors alone.

N-CMAPSS ships a T matrix of 10 engine health parameters (efficiency and flow
modifiers for fan, LPC, HPC, HPT, LPT). Those are simulator internals: no real
engine instruments them. Predicting them FROM the sensors is exactly the
"which component is failing" problem.

    python ncmapss_health_model.py                  # diagnose + train + evaluate
    python ncmapss_health_model.py --diagnose-only  # data check only, no training

Reads  ./data/*_residuals.parquet     (Phase 2 output)
Writes ./data/health_model_<name>.joblib
       ./data/phase4_component_health.csv
       ./plots/phase4_*.png

ACTIVE TARGETS ONLY
    Parameters that never move in a subset are auto-detected and skipped.
    In DS02 only HPT_eff, LPT_eff and LPT_flow degrade; the other seven are
    identically zero, and "predicting" them would score perfectly while
    learning nothing.

VALIDATION
    Leave-one-unit-out on dev units, then the held-out test units. Component
    identification is scored at the ENGINE level: does the model pick the same
    dominant failing component the ground truth does?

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
from sklearn.metrics import mean_squared_error, r2_score

DATA_DIR = Path("data")
PLOT_DIR = Path("plots")
BASE_CYCLES = 5
ACTIVE_TOL = 1e-6

COMPONENT = {"fan": "Fan", "LPC": "LPC", "HPC": "HPC", "HPT": "HPT", "LPT": "LPT"}


def component_of(param):
    return param.split("_")[0]


def find_input():
    c = sorted(DATA_DIR.glob("*_residuals.parquet"))
    if not c:
        sys.exit(f"No *_residuals.parquet in {DATA_DIR.resolve()} — run Phase 2 first.")
    return c[0]


def prepare(df):
    """Per-engine centered residuals (see Phase 3 for why centering matters)."""
    res = [c for c in df.columns if "_res" in c]
    df = df.sort_values(["split", "unit", "cycle"]).reset_index(drop=True)
    g = df.groupby(["split", "unit"])
    cent = {f"{c}_c": df[c] - g[c].transform(lambda s: s.iloc[:BASE_CYCLES].mean())
            for c in res}
    df = pd.concat([df, pd.DataFrame(cent, index=df.index)], axis=1)
    return df, list(cent) + ["cycle"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--diagnose-only", action="store_true", dest="diagnose_only",
                    help="report which components degrade and whether they differ "
                         "across engines, then stop without training")
    args = ap.parse_args()

    inp = Path(args.inp) if args.inp else find_input()
    PLOT_DIR.mkdir(exist_ok=True)
    t0 = time.time()
    print(f"Reading {inp.resolve()}\n")

    df, feats = prepare(pd.read_parquet(inp))
    health = [c for c in df.columns if c.endswith("_mod")]

    # ---- which parameters actually degrade here? ---------------------------
    drift = {}
    for c in health:
        d = df.groupby(["split", "unit"]).apply(
            lambda g: g.sort_values("cycle")[c].iloc[-3:].mean()
                      - g.sort_values("cycle")[c].iloc[:3].mean(), include_groups=False)
        drift[c] = d.abs().max()
    active = [c for c in health if drift[c] > ACTIVE_TOL]
    print(f"ACTIVE targets ({len(active)}): {active}")
    print(f"skipped (never degrade): {[c for c in health if c not in active]}\n")
    if not active:
        sys.exit("No active health parameters in this file.")

    # ---- PREFLIGHT: is localization a real problem in this data? -----------
    # If every engine degrades in the same proportions, "which component" has
    # one answer for the whole fleet and a model adds nothing. Worth knowing
    # BEFORE training, so --diagnose-only stops here.
    per_unit = {}
    for (sp, u), g in df.groupby(["split", "unit"]):
        g = g.sort_values("cycle")
        per_unit[(sp, int(u))] = (g[active].iloc[-3:].mean()
                                  - g[active].iloc[:3].mean()).abs()
    D = pd.DataFrame(per_unit).T
    share = D.div(D.sum(axis=1).replace(0, np.nan), axis=0)

    print("Damage share per engine (fraction of that engine's total drift):")
    print(share.round(3).to_string())

    dominant = share.idxmax(axis=1)
    spread = share.std()
    print("\nDominant component per engine:")
    print(dominant.value_counts().to_string())
    print("\nAcross-engine variation in damage share:")
    print(spread.round(3).to_string())

    if dominant.nunique() > 1 and spread.max() > 0.05:
        print("\n  VERDICT: engines fail differently -> localization is a real")
        print("  prediction problem in this data.")
    else:
        print("\n  VERDICT: all engines degrade in the same proportions ->")
        print("  localization here is near-trivial. The magnitude estimate is")
        print("  still useful, but source mode variety from other DS subsets")
        print("  before claiming component identification.")

    fig, ax = plt.subplots(figsize=(1.1 * len(D) + 3, 4.2))
    bottom = np.zeros(len(D))
    labels = [f"{sp[:1]}{u}" for sp, u in D.index]
    for c in active:
        v = share[c].fillna(0).values
        ax.bar(labels, v, bottom=bottom, label=c)
        bottom += v
    ax.set_ylabel("share of total degradation")
    ax.set_xlabel("engine (d = dev, t = test)")
    ax.set_title("Where is the damage? Per-engine component damage share")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase4_damage_share.png", dpi=150)

    if args.diagnose_only:
        print(f"\nDiagnosis only — no models trained. "
              f"Plot in {PLOT_DIR.resolve()}")
        return

    dev, test = df[df.split == "dev"], df[df.split == "test"]
    print(f"\ndev {len(dev):,} flights / {dev.unit.nunique()} units | "
          f"test {len(test):,} flights / {test.unit.nunique()} units")
    print(f"features: {len(feats)}\n")

    def fit(X, y):
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, min_samples_leaf=20,
            random_state=42).fit(X, y)

    # ---- leave-one-unit-out per target -------------------------------------
    print("Leave-one-unit-out R^2 per target:")
    cv_r2 = {}
    for tgt in active:
        preds, truths = [], []
        for u in sorted(dev.unit.unique()):
            tr, va = dev[dev.unit != u], dev[dev.unit == u]
            preds.append(fit(tr[feats], tr[tgt]).predict(va[feats]))
            truths.append(va[tgt].to_numpy())
        cv_r2[tgt] = r2_score(np.concatenate(truths), np.concatenate(preds))
        print(f"  {tgt:<15} {cv_r2[tgt]:>7.3f}")

    # ---- final models, evaluated on held-out test units ---------------------
    models, rows, P = {}, [], {}
    for tgt in active:
        m = fit(dev[feats], dev[tgt])
        models[tgt] = m
        P[tgt] = m.predict(test[feats])
        rows.append({
            "parameter": tgt,
            "component": component_of(tgt),
            "test_r2": r2_score(test[tgt], P[tgt]),
            "test_rmse": np.sqrt(mean_squared_error(test[tgt], P[tgt])),
            "true_range": test[tgt].max() - test[tgt].min(),
        })
    R = pd.DataFrame(rows)

    # How many TRAINING units actually exhibit each failure mode? A target that
    # only a couple of dev engines ever display cannot be learned, however good
    # the features are -- and that is a data problem, not a modelling one.
    support = {}
    for tgt in active:
        n = sum(abs(g.sort_values("cycle")[tgt].iloc[-3:].mean()) > ACTIVE_TOL
                for _, g in dev.groupby("unit"))
        support[tgt] = n
    R["dev_units_affected"] = R.parameter.map(support)
    R["of_units"] = dev.unit.nunique()

    print("\nHeld-out test performance:")
    print(R.round(4).to_string(index=False))
    print("\n  R^2 near 1 = the sensors carry enough information to infer that")
    print("  component's health. Negative R^2 = worse than predicting the mean.")

    thin = R[R.dev_units_affected <= 3]
    if len(thin):
        print("\n  DIAGNOSIS — thin training support:")
        for _, r in thin.iterrows():
            print(f"    {r.parameter}: only {r.dev_units_affected}/{r.of_units} "
                  f"development units ever exhibit this mode (test R^2 {r.test_r2:.2f})")
        print("    With leave-one-unit-out this leaves as few as "
              f"{max(1, int(thin.dev_units_affected.min()) - 1)} examples in training.")
        print("    This is a DATA limitation, not a model one. The remedy is more")
        print("    engines that fail this way -- pool additional DS subsets rather")
        print("    than tuning hyperparameters.")

    # ---- engine-level component identification ------------------------------
    print("\nDominant failing component, per test engine:")
    ident = []
    for u in sorted(test.unit.unique()):
        m = test.unit.to_numpy() == u
        # end-of-life damage magnitude per parameter
        true_dmg = {t: abs(test[t].to_numpy()[m][-3:].mean()) for t in active}
        pred_dmg = {t: abs(P[t][m][-3:].mean()) for t in active}
        td = max(true_dmg, key=true_dmg.get)
        pd_ = max(pred_dmg, key=pred_dmg.get)
        ident.append({"unit": int(u), "true_dominant": td, "pred_dominant": pd_,
                      "correct": td == pd_,
                      "true_component": component_of(td),
                      "pred_component": component_of(pd_),
                      "component_correct": component_of(td) == component_of(pd_)})
    I = pd.DataFrame(ident)
    print(I[["unit", "true_dominant", "pred_dominant", "correct"]].to_string(index=False))
    print(f"\n  parameter-level: {I.correct.sum()}/{len(I)} correct")
    print(f"  component-level: {I.component_correct.sum()}/{len(I)} correct")

    # ---- per-flight health report ------------------------------------------
    report = pd.DataFrame({"unit": test.unit.values, "cycle": test.cycle.values})
    for tgt in active:
        report[f"{tgt}_true"] = test[tgt].values
        report[f"{tgt}_pred"] = P[tgt]
    report.to_csv(DATA_DIR / "phase4_component_health.csv", index=False)

    # ---- plots ---------------------------------------------------------------
    n_u, n_t = test.unit.nunique(), len(active)
    fig, axes = plt.subplots(n_t, n_u, figsize=(4.4 * n_u, 3.2 * n_t), squeeze=False)
    for i, tgt in enumerate(active):
        for j, u in enumerate(sorted(test.unit.unique())):
            ax = axes[i][j]
            m = test.unit.to_numpy() == u
            o = np.argsort(test.cycle.to_numpy()[m])
            c = test.cycle.to_numpy()[m][o]
            ax.plot(c, test[tgt].to_numpy()[m][o], "k--", lw=1.3, label="true")
            ax.plot(c, P[tgt][m][o], lw=1.4, label="predicted")
            if i == 0:
                ax.set_title(f"unit {int(u)}", fontsize=10)
            if j == 0:
                ax.set_ylabel(tgt, fontsize=8)
            ax.set_xlabel("cycle", fontsize=8)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("Phase 4 — component health inferred from sensors (held-out engines)")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase4_component_health.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(R))
    ax.bar(x, R.test_r2)
    ax.set_xticks(x); ax.set_xticklabels(R.parameter, rotation=20, ha="right", fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("test $R^2$"); ax.set_title("How well can each component's health be inferred?")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "phase4_target_r2.png", dpi=150)

    out = DATA_DIR / f"health_model_{inp.stem.replace('_residuals','')}.joblib"
    joblib.dump({"models": models, "features": feats, "active": active,
                 "base_cycles": BASE_CYCLES,
                 "test_r2": dict(zip(R.parameter, R.test_r2)),
                 "dev_units_affected": support}, out)
    print(f"\nSaved {out.resolve()}")
    print(f"Plots in {PLOT_DIR.resolve()}   elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
