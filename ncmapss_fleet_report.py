"""
Phase 5 — "How urgent, and what work?"  Fleet maintenance report
================================================================
Combines the Phase 3 RUL model (WHEN) with the Phase 4 health model (WHERE)
into a ranked, actionable fleet status.

    python ncmapss_fleet_report.py            # whole test fleet, ranked
    python ncmapss_fleet_report.py --unit 14  # one engine in detail

Reads  ./data/*_residuals.parquet
       ./data/rul_model_*.joblib      (Phase 3)
       ./data/health_model_*.joblib   (Phase 4)
Writes ./data/fleet_status.csv
       ./plots/phase5_fleet.png

THIS IS A RULES LAYER, NOT A MODEL.
    Timeline comes from the RUL model's conservative lower bound -- never the
    point estimate. Overestimating remaining life risks an in-flight failure;
    underestimating it costs an early shop visit. The two errors are not
    symmetric and the ranking should not pretend they are.

    Work scope comes from the health model: which component carries the most
    predicted degradation, and how confident that call is.

HONESTY NOTE
    Component attribution is only as good as Phase 4's per-target R^2. Targets
    the model cannot infer are reported as "component undetermined" rather than
    given a confident-looking label. Check the Phase 4 output before trusting
    the WHERE column.

Requires: numpy, pandas, scikit-learn, matplotlib, joblib, pyarrow
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
PLOT_DIR = Path("plots")
BASE_CYCLES = 5

# Action thresholds on the CONSERVATIVE lower bound, in cycles
GROUND_BELOW = 15
SCHEDULE_BELOW = 40

# Minimum Phase 4 test R^2 before a component call is reported at all
MIN_R2_FOR_ATTRIBUTION = 0.30


def newest(pattern, what):
    c = sorted(DATA_DIR.glob(pattern))
    if not c:
        sys.exit(f"No {pattern} in {DATA_DIR.resolve()} — run {what} first.")
    return c[-1]


def prepare(df):
    res = [c for c in df.columns if "_res" in c]
    df = df.sort_values(["split", "unit", "cycle"]).reset_index(drop=True)
    g = df.groupby(["split", "unit"])
    cent = {f"{c}_c": df[c] - g[c].transform(lambda s: s.iloc[:BASE_CYCLES].mean())
            for c in res}
    return pd.concat([df, pd.DataFrame(cent, index=df.index)], axis=1)


def action(lo):
    if lo <= GROUND_BELOW:
        return "GROUND"
    if lo <= SCHEDULE_BELOW:
        return "SCHEDULE"
    return "MONITOR"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--unit", type=float, help="detail view for one engine")
    ap.add_argument("--split", default="test", help="which split to report on")
    ap.add_argument("--at-cycle", type=int, dest="at_cycle",
                    help="report each engine as of this cycle number instead of "
                         "its latest (test engines all run to failure, so the "
                         "latest cycle shows every engine as critical)")
    args = ap.parse_args()

    inp = Path(args.inp) if args.inp else newest("*_residuals.parquet", "Phase 2")
    rul_path = newest("rul_model_*.joblib", "Phase 3")
    health_path = newest("health_model_*.joblib", "Phase 4")
    PLOT_DIR.mkdir(exist_ok=True)

    print(f"data   {inp.name}")
    print(f"RUL    {rul_path.name}")
    print(f"health {health_path.name}\n")

    df = prepare(pd.read_parquet(inp))
    rul_b = joblib.load(rul_path)
    hea_b = joblib.load(health_path)

    fleet = df[df.split == args.split]
    if not len(fleet):
        sys.exit(f"No rows with split == '{args.split}'.")

    # ---- pick the snapshot cycle for each engine ----------------------------
    if args.at_cycle:
        sel = fleet[fleet.cycle <= args.at_cycle]
        if not len(sel):
            sys.exit(f"No flights at or before cycle {args.at_cycle}.")
        latest = sel.sort_values("cycle").groupby("unit").tail(1).sort_values("unit")
        print(f"Reporting each engine as of cycle {args.at_cycle}\n")
    else:
        latest = fleet.sort_values("cycle").groupby("unit").tail(1).sort_values("unit")
    point = rul_b["models"]["point"]
    mid = np.clip(point.predict(latest[rul_b["features"]]), 0, None)

    # conformal band stored by Phase 3 if present, else fall back to +-20%
    band = rul_b.get("conformal_band")
    if band is None:
        band = (-0.2 * mid.mean(), 0.2 * mid.mean())
    lo = np.clip(mid + band[0], 0, None)
    hi = mid + band[1]

    # ---- component attribution ---------------------------------------------
    active = hea_b["active"]
    r2 = hea_b.get("test_r2", {})
    trust = [t for t in active if r2.get(t, 1.0) >= MIN_R2_FOR_ATTRIBUTION]
    if not trust:
        print("WARNING: no health target met the R^2 threshold for attribution.")
        print("         Reporting timeline only; re-run Phase 4 on pooled data.\n")

    dmg = {}
    for t in active:
        dmg[t] = np.abs(hea_b["models"][t].predict(latest[hea_b["features"]]))

    rows = []
    for i, (_, r) in enumerate(latest.iterrows()):
        if trust:
            sev = {t: dmg[t][i] for t in trust}
            top = max(sev, key=sev.get)
            total = sum(sev.values()) or 1e-12
            share = sev[top] / total
            comp = top.split("_")[0]
            note = f"{comp} ({share*100:.0f}% of detected damage)"
        else:
            comp, note = "undetermined", "component undetermined"
        rows.append({
            "unit": int(r.unit),
            "dataset": r.get("dataset", ""),
            "cycles_flown": int(r.cycle),
            "RUL": round(float(mid[i])),
            "lo": round(float(lo[i])),
            "hi": round(float(hi[i])),
            "action": action(lo[i]),
            "component": comp,
            "detail": note,
            "true_RUL": int(r.RUL) if "RUL" in r else np.nan,
        })
    F = pd.DataFrame(rows).sort_values("lo").reset_index(drop=True)

    if args.unit is not None:
        row = F[F.unit == int(args.unit)]
        if row.empty:
            sys.exit(f"Unit {int(args.unit)} not in split '{args.split}'.")
        r = row.iloc[0]
        print(f"Engine {r.unit}")
        print(f"  Cycles flown     : {r.cycles_flown}")
        print(f"  Predicted RUL    : {r.RUL} cycles")
        print(f"  Conservative band: {r.lo} - {r.hi} cycles")
        print(f"  Action           : {r.action}")
        print(f"  Work scope       : {r.detail}")
        if not np.isnan(r.true_RUL):
            print(f"  (ground truth    : {int(r.true_RUL)} cycles)")
        return

    print(f"FLEET STATUS — {len(F)} engines, most urgent first\n")
    cols = ["unit", "cycles_flown", "RUL", "lo", "hi", "action", "component"]
    print(F[cols].to_string(index=False))

    print("\nAction summary:")
    print(F.action.value_counts().to_string())

    if F.true_RUL.notna().all():
        err = F.RUL - F.true_RUL
        print(f"\nAccuracy at latest cycle: RMSE {np.sqrt((err**2).mean()):.1f} cycles, "
              f"{(err > 0).mean()*100:.0f}% late (unsafe side)")
        unsafe = (F.true_RUL < F.lo).sum()
        print(f"Engines whose true RUL fell BELOW the conservative bound: "
              f"{unsafe}/{len(F)}")

    F.to_csv(DATA_DIR / "fleet_status.csv", index=False)

    # ---- plot ----------------------------------------------------------------
    colors = {"GROUND": "#b04a3a", "SCHEDULE": "#c98a2e", "MONITOR": "#2f7d4f"}
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(F) + 2.5))
    y = np.arange(len(F))
    ax.barh(y, F.hi - F.lo, left=F.lo, height=0.55,
            color=[colors[a] for a in F.action], alpha=0.45)
    ax.plot(F.RUL, y, "o", color="k", ms=5, label="predicted RUL")
    if F.true_RUL.notna().all():
        ax.plot(F.true_RUL, y, "x", color="crimson", ms=8, mew=2, label="true RUL")
    ax.set_yticks(y)
    ax.set_yticklabels([f"u{u} · {w}" for u, w in zip(F["unit"], F["component"])])
    ax.invert_yaxis()
    ax.axvline(GROUND_BELOW, color=colors["GROUND"], ls="--", lw=1)
    ax.axvline(SCHEDULE_BELOW, color=colors["SCHEDULE"], ls="--", lw=1)
    ax.set_xlabel("cycles remaining")
    ax.set_title("Fleet maintenance priority (bar = conservative band)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "phase5_fleet.png", dpi=150)

    print(f"\nWrote {(DATA_DIR / 'fleet_status.csv').resolve()}")
    print(f"Plot  {(PLOT_DIR / 'phase5_fleet.png').resolve()}")


if __name__ == "__main__":
    main()
