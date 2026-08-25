"""
Phase 1 — N-CMAPSS per-cycle aggregation (multi-file)
=====================================================
Collapses 1 Hz within-flight samples into ONE feature row per (unit, cycle),
turning millions of rows into thousands. Everything downstream reads the
Parquet this produces; nothing touches the .h5 again.

    python ncmapss_aggregate.py --scan            # WHICH FILES HAVE WHICH FAULTS (fast)
    python ncmapss_aggregate.py                   # DS02 only
    python ncmapss_aggregate.py --files N-CMAPSS_DS02-006.h5 N-CMAPSS_DS03-012.h5
    python ncmapss_aggregate.py --all             # every .h5 in ./data/  (SLOW)
    python ncmapss_aggregate.py --units 2 5       # quick test on 2 units

Reads  ./data/*.h5
Writes ./data/<name>_cycles.parquet          (single file)
       ./data/pooled_cycles.parquet          (multiple files)

START WITH --scan. It samples every Nth row of the small T and A arrays only,
so it reads a few percent of each file and reports which components degrade
where. Use that to choose files that give each component enough engines --
a component only 2-3 engines ever exhibit cannot be learned (see Phase 4).

POOLING AND UNIT NUMBERS
    Unit numbers collide across subsets (DS01 and DS02 both have a unit 2).
    Pooled output remaps them to globally unique ids:  uid = 1000*file_index
    + original_unit, with `dataset` and `unit_orig` columns preserving
    provenance. Downstream phases group by (split, unit) and work unchanged.

MEMORY STRATEGY
    The auxiliary array A is small, so it loads fully and locates each flight's
    row range. Sensor arrays are read in chunks ALIGNED TO CYCLE BOUNDARIES, so
    no flight is split across reads and peak memory stays flat.

FEATURES  mean, std, min, max, p10, p50, p90  x  (4 condition + 14 sensor)
    X_v is deliberately excluded: virtual sensors are simulator internals that
    no real engine instruments.

Requires: h5py, numpy, pandas, pyarrow
"""

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
DEFAULT_FILE = "N-CMAPSS_DS02-006.h5"
CHUNK_ROWS = 2_000_000
STATS = ["mean", "std", "min", "max"]
PCTL = [0.10, 0.50, 0.90]
SCAN_STRIDE = 200          # read every Nth row during --scan
ACTIVE_TOL = 1e-6


def names(hdf, key):
    raw = np.array(hdf.get(key)).flatten()
    return [v.decode() if isinstance(v, bytes) else str(v) for v in raw]


def resolve(arg):
    p = Path(arg)
    if p.exists():
        return p
    cand = DATA_DIR / p.name
    if cand.exists():
        return cand
    avail = sorted(DATA_DIR.glob("*.h5")) if DATA_DIR.is_dir() else []
    sys.exit(f"Could not find '{arg}'.\nAvailable in {DATA_DIR.resolve()}:\n" +
             ("\n".join(f"  {f.name}" for f in avail) or "  (none)"))


def group_bounds(keys):
    change = np.flatnonzero(np.diff(keys)) + 1
    return np.concatenate(([0], change, [len(keys)]))


# ---------------------------------------------------------------------------
# --scan : cheap survey of which components degrade in which file
# ---------------------------------------------------------------------------
def scan():
    files = sorted(DATA_DIR.glob("*.h5"))
    if not files:
        sys.exit(f"No .h5 files in {DATA_DIR.resolve()}")
    print(f"Scanning {len(files)} files (every {SCAN_STRIDE}th row of T and A only)\n")

    rows = []
    for f in files:
        t0 = time.time()
        with h5py.File(f, "r") as hdf:
            t_var = names(hdf, "T_var")
            A_var = names(hdf, "A_var")
            A = np.array(hdf["A_dev"][::SCAN_STRIDE])
            T = np.array(hdf["T_dev"][::SCAN_STRIDE])
        A = pd.DataFrame(A, columns=A_var)
        T = pd.DataFrame(T, columns=t_var)
        T["unit"] = A["unit"].values
        T["cycle"] = A["cycle"].values

        per_unit = {}
        for u, g in T.groupby("unit"):
            g = g.sort_values("cycle")
            n = max(1, len(g) // 20)
            per_unit[u] = (g[t_var].iloc[-n:].mean() - g[t_var].iloc[:n].mean()).abs()
        D = pd.DataFrame(per_unit).T

        rec = {"file": f.name, "units": len(D), "GB": f.stat().st_size / 1e9}
        for c in t_var:
            rec[c] = int((D[c] > ACTIVE_TOL).sum())     # units affected
        rows.append(rec)
        print(f"  {f.name:<26} {len(D):>3} units  ({time.time()-t0:.0f}s)")

    S = pd.DataFrame(rows).set_index("file")
    tcols = [c for c in S.columns if c.endswith("_mod")]
    S = S.loc[:, ["units", "GB"] + [c for c in tcols if S[c].sum() > 0]]

    print("\nUNITS AFFECTED per health parameter (0 = component never degrades):\n")
    print(S.round(1).to_string())

    print("\nTotal engines available per component across all files:")
    totals = S[[c for c in S.columns if c.endswith("_mod")]].sum().sort_values(ascending=False)
    print(totals.to_string())
    weak = totals[totals < 8]
    if len(weak):
        print(f"\n  Components with thin coverage even pooled: {list(weak.index)}")
    print("\nPick files so every component you want to predict has >= 8 engines.")
    S.to_csv(DATA_DIR / "scan_summary.csv")
    print(f"\nSaved {(DATA_DIR / 'scan_summary.csv').resolve()}")


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------
def aggregate_split(hdf, split, chan_cols, t_cols, keep_units=None):
    A_var = names(hdf, "A_var")
    A = pd.DataFrame(np.array(hdf.get(f"A_{split}")), columns=A_var)
    if len(A) == 0:
        return pd.DataFrame()

    Y = np.array(hdf.get(f"Y_{split}")).ravel()
    unit = A["unit"].to_numpy()
    cycle = A["cycle"].to_numpy()

    key = unit.astype(np.int64) * 1_000_000 + cycle.astype(np.int64)
    bounds = group_bounds(key)
    n_groups = len(bounds) - 1
    if n_groups != len(np.unique(key)):
        sys.exit("Rows for a single (unit, cycle) are not contiguous — "
                 "sort the arrays by unit then cycle before aggregating.")

    W_ds, Xs_ds = hdf[f"W_{split}"], hdf[f"X_s_{split}"]
    T_ds = hdf.get(f"T_{split}")

    out, done = [], 0
    while done < n_groups:
        start_row = bounds[done]
        stop = done
        while stop < n_groups and bounds[stop + 1] - start_row < CHUNK_ROWS:
            stop += 1
        stop = max(stop, done + 1)
        end_row = bounds[stop]

        block = pd.DataFrame(
            np.hstack([W_ds[start_row:end_row], Xs_ds[start_row:end_row]]),
            columns=chan_cols)
        block["_key"] = key[start_row:end_row]

        mask = None
        if keep_units is not None:
            mask = np.isin(unit[start_row:end_row], keep_units)
            block = block[mask]

        if len(block):
            g = block.groupby("_key")[chan_cols]
            agg = g.agg(STATS)
            agg.columns = [f"{c}_{s}" for c, s in agg.columns]
            q = g.quantile(PCTL).unstack()
            q.columns = [f"{c}_p{int(p*100)}" for c, p in q.columns]
            feat = pd.concat([agg, q], axis=1)

            meta = pd.DataFrame({
                "_key": key[start_row:end_row],
                "unit": unit[start_row:end_row],
                "cycle": cycle[start_row:end_row],
                "Fc": A["Fc"].to_numpy()[start_row:end_row],
                "hs": A["hs"].to_numpy()[start_row:end_row],
                "RUL": Y[start_row:end_row],
            })
            if mask is not None:
                meta = meta[mask]
            meta = meta.groupby("_key").agg(
                unit=("unit", "first"), cycle=("cycle", "first"),
                Fc=("Fc", "first"), hs=("hs", "mean"), RUL=("RUL", "first"),
                n_samples=("unit", "size"))

            if T_ds is not None:
                T_blk = pd.DataFrame(T_ds[start_row:end_row], columns=t_cols)
                T_blk["_key"] = key[start_row:end_row]
                if mask is not None:
                    T_blk = T_blk[mask]
                meta = meta.join(T_blk.groupby("_key")[t_cols].mean())

            out.append(meta.join(feat))

        done = stop
        print(f"\r  {split}: {done}/{n_groups} flights ({100*done/n_groups:.0f}%)",
              end="", flush=True)

    print()
    if not out:
        return pd.DataFrame()
    df = pd.concat(out).reset_index(drop=True)
    df.insert(0, "split", split)
    return df


def aggregate_file(path, keep_units=None):
    with h5py.File(path, "r") as hdf:
        W_var, Xs_var = names(hdf, "W_var"), names(hdf, "X_s_var")
        t_cols = names(hdf, "T_var")
        chan_cols = W_var + Xs_var
        print(f"\n{path.name} ({path.stat().st_size/1e9:.2f} GB): "
              f"{len(chan_cols)} channels, {len(t_cols)} health targets")
        frames = [f for f in (aggregate_split(hdf, s, chan_cols, t_cols, keep_units)
                              for s in ("dev", "test")) if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description="Aggregate N-CMAPSS to per-cycle rows.")
    ap.add_argument("file", nargs="?", default=None)
    ap.add_argument("--files", nargs="+", help="several .h5 files to pool")
    ap.add_argument("--all", action="store_true", help="pool every .h5 in ./data/")
    ap.add_argument("--scan", action="store_true",
                    help="survey which components degrade in which file (fast)")
    ap.add_argument("--units", nargs="*", type=float)
    ap.add_argument("--out")
    args = ap.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    if args.scan:
        return scan()

    if args.all:
        paths = sorted(DATA_DIR.glob("*.h5"))
        if not paths:
            sys.exit(f"No .h5 files in {DATA_DIR.resolve()}")
    elif args.files:
        paths = [resolve(f) for f in args.files]
    else:
        paths = [resolve(args.file or DEFAULT_FILE)]

    pooled = len(paths) > 1
    default_name = "pooled_cycles.parquet" if pooled else f"{paths[0].stem}_cycles.parquet"
    out_path = Path(args.out) if args.out else DATA_DIR / default_name

    t0 = time.time()
    print(f"Working directory : {Path.cwd()}")
    print(f"Files to process  : {len(paths)}")
    for p in paths:
        print(f"    {p.name}  ({p.stat().st_size/1e9:.2f} GB)")
    print(f"Will write        : {out_path.resolve()}")
    if pooled:
        print("\nNOTE: pooling several multi-GB files takes a while. Progress is")
        print("      reported per file; partial work is not saved until the end.")

    frames = []
    for i, p in enumerate(paths):
        df = aggregate_file(p, args.units)
        if not len(df):
            print(f"  (no rows from {p.name}, skipped)")
            continue
        df.insert(1, "dataset", p.stem)
        df["unit_orig"] = df["unit"]
        if pooled:
            df["unit"] = 1000 * (i + 1) + df["unit"]      # globally unique ids
        frames.append(df)

    if not frames:
        sys.exit("No rows produced.")

    df = pd.concat(frames, ignore_index=True)
    # health columns may differ in order across files; align on the union
    df = df.loc[:, ~df.columns.duplicated()]
    t_cols = [c for c in df.columns if c.endswith("_mod")]
    feat_cols = [c for c in df.columns
                 if c not in ("split", "dataset", "unit", "unit_orig", "cycle",
                              "Fc", "hs", "RUL", "n_samples", *t_cols)]

    df.to_parquet(out_path, index=False)

    print(f"\nWrote {out_path.resolve()}  ({out_path.stat().st_size/1e6:.1f} MB)")
    print(f"  {len(df):,} flights x {len(feat_cols)} features "
          f"+ {len(t_cols)} health targets")
    print(f"  samples reduced: {df.n_samples.sum():,} -> {len(df):,} rows "
          f"({df.n_samples.sum()/len(df):.0f}x)")
    print(f"  elapsed {time.time()-t0:.1f}s")

    print("\nUnits per dataset and split:")
    print(df.groupby(["dataset", "split"])["unit"].agg(
        units="nunique", flights="size").to_string())

    if pooled:
        print("\nEngines exhibiting each health parameter (pooled):")
        aff = {}
        for c in t_cols:
            n = sum(abs(g.sort_values("cycle")[c].iloc[-3:].mean()
                        - g.sort_values("cycle")[c].iloc[:3].mean()) > ACTIVE_TOL
                    for _, g in df.groupby("unit"))
            aff[c] = n
        s = pd.Series(aff).sort_values(ascending=False)
        print(s[s > 0].to_string())
        thin = s[(s > 0) & (s < 8)]
        if len(thin):
            print(f"\n  Still thin (<8 engines): {list(thin.index)} — "
                  "add files that exercise these.")


if __name__ == "__main__":
    main()
