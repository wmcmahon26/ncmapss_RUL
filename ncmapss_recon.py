"""
 
Expects the .h5 files in ./data/ and writes figures to ./plots/
 
    python ncmapss_recon.py                        # defaults to DS02
    python ncmapss_recon.py N-CMAPSS_DS04.h5       # any file in ./data/
    python ncmapss_recon.py --list                 # show what's in ./data/
    python ncmapss_recon.py /abs/path/to/file.h5   # absolute paths still work
 
Requires: h5py, numpy, pandas, matplotlib
"""
 
import sys
from pathlib import Path
 
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
 
DATA_DIR = Path("data")
PLOT_DIR = Path("plots")
DEFAULT_FILE = "N-CMAPSS_DS02-006.h5"
 
 
def resolve(arg):
    """Accept a bare filename (looked up in ./data/) or a full path."""
    p = Path(arg)
    if p.exists():
        return p
    candidate = DATA_DIR / p.name
    if candidate.exists():
        return candidate
    available = sorted(DATA_DIR.glob("*.h5")) if DATA_DIR.is_dir() else []
    msg = [f"Could not find '{arg}'.",
           f"Looked in: {p.resolve()}", f"       and: {candidate.resolve()}"]
    if available:
        msg.append("\nAvailable in ./data/:")
        msg += [f"  {f.name}" for f in available]
    else:
        msg.append(f"\nNo .h5 files found in {DATA_DIR.resolve()} — "
                   "move the N-CMAPSS files there, or pass a full path.")
    sys.exit("\n".join(msg))
 
 
def names(hdf, key):
    """Variable-name arrays are stored as fixed-width byte strings.
 
    h5py refuses a direct bytes->unicode cast, so read the raw array first and
    convert afterwards. Handles both bytes and str payloads across h5py versions.
    """
    raw = np.array(hdf.get(key)).flatten()
    return [v.decode() if isinstance(v, bytes) else str(v) for v in raw]
 
 
def main(path):
    path = resolve(path)
    PLOT_DIR.mkdir(exist_ok=True)
    print(f"File: {path}  ({path.stat().st_size / 1e9:.2f} GB on disk)\n")
 
    with h5py.File(path, "r") as hdf:
        # shapes first — nothing loaded into memory yet
        print("Array shapes (rows = 1 Hz samples):")
        for k in ("W_dev", "X_s_dev", "X_v_dev", "T_dev", "Y_dev", "A_dev",
                  "W_test", "X_s_test", "T_test", "Y_test", "A_test"):
            obj = hdf.get(k)
            if obj is not None:
                print(f"  {k:<10} {obj.shape}")
 
        W_var = names(hdf, "W_var")
        Xs_var = names(hdf, "X_s_var")
        Xv_var = names(hdf, "X_v_var")
        T_var = names(hdf, "T_var")
        A_var = names(hdf, "A_var")
        print(f"\nW    ({len(W_var)}): {W_var}")
        print(f"X_s  ({len(Xs_var)}): {Xs_var}")
        print(f"T    ({len(T_var)}): {T_var}")
        print(f"A    ({len(A_var)}): {A_var}")
 
        # load only what recon needs
        A = pd.DataFrame(np.array(hdf.get("A_dev")), columns=A_var)
        Y = np.array(hdf.get("Y_dev")).ravel()
        T = pd.DataFrame(np.array(hdf.get("T_dev")), columns=T_var)
 
    n_rows = len(A)
    total_cols = len(W_var) + len(Xs_var) + len(Xv_var) + len(T_var) + len(A_var) + 1
    est_gb = n_rows * total_cols * 8 / 1e9
    print(f"\n{n_rows:,} dev rows x {total_cols} columns "
          f"= ~{est_gb:.2f} GB if you load everything as float64")
 
    # ---- units and cycles --------------------------------------------------
    A["RUL"] = Y
    per_unit = A.groupby("unit").agg(
        samples=("cycle", "size"),
        cycles=("cycle", "max"),
        flight_class=("Fc", lambda s: s.mode().iloc[0]),
        healthy_frac=("hs", "mean"),
    )
    print("\nDev units:")
    print(per_unit.to_string())
    print(f"\nSamples per cycle (avg): {per_unit.samples.sum() / per_unit.cycles.sum():.0f}"
          f"   <- this is why per-cycle aggregation matters")
 
    # ---- which components degrade? -----------------------------------------
    print("\nHealth-parameter drift per component (healthy -> end of life):")
    T2 = T.copy(); T2["unit"] = A["unit"].values; T2["cycle"] = A["cycle"].values
    rows = []
    for comp in T.columns:
        drift = []
        for u, g in T2.groupby("unit"):
            early = g[g.cycle <= g.cycle.min() + 1][comp].mean()
            late = g[g.cycle >= g.cycle.max() - 1][comp].mean()
            drift.append(late - early)
        rows.append({"parameter": comp, "mean_drift": np.mean(drift),
                     "max_abs_drift": np.max(np.abs(drift))})
    dr = pd.DataFrame(rows).sort_values("max_abs_drift", ascending=False)
    print(dr.to_string(index=False))
    print("\n  -> parameters with near-zero drift are NOT active in this subset;")
    print("     only the active ones are worth modeling as 'where' targets.")
 
    # ---- plot one unit's degradation ---------------------------------------
    u = per_unit.index[0]
    sel = T2[T2.unit == u]
    per_cycle = sel.groupby("cycle")[list(T.columns)].mean()
    active = dr[dr.max_abs_drift > dr.max_abs_drift.max() * 0.05].parameter.tolist()
 
    plt.figure(figsize=(8, 5))
    for c in (active or list(T.columns)):
        plt.plot(per_cycle.index, per_cycle[c], label=c)
    plt.xlabel("cycle"); plt.ylabel("health parameter (modifier)")
    plt.title(f"{path.stem} — unit {int(u)} component degradation")
    plt.legend(fontsize=8); plt.tight_layout()
    out = PLOT_DIR / f"recon_{path.stem}_unit{int(u)}.png"
    plt.savefig(out, dpi=150)
    print(f"\nSaved {out.resolve()}")
 
 
if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FILE
    if arg in ("--list", "-l"):
        files = sorted(DATA_DIR.glob("*.h5")) if DATA_DIR.is_dir() else []
        if not files:
            sys.exit(f"No .h5 files in {DATA_DIR.resolve()}")
        print(f"N-CMAPSS files in {DATA_DIR.resolve()}:")
        for f in files:
            print(f"  {f.name:<28} {f.stat().st_size / 1e9:>6.2f} GB")
    else:
        main(arg)