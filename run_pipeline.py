"""Run every phase in order.   Usage:  python run_pipeline.py"""

import subprocess
import sys

SCRIPTS = [
    "ncmapss_aggregate.py",      # phase 1 - compress .h5 to per-cycle rows
    "ncmapss_residuals.py",      # phase 2 - condition-normalized features
    "ncmapss_rul_model.py",      # phase 3 - when is maintenance needed
    "ncmapss_health_model.py",   # phase 4 - where is maintenance needed
    "ncmapss_fleet_report.py",   # phase 5 - ranked fleet report
]

for i, script in enumerate(SCRIPTS, start=1):
    print(f"\n{'='*60}\nPHASE {i} — {script}\n{'='*60}")
    if subprocess.run([sys.executable, script]).returncode != 0:
        sys.exit(f"\nPHASE {i} FAILED ({script}) — stopping. "
                 "Later phases read this one's output.")

print(f"\n{'='*60}\nDONE — all phases complete\n{'='*60}")
