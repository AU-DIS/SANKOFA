#!/usr/bin/env python3

import os
import shutil
import subprocess
from pathlib import Path

# ---------------------------------------------
# CONFIGURATION
# ---------------------------------------------

N_RUNS = 1

PARENT_DIR = Path("multi_runs")
QUERY_LOG_SOURCE = Path("/Users/au735195/Downloads/ExploratoryQueryingSessions-main/sessions/query_logs_snapshots")

# Make sure multi_runs folder exists
PARENT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------
#             MULTI-RUN EXPERIMENT
# ---------------------------------------------
for r in range(1, N_RUNS + 1):

    print(f"\n============================")
    print(f"        RUN {r}/{N_RUNS}")
    print(f"============================\n")

    run_dir = PARENT_DIR / f"run_{r}"
    run_dir.mkdir(exist_ok=True)

    # -------------------------------------------------------
    # 1. Copy correct query snapshot for this run
    # -------------------------------------------------------

    snapshot_file = QUERY_LOG_SOURCE / f"query_log_snapshot_{r:02d}.pkl"

    if not snapshot_file.exists():
        raise FileNotFoundError(f"Missing snapshot file: {snapshot_file}")

    # Copy to working directory with fixed name
    shutil.copy(snapshot_file, "query_log_snapshot.pkl")

    print(f"✔ Using {snapshot_file.name} for this run")

    # -------------------------------------------------------
    # 2. Run your main experiment script
    # -------------------------------------------------------

    subprocess.run(["python3", "main.py"], check=True)

    # -------------------------------------------------------
    # 3. Move results + used query snapshot to run folder
    # -------------------------------------------------------

    # Move CSV result files
    for csv_file in Path(".").glob("*.csv"):
        shutil.move(str(csv_file), str(run_dir / csv_file.name))

    # Move the query snapshot used
    used_snapshot = Path("query_log_snapshot.pkl")
    if used_snapshot.exists():
        shutil.move(str(used_snapshot),
                    str(run_dir / snapshot_file.name))

    print(f"✔ Saved run {r} outputs to {run_dir}")

print("\nAll runs completed.\n")