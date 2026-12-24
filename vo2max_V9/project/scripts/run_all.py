#!/usr/bin/env python
"""Run the whole pipeline: audit -> lab training -> wearable calibration -> LOSO validation -> hold-out."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["01_audit_data.py", "02_train_lab.py", "03_calibrate_wearable.py", "04_validate_loso.py", "05_evaluate_holdout.py"]

if __name__ == "__main__":
    extra = sys.argv[1:]            # e.g. --data-dir D:/data  --config my.yaml
    for s in STEPS:
        print(f"\n=== {s} ===", flush=True)
        r = subprocess.run([sys.executable, str(HERE / s), *extra])
        if r.returncode != 0:
            raise SystemExit(f"{s} failed (exit code {r.returncode}); fix the message above and re-run.")
    print("\nDone. See output/results.md, output/audit/audit_report.md and output/validation/plots/.")
