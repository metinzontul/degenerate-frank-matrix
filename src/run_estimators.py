"""Estimator study (after run_all.py): python run_estimators.py [--quick] [--force] [--offline] [--from-step 7|8|9|10]"""
import argparse, os, subprocess, sys, time
from pathlib import Path

STEPS = {7: "07_holdout.py", 8: "08_estimators.py", 9: "09_estimator_report.py",
         10: "10_diagnostics.py"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for o in ("--quick", "--force", "--offline"):
        ap.add_argument(o, action="store_true")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--from-step", type=int, default=7, choices=STEPS)
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    for k, s in STEPS.items():
        if k < a.from_step:
            continue
        cmd = [sys.executable, str(here / s)] + ["--quick"] * a.quick + ["--force"] * a.force
        cmd += ["--offline"] * (a.offline and k == 7)
        cmd += ["--workers", str(a.workers)] if a.workers else []
        print(f"\n=== Step {k}: {s} ===", flush=True)
        t = time.time()
        if subprocess.run(cmd, env={"XLA_PYTHON_CLIENT_PREALLOCATE": "false", **os.environ,
                                    "PYTHONUTF8": "1"}).returncode:
            sys.exit(f"Step {k} failed. Read the newest file in the logs folder, fix it, "
                     f"then run: python run_estimators.py --from-step {k}")
        print(f"=== Step {k} finished in {time.time() - t:.0f} s ===", flush=True)
