"""Final experiment: python run_final.py [--quick] [--select-only] [--offline] [--force] [--from-step 11|12|13]"""
import argparse, os, subprocess, sys, time
from pathlib import Path

STEPS = {11: "11_confirm_data.py", 12: "12_final_runs.py", 13: "13_final_report.py"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for o in ("--quick", "--force", "--offline", "--select-only"):
        ap.add_argument(o, action="store_true")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--from-step", type=int, default=11, choices=STEPS)
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", **os.environ, "PYTHONUTF8": "1"}
    for k, s in STEPS.items():
        if k < a.from_step:
            continue
        cmd = [sys.executable, str(here / s)] + ["--quick"] * a.quick + ["--force"] * a.force
        if k == 11:
            cmd += ["--offline"] * a.offline + ["--select-only"] * a.select_only
        cmd += ["--workers", str(a.workers)] if a.workers else []
        print(f"\n=== Step {k}: {s} ===", flush=True)
        t = time.time()
        if subprocess.run(cmd, env={**env, **({"OMP_NUM_THREADS": "1"} if k != 12 else {})}).returncode:
            sys.exit(f"Step {k} failed. Read the newest file in the logs folder, fix it, "
                     f"then run: python run_final.py --from-step {k}")
        print(f"=== Step {k} finished in {time.time() - t:.0f} s ===", flush=True)
        if a.select_only:
            break
