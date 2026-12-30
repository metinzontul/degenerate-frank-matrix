"""Run the whole pipeline: python run_all.py [--quick] [--force] [--offline] [--from-step N]"""
import argparse, os, subprocess, sys, time
from pathlib import Path

STEPS = ["01_download_data.py", "02_build_references.py", "03_run_experiments.py",
         "04_process_results.py", "05_make_tables.py", "06_make_figures.py"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for o in ("--quick", "--force", "--offline"):
        ap.add_argument(o, action="store_true")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--from-step", type=int, default=1, choices=range(1, 7))
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    for k, s in enumerate(STEPS, 1):
        if k < a.from_step:
            continue
        cmd = [sys.executable, str(here / s)]
        cmd += ["--quick"] * a.quick + ["--force"] * a.force
        cmd += ["--offline"] * (a.offline and k == 1)
        cmd += ["--workers", str(a.workers)] if a.workers else []
        print(f"\n=== Step {k}/6: {s} ===", flush=True)
        t = time.time()
        if subprocess.run(cmd, env={"XLA_PYTHON_CLIENT_PREALLOCATE": "false", **os.environ,
                                    "PYTHONUTF8": "1"}).returncode:
            sys.exit(f"Step {k} failed. Read the newest file in the logs folder, fix it, "
                     f"then run: python run_all.py --from-step {k}")
        print(f"=== Step {k} finished in {time.time() - t:.0f} s ===", flush=True)
