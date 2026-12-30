"""Paths, configuration, logging and small I/O helpers shared by all steps."""
import argparse, hashlib, json, logging, os, sys, time
from pathlib import Path

ROOT = Path(os.environ.get("DFM_ROOT", Path(__file__).resolve().parent.parent))
SRC = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
SS_RAW = DATA / "suitesparse" / "raw"
SS_META = DATA / "suitesparse" / "selection.csv"
MATS = DATA / "matrices"
REFS = DATA / "references"
MANIFEST = DATA / "manifest.csv"


class Paths:
    """Quick runs live in results_quick/, so they can never mix with real results."""
    def __init__(self, quick):
        self.results = ROOT / ("results_quick" if quick else "results")
        self.raw = self.results / "raw"
        self.eigs = self.raw / "eigenvalues"
        self.processed = self.results / "processed"
        self.logs = self.results / "logs"
        base = self.results / "article" if quick else ROOT / "article"
        self.figures, self.tables = base / "figures", base / "tables"
        for p in (self.eigs, self.processed, self.logs, self.figures, self.tables,
                  SS_RAW, MATS, REFS):
            p.mkdir(parents=True, exist_ok=True)


def start(step, extra=None):
    """Parse options, open the log file and return (args, cfg, paths, log)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--force", action="store_true", help="recompute existing outputs")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    if extra:
        extra(ap)
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    cfg_file = SRC / ("config_quick.json" if args.quick else "config.json")
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    paths = Paths(args.quick)
    log = logging.getLogger(step)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
    name = f"{time.strftime('%Y%m%d_%H%M%S')}_{step}.log"
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(paths.logs / name, encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    sys.excepthook = lambda *e: log.critical("Unhandled error", exc_info=e)
    log.info("project=%s config=%s args=%s", ROOT.name, cfg_file.name, vars(args))
    log.info("config=%s", json.dumps(cfg))
    return args, cfg, paths, log


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(df, path):
    """Write through a temporary file so an interruption cannot leave half a table."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def save_npz(path, **arrays):
    import numpy as np
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def is_current(path, sha):
    """True if the stored result exists and belongs to the current matrix."""
    import numpy as np
    if not Path(path).exists():
        return False
    try:
        with np.load(path) as z:
            return "sha256" in z and str(z["sha256"]) == sha
    except Exception:
        return False


def read_csv(path):
    """Read floats exactly as written; the pandas default can change the last digit of lambda."""
    import pandas as pd
    return pd.read_csv(path, float_precision="round_trip")
