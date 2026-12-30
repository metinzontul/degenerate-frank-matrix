"""Step 11: confirmation set. New SuiteSparse matrices (n = 501-1000) with fp64 references.

At most per_problem matrices are taken from one numbered sequence. The rule is fixed here,
before any result for this set exists.
"""
import importlib, os, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
import common as C
from refcore import reference, tag

S1, S2 = importlib.import_module("01_download_data"), importlib.import_module("02_build_references")
problem_of = importlib.import_module("10_diagnostics").family_of


def workers_for(n, wanted, log):
    """About 0.8 GB per reference of order 1000; keep a quarter of the memory free."""
    try:
        gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") / 2 ** 30
    except (AttributeError, ValueError, OSError):
        return wanted
    k = max(1, min(wanted, int(0.75 * gb / (0.8 * (n / 1000) ** 2 + 0.1))))
    log.info("%.0f GB memory available: %d workers", gb, k)
    return k


def main():
    args, cfg, paths, log = C.start(
        "11_confirm", lambda p: (p.add_argument("--offline", action="store_true"),
                                 p.add_argument("--select-only", action="store_true")))
    s = cfg["confirm"]
    if args.offline:
        sel = pd.DataFrame([dict(group=f.name.split("__")[0], name=f.name[:-7].split("__")[-1], kind="", n=0)
                            for f in sorted(C.SS_RAW.glob("*__*.tar.gz"))])
    else:
        idx = C.DATA / "suitesparse" / "ssstats.csv"
        sel, total = S1.read_index(idx.read_text(encoding="utf-8", errors="replace"),
                                   {**s, "max_matrices": 10 ** 6})
        log.info("%d matrices satisfy the criteria", total)
    sel["problem"] = sel.group + "/" + sel.name.map(problem_of) if "name" in sel else ""
    if not args.offline:
        # evenly spaced members of each sequence, in the order of their names
        sel = sel.sort_values(["problem", "name"])
        keep = []
        for _, g in sel.groupby("problem", sort=True):
            k = min(len(g), s["per_problem"])
            keep += list(g.index[np.unique(np.linspace(0, len(g) - 1, k).round().astype(int))])
        sel = sel.loc[keep]
        log.info("%d matrices from %d problems after the sequence rule", len(sel), sel.problem.nunique())
        sel = sel.sort_values(["n", "problem"]).head(s["max_matrices"])
        log.info("%d selected, sum of (n/1000)^3 = %.1f", len(sel), ((sel.n / 1000) ** 3).sum())
        if args.select_only:
            log.info("selection:\n%s", sel[["problem", "name", "n", "kind"]].to_string())
            return
    rows = []
    for m in sel.to_dict("records"):
        f = C.SS_RAW / f"{m['group']}__{m['name']}.tar.gz"
        if not f.exists():
            data = S1.get(f"{S1.URL}/MM/{m['group']}/{m['name']}.tar.gz", log)
            if data:
                f.write_bytes(data)
            time.sleep(0.3)
        try:
            A = S2.load_suitesparse(f.name, m["name"])
            if np.iscomplexobj(A):
                raise ValueError("complex")
            A = A.astype(float)
            if A.shape[0] != A.shape[1] or not s["n_min"] <= len(A) <= s["n_max"]:
                raise ValueError(f"shape {A.shape}")
            if np.abs(A - A.T).max() <= 1e-12 * np.abs(A).max() or not np.isfinite(A).all():
                raise ValueError("symmetric, zero or nonfinite")
        except Exception as e:
            (log.info if args.offline else log.warning)("skip %s: %s", m["name"], e)
            continue
        mid = f"ss_{m['group']}_{m['name']}"
        np.save(C.MATS / f"{mid}.npy", A)
        rows.append(dict(id=mid, family="confirm", n=len(A), group=m["group"], name=m["name"], kind=m["kind"],
                         sha256=C.sha256(C.MATS / f"{mid}.npy")))
    if not rows:
        raise SystemExit("No confirmation matrix available")
    man = pd.DataFrame(rows)
    C.write_csv(man, paths.raw / "manifest_confirm.csv")
    r = cfg["final"]["confirm_reference"]
    jobs = [(m["id"], "fp64", tag(m["sha256"], "fp64"), r["start_bits"], r["max_bits"], r["tol"], False, None)
            for m in man.sort_values("n", ascending=False).to_dict("records")
            if args.force or not C.is_current(C.REFS / f"{m['id']}__fp64.npz", tag(m["sha256"], "fp64"))]
    log.info("%d matrices, %d references to compute", len(man), len(jobs))
    if jobs:
        w = workers_for(int(man.n.max()), args.workers, log)
        with ProcessPoolExecutor(w) as ex:
            for k, fu in enumerate(as_completed([ex.submit(reference, j) for j in jobs]), 1):
                mid, fmt, out, sec = fu.result()
                C.save_npz(C.REFS / f"{mid}__{fmt}.npz", **out)
                log.info("[%d/%d] %s %s %.0fs", k, len(jobs), mid, out["status"], sec)
    log.info("done")


if __name__ == "__main__":
    main()
