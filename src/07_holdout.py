"""Step 7: hold-out set. SuiteSparse matrices larger than those used so far (n > n_max of
step 1), selected by the same rule, with multiprecision references for fp64 and fp32."""
import importlib, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
import common as C
from refcore import reference, tag

S1, S2 = importlib.import_module("01_download_data"), importlib.import_module("02_build_references")
FMTS = ["fp64", "fp32"]


def main():
    args, cfg, paths, log = C.start(
        "07_holdout", lambda p: p.add_argument("--offline", action="store_true"))
    s = cfg["holdout"]
    if args.offline:  # archives placed by hand in raw/, chosen by size below
        sel = pd.DataFrame([dict(group=f.name.split("__")[0], name=f.name[:-7].split("__")[-1], kind="")
                            for f in sorted(C.SS_RAW.glob("*__*.tar.gz"))])
    else:
        idx = C.DATA / "suitesparse" / "ssstats.csv"
        if not idx.exists():
            raw = S1.get(f"{S1.URL}/files/ssstats.csv", log)
            if not raw:
                raise SystemExit("SuiteSparse index not available")
            idx.write_bytes(raw)
        sel, total = S1.read_index(idx.read_text(encoding="utf-8", errors="replace"), s)
        log.info("%d matrices satisfy the hold-out criteria, %d selected", total, len(sel))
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
            if np.array_equal(A, A.T) or not np.isfinite(A).all() or not A.any():
                raise ValueError("symmetric, zero or nonfinite")
        except Exception as e:
            (log.info if args.offline else log.warning)("skip %s: %s", m["name"], e)
            continue
        mid = f"ss_{m['group']}_{m['name']}"
        np.save(C.MATS / f"{mid}.npy", A)
        rows.append(dict(id=mid, family="holdout", n=len(A), group=m["group"], name=m["name"],
                         kind=m["kind"], sha256=C.sha256(C.MATS / f"{mid}.npy")))
    man = pd.DataFrame(rows)
    if man.empty:
        raise SystemExit("No hold-out matrix available")
    C.write_csv(man, paths.raw / "manifest_holdout.csv")
    r = cfg["reference"]
    jobs = [(m["id"], f, tag(m["sha256"], f), r["start_bits"], r["max_bits"], r["tol"], False, None)
            for m in man.sort_values("n", ascending=False).to_dict("records") for f in FMTS
            if args.force or not C.is_current(C.REFS / f"{m['id']}__{f}.npz", tag(m["sha256"], f))]
    log.info("%d hold-out matrices, %d references to compute, %d workers", len(man), len(jobs), args.workers)
    if jobs:
        with ProcessPoolExecutor(args.workers) as ex:
            for k, fu in enumerate(as_completed([ex.submit(reference, j) for j in jobs]), 1):
                mid, fmt, out, sec = fu.result()
                C.save_npz(C.REFS / f"{mid}__{fmt}.npz", **out)
                log.info("[%d/%d] %s %s %s %.0fs", k, len(jobs), mid, fmt, out["status"], sec)
    log.info("done")


if __name__ == "__main__":
    main()
