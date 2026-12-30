"""Step 3: run every backend on A and A^T. Only raw output is stored here.

Eigenvalues go to results/raw/eigenvalues, timings and Sturm checks to results/raw.
All error measures are computed later from these files (step 4).
"""
import json, os
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
import common as C, dfm
from backends import discover, timed
from precision import prepare, emulated_eigvals


def solve_pair(solve, mid, fmt):
    P, _ = prepare(np.load(C.MATS / f"{mid}.npy"), fmt)
    out = {}
    for key, M in (("A", P), ("T", P.T.copy())):
        try:
            w, sec = timed(solve, M, fmt)
            out.update({key: w, key + "_sec": sec,
                        key + "_status": "ok" if np.isfinite(w).all() else "nonfinite"})
        except Exception as e:
            out.update({key: np.full(len(P), np.nan + 0j), key + "_sec": np.nan,
                        key + "_status": f"{type(e).__name__}: {str(e)[:100]}"})
    return out


def emulated_job(job):
    return job, solve_pair(emulated_eigvals, *job)


def main():
    args, cfg, paths, log = C.start("03_experiments")
    B, env = discover(log)
    env_file = paths.raw / "environment.json"
    if env_file.exists() and not args.force:
        old = json.loads(env_file.read_text(encoding="utf-8"))
        same = [k for k in ("platform", "gpu", "torch", "cupy", "jax", "scipy")
                if old.get(k) != env.get(k)]
        if same:
            raise SystemExit(f"Results from another environment exist (differs in {same}). "
                             "Rerun with --force, or move the results folder away.")
    if args.force:
        for f in paths.eigs.glob("*/*.npz"):
            f.unlink()
    env_file.write_text(json.dumps(env, indent=2, default=str), encoding="utf-8")
    log.info("backends: %s | gpu: %s", list(B), env.get("gpu", "none"))
    man = C.read_csv(C.MANIFEST if not args.quick else paths.raw / "manifest.csv")

    sha = dict(zip(man.id, man.sha256))
    for name, (fmts, solve) in B.items():
        for fmt in [f for f in fmts if f in cfg["formats"]]:
            out = paths.eigs / f"{name}__{fmt}"
            out.mkdir(exist_ok=True)
            ids = man if name != "emulated_qr" else man[man.n <= cfg["emulation_n_max"]]
            todo = [i for i in ids.id if not C.is_current(out / f"{i}.npz", sha[i])]
            log.info("%s %s: %d matrices", name, fmt, len(todo))
            if not todo:
                continue
            bad = 0
            if name == "emulated_qr":
                with ProcessPoolExecutor(args.workers) as ex:
                    for fu in as_completed([ex.submit(emulated_job, (i, fmt)) for i in todo]):
                        (mid, _), r = fu.result()
                        bad += r["A_status"] != "ok"
                        C.save_npz(out / f"{mid}.npz", sha256=sha[mid], **r)
            else:
                timed(solve, np.random.default_rng(0).normal(size=(16, 16)), fmt)  # warm-up
                for mid in todo:
                    r = solve_pair(solve, mid, fmt)
                    bad += r["A_status"] != "ok"
                    C.save_npz(out / f"{mid}.npz", sha256=sha[mid], **r)
            if bad:
                log.warning("%s %s: %d matrices without a finite result", name, fmt, bad)

    sturm = paths.raw / "sturm_eigenvalues"
    sturm.mkdir(exist_ok=True)
    for m in man[man.family == "dfm"].to_dict("records"):
        np.save(sturm / f"{m['id']}.npy", dfm.sturm_eigenvalues(int(m["n"]), m["x"], m["lam"]))

    f = paths.raw / "timing.csv"
    if args.force or not f.exists():
        t, rows = cfg["timing"], []
        for n in t["n"]:
            lam = t["f"] * dfm.lam_max(n, t["x"])
            A = dfm.matrix(n, t["x"], lam)
            for rep in range(t["repeats"] + 1):  # repetition 0 is a warm-up
                _, sec = timed(lambda *_: dfm.sturm_eigenvalues(n, t["x"], lam), A, "fp64")
                if rep:
                    rows.append(dict(backend="sturm", fmt="fp64", n=n, rep=rep, seconds=sec))
                for name, (fmts, solve) in B.items():
                    if name == "emulated_qr":
                        continue
                    for fmt in fmts:
                        try:
                            _, sec = timed(solve, A, fmt)
                        except Exception as e:
                            log.warning("timing %s %s n=%d: %s", name, fmt, n, e)
                            continue
                        if rep:
                            rows.append(dict(backend=name, fmt=fmt, n=n, rep=rep, seconds=sec))
            log.info("timing n=%d done", n)
        C.write_csv(pd.DataFrame(rows), f)

    # Remark 3.15: does every eigenvalue decrease with lambda?
    f = paths.raw / "conjecture.csv"
    if args.force or not f.exists():
        rng, rows = np.random.default_rng(cfg["seed"]), []
        while len(rows) < cfg["conjecture_samples"]:
            n, x = int(rng.integers(2, 25)), 1 + 10 ** rng.uniform(-2, 1.3)
            f1, f2 = np.sort(rng.uniform(0, 0.99, 2))
            if f2 - f1 < 1e-3:
                continue
            L = dfm.lam_max(n, x)
            a, b = dfm.sturm_eigenvalues(n, x, f1 * L), dfm.sturm_eigenvalues(n, x, f2 * L)
            rows.append(dict(n=n, x=x, f1=f1, f2=f2, min_relative_decrease=np.min((a - b) / a)))
        C.write_csv(pd.DataFrame(rows), f)
    log.info("done")


if __name__ == "__main__":
    main()
