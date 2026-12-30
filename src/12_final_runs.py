"""Step 12: raw data of the final experiment (no error is computed here).

For A: the transpose, K random permutations, one componentwise and one normwise perturbation (the
re-solves of Algorithm 3 in the 1997 paper), the first-order bound and the statistical condition estimates of Gudmundsson, Kenney and Laub (sce.py).
"""
import importlib, time, zlib
import numpy as np, pandas as pd
import common as C
import sce
from backends import discover, timed, NP
from precision import prepare, unit_roundoff

S8 = importlib.import_module("08_estimators")


def main():
    args, cfg, paths, log = C.start("12_final_runs")
    B, env = discover(log)
    use = [s for s in S8.SOLVERS if s in B]
    base = C.read_csv(C.MANIFEST if not args.quick else paths.raw / "manifest.csv")
    man = pd.concat([base[base.family.isin(["dfm", "random", "suitesparse"])],
                     C.read_csv(paths.raw / "manifest_holdout.csv"),
                     C.read_csv(paths.raw / "manifest_confirm.csv")], ignore_index=True)
    c = cfg["final"]
    for fmt in ("fp64", "fp32"):
        sub = man if fmt == "fp64" else man[man.family != "confirm"]
        for s in use:
            solve, out = B[s][1], paths.raw / "final" / f"{s}__{fmt}"
            out.mkdir(parents=True, exist_ok=True)
            todo = [m for m in sub.to_dict("records")
                    if args.force or not C.is_current(out / f"{m['id']}.npz", m["sha256"])]
            log.info("%s %s: %d matrices", s, fmt, len(todo))
            timed(solve, np.random.default_rng(0).normal(size=(64, 64)), fmt)
            for k, m in enumerate(todo, 1):
                P, _ = prepare(np.load(C.MATS / f"{m['id']}.npy"), fmt)
                n, A = len(P), P.astype(NP[fmt])
                rng = np.random.default_rng([cfg["seed"], zlib.crc32(m["id"].encode()), 12])
                K = c["permutations"] if n <= c["large_n"] else c["permutations_large"]
                up = np.where(rng.random((n, n)) < 0.5, np.inf, -np.inf).astype(A.dtype)
                G = rng.normal(size=(n, n))  # Algorithm 3 of the 1997 paper, class nb, eps = u
                G *= unit_roundoff(fmt) * np.linalg.norm(P) / np.linalg.norm(G)
                M = {"pnorm": (P + G).astype(A.dtype), "A": A, "T": A.T.copy(), "pcomp": np.where(A != 0, np.nextafter(A, up), A)}
                r = {}
                for key, X in M.items():
                    r[key], r["sec_" + key] = run(solve, X, fmt, n, m["id"], key, log)
                W, S = [], []
                for _ in range(K):
                    q = rng.permutation(n)
                    w, sec = run(solve, A[np.ix_(q, q)], fmt, n, m["id"], "perm", log)
                    W.append(w), S.append(sec)
                r["perm"], r["sec_perm"] = np.array(W), np.array(S)
                if s == "scipy_geev":  # these estimates do not depend on the solver
                    try:
                        t = time.perf_counter()
                        r["bound"] = S8.first_order_bound(P, fmt)
                        r["sec_bound"] = time.perf_counter() - t
                        t = time.perf_counter()
                        r["sce_w"], L, R = sce.eigen_system(P, NP[fmt])
                        r.update(sce.estimates(P, L, R, fmt, rng))
                        r["sec_sce"] = time.perf_counter() - t
                    except Exception as e:
                        log.warning("condition estimates %s %s: %s", fmt, m["id"], str(e)[:100])
                C.save_npz(out / f"{m['id']}.npz", sha256=m["sha256"], **r)
                if k % 50 == 0 or n > 500:
                    log.info("  %d/%d %s n=%d", k, len(todo), m["id"], n)
    log.info("done")


def run(solve, X, fmt, n, mid, key, log):
    try:
        return timed(solve, X, fmt)
    except Exception as e:
        log.warning("%s %s %s: %s", fmt, mid, key, str(e)[:100])
        return np.full(n, np.nan + 0j), np.nan


if __name__ == "__main__":
    main()
