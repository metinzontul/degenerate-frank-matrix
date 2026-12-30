"""Step 8: raw data for the comparison of error estimators (no error is computed here).

For each matrix, solver and format the eigenvalues of A are stored together with the extra
solves that the estimators need:
  T        the transpose A^T
  perm     Q A Q^T with a random permutation Q (exactly similar, no rounding)
  pcomp    every nonzero entry moved to a neighbouring floating-point number
  pnorm    A + E, E Gaussian with norm about u |A|
  bound    first-order bound u |B|_1 kappa_i after balancing, as in LAPACK's xGEEVX
"""
import time, zlib
import numpy as np, pandas as pd, scipy.linalg as sl
import common as C
from backends import discover, timed, NP
from precision import prepare, unit_roundoff

SOLVERS = ["scipy_geev", "torch_cuda"]


def variants(P, fmt, rng):
    dt, n = NP[fmt], len(P)
    A = P.astype(dt)
    q = rng.permutation(n)
    up = np.where(rng.random((n, n)) < 0.5, np.inf, -np.inf).astype(dt)
    G = rng.normal(size=(n, n))
    E = G * (unit_roundoff(fmt) * np.linalg.norm(P, 2) / np.linalg.norm(G, 2))
    return {"A": A, "T": A.T.copy(), "perm": A[np.ix_(q, q)],
            "pcomp": np.where(A != 0, np.nextafter(A, up), A), "pnorm": (P + E).astype(dt)}


def first_order_bound(P, fmt):
    """max_i u |B|_1 |l_i||r_i| / |l_i^H r_i|, computed in the working precision."""
    B = sl.matrix_balance(P.astype(NP[fmt]))[0]
    _, L, R = sl.eig(B, left=True, right=True, check_finite=False)
    L, R = L.astype(complex), R.astype(complex)
    ip = np.abs((L.conj() * R).sum(0))
    with np.errstate(divide="ignore"):
        kap = np.linalg.norm(L, axis=0) * np.linalg.norm(R, axis=0) / ip
    return unit_roundoff(fmt) * np.linalg.norm(B.astype(float), 1) * kap


def main():
    args, cfg, paths, log = C.start("08_estimators")
    B, env = discover(log)
    use = [s for s in SOLVERS if s in B]
    if "torch_cuda" not in use:
        log.warning("No GPU solver: only LAPACK is studied")
    base = C.read_csv(C.MANIFEST if not args.quick else paths.raw / "manifest.csv")
    man = pd.concat([base[base.family.isin(["dfm", "random", "suitesparse"])],
                     C.read_csv(paths.raw / "manifest_holdout.csv")], ignore_index=True)
    reps = cfg["estimators"]["repeats"]
    for s in use:
        solve = B[s][1]
        for fmt in ("fp64", "fp32"):
            out = paths.raw / "estimators" / f"{s}__{fmt}"
            out.mkdir(parents=True, exist_ok=True)
            todo = [m for m in man.to_dict("records")
                    if args.force or not C.is_current(out / f"{m['id']}.npz", m["sha256"])]
            log.info("%s %s: %d matrices", s, fmt, len(todo))
            timed(solve, np.random.default_rng(0).normal(size=(64, 64)), fmt)
            for k, m in enumerate(todo, 1):
                P, _ = prepare(np.load(C.MATS / f"{m['id']}.npy"), fmt)
                rng = np.random.default_rng([cfg["seed"], zlib.crc32(m["id"].encode())])
                r = {}
                for key, M in variants(P, fmt, rng).items():
                    try:
                        t = []
                        for _ in range(reps):
                            w, sec = timed(solve, M, fmt)
                            t.append(sec)
                        r[key], r["sec_" + key] = w, min(t)
                    except Exception as e:
                        log.warning("%s %s %s %s: %s", s, fmt, m["id"], key, str(e)[:100])
                        r[key], r["sec_" + key] = np.full(len(P), np.nan + 0j), np.nan
                t = []
                try:
                    for _ in range(reps):
                        t0 = time.perf_counter()
                        b = first_order_bound(P, fmt)
                        t.append(time.perf_counter() - t0)
                    r["bound"], r["sec_bound"] = b, min(t)
                except Exception as e:
                    log.warning("bound %s %s: %s", fmt, m["id"], str(e)[:100])
                    r["bound"], r["sec_bound"] = np.full(len(P), np.nan), np.nan
                C.save_npz(out / f"{m['id']}.npz", sha256=m["sha256"], **r)
                if k % 50 == 0:
                    log.info("  %d/%d", k, len(todo))
    log.info("done")


if __name__ == "__main__":
    main()
