"""Step 2: build all test matrices and their multiprecision reference eigenvalues.

The reference for a format belongs to the matrix AFTER scaling and rounding to that
format, so the measured error is the solver's error and not the input rounding.
Every reference is computed at two working precisions; their difference is stored.
"""
import tarfile, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd, scipy.io, scipy.sparse as sp
import common as C, dfm
from refcore import reference, tag


def frank(n):
    i, j = np.indices((n, n))
    return np.where(j <= i + 1, n - np.maximum(i, j), 0).astype(float)


def grcar(n):
    return np.triu(np.tril(np.ones((n, n)), 3)) - np.diag(np.ones(n - 1), -1)


def random_with_cond(n, cond, rng):
    """X D X^-1 with a prescribed 2-norm condition number of X."""
    q = lambda: np.linalg.qr(rng.normal(size=(n, n)))[0]
    s = np.geomspace(1, 1 / cond, n)
    U, V, d = q(), q(), rng.uniform(-1, 1, n)
    return (U * s) @ V @ np.diag(d) @ V.T @ np.diag(1 / s) @ U.T


def load_suitesparse(file, name):
    with tarfile.open(C.SS_RAW / file) as t:
        mm = [m for m in t.getmembers() if m.isfile() and m.name.endswith(".mtx")]
        best = [m for m in mm if m.name.split("/")[-1] == name + ".mtx"] or mm[:1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            M = scipy.io.mmread(t.extractfile(best[0]))
    return np.asarray(M.toarray() if sp.issparse(M) else M)


def build(cfg, log):
    rows = []

    def add(mid, family, A, **meta):
        f = C.MATS / f"{mid}.npy"
        np.save(f, A)
        rows.append(dict(id=mid, family=family, n=len(A), **meta, sha256=C.sha256(f)))

    for x in cfg["dfm"]["x"]:
        for n in cfg["dfm"]["n"]:
            for f in cfg["dfm"]["f"]:
                lam = f * dfm.lam_max(n, x)
                add(f"dfm_x{x}_n{n}_f{f}", "dfm", dfm.matrix(n, x, lam), x=x, lam=lam, f=f)
    for n in cfg["frank_n"]:
        add(f"frank_n{n}", "frank", frank(n))
    for n in cfg["grcar_n"]:
        add(f"grcar_n{n}", "grcar", grcar(n))
    rng, r = np.random.default_rng(cfg["seed"]), cfg["random"]
    for n in r["n"]:
        for c in r["cond"]:
            for s in range(r["seeds"]):
                add(f"rand_n{n}_c{c:.0e}_s{s}", "random", random_with_cond(n, c, rng), target_cond=c)
    if C.SS_META.exists():
        s = cfg["suitesparse"]
        k = 0
        for m in C.read_csv(C.SS_META).fillna("").to_dict("records"):
            if not m["file"] or k >= s["max_matrices"]:
                continue
            try:
                A = load_suitesparse(m["file"], m["name"])
                if np.iscomplexobj(A):
                    raise ValueError("complex")
                A = A.astype(float)
                if A.shape[0] != A.shape[1] or not s["n_min"] <= len(A) <= s["n_max"]:
                    raise ValueError(f"shape {A.shape}")
                if np.array_equal(A, A.T) or not np.isfinite(A).all() or not A.any():
                    raise ValueError("symmetric, zero or nonfinite")
            except Exception as e:
                log.warning("skip %s: %s", m["name"], e)
                continue
            add(f"ss_{m['group']}_{m['name']}", "suitesparse", A, kind=m.get("kind", ""),
                group=m["group"], name=m["name"])
            k += 1
        log.info("%d real matrices accepted", k)
    else:
        log.warning("No SuiteSparse selection found: only synthetic families are built")
    return pd.DataFrame(rows)


def main():
    args, cfg, paths, log = C.start("02_references")
    man = build(cfg, log)
    C.write_csv(man, C.MANIFEST if not args.quick else paths.raw / "manifest.csv")
    r, jobs = cfg["reference"], []
    for m in man.to_dict("records"):
        for fmt in cfg["formats"] + ["exact"] * (m["family"] == "dfm"):
            f = C.REFS / f"{m['id']}__{fmt}.npz"
            if args.force or not C.is_current(f, tag(m["sha256"], fmt)):
                jobs.append((m["id"], fmt, tag(m["sha256"], fmt), r["start_bits"], r["max_bits"], r["tol"], fmt == "fp64",
                             (m.get("x"), m.get("lam"))))
    size = dict(zip(man.id, man.n))
    jobs.sort(key=lambda j: -size[j[0]])
    log.info("%d matrices, %d references to compute, %d workers", len(man), len(jobs), args.workers)
    if jobs:
        with ProcessPoolExecutor(args.workers) as ex:
            for k, fu in enumerate(as_completed([ex.submit(reference, j) for j in jobs]), 1):
                mid, fmt, out, sec = fu.result()
                C.save_npz(C.REFS / f"{mid}__{fmt}.npz", **out)
                if out["status"] != "ok" or k % 50 == 0 or size[mid] > 100:
                    log.info("[%d/%d] %s %s %s %.1fs", k, len(jobs), mid, fmt, out["status"], sec)
    rows = []
    for m in man.to_dict("records"):
        for fmt in cfg["formats"]:
            with np.load(C.REFS / f"{m['id']}__{fmt}.npz") as z:
                rows.append(dict(id=m["id"], family=m["family"], n=m["n"], fmt=fmt,
                                 status=str(z["status"]), note=str(z["note"]) if "note" in z else "",
                                 bits=int(z["bits"]) if "bits" in z else 0,
                                 agreement=float(z["agreement"]) if "agreement" in z else np.nan,
                                 norm2=float(z["norm2"]),
                                 kappa_max=float(z["kappa"].max()) if "kappa" in z else np.nan))
    df = pd.DataFrame(rows)
    C.write_csv(df, paths.raw / "reference_status.csv")
    log.info("reference status:\n%s", df.groupby(["family", "fmt", "status"]).size().to_string())


if __name__ == "__main__":
    main()
