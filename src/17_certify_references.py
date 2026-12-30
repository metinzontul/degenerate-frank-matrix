"""Step 17: rigorous error bounds for the stored reference eigenvalues.

Step 2 accepts a reference if two working precisions agree. That is a consistency check, not a proof.
Here every reference is checked with ball arithmetic. Let P be the rounded matrix that the solvers received
and V an approximate eigenvector matrix. B = V^-1 P V is enclosed with balls, so that B and P are similar.
By Gershgorin's theorem a connected component of k discs of B contains exactly k eigenvalues of P. If the
stored values are assigned to the discs, every one is therefore closer to its own exact eigenvalue than
    |stored - centre| + 2 * (sum of the radii of the component).
The largest of these numbers is a rigorous bound for the optimal matching distance between the reference
and the exact spectrum. It is stored relative to |P|_2 and compared with the solver errors of step 13.
Matrices with a large solver error are checked first. An interrupted run continues where it stopped.
"""
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np, pandas as pd
import common as C
from precision import prepare


def components(c, r):
    """Labels of the connected components of the discs |z - c_i| <= r_i."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    touch = np.abs(c[:, None] - c[None]) <= (r[:, None] + r[None]) * (1 + 1e-12) + 1e-14 * np.abs(c[:, None])
    # a pair that floating point cannot separate is treated as touching, which can only enlarge the bound
    return connected_components(csr_matrix(touch), directed=False)[1]


def discs(P, bits, shake):
    """Centres (exact balls) and radii of Gershgorin discs that enclose the spectrum of the block P."""
    from flint import acb_mat, arb, ctx
    n = len(P)
    # eigenvectors of a nearly defective matrix are accurate only far beyond the size of the shake
    high = 4 * bits if shake else 2 * bits
    ctx.prec = high
    M = acb_mat(P.tolist())
    if n == 1:
        return [M[0, 0].mid()], np.zeros(1)
    ctx.prec = high if shake else bits
    X = M
    if shake:  # V may come from any matrix: the enclosure below always belongs to P itself
        E = np.random.default_rng(n).normal(size=(n, n)) * np.abs(P).max()
        X = M + acb_mat(E.tolist()) * (arb(2) ** (8 - bits))
    V = X.eig(right=True, algorithm="approx")[1].mid()
    ctx.prec = high
    # columns of comparable size: otherwise single rows of B can have large entries off the diagonal
    size = [max(float(V[i, j].abs_upper().log().mid()) for i in range(n) if V[i, j] != 0) for j in range(n)]
    V = V * acb_mat(n, n, [arb(2) ** round(-size[j] / np.log(2)) if i == j else 0 for i in range(n) for j in range(n)])
    B = V.solve(M * V)
    centre, rad = [B[i, i].mid() for i in range(n)], np.empty(n)
    for i in range(n):
        s = arb((B[i, i] - centre[i]).abs_upper())
        for j in range(n):
            if j != i:
                s += B[i, j].abs_upper()
        rad[i] = float(s.upper()) * (1 + 1e-15)
    if not np.isfinite(rad).all():
        raise ArithmeticError("no finite enclosure")
    return centre, rad


def certify(P, hi, lo, bits, shake=False):
    """Rigorous bound for the matching distance between hi + lo and the spectrum of P."""
    from flint import acb, arb, ctx
    from scipy.optimize import linear_sum_assignment
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    # The spectrum of P is the union of the spectra of its irreducible diagonal blocks.
    k, block = connected_components(csr_matrix(P != 0), directed=True, connection="strong")
    centre, reach, largest = [], [], 1
    for b in range(k):
        q = np.flatnonzero(block == b)
        c, rad = discs(P[np.ix_(q, q)], bits, shake)
        lab = components(np.array([complex(z) for z in c]), rad)
        size, total = np.bincount(lab)[lab], np.bincount(lab, rad)[lab] * (1 + 1e-12)
        centre += c
        # single disc: distance to the centre at most rad; component: at most its diameter
        reach.append(np.where(size == 1, rad, 2 * total))
        largest = max(largest, int(size.max()))
    reach, c = np.concatenate(reach), np.array([complex(z) for z in centre])
    i, j = linear_sum_assignment(np.abs(c[:, None] - hi[None]))
    ctx.prec = 4 * bits
    off = np.empty(len(P))
    for a, b in zip(i, j):
        z = acb(hi[b].real, hi[b].imag) + acb(lo[b].real, lo[b].imag)
        off[a] = float(arb((centre[a] - z).abs_upper()).upper()) * (1 + 1e-15)
    return float((off + reach).max() * (1 + 1e-12)), largest


def job(a):
    mid, family, fmt, start, cap = a
    t0, best, big, bits = time.time(), np.inf, 0, start
    P, _ = prepare(np.load(C.MATS / f"{mid}.npy"), fmt)
    with np.load(C.REFS / f"{mid}__{fmt}.npz") as z:
        hi, lo, nrm, used = z["hi"], z["lo"], float(z["norm2"]), int(z["bits"])
    note = ""
    while bits <= cap:
        for shake in (False, True):
            try:
                b, k = certify(P, hi, lo, bits, shake)
                if b < best:
                    best, big, note = b, k, ""
            except Exception as e:
                note = note or str(e)[:80]
            if best <= 1e-18 * nrm:
                break
        if best <= 1e-18 * nrm:
            break
        bits *= 2
    return dict(id=mid, set=family, n=len(P), fmt=fmt, reference_bits=used, certificate_bits=min(bits, cap),
                bound=best / nrm, largest_component=big, seconds=time.time() - t0, note=note)


def main():
    args, cfg, paths, log = C.start("17_certify", lambda ap: ap.add_argument(
        "--large-only", action="store_true", help="only matrices with a large solver error"))
    e = C.read_csv(paths.processed / "final_estimates.csv")
    e = e[e.ref_status == "ok"].copy()
    e["large"] = e.e_A > cfg["final"]["fail_factor"] * e.u
    g = e.groupby(["id", "set", "n", "fmt"], as_index=False).agg(large=("large", "max"), e_max=("e_A", "max"),
                                                                 u=("u", "first"))
    if args.large_only:
        g = g[g.large | (g.set == "dfm")]
    out = paths.raw / "reference_certificates.csv"
    done = pd.read_csv(out) if out.exists() and not args.force else pd.DataFrame(columns=["id", "fmt"])
    key = set(zip(done.id, done.fmt))
    todo = g[[k not in key for k in zip(g.id, g.fmt)]].sort_values(["large", "n"], ascending=[False, True])
    log.info("%d references, %d to do, %d workers", len(g), len(todo), args.workers)
    rows = done.to_dict("records")
    if len(todo):
        k = 0
        # the largest matrices need about 2 GB each, so fewer of them run at the same time
        for part, workers in ((todo[todo.n <= 500], args.workers), (todo[todo.n > 500], min(args.workers, 6))):
            if part.empty:
                continue
            with ProcessPoolExecutor(workers) as ex:
                fs = [ex.submit(job, (m.id, m.set, m.fmt, 128 if m.n > 100 else 256,
                                      2048 if m.n <= 100 else 512 if m.n <= 500 else 256))
                      for m in part.itertuples()]
                for fu in as_completed(fs):
                    k += 1
                    rows.append(fu.result())
                    C.write_csv(pd.DataFrame(rows), out)
                    r = rows[-1]
                    if k % 25 == 0 or r["n"] > 200 or not r["bound"] < 1e-18:
                        log.info("[%d/%d] %s %s bound %.1e %.0fs %s", k, len(todo), r["id"], r["fmt"], r["bound"],
                                 r["seconds"], r["note"])
    d = pd.DataFrame(rows).merge(g, on=["id", "set", "n", "fmt"])
    d["bound_over_u"] = d.bound / d.u
    log.info("certified bounds, relative to |A|_2:\n%s", d.groupby(["set", "fmt", "large"]).agg(
        references=("id", "size"), largest_bound=("bound", "max"), largest_bound_over_u=("bound_over_u", "max"),
        failed=("bound", lambda b: int((~np.isfinite(b)).sum()))).to_string())
    platoon(cfg, paths, log)
    log.info("done")


def platoon(cfg, paths, log):
    """The platoon matrices of step 15: sign changes of the characteristic polynomial of L in ball arithmetic."""
    import importlib
    import mpmath as mp
    from flint import acb, arb, ctx
    from scipy.optimize import linear_sum_assignment
    S, c, rows = importlib.import_module("15_platoon_runs"), cfg["platoon"], []
    if not (paths.raw / "platoon").exists():
        return
    ctx.prec = 512
    for f in sorted((paths.raw / "platoon").glob("*.npz")):
        with np.load(f) as z:
            law, eps, N, fmt, stored, nrm = str(z["law"]), float(z["eps"]), int(z["N"]), str(z["fmt"]), z["exact"], float(z["norm2"])
        L = S.laplacian(N, eps).astype(S.NP[fmt]).astype(float)
        d, o = np.diag(L), [arb(a) * arb(b) for a, b in zip(np.diag(L, 1), np.diag(L, -1))]

        def sign(v):
            p0, p1 = arb(1), arb(d[0]) - v
            for k in range(1, N):
                p0, p1 = p1, (arb(d[k]) - v) * p1 - o[k - 1] * p0
            return 1 if p1 > 0 else -1 if p1 < 0 else 0

        balls = []
        for v in sorted(S.laplacian_eigenvalues(L)):
            v = arb(mp.nstr(v, 45))
            a, b = (v * (1 - arb("1e-20"))).mid(), (v * (1 + arb("1e-20"))).mid()
            assert a > 0 and sign(a) * sign(b) == -1 and (not balls or balls[-1].upper() < a)
            balls.append(a.union(b))
        # N disjoint intervals with a sign change contain all N eigenvalues of L; all of them are positive
        w = []
        for v in balls:
            b = arb(c["b0"]) * (1 if law == "RPAV" else v)
            r = acb(b * b - 4 * arb(c["k0"]) * v).sqrt()
            w += [(-b + r) / 2, (-b - r) / 2]
        assert all(z.real < 0 for z in w)
        m = np.array([complex(z.mid()) for z in w])
        i, j = linear_sum_assignment(np.abs(m[:, None] - stored[None]))
        e = max(float(arb((w[a] - acb(stored[b].real, stored[b].imag)).abs_upper()).upper()) for a, b in zip(i, j))
        rows.append(dict(law=law, eps=eps, N=N, fmt=fmt, bound=e / nrm, stable=True))
    df = pd.DataFrame(rows)
    C.write_csv(df, paths.raw / "platoon_certificates.csv")
    log.info("platoon: %d matrices certified stable, largest reference error %.1e |A|_2", len(df), df.bound.max())


if __name__ == "__main__":
    main()
