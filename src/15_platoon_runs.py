"""Step 15: raw data of the engineering example, a platoon of vehicles with asymmetric control.

Model of Hao and Barooah (IEEE Trans. Autom. Control 57 (2012) 2688-2694): N double integrators, gains
(1 + eps) k0 to the vehicle in front and (1 - eps) k0 to the vehicle behind, nominal values k0 = 1, b0 = 0.5.
  RPAV  relative position, absolute velocity:  A = I x [0 1; 0 -b0] + L x [0 0; -k0 0]
  RPRV  relative position, relative velocity:  A = I x [0 1; 0  0 ] + L x [0 0; -k0 -b0]
The eigenvalues of L are real and positive, so every matrix of the grid is stable. The grid was fixed before
the first run of this script. The reference uses the eigenvalues of L in 50-digit arithmetic.
"""
import zlib
import numpy as np, mpmath as mp
import common as C
import importlib
from backends import discover, timed, NP
from precision import unit_roundoff

S8 = importlib.import_module("08_estimators")
S12 = importlib.import_module("12_final_runs")


def laplacian(N, eps):
    L = np.diag(np.full(N, 2.0)) + np.diag(np.full(N - 1, -(1 + eps)), -1) + np.diag(np.full(N - 1, -(1 - eps)), 1)
    L[-1, -1] = 1 + eps
    return L


def state_matrix(L, law, k0, b0):
    I = np.eye(len(L))
    if law == "RPAV":
        return np.kron(I, [[0, 1], [0, -b0]]) + np.kron(L, [[0, 0], [-k0, 0]])
    return np.kron(I, [[0, 1], [0, 0]]) + np.kron(L, [[0, 0], [-k0, -b0]])


def laplacian_eigenvalues(L, digits=50):
    """Newton's method for the characteristic polynomial of the tridiagonal matrix, exact entries."""
    d, o = np.diag(L), np.diag(L, 1) * np.diag(L, -1)
    S = np.diag(d) + np.diag(np.sqrt(o), 1) + np.diag(np.sqrt(o), -1)
    out = []
    with mp.workdps(digits):
        D = [mp.mpf(float(t)) for t in d]
        O = [mp.mpf(float(a)) * mp.mpf(float(b)) for a, b in zip(np.diag(L, 1), np.diag(L, -1))]
        for v in np.linalg.eigvalsh(S):
            v = mp.mpf(float(v))
            for _ in range(20):
                p0, p1, q0, q1 = mp.mpf(1), D[0] - v, mp.mpf(0), mp.mpf(-1)
                for k in range(1, len(D)):
                    p0, p1, q0, q1 = p1, (D[k] - v) * p1 - O[k - 1] * p0, q1, -p1 + (D[k] - v) * q1 - O[k - 1] * q0
                step = p1 / q1
                v -= step
                if abs(step) < mp.mpf(10) ** (-digits // 2 - 10):
                    break
            else:
                raise RuntimeError("Newton iteration did not converge")
            out.append(v)
    assert min(out) > 0 and len({mp.nstr(v, 25) for v in out}) == len(d)
    return out


def exact_spectrum(lams, law, k0, b0, digits=50):
    w = []
    with mp.workdps(digits):
        k0, b0 = mp.mpf(float(k0)), mp.mpf(float(b0))
        for v in lams:
            b = b0 if law == "RPAV" else b0 * v
            r = mp.sqrt(mp.mpc(b * b - 4 * k0 * v))
            w += [complex((-b + r) / 2), complex((-b - r) / 2)]
    w = np.array(w)
    assert (w.real < 0).all()
    return w


def main():
    args, cfg, paths, log = C.start("15_platoon_runs")
    B, env = discover(log)
    c = cfg["platoon"]
    sizes = c["N"] if not args.quick else c["N"][:3]
    out = paths.raw / "platoon"
    out.mkdir(parents=True, exist_ok=True)
    for fmt in ("fp64", "fp32"):
        for eps in c["eps"]:
            for N in sizes:
                L = laplacian(N, eps).astype(NP[fmt]).astype(float)
                lams = laplacian_eigenvalues(L)
                for law in ("RPAV", "RPRV"):
                    A = state_matrix(L, law, c["k0"], c["b0"])
                    X = A.astype(NP[fmt])
                    assert (X.astype(float) == A).all()  # the matrix is exact in the working format
                    name = f"{law}_e{eps}_N{N}__{fmt}"
                    r = dict(exact=exact_spectrum(lams, law, c["k0"], c["b0"]), norm2=np.linalg.norm(A, 2))
                    rng = np.random.default_rng([cfg["seed"], zlib.crc32(name.encode()), 15])
                    perms = [rng.permutation(2 * N) for _ in range(c["permutations"])]
                    for s in [s for s in S8.SOLVERS if s in B]:
                        r[f"{s}__A"] = S12.run(B[s][1], X, fmt, 2 * N, name, "A", log)[0]
                        r[f"{s}__T"] = S12.run(B[s][1], X.T.copy(), fmt, 2 * N, name, "T", log)[0]
                        r[f"{s}__perm"] = np.array([S12.run(B[s][1], X[np.ix_(q, q)], fmt, 2 * N, name, "perm", log)[0]
                                                    for q in perms])
                    r["bound"] = S8.first_order_bound(A, fmt)
                    C.save_npz(out / f"{name}.npz", law=law, eps=eps, N=N, fmt=fmt, u=unit_roundoff(fmt), **r)
            log.info("%s eps=%.1f finished", fmt, eps)
    log.info("done")


if __name__ == "__main__":
    main()
