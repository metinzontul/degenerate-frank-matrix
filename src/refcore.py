"""Multiprecision reference eigenvalues (used by steps 2 and 7)."""
import time
import numpy as np
import common as C
from precision import prepare


def _split(z):
    """complex high part + complex low part of a multiprecision number."""
    from flint import acb
    hi = complex(z)
    return hi, complex(z - acb(hi.real, hi.imag))


def _pair(a, b):
    from scipy.optimize import linear_sum_assignment
    x, y = np.array([complex(z) for z in a]), np.array([complex(z) for z in b])
    s = np.abs(x[:, None]) + np.abs(y[None])
    d = np.abs(x[:, None] - y[None])
    return linear_sum_assignment(np.divide(d, s, out=np.zeros_like(d), where=s > 0))[1]


def exact_dfm(n, x, lam):
    """Unscaled F_n(x, lambda) in the current working precision."""
    from flint import arb
    a = [arb(1)]
    for k in range(n):
        a.append(a[-1] * (arb(x) - k * arb(lam)))
    return [[a[n - max(i, j)] if j <= i + 1 else arb(0) for j in range(n)] for i in range(n)]


def condition_numbers(P, hi, bits):
    """kappa_i = |l_i| |r_i| / |l_i r_i| in multiprecision, in the order of hi."""
    from flint import acb_mat, ctx
    ctx.prec, n = bits, len(P)
    E, L, R = acb_mat(P.tolist()).eig(left=True, right=True, algorithm="approx")
    kap = np.full(n, np.inf)
    for i in range(n):
        l, r = [L[i, k] for k in range(n)], [R[k, i] for k in range(n)]
        a = sum((abs(z) ** 2 for z in l), 0 * abs(l[0]))
        b = sum((abs(z) ** 2 for z in r), 0 * abs(l[0]))
        q = (a * b).sqrt() / abs(sum((p * q for p, q in zip(l, r)), 0 * l[0]))
        if q.is_finite():
            kap[i] = max(float(q.mid()), 1.0)
    return kap[_pair([complex(z) for z in hi], E)]


def tag(sha, fmt):
    """Stored with each reference; the suffix forces old condition numbers to be redone."""
    return sha + "|kappa2" if fmt == "fp64" else sha


def reference(job):
    mid, fmt, sha, start, cap, tol, with_kappa, params = job
    from flint import acb_mat, ctx
    t0 = time.time()
    exact = fmt == "exact"  # DFM built from (x, lambda) without rounding the entries
    P, shift = prepare(np.load(C.MATS / f"{mid}.npy"), "fp64" if exact else fmt)
    n, nrm = len(P), np.linalg.norm(P, 2)
    out = dict(sha256=sha, shift=shift, norm2=nrm, status="unresolved")
    if not np.isfinite(P).all() or nrm == 0:
        out["status"] = "invalid_after_rounding"
        return mid, fmt, out, time.time() - t0
    prev, bits = None, start
    while bits <= cap:
        try:
            ctx.prec = bits
            E = acb_mat(exact_dfm(n, *params) if exact else P.tolist()).eig(algorithm="approx")
        except Exception as e:  # no convergence at this precision
            out["note"], E = str(e)[:80], None
        if E is not None and prev is not None:
            j = _pair(prev, E)
            gap = np.array([abs(complex(prev[i] - E[j[i]])) for i in range(n)])
            mag = np.array([abs(complex(E[j[i]])) for i in range(n)])
            if gap.max() <= tol * (nrm if not exact else mag.max()):
                hi, lo = zip(*[_split(E[k]) for k in j])
                out.update(status="ok", hi=np.array(hi), lo=np.array(lo), bits=bits,
                           agreement=gap.max() / nrm, rel_ok=gap <= tol * mag)
                break
        prev, bits = E, bits * 2
    if out["status"] == "ok" and with_kappa:
        try:
            k1, k2 = condition_numbers(P, out["hi"], bits), condition_numbers(P, out["hi"], 2 * bits)
            # A multiple (defective) eigenvalue has no finite condition number: the computed
            # value then grows with the working precision instead of converging.
            with np.errstate(invalid="ignore"):
                stable = np.isfinite(k1) & np.isfinite(k2) & (np.abs(k1 - k2) <= 0.01 * k2)
            out["kappa"] = np.where(stable, k2, np.inf)
        except Exception as e:
            out["note"] = "kappa: " + str(e)[:80]
    return mid, fmt, out, time.time() - t0
