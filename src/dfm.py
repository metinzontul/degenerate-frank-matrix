"""Degenerate Frank matrix F_n(x, lambda) and its Sturm-bisection eigenvalues."""
import numpy as np


def lam_max(n, x):
    """Upper end of condition (S): lambda < (x-1)/(n-1)."""
    return (x - 1.0) / (n - 1)


def falling(n, x, lam):
    a = np.empty(n + 1)
    a[0] = 1.0
    for k in range(n):
        a[k + 1] = a[k] * (x - k * lam)
    return a


def matrix(n, x, lam):
    a = falling(n, x, lam)
    i, j = np.indices((n, n))
    return np.where(j <= i + 1, a[n - np.maximum(i, j)], 0.0)


def sturm_eigenvalues(n, x, lam):
    """All eigenvalues (ascending) from the recurrence of Proposition 3.3(d).

    q_k = (w_k - d) - a_{k-1} d / q_{k-1},  w_k = a_{k-1} (x - 1 - (k-1) lam).
    The number of negative q_k is the number of eigenvalues below d. Writing w_k
    as a product avoids the cancellation in a_k - a_{k-1}. All n bisections run
    simultaneously, so each sweep costs O(n) per eigenvalue.
    """
    if not (lam >= 0 and x > 1 + (n - 1) * lam):
        raise ValueError("condition (S) violated")
    a = falling(n, x, lam)
    w = a[:n] * (x - 1.0 - np.arange(n) * lam)
    w[0] = x
    tiny = np.finfo(float).tiny

    def count(d):
        q = w[0] - d
        q = np.where(q == 0, tiny, q)
        c = (q < 0).astype(int)
        for k in range(1, n):
            q = (w[k] - d) - a[k] * (d / q)
            q = np.where(q == 0, tiny, q)
            c += q < 0
        return c

    # rho <= infinity norm; product/inverse bounds are replaced by doubling search
    hi = np.full(n, float(np.max(np.arange(2, n + 2) * a[n:0:-1])))
    lo = np.full(n, min(x, 1.0))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        while count(lo).max() > 0:
            lo = lo * 2.0 ** -8
        want = np.arange(1, n + 1)
        for _ in range(200):
            mid = np.sqrt(lo) * np.sqrt(hi)
            below = count(mid) >= want
            hi = np.where(below, mid, hi)
            lo = np.where(below, lo, mid)
            if np.all(hi <= lo * (1 + 5e-16)):
                break
    return np.sqrt(lo) * np.sqrt(hi)
