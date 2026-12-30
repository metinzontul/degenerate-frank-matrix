"""Error measures shared by the processing steps."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match(w, hi, relative):
    d = np.abs(w[:, None] - hi[None])
    if relative:
        s = np.abs(w[:, None]) + np.abs(hi[None])
        d = np.divide(d, s, out=np.zeros_like(d), where=s > 0)
    i, j = linear_sum_assignment(d)
    return w[i], j


def errors(w, ref):
    hi, lo, nrm = ref["hi"], ref["lo"], float(ref["norm2"])
    v, j = match(w, hi, False)
    absolute = np.abs((v - hi[j]) - lo[j])
    v, j = match(w, hi, True)
    ok = ref["rel_ok"][j] & (hi[j] != 0)
    rel = np.abs((v - hi[j]) - lo[j])[ok] / np.abs(hi[j][ok])
    cut = 1e-25 * nrm
    return dict(err_norm=absolute.max() / nrm,
                err_rel_max=rel.max() if len(rel) else np.nan,
                n_rel_bad=int((rel > 0.1).sum()), n_rel=len(rel),
                n_nonreal=int((w.imag != 0).sum()),
                n_nonreal_ref=int((np.abs(hi.imag) > cut).sum()),
                abscissa_ref=hi.real.max() / nrm, abscissa=w.real.max() / nrm)


def auc(score, label):
    """Probability that a failed case gets a larger score than a good one."""
    p, q = np.asarray(score)[label], np.asarray(score)[~label]
    if not len(p) or not len(q):
        return np.nan
    return float(((p[:, None] > q[None]) + 0.5 * (p[:, None] == q[None])).mean())


def distance(v, hi, lo=0.0):
    """Optimal matching distance min_pi max_i |v_i - w_pi(i)| (Section 4 of the paper).

    Returns the distance and a matching that attains it: v[k] belongs to entry col[k].
    Among the optimal matchings, one with a small sum is used.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    D = np.abs((v[:, None] - hi[None]) - np.broadcast_to(lo, hi.shape)[None])
    n = len(D)
    _, col = linear_sum_assignment(D)
    upper = D[np.arange(n), col].max()
    lower = max(D.min(0).max(), D.min(1).max())
    if upper > lower:
        c = np.unique(D[(D >= lower) & (D <= upper)])
        a, b = 0, len(c) - 1
        while a < b:
            m = (a + b) // 2
            full = (maximum_bipartite_matching(csr_matrix(D <= c[m]), perm_type="column") >= 0).all()
            a, b = (a, m) if full else (m + 1, b)
        if c[a] < upper:
            upper = c[a]
            big = (n + 1.0) * max(upper, 1e-300)
            _, col = linear_sum_assignment(np.where(D <= upper, D, big))
    return float(upper), col
