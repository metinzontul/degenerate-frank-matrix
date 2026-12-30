"""Small-sample statistical condition estimation for eigenvalues.

T. Gudmundsson, C. Kenney, A. J. Laub, SIAM J. Matrix Anal. Appl. 18 (1997) 868-886:
Algorithm 1 applied to every single eigenvalue (k = 1), where the first-order change of the
eigenvalue is y^* E z / y^* z. Two perturbation classes of the paper are used:
  nb  E = eps |A|_F unvec(z)          (Section 4.1)
  cr  E_ij = eps a_ij z_ij, a_ij /= 0 (Section 4.2)
The condition estimate is multiplied by eps = u to obtain an error estimate.
"""
import numpy as np, scipy.linalg as sl
from precision import unit_roundoff

WALLIS = {1: 1.0, 2: 2 / np.pi, 3: 0.5}


def wallis(p):
    return WALLIS.get(p) or np.sqrt(2 / (np.pi * (p - 0.5)))


def eigen_system(P, dtype):
    w, L, R = sl.eig(P.astype(dtype), left=True, right=True, check_finite=False)
    return w.astype(complex), L.astype(complex), R.astype(complex)


def estimates(P, L, R, fmt, rng, samples=3):
    """Error estimates per eigenvalue for both classes with m = 1 and m = samples."""
    out, u = {}, unit_roundoff(fmt)
    ip = np.abs((L.conj() * R).sum(0))
    for cls in ("nb", "cr"):
        mask = np.ones(P.shape, bool) if cls == "nb" else P != 0
        weight = np.full(int(mask.sum()), np.linalg.norm(P)) if cls == "nb" else P[mask]
        p = len(weight)
        Z = np.linalg.qr(rng.normal(size=(p, samples)))[0]
        phi = []
        for k in range(samples):
            E = np.zeros(P.shape)
            E[mask] = weight * Z[:, k]
            with np.errstate(divide="ignore", invalid="ignore"):
                phi.append(np.abs((L.conj() * (E @ R)).sum(0)) / ip)
        phi = np.array(phi)
        for m in (1, samples):
            out[f"sce_{cls}{m}"] = u * wallis(m) / wallis(p) * np.sqrt((phi[:m] ** 2).sum(0))
    return out
