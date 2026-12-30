"""Number formats and an eigenvalue solver with emulated low-precision arithmetic.

bf16 and fp16 have no native eigensolver, so an unbalanced Householder reduction and
a shifted complex QR iteration are run with every elementary result rounded to the
target format. Complex products are rounded once per real/imaginary part, which is
slightly more accurate than real hardware. The emulated fp32 run is the control: it
should agree in magnitude with the native fp32 solvers.
"""
import numpy as np

#          bits(p) emin  emax
FORMATS = {"fp64": (53, -1022, 1023), "fp32": (24, -126, 127),
           "bf16": (8, -126, 127), "fp16": (11, -14, 15)}


def unit_roundoff(fmt):
    return 2.0 ** -FORMATS[fmt][0]


def chop(x, fmt):
    """Round to nearest even in the given format, with subnormals and overflow."""
    x = np.asarray(x)
    if fmt == "fp64":
        return x
    if np.iscomplexobj(x):
        return chop(x.real, fmt) + 1j * chop(x.imag, fmt)
    p, emin, emax = FORMATS[fmt]
    _, e = np.frexp(x)
    q = np.maximum(e - p, emin - p + 1)
    r = np.ldexp(np.rint(np.ldexp(x, -q)), q)
    big = (2.0 - 2.0 ** (1 - p)) * 2.0 ** emax
    return np.where(np.abs(r) > big, np.copysign(np.inf, x), r)


def prepare(A, fmt):
    """Scale by a power of two so that max|a_ij| is in [0.5, 1), then round."""
    m = np.abs(A).max()
    s = 0 if m == 0 else -int(np.frexp(m)[1])
    return np.asarray(chop(np.ldexp(np.asarray(A, float), s), fmt), float), s


def emulated_eigvals(A, fmt, max_sweeps=40):
    c = lambda z: chop(z, fmt)
    H = np.array(c(A), float)
    n = len(H)
    u, tiny = unit_roundoff(fmt), 2.0 ** FORMATS[fmt][1]

    def vecmat(v, M):  # v^T M, sequential summation in the target format
        s = np.zeros(M.shape[1])
        for vi, row in zip(v, M):
            s = c(s + c(vi * row))
        return s

    with np.errstate(all="ignore"):
        for k in range(n - 2):
            v = H[k + 1:, k].copy()
            m = np.abs(v).max()
            if m == 0 or np.abs(v[1:]).max() == 0:
                continue
            v = c(v / m)
            s = 0.0
            for t in v:
                s = float(c(s + float(c(t * t))))
            nv = float(c(np.sqrt(s)))
            v[0] = c(v[0] + np.copysign(nv, v[0]))
            s = 0.0
            for t in v:
                s = float(c(s + float(c(t * t))))
            beta = float(c(2.0 / s))
            w = c(beta * vecmat(v, H[k + 1:, k:]))
            H[k + 1:, k:] = c(H[k + 1:, k:] - c(np.outer(v, w)))
            w = c(beta * vecmat(v, H[:, k + 1:].T))
            H[:, k + 1:] = c(H[:, k + 1:] - c(np.outer(w, v)))
            H[k + 2:, k] = 0.0
        H = H.astype(complex)
        hi, it, total = n - 1, 0, 0
        while hi > 0:
            if not np.isfinite(H[:hi + 1, :hi + 1]).all():
                raise FloatingPointError("overflow")
            lo = hi
            while lo > 0:
                small = u * (abs(H[lo, lo]) + abs(H[lo - 1, lo - 1]))
                # entries below the smallest normal number carry no reliable digits
                if abs(H[lo, lo - 1]) <= max(small, tiny):
                    H[lo, lo - 1] = 0.0
                    break
                lo -= 1
            if lo == hi:
                hi, it = hi - 1, 0
                continue
            it += 1
            total += 1
            if total > max_sweeps * n:
                raise ArithmeticError("no convergence")
            a, b, g, d = H[hi-1, hi-1], H[hi-1, hi], H[hi, hi-1], H[hi, hi]
            if it % 10 == 0:
                mu = c(d + abs(g))  # exceptional shift
            else:
                half = c(c(a - d) / 2)
                r = c(np.sqrt(complex(c(c(half * half) + c(b * g)))))
                den = c(half + r) if abs(half + r) >= abs(half - r) else c(half - r)
                mu = d if den == 0 else c(d - c(c(b * g) / den))
            rot = []
            for i in range(lo, hi + 1):
                H[i, i] = c(H[i, i] - mu)
            for i in range(lo, hi):
                p, q = H[i, i], H[i + 1, i]
                r = float(c(np.hypot(abs(p), abs(q))))
                if r == 0:
                    rot.append((1.0 + 0j, 0j))
                    continue
                cs, sn = complex(c(p / r)), complex(c(q / r))
                rot.append((cs, sn))
                x, y = H[i, i:hi + 1].copy(), H[i + 1, i:hi + 1].copy()
                H[i, i:hi + 1] = c(c(np.conj(cs) * x) + c(np.conj(sn) * y))
                H[i + 1, i:hi + 1] = c(c(cs * y) - c(sn * x))
                H[i + 1, i] = 0.0
            for i in range(lo, hi):
                cs, sn = rot[i - lo]
                x, y = H[lo:i + 2, i].copy(), H[lo:i + 2, i + 1].copy()
                H[lo:i + 2, i] = c(c(x * cs) + c(y * sn))
                H[lo:i + 2, i + 1] = c(c(y * np.conj(cs)) - c(x * np.conj(sn)))
            for i in range(lo, hi + 1):
                H[i, i] = c(H[i, i] + mu)
    return np.diag(H).copy()
