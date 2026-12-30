"""Step 14: the introductory example (Table 1 of the paper), LAPACK GEEV, n = 20, x = 2."""
import numpy as np, pandas as pd, scipy.linalg as sl
import common as C, dfm
from metrics import distance


def main():
    args, cfg, paths, log = C.start("14_example")
    n, x, rows = 20, 2.0, []
    for r in (0.0, 0.5, 0.9):
        lam = r / (n - 1)
        A, exact = dfm.matrix(n, x, lam), dfm.sturm_eigenvalues(n, x, lam)
        for name, t in (("fp64", np.float64), ("fp32", np.float32)):
            a, b = (sl.eigvals(M.astype(t)).astype(complex) for M in (A, A.T))
            rows.append(dict(r=r, format=name, exact_smallest=exact[0], computed=a[np.argmin(a.real)],
                             nonreal=int((a.imag != 0).sum()),
                             largest_error=distance(a, exact.astype(complex))[0], gap=distance(a, b)[0]))
    df = pd.DataFrame(rows)
    C.write_csv(df, paths.tables / "example.csv")
    log.info("example:\n%s", df.to_string())


if __name__ == "__main__":
    main()
