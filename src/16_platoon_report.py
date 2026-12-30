"""Step 16: stability decisions for the platoon. Reads only the files of step 15.

Exact answer: every matrix is stable. A decision is wrong if the computed spectral abscissa is not negative.
It is flagged if the abscissa is not larger in modulus than the estimated error (rule of Section 5.5).
"""
import numpy as np, pandas as pd
import common as C
from metrics import distance
from plotting import plt, save, INK, MUTED

SOLVERS = ("scipy_geev", "torch_cuda")
NAME = {"scipy_geev": "LAPACK", "torch_cuda": "GPU"}


def main():
    args, cfg, paths, log = C.start("16_platoon_report")
    rows = []
    for f in sorted((paths.raw / "platoon").glob("*.npz")):
        with np.load(f) as z:
            ex, nrm, u = z["exact"], float(z["norm2"]), float(z["u"])
            for s in SOLVERS:
                if f"{s}__A" not in z:
                    continue
                a, t, q = z[f"{s}__A"], z[f"{s}__T"], z[f"{s}__perm"][0]
                r = dict(law=str(z["law"]), eps=float(z["eps"]), N=int(z["N"]), fmt=str(z["fmt"]), solver=s, u=u, norm2=nrm,
                         abscissa_exact=ex.real.max(), abscissa_A=a.real.max(), abscissa_T=t.real.max(),
                         e_A=distance(a, ex)[0], e_T=distance(t, ex)[0], est_T=distance(a, t)[0],
                         est_perm=distance(a, q)[0], est_bound=z["bound"].max())
                r["wrong"] = not r["abscissa_A"] < 0
                r["wrong_T"] = not r["abscissa_T"] < 0
                r["large"] = r["e_A"] > 1000 * u * nrm
                for e in ("T", "perm", "bound"):
                    r["alarm_" + e] = r["est_" + e] > 1000 * u * nrm
                    r["flag_" + e] = abs(r["abscissa_A"]) <= r["est_" + e]
                rows.append(r)
    df = pd.DataFrame(rows).sort_values(["solver", "fmt", "law", "eps", "N"], ignore_index=True)
    C.write_csv(df, paths.processed / "platoon.csv")
    g = df.groupby(["fmt", "solver", "eps"], sort=True)
    tab = g.apply(lambda d: pd.Series({
        "Computations": len(d), "Large errors": d.large.sum(), "Wrong decisions": d.wrong.sum(),
        "Flagged by transpose": (d.wrong & d.flag_T).sum(), "Flagged by permutation": (d.wrong & d.flag_perm).sum(),
        "Smallest wrong N": d.N[d.wrong].min() if d.wrong.any() else np.nan,
        "Correct decisions flagged (T)": (~d.wrong & d.flag_T).sum(),
        "Correct decisions flagged (perm)": (~d.wrong & d.flag_perm).sum(),
        "Correct decisions flagged (bound)": (~d.wrong & d.flag_bound).sum(),
        "Large errors found by T": (d.large & d.alarm_T).sum(), "False alarms of T": (~d.large & d.alarm_T).sum()}),
        include_groups=False).reset_index()
    C.write_csv(tab, paths.tables / "platoon.csv")
    log.info("platoon:\n%s", tab.to_string())
    figure(df, paths, log)


def figure(df, paths, log):
    with np.load(paths.raw / "platoon" / "RPRV_e0.5_N100__fp64.npz") as z:
        ex, a, t = z["exact"], z["scipy_geev__A"], z["scipy_geev__T"]
    fig, (p, q) = plt.subplots(1, 2, figsize=(6.6, 2.7), width_ratios=[1.15, 1])
    p.axvline(0, color=INK, lw=0.8)
    p.plot(a.real, a.imag, "o", ms=3.2, mfc="none", mew=0.8, color="#f47230", label="computed from $A$")
    p.plot(t.real, t.imag, "x", ms=3.6, mew=0.8, color="#257de0", label="computed from $A^T$")
    p.plot(ex.real, ex.imag, ".", ms=2.6, color=INK, label="exact")
    p.set(xlabel="Real part", ylabel="Imaginary part", title="Eigenvalues, 100 vehicles, fp64")
    p.legend(loc="center left", handletextpad=0.2, bbox_to_anchor=(0.12, 0.5))
    d = df[(df.law == "RPRV") & (df.eps == 0.5) & (df.fmt == "fp64") & (df.solver == "scipy_geev")]
    q.semilogy(d.N, d.e_A, "o-", color="#f47230", label="error for $A$")
    q.semilogy(d.N, d.est_T, "x--", color="#257de0", label="gap between $A$ and $A^T$")
    q.semilogy(d.N, -d.abscissa_exact, "-", color=INK, lw=1, label="distance of the exact\nspectrum from the axis")
    q.set(xlabel="Number of vehicles $N$", title="Error and estimate, fp64")
    q.legend(loc="lower right")
    save(fig, paths.figures, "fig11_platoon", log)


if __name__ == "__main__":
    main()
