"""Step 10: why does one extra solve reveal the error? Reads only stored files.

Two solves with computed eigenvalues a_i and b_i of the same exact d_i satisfy
|a_i - b_i| = |(a_i - d_i) - (b_i - d_i)|, so the estimate is good when the two errors are not
nearly equal. This step measures, for each matrix, the error of every variant, the error of
both solves at the worst eigenvalue, and the ratio
    rho = |(a_i - d_i) - (b_i - d_i)| / |a_i - d_i|   (rho << 1: common error, not detected).
Problems of one numbered sequence are also reported as a single problem.
"""
import re
import numpy as np, pandas as pd
import common as C
from metrics import match, errors
from precision import unit_roundoff


def family_of(name):
    """Name without its trailing number: oscil_dcop_24 -> oscil_dcop, west0132 -> west."""
    return re.sub(r"[_-]?\d+[a-z]?$", "", str(name)) or str(name)


def main():
    args, cfg, paths, log = C.start("10_diagnostics")
    base = C.read_csv(C.MANIFEST if not args.quick else paths.raw / "manifest.csv")
    man = pd.concat([base, C.read_csv(paths.raw / "manifest_holdout.csv")], ignore_index=True)
    rows = []
    for d in sorted((paths.raw / "estimators").iterdir()):
        solver, fmt = d.name.rsplit("__", 1)
        u = unit_roundoff(fmt)
        for m in man.to_dict("records"):
            f, rf = d / f"{m['id']}.npz", C.REFS / f"{m['id']}__{fmt}.npz"
            if not f.exists() or not rf.exists():
                continue
            A = np.load(C.MATS / f"{m['id']}.npy")
            if np.abs(A - A.T).max() <= 1e-12 * np.abs(A).max():
                continue
            with np.load(f) as z:
                r = {k: z[k] for k in z.files}
            with np.load(rf) as z:
                ref = {k: z[k] for k in z.files}
            if str(ref["status"]) != "ok" or not np.isfinite(r["A"]).all():
                continue
            hi, lo, nrm = ref["hi"], ref["lo"], float(ref["norm2"])
            fam = f"{m['group']}/{family_of(m['name'])}" if isinstance(m.get("name"), str) else m["family"]
            w = np.abs(A)
            half = len(A) // 2
            row = dict(id=m["id"], set=m["family"], problem=fam, n=m["n"], solver=solver, fmt=fmt, u=u,
                       err_A=errors(r["A"], ref)["err_norm"],
                       # share of |A| in the trailing half: grading of the matrix
                       trailing_weight=w[half:, half:].sum() / w.sum())
            v, j = match(r["A"], hi, False)
            ea = np.empty(len(hi), complex)
            ea[j] = (v - hi[j]) - lo[j]
            worst = int(np.abs(ea).argmax())
            row["n_over_half_worst"] = int((np.abs(ea) > 0.5 * np.abs(ea).max()).sum())
            for e in ("T", "perm", "pcomp", "pnorm"):
                if not np.isfinite(r[e]).all():
                    continue
                v, j = match(r[e], hi, False)
                eb = np.empty(len(hi), complex)
                eb[j] = (v - hi[j]) - lo[j]
                row["err_" + e] = np.abs(eb).max() / nrm
                row["at_worst_" + e] = np.abs(eb[worst]) / nrm
                row["rho_" + e] = np.abs(ea[worst] - eb[worst]) / max(np.abs(ea[worst]), 1e-300)
            rows.append(row)
    df = pd.DataFrame(rows)
    C.write_csv(df, paths.processed / "diagnostics.csv")
    out = []
    for (st, s, f), g in df[df.err_A > df.u].groupby(["set", "solver", "fmt"]):
        for e in ("T", "perm", "pcomp"):
            x = g[g["err_" + e].notna()]
            out.append(dict(set=st, solver=s, fmt=f, variant=e, matrices=len(x), problems=x.problem.nunique(),
                            median_err_ratio=(x["err_" + e] / x.err_A).median(),
                            share_A_worse=(x.err_A > x["err_" + e]).mean(),
                            rho_min=x["rho_" + e].min(), rho_q05=x["rho_" + e].quantile(.05),
                            rho_median=x["rho_" + e].median(), rho_max=x["rho_" + e].max()))
    s = pd.DataFrame(out)
    C.write_csv(s, paths.processed / "diagnostics_summary.csv")
    log.info("summary:\n%s", s.round(3).to_string())
    g = df[df.set.isin(["holdout", "suitesparse"]) & (df.fmt == "fp64")]
    log.info("error of A relative to the error of each variant, by problem (fp64):\n%s",
             g.assign(T=g.err_A / g.err_T, perm=g.err_A / g.err_perm, pcomp=g.err_A / g.err_pcomp)
             .groupby(["problem", "solver"])[["T", "perm", "pcomp", "trailing_weight"]].median().round(2).to_string())


if __name__ == "__main__":
    main()
