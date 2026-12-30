"""Step 18: numbers added during the internal review. Reads stored files and calls LAPACK once (Table 1).

  signs       sign decisions; for the degenerate Frank matrices no case is left out any more
  factors     median factor of Table 5 without clipping, max(estimate/error, error/estimate), 0/0 = 1
  intervals   exact binomial (Clopper-Pearson) intervals, per computation and per problem
  sturm       bisection against the multiprecision reference of the same x and lambda
  fp16        entries of the scaled Frank matrices outside the range of normal numbers
  matching    why Table 1 and Table 3 show different numbers for n = 20, x = 2, r = 0.9, fp32
  excluded    every matrix that is not used, with the reason
"""
import importlib
import numpy as np, pandas as pd, scipy.linalg as sl
from scipy.stats import beta
import common as C, dfm
from metrics import match
from precision import prepare


def interval(k, n):
    return (0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1), 1.0 if k == n else beta.ppf(0.975, k + 1, n - k))


def factor(est, err):
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.maximum(est / err, err / est)
    return np.where((est == 0) & (err == 0), 1.0, np.where((est == 0) | (err == 0), np.inf, q))


def main():
    args, cfg, paths, log = C.start("18_review_checks")
    S13 = importlib.import_module("13_final_report")
    alle = C.read_csv(paths.processed / "final_estimates.csv")
    df = alle[alle.ref_status == "ok"].copy()
    df.loc[df.id.str.startswith("ss_Sandia"), "problem"] = "Sandia"  # 57 x oscil_dcop, 1 x oscil_trans: one circuit

    sg = S13.signs(df)
    C.write_csv(sg, paths.processed / "final_signs.csv")
    S13.sign_table(sg, paths, log)
    log.info("sign decisions:\n%s", sg.groupby(["set", "fmt", "estimator"])[
        ["matrices", "wrong", "wrong_not_flagged", "correct_flagged"]].sum().to_string())

    real, rows = df[df.set.isin(["holdout", "confirm"])], []
    for (st, f, s), g in real.groupby(["set", "fmt", "solver"]):
        u = g.u.iloc[0]
        for e in S13.EST:
            a = g["est_" + e]
            same = ((a > 1000 * u) == (np.clip(a, u, 2) > 1000 * u)).all()
            rows.append(dict(set=st, fmt=f, solver=s, estimator=e, factor_unclipped=np.median(factor(a, g.e_A)),
                             factor_clipped=np.median(factor(np.clip(a, u, 2), np.clip(g.e_A, u, 2))),
                             same_alarms=bool(same)))
    t = pd.DataFrame(rows)
    C.write_csv(t, paths.processed / "factors_unclipped.csv")
    log.info("clipping changes an alarm: %s\n%s", not t.same_alarms.all(), t.round(3).to_string())

    rows = []
    for name, d in (("real matrices", real), ("without Sandia", real[~real.id.str.startswith("ss_Sandia")]),
                    ("DFM", df[df.set == "dfm"])):
        bad, alarm = d.e_A > 1000 * d.u, d.est_T > 1000 * d.u
        cases = [("computations", "large errors found", int((bad & alarm).sum()), int(bad.sum())),
                 ("computations", "false alarms", int((~bad & alarm).sum()), int((~bad).sum()))]
        if name != "DFM":  # a problem counts as a success only if all of its large errors were found
            cases += [("problems", "large errors found", int((~(bad & ~alarm)[bad].groupby(d.problem[bad]).any()).sum()),
                       d.problem[bad].nunique()),
                      ("problems", "false alarms", int(alarm[~bad].groupby(d.problem[~bad]).any().sum()),
                       d.problem[~bad].nunique())]
        rows += [dict(data=name, unit=a, event=b, k=k, n=n, low=interval(k, n)[0], high=interval(k, n)[1])
                 for a, b, k, n in cases]
    t = pd.DataFrame(rows)
    C.write_csv(t, paths.processed / "intervals.csv")
    log.info("95%% Clopper-Pearson intervals, transpose:\n%s", t.round(4).to_string())

    d = C.read_csv(paths.processed / "dfm_reference_check.csv")
    est = (14 * d.n + 6) * 2.0 ** -53 / (1 - d.f)
    log.info("Sturm against reference: %d matrices, largest relative difference %.2e, largest ratio to the "
             "first-order estimate of the same matrix %.4f", len(d), d.sturm_err_rel_max.max(),
             (d.sturm_err_rel_max / est).max())
    r = C.read_csv(paths.raw / "reference_status.csv")
    r = r[r.fmt.isin(["fp64", "fp32"])].merge(d[["id", "x", "lam"]], on="id")
    low = [q.agreement * q.norm2 / (dfm.sturm_eigenvalues(q.n, q.x, q.lam)[0]
           * 2.0 ** -np.frexp(dfm.falling(q.n, q.x, q.lam).max())[1]) for q in r.itertuples()]
    log.info("DFM references: largest difference of the two precisions relative to the smallest eigenvalue %.1e", max(low))

    sub = zero = 0
    for q in d.itertuples():
        A = dfm.matrix(q.n, q.x, q.lam)
        v = np.abs(prepare(A, "fp16")[0][A != 0])
        sub, zero = sub + (v < 2.0 ** -14).any(), zero + (v == 0).any()
    log.info("fp16: %d of %d matrices have subnormal or zero entries after scaling, %d have zeros", sub, len(d), zero)

    n, x, lam = 20, 2.0, 0.9 / 19
    ex = dfm.sturm_eigenvalues(n, x, lam)
    w = sl.eigvals(dfm.matrix(n, x, lam).astype(np.float32)).astype(complex)
    v, j = match(w, ex.astype(complex), True)
    rel, k = np.abs(v - ex[j]) / ex[j], int(np.argmin(v.real))
    log.info("matching: leftmost computed value %s belongs to %.6f (relative error %.3f), the smallest exact value "
             "%.6f is paired with %s; largest relative error %.3f", v[k], ex[j[k]], rel[k], ex[0],
             v[np.flatnonzero(j == 0)[0]], rel.max())

    out = alle[alle.ref_status != "ok"][["id", "set", "n", "fmt"]].drop_duplicates().assign(
        reason="reference not accepted: two precisions differ by more than 1e-20 |A|_2")
    man = [C.read_csv(p) for p in (C.MANIFEST, paths.raw / "manifest_holdout.csv", paths.raw / "manifest_confirm.csv")
           if p.exists()]
    man = pd.concat(man, ignore_index=True)
    man = man[man.family.isin(["dfm", "random", "suitesparse", "holdout", "confirm"]) & ~man.id.isin(alle.id)]
    out = pd.concat([out, man.rename(columns={"family": "set"})[["id", "set", "n"]].assign(
        fmt="all", reason="symmetric up to rounding")], ignore_index=True)
    C.write_csv(out, paths.raw / "excluded_matrices.csv")
    log.info("excluded:\n%s", out.to_string())
    log.info("done")


if __name__ == "__main__":
    main()
