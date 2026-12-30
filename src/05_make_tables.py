"""Step 5: tables (.tex and .csv) from results/ only."""
import json
import numpy as np, pandas as pd
import common as C
from plotting import LABEL

FMTS = ["fp64", "fp32", "bf16", "fp16"]


def tex(v):
    if isinstance(v, str):
        for a in "&%_#":
            v = v.replace(a, "\\" + a)
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, (int, np.integer)) or (float(v).is_integer() and abs(v) < 1e5):
        return str(int(v))
    if np.isinf(v):
        return r"$\infty$"
    if 1e-2 <= abs(v) < 1e3:
        return f"{v:.3g}"
    m, e = f"{v:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def emit(df, name, caption, paths, log):
    if df is None or df.empty:
        log.warning("table %s skipped: no data", name)
        return
    df.to_csv(paths.tables / f"{name}.csv", index=False, encoding="utf-8")
    num = [pd.api.types.is_numeric_dtype(t) for t in df.dtypes]
    lines = [r"\begin{table}[ht]", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{tab:{name}}}", r"\footnotesize",
             r"\begin{tabular}{" + "".join("r" if k else "l" for k in num) + "}", r"\hline",
             " & ".join(tex(str(c)) if "$" not in str(c) else str(c) for c in df.columns) + r" \\",
             r"\hline"]
    lines += [" & ".join(tex(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    (paths.tables / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    log.info("table %s (%d rows)", name, len(df))


def main():
    args, cfg, paths, log = C.start("05_tables")
    P = paths.processed
    df = C.read_csv(P / "accuracy.csv")
    df["Solver"] = df.backend.map(LABEL)
    df["fmt"] = pd.Categorical(df.fmt, FMTS)
    dfm = df[df.family == "dfm"]

    env = json.loads((paths.raw / "environment.json").read_text(encoding="utf-8"))
    keys = ["platform", "processor", "gpu", "python", "numpy", "scipy", "torch", "torch_cuda",
            "torch_magma", "torch_linalg_preference", "cupy", "cupy_cuda_runtime", "jax"]
    emit(pd.DataFrame([(k, str(env[k])) for k in keys if k in env], columns=["Item", "Value"]),
         "environment", "Hardware and software used in the experiments.", paths, log)

    # one representative size: the largest n <= 20 at x = 2
    x = 2.0
    n = max(k for k in dfm.n.unique() if k <= 20)
    g = dfm[(dfm.x == x) & (dfm.n == n)]
    t = g.pivot_table(index=["Solver", "fmt"], columns="f", values="err_rel_max", observed=True)
    lost = g[g.status != "ok"]
    t = t.astype(object)
    for s_, f_, r_ in zip(lost.Solver, lost.fmt, lost.f):
        if (s_, f_) in t.index and r_ in t.columns:
            t.loc[(s_, f_), r_] = "n.c."
    t = t[[c for c in t.columns if c in (0, .3, .5, .7, .9, .95)]].reset_index()
    t.columns = [c if isinstance(c, str) else f"$r={c:g}$" for c in t.columns]
    emit(t.rename(columns={"fmt": "Format"}), "dfm_error",
         rf"Largest relative eigenvalue error for $F_{{{n}}}(2,\lambda)$, $\lambda=r(x-1)/(n-1)$; n.c.: no convergence.", paths, log)

    def first_failure(h):
        h = h.sort_values("f")
        b = h[(h.err_rel_max > 0.1) | (h.status != "ok")]
        return b.f.min() if len(b) else np.nan
    t = (dfm[dfm.x == x].groupby(["Solver", "fmt", "n"], observed=True)[["f", "err_rel_max", "status"]]
         .apply(first_failure).unstack("n").reset_index())
    t.columns = [c if isinstance(c, str) else f"$n={c}$" for c in t.columns]
    emit(t.rename(columns={"fmt": "Format"}), "dfm_first_failure",
         r"Smallest tested $r=\lambda(n-1)/(x-1)$ at which some eigenvalue of $F_n(2,\lambda)$ has "
         r"a relative error above $10\%$ (-- : no such $r$).", paths, log)

    real = df[df.family == "suitesparse"]
    rs = C.read_csv(paths.raw / "reference_status.csv")
    if len(real):
        man = C.read_csv(C.MANIFEST if not args.quick else paths.raw / "manifest.csv")
        m = man[man.family == "suitesparse"].merge(
            rs[rs.fmt == "fp64"][["id", "status", "kappa_max"]], on="id")
        emit(m[["group", "name", "n", "kind", "kappa_max", "status"]].rename(columns={
            "group": "Group", "name": "Matrix", "kind": "Problem",
            "kappa_max": r"$\max_i\kappa_i$", "status": "Reference"}).sort_values(["Group", "Matrix"]),
            "real_matrices", "Real nonsymmetric matrices from the SuiteSparse collection.", paths, log)
        rows = []
        real = real.assign(cls=np.where(np.isfinite(real.kappa_max), "simple", "multiple"))
        for (c_, s, f), h in real.groupby(["cls", "Solver", "fmt"], observed=True, sort=True):
            e = h.err_norm / h.u
            rows.append({"Spectrum": c_, "Solver": s, "Format": f, "Matrices": len(h),
                         "No reference": int((h.ref_status != "ok").sum()),
                         "No result": int((h.status != "ok").sum()),
                         "Median $e/u$": e.median(), "90\\% $e/u$": e.quantile(.9),
                         "Max $e/u$": e.max(),
                         "Fails": int((e > cfg["fail_factor"]).sum())})
        rows.sort(key=lambda r: r["Spectrum"] != "simple")
        emit(pd.DataFrame(rows), "real_error",
             r"Error on the real matrices, $e=\max_i|\hat\delta_i-\delta_i|/\|A\|_2$ in units of the "
             rf"roundoff $u$. Fails: $e>{cfg['fail_factor']:g}u$. "
             r"Multiple: some eigenvalue has no finite condition number.", paths, log)
        c = C.read_csv(P / "calibration.csv").dropna(subset=["median_abs_log10"])
        c["Solver"] = c.backend.map(LABEL)
        c["rule"] = c.rule.map({"dfm": "DFM", "random": "Random", "bound": r"kappa u bound", "constant": "constant u"})
        emit(c[["Solver", "fmt", "rule", "slope", "n_real", "median_abs_log10", "p90_abs_log10"]].rename(
            columns={"fmt": "Format", "rule": "Rule", "slope": "Slope", "n_real": "Matrices",
                     "median_abs_log10": "Median", "p90_abs_log10": "90\\%"}), "calibration",
             r"Prediction of the error on real matrices from $\max_i\kappa_i$: absolute $\log_{10}$ "
             r"ratio of predicted to observed error (smaller is better).", paths, log)
    else:
        log.warning("No real matrix in the results: real-data tables are skipped")

    t = C.read_csv(P / "transpose_test.csv")
    t = t[t.family.isin(["dfm", "suitesparse", "random"])].copy()
    t["Solver"] = t.backend.map(LABEL)
    emit(t[["Solver", "fmt", "family", "n", "n_failed", "auc", "spearman"]].rename(columns={
        "fmt": "Format", "family": "Family", "n": "Matrices", "n_failed": "Fails",
        "auc": "AUC", "spearman": "Spearman"}), "transpose_test",
        r"Transpose test: the distance between the computed spectra of $A$ and $A^T$ as an "
        r"indicator of the true error (AUC undefined without both outcomes).", paths, log)

    t = C.read_csv(P / "backend_agreement.csv")
    t["backend_1"], t["backend_2"] = t.backend_1.map(LABEL), t.backend_2.map(LABEL)
    emit(t.rename(columns={"backend_1": "Solver 1", "backend_2": "Solver 2", "fmt": "Format",
                           "matrices": "Matrices", "identical": "Identical"}), "backend_agreement",
         "Number of matrices for which two solvers return bitwise identical eigenvalues.", paths, log)

    s = C.read_csv(P / "dfm_reference_check.csv")
    emit(s.groupby("n").agg(Matrices=("id", "size"), kappa=("kappa_max", "max"),
                            err=("sturm_err_rel_max", "max")).reset_index().rename(
        columns={"n": "$n$", "kappa": r"Max $\kappa_i$", "err": "Max relative error"}), "sturm_accuracy",
        "Accuracy of the Sturm bisection in double precision against multiprecision references "
         r"for the exact parameters $(x,\lambda)$.", paths, log)

    t = C.read_csv(paths.raw / "timing.csv").groupby(["backend", "fmt", "n"]).seconds.median().mul(1e3)
    t = t.unstack("n").reset_index()
    t["backend"] = t.backend.map(LABEL)
    t.columns = [c if isinstance(c, str) else f"$n={c}$" for c in t.columns]
    emit(t.rename(columns={"backend": "Solver", "fmt": "Format"}), "timing",
         "Median time in milliseconds for all eigenvalues, including data transfer.", paths, log)
    c = C.read_csv(paths.raw / "conjecture.csv")
    emit(pd.DataFrame([{"Samples": len(c), "Violations": int((c.min_relative_decrease < -1e-13).sum()),
                        "Smallest relative decrease": c.min_relative_decrease.min()}]), "conjecture",
         r"Numerical test of the conjecture that all eigenvalues decrease with $\lambda$.", paths, log)


if __name__ == "__main__":
    main()
