"""Step 9: compare the error estimators. Reads only stored files.

Fixed before the hold-out data were seen:
  target       err = max_i |computed - exact| / |A|_2 for the solver applied to A
  failure      err > fail_factor * u;   alarm: estimate > alarm_factor * u
  clipping     errors and estimates to [u, 2]; a smaller error is of no practical interest
  primary set  hold-out (n > 200); the other sets are for information
  excluded     symmetric matrices, and matrices without a reference
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
import common as C
from metrics import match, errors, auc
from plotting import plt, save, MUTED, LABEL
from precision import unit_roundoff

EST = {"T": "Transpose", "perm": "Random permutation", "pcomp": "Componentwise perturbation",
       "pnorm": "Normwise perturbation", "bound": "First-order bound", "fp64": "fp64 solution"}
SETS = {"holdout": "Hold-out", "suitesparse": "SuiteSparse, n <= 200", "dfm": "DFM", "random": "Random"}
COL = {"T": "#257de0", "perm": "#f47230", "pcomp": "#00b894", "pnorm": "#f2a600",
       "bound": "#ee7fac", "fp64": "#008a17"}


def collect(man, paths, log):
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
            row = dict(id=m["id"], set=m["family"], n=m["n"], solver=solver, fmt=fmt, u=u,
                       ref_status=str(ref["status"]), sec_A=float(r["sec_A"]))
            if row["ref_status"] == "ok" and np.isfinite(r["A"]).all():
                row["err"] = errors(r["A"], ref)["err_norm"]
            nrm = float(ref["norm2"])
            for e in ("T", "perm", "pcomp", "pnorm"):
                if np.isfinite(r["A"]).all() and np.isfinite(r[e]).all():
                    v, j = match(r["A"], r[e], False)
                    row["est_" + e] = np.abs(v - r[e][j]).max() / nrm
                row["sec_" + e] = float(r["sec_" + e])
            if not np.isnan(r["bound"]).any():
                row["est_bound"] = r["bound"].max() / nrm
            row["sec_bound"] = float(r["sec_bound"])
            if fmt == "fp32":  # only possible when a higher precision is available
                g = d.with_name(f"{solver}__fp64") / f"{m['id']}.npz"
                with np.load(g) as z, np.load(C.REFS / f"{m['id']}__fp64.npz") as zr:
                    w, sec = z["A"], float(z["sec_A"])
                if np.isfinite(w).all() and np.isfinite(r["A"]).all():
                    v, j = match(r["A"], w, False)
                    row["est_fp64"] = np.abs(v - w[j]).max() / nrm
                row["sec_fp64"] = sec
            rows.append(row)
    df = pd.DataFrame(rows)
    log.info("%d rows, %d without a usable reference", len(df), (df.ref_status != "ok").sum())
    return df


def summarise(df, cfg):
    rows, rng, c = [], np.random.default_rng(cfg["seed"]), cfg["estimators"]
    for (st, s, f), g in df[df.err.notna()].groupby(["set", "solver", "fmt"]):
        u = g.u.iloc[0]
        clip = lambda v: np.clip(v, u, 2.0)
        for e in EST:
            col = "est_" + e
            if col not in g or g[col].notna().sum() < 3:
                continue
            h = g[g[col].notna()]
            err, est = clip(h.err.values), clip(h[col].values)
            bad, alarm = err > cfg["fail_factor"] * u, est > c["alarm_factor"] * u
            lr = np.log10(est / err)
            boot = [np.median(np.abs(rng.choice(lr, len(lr)))) for _ in range(c["bootstrap"])]
            both = h[h.est_T.notna()]
            a = np.abs(np.log10(clip(both[col].values) / clip(both.err.values)))
            t = np.abs(np.log10(clip(both.est_T.values) / clip(both.err.values)))
            big = h[h.n >= c["cost_n_min"]]
            rows.append(dict(set=st, solver=s, fmt=f, estimator=e, n=len(h), failures=int(bad.sum()),
                             caught=int((bad & alarm).sum()), false_alarms=int((~bad & alarm).sum()),
                             auc=auc(est, bad), spearman=spearmanr(est, err).statistic
                             if np.ptp(est) > 0 and np.ptp(err) > 0 else np.nan,
                             median_abs_log10=np.median(np.abs(lr)),
                             ci_low=np.quantile(boot, .025), ci_high=np.quantile(boot, .975),
                             median_log10=np.median(lr), under_10x=float((lr < -1).mean()),
                             over_10x=float((lr > 1).mean()),
                             p_vs_transpose=wilcoxon(a, t).pvalue if e != "T" and np.any(a != t) else np.nan,
                             extra_cost=(big["sec_" + e] / big.sec_A).median() if len(big) else np.nan))
    return pd.DataFrame(rows)


def main():
    args, cfg, paths, log = C.start("09_report")
    emit = __import__("importlib").import_module("05_make_tables").emit
    base = C.read_csv(C.MANIFEST if not args.quick else paths.raw / "manifest.csv")
    hold = C.read_csv(paths.raw / "manifest_holdout.csv")
    df = collect(pd.concat([base, hold], ignore_index=True), paths, log)
    C.write_csv(df, paths.processed / "estimators.csv")
    s = summarise(df, cfg)
    C.write_csv(s, paths.processed / "estimator_summary.csv")
    log.info("hold-out summary:\n%s", s[s.set == "holdout"].drop(columns=["set"]).round(3).to_string())

    st = df[(df.fmt == "fp64") & (df.solver == "scipy_geev")][["id", "ref_status"]]
    emit(hold.merge(st, on="id", how="left")[["group", "name", "n", "kind", "ref_status"]]
         .fillna({"ref_status": "symmetric"}).fillna("").sort_values(["group", "name"]).rename(columns={
             "group": "Group", "name": "Matrix", "kind": "Problem", "ref_status": "Reference"}),
         "holdout_matrices", "Hold-out matrices from the SuiteSparse collection.", paths, log)
    for key, lab in SETS.items():
        g = s[s.set == key]
        if g.empty:
            continue
        t = pd.DataFrame({"Solver": g.solver.map(LABEL), "Format": g.fmt, "Estimator": g.estimator.map(EST),
                          "Matrices": g.n, "Failures": g.failures, "Caught": g.caught,
                          "False alarms": g.false_alarms, "Spearman": g.spearman,
                          "Median": g.median_abs_log10, "Under": g.under_10x, "Cost": g.extra_cost})
        emit(t, f"estimators_{key}",
             rf"Error estimators, {lab.replace('<=', chr(36) + chr(92) + 'le' + chr(36))}. Median: median absolute "
             r"$\log_{10}$ ratio of estimate to error. Under: share of matrices with an estimate more than "
             r"ten times too small. Cost: extra time relative to one solve.", paths, log)

    main_s = "torch_cuda" if "torch_cuda" in set(df.solver) else "scipy_geev"
    d = df[(df.set == "holdout") & (df.solver == main_s) & df.err.notna()]
    for fmt in ("fp64", "fp32"):
        g = d[d.fmt == fmt]
        es = [e for e in EST if "est_" + e in g and g["est_" + e].notna().any()]
        if not es:
            continue
        nc = 3
        nr = -(-len(es) // nc)
        fig, axs = plt.subplots(nr, nc, figsize=(7.4, 2.5 * nr), sharex=True, sharey=True, squeeze=False)
        u = g.u.iloc[0]
        for ax, e in zip(axs.flat, es):
            ax.loglog(np.clip(g.err, u, 2), np.clip(g["est_" + e], u, 2), ls="", marker="o", ms=4.5,
                      color=COL[e], mec="white", mew=.5)
            ax.plot([u, 2], [u, 2], color=MUTED, lw=1, ls="--")
            ax.axvline(1000 * u, color=MUTED, lw=.7, ls=":")
            ax.axhline(1000 * u, color=MUTED, lw=.7, ls=":")
            ax.set_title(EST[e])
        for ax in list(axs.flat)[len(es):]:
            ax.set_visible(False)
        for ax in list(axs.flat)[max(0, len(es) - nc):len(es)]:
            ax.set_xlabel("True error")
            ax.tick_params(labelbottom=True)
        for ax in axs[:, 0]:
            ax.set_ylabel("Estimate")
        save(fig, paths.figures, f"fig8_estimators_holdout_{fmt}", log)


if __name__ == "__main__":
    main()
