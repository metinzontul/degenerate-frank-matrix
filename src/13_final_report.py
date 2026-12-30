"""Step 13: final analysis. Reads only stored files.

Fixed before any result for the confirmation set existed:
  distance     optimal matching distance, divided by |A|_2 (Section 4 of the paper)
  primary set  confirmation set, fp64; at most three matrices per problem sequence
  failure      e_A > fail_factor * u;  alarm: estimate > alarm_factor * u;  clipping to [u, 2]
  intervals    bootstrap over problems, not over matrices
  model test   simple eigenvalues only: distance to the nearest other eigenvalue larger than
               100 times the largest error of the group; rms error above 10 u |A|_2; every
               matrix has the same weight
"""
import importlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import common as C
from metrics import distance, auc
from plotting import plt, save, MUTED, INK, LABEL
from precision import unit_roundoff

problem_of = importlib.import_module("10_diagnostics").family_of
EST = {"T": "Transpose", "perm": "Permutation", "perm3": "3 permutations", "pcomp": "Componentwise perturbation",
       "pnorm": "Normwise perturbation",
       "sce_cr1": "SCE componentwise, m=1", "sce_cr3": "SCE componentwise, m=3",
       "sce_nb1": "SCE normwise, m=1", "sce_nb3": "SCE normwise, m=3", "bound": "First-order bound"}
SETS = {"confirm": "confirmation set", "holdout": "hold-out set", "suitesparse": "SuiteSparse, small",
        "dfm": "DFM", "random": "random matrices"}


def analyse(job):
    m, solver, fmt, raw, taus = job
    f, rf = raw / "final" / f"{solver}__{fmt}" / f"{m['id']}.npz", C.REFS / f"{m['id']}__{fmt}.npz"
    if not f.exists() or not rf.exists():
        return None
    A = np.load(C.MATS / f"{m['id']}.npy")
    if np.abs(A - A.T).max() <= 1e-12 * np.abs(A).max():
        return None
    with np.load(f) as z:
        r = {k: z[k] for k in z.files}
    with np.load(rf) as z:
        ref = {k: z[k] for k in z.files}
    u = unit_roundoff(fmt)
    row = dict(id=m["id"], set=m["family"], n=m["n"], solver=solver, fmt=fmt, u=u, ref_status=str(ref["status"]),
               problem=f"{m['group']}/{problem_of(m['name'])}" if isinstance(m.get("name"), str) else m["id"])
    if row["ref_status"] != "ok" or not np.isfinite(r["A"]).all():
        return row, []
    hi, lo, nrm = ref["hi"], ref["lo"], float(ref["norm2"])

    def signed_errors(w):
        d, col = distance(w, hi, lo)
        e = np.empty(len(hi), complex)
        e[col] = (w - hi[col]) - lo[col]
        return d / nrm, e / nrm

    eA, sA = signed_errors(r["A"])
    row["e_A"], row["sec_A"] = eA, float(r["sec_A"])
    S = {}
    for k in ("T", "pcomp", "pnorm"):
        if np.isfinite(r[k]).all():
            row["e_" + k], S[k] = signed_errors(r[k])
            g, col = distance(r["A"], r[k])
            row["est_" + k] = g / nrm
            row["sec_" + k] = float(r["sec_" + k])
    P = [w for w in r["perm"] if np.isfinite(w).all()]
    SP = []
    G = []
    for w in P:
        d, s = signed_errors(w)
        SP.append(s)
        G.append(distance(r["A"], w)[0] / nrm)
    if P:
        row.update(e_perm=np.abs(SP[0]).max(), est_perm=G[0], perm_gap_median=np.median(G), perm_gap_min=min(G),
                   perm_gap_max=max(G), sec_perm=float(np.nanmedian(r["sec_perm"])), n_perm=len(P))
        if len(P) >= 3:
            row.update(est_perm3=max(G[:3]), sec_perm3=float(r["sec_perm"][:3].sum()))
    src = f.parent.with_name(f"scipy_geev__{fmt}") / f.name
    if src.exists():
        with np.load(src) as z:
            q = {k: z[k] for k in z.files}
        if "bound" in q:
            row["est_bound"] = np.nanmax(q["bound"]) / nrm if not np.isnan(q["bound"]).any() else np.inf
            row["sec_bound"] = float(q["sec_bound"])
        for k in ("sce_nb1", "sce_nb3", "sce_cr1", "sce_cr3"):
            if k in q:
                row["est_" + k] = q[k].max() / nrm if np.isfinite(q[k]).all() else np.inf
                row["sec_" + k] = float(q["sec_sce"])
        row["sec_lapack"] = float(q["sec_A"])
    # sign decisions: is max Re < 0 (for A) and is min Re > 0 (for -A)?
    for name, sg in (("A", 1), ("minusA", -1)):
        exact, comp = (sg * hi.real).max() / nrm, (sg * r["A"].real).max() / nrm
        row[f"abscissa_{name}"], row[f"abscissa_hat_{name}"] = exact, comp
    # model test on simple eigenvalues
    rows = []
    if len(SP) >= 4:
        D = np.abs(hi[:, None] - hi[None]) / nrm
        np.fill_diagonal(D, np.inf)
        E = np.array(SP)
        rms = np.sqrt((np.abs(E) ** 2).mean(0))
        big = np.abs(np.vstack([E, sA[None], S.get("T", sA)[None]])).max(0)
        ok = (D.min(1) > 100 * big) & (rms > 10 * u)
        real = np.abs(hi.imag) <= 1e-25 * nrm
        for kind, sel in (("real", ok & real), ("nonreal", ok & ~real)):
            if not sel.any():
                continue
            X = E[:, sel].real if kind == "real" else E[:, sel]
            K = len(X)
            out = dict(id=m["id"], set=m["family"], problem=row["problem"], solver=solver, fmt=fmt, kind=kind,
                       n_eigs=int(sel.sum()))
            q = np.abs(X[:, None] - X[None]) / np.maximum(np.abs(X[:, None]), 1e-300)  # K x K x eigs
            off = ~np.eye(K, dtype=bool)
            mean2 = (np.abs(X) ** 2).mean(0)
            cross = (np.abs(X.sum(0)) ** 2 - (np.abs(X) ** 2).sum(0)) / (K * (K - 1))
            out["corr_perm"] = float((cross / mean2).mean())
            for key in ("T", "pcomp"):
                if key not in S:
                    continue
                a, b = (sA[sel], S[key][sel]) if kind == "nonreal" else (sA[sel].real, S[key][sel].real)
                with np.errstate(divide="ignore", invalid="ignore"):
                    out["corr_" + key] = float(np.nanmean(2 * (a * np.conj(b)).real / (np.abs(a)**2 + np.abs(b)**2)))
                    ratio = np.abs(a - b) / np.maximum(np.abs(a), 1e-300)
                for t in taus:
                    out[f"{key}_{t}"] = float((ratio <= t).mean())
            for t in taus:
                hit = (q <= t) & off[:, :, None]
                h = hit.sum(1)  # number of misleading partners of each first solve
                out[f"m1_{t}"] = float((h / (K - 1)).mean())
                out[f"m2_{t}"] = float((h * (h - 1) / ((K - 1) * (K - 2))).mean())
                out[f"m3_{t}"] = float((h * (h - 1) * (h - 2) / ((K - 1) * (K - 2) * (K - 3))).mean())
            rows.append(out)
    return row, rows


def summary(df, c, seed):
    rows, rng = [], np.random.default_rng(seed)
    for (st, s, f), g in df[df.e_A.notna()].groupby(["set", "solver", "fmt"]):
        u = g.u.iloc[0]
        for e in EST:
            k = "est_" + e
            if k not in g or g[k].notna().sum() < 3:
                continue
            h = g[g[k].notna()]
            err, est = np.clip(h.e_A.values, u, 2), np.clip(h[k].values, u, 2)
            bad, alarm, lr = err > c["fail_factor"] * u, est > c["alarm_factor"] * u, np.log10(est / err)
            groups = [np.flatnonzero(h.problem.values == p) for p in h.problem.unique()]
            boot = []
            for _ in range(c["bootstrap"]):
                i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
                boot.append(np.median(np.abs(lr[i])))
            base = h.sec_lapack if e.startswith("sce") or e == "bound" else h.sec_A
            rows.append(dict(set=st, solver=s, fmt=f, estimator=e, matrices=len(h), problems=len(groups),
                             failures=int(bad.sum()), caught=int((bad & alarm).sum()),
                             false_alarms=int((alarm & ~bad).sum()), auc=auc(est, bad),
                             spearman=spearmanr(est, err).statistic if np.ptp(est) and np.ptp(err) else np.nan,
                             median_factor=10 ** np.median(np.abs(lr)), factor_low=10 ** np.quantile(boot, .025),
                             factor_high=10 ** np.quantile(boot, .975), max_under=10 ** max(0, -lr.min()),
                             max_over=10 ** max(0, lr.max()), extra_cost=(h["sec_" + e] / base).median()))
    return pd.DataFrame(rows)


def signs(df):
    """Sign decisions with and without the rule 'undecided if |value| <= gap'."""
    rows = []
    d = df[df.e_A.notna() & df.est_T.notna()]
    for (st, s, f), g in d.groupby(["set", "solver", "fmt"]):
        for name in ("A", "minusA"):
            ex, co = g["abscissa_" + name], g["abscissa_hat_" + name]
            # An exact zero has no correct sign. The eigenvalues of a DFM are positive, however small.
            clear = (ex.abs() > 1e-20) | (st == "dfm")
            wrong = clear & (np.sign(ex) != np.sign(co))
            for e in ("T", "perm"):
                und = co.abs() <= g["est_" + e]
                rows.append(dict(set=st, solver=s, fmt=f, decision=name, estimator=e, matrices=int(clear.sum()),
                                 wrong=int(wrong.sum()), wrong_not_flagged=int((wrong & ~und).sum()),
                                 correct_flagged=int((clear & ~wrong & und).sum())))
    return pd.DataFrame(rows)


def sign_table(sg, paths, log):
    """Table final_signs; also called by step 18."""
    emit = importlib.import_module("05_make_tables").emit
    g = sg.groupby(["set", "fmt", "estimator"], as_index=False)[
        ["matrices", "wrong", "wrong_not_flagged", "correct_flagged"]].sum()
    g["set"], g["estimator"] = g.set.map(SETS), g.estimator.map(EST)
    emit(g.rename(columns={"set": "Set", "fmt": "Format", "estimator": "Estimator", "matrices": "Decisions",
                           "wrong": "Wrong", "wrong_not_flagged": "Wrong, not flagged",
                           "correct_flagged": "Correct, flagged"}), "final_signs",
         r"Sign of the spectral abscissa of $A$ and $-A$, all solvers together. A decision is flagged if the "
         r"computed abscissa is not larger than the estimated error.", paths, log)


def main():
    args, cfg, paths, log = C.start("13_final_report")
    emit = importlib.import_module("05_make_tables").emit
    c = cfg["final"]
    base = C.read_csv(C.MANIFEST if not args.quick else paths.raw / "manifest.csv")
    man = pd.concat([base[base.family.isin(["dfm", "random", "suitesparse"])],
                     C.read_csv(paths.raw / "manifest_holdout.csv"),
                     C.read_csv(paths.raw / "manifest_confirm.csv")], ignore_index=True)
    jobs = [(m, *d.name.rsplit("__", 1), paths.raw, c["taus"]) for d in sorted((paths.raw / "final").iterdir())
            for m in man.to_dict("records")]
    with ProcessPoolExecutor(args.workers) as ex:
        res = [r for r in ex.map(analyse, jobs, chunksize=4) if r]
    df, mt = pd.DataFrame([r[0] for r in res]), pd.DataFrame([x for r in res for x in r[1]])
    C.write_csv(df, paths.processed / "final_estimates.csv")
    C.write_csv(mt, paths.processed / "final_model_test.csv")
    log.info("unresolved references:\n%s", df[df.ref_status != "ok"].groupby(["set", "fmt"]).id.nunique().to_string())
    # Theorem 4.1: |e_A - e_T| <= gap <= e_A + e_T up to rounding in the evaluation
    x = df[df.e_A.notna() & df.est_T.notna()]
    slack = 8 * 2.0 ** -53
    log.info("Theorem 4.1 violated in %d of %d cases", int(((x.est_T > (x.e_A + x.e_T) * (1 + 1e-9) + slack) |
             (x.est_T < (x.e_A - x.e_T).abs() * (1 - 1e-9) - slack)).sum()), len(x))
    s = summary(df, c, cfg["seed"])
    C.write_csv(s, paths.processed / "final_summary.csv")
    log.info("summary, real matrices:\n%s", s[s.set.isin(["confirm", "holdout"])].round(3).to_string())
    sg = signs(df)
    C.write_csv(sg, paths.processed / "final_signs.csv")
    log.info("sign decisions:\n%s", sg.groupby(["set", "fmt", "estimator"])[
        ["matrices", "wrong", "wrong_not_flagged", "correct_flagged"]].sum().to_string())

    for key, lab in SETS.items():
        g = s[s.set == key]
        if g.empty:
            continue
        emit(pd.DataFrame({"Solver": g.solver.map(LABEL), "Format": g.fmt, "Estimator": g.estimator.map(EST),
                           "Matrices": g.matrices, "Problems": g.problems, "Failures": g.failures,
                           "Caught": g.caught, "False alarms": g.false_alarms, "Spearman": g.spearman,
                           "Factor": g.median_factor, "Max under": g.max_under, "Cost": g.extra_cost}),
             f"final_{key}", rf"Error estimators on the {lab}. Factor: median factor between estimate and error. "
             r"Max under: largest factor by which the error is underestimated. Cost: extra time in units of one solve.",
             paths, log)
    sign_table(sg, paths, log)

    if len(mt):
        T = c["taus"]
        mt["corr_T"], mt["corr_pcomp"] = mt.get("corr_T"), mt.get("corr_pcomp")
        a = []
        for (kind, f), g in mt.groupby(["kind", "fmt"]):
            mm = g.groupby(["id", "solver"]).mean(numeric_only=True)
            for lab, pre in (("One permutation", "m1"), ("Two permutations", "m2"), ("Three permutations", "m3"),
                             ("Transpose", "T"), ("Componentwise perturbation", "pcomp")):
                cor = {"m1": "corr_perm", "T": "corr_T", "pcomp": "corr_pcomp"}.get(pre)
                a.append({"Eigenvalues": kind, "Format": f, "Second solve": lab, "Matrices": g.id.nunique(),
                          "Correlation": mm[cor].median() if cor else np.nan,
                          **{f"$\\tau={t}$": mm[f"{pre}_{t}"].mean() for t in T}})
        for kind in ("real", "nonreal"):
            a.append({"Eigenvalues": kind, "Format": "", "Second solve": "Model, one solve", "Matrices": np.nan,
                      "Correlation": 0.0, **{f"$\\tau={t}$": model(t, kind) for t in T}})
        tab = pd.DataFrame(a)
        C.write_csv(tab, paths.processed / "final_model_summary.csv")
        log.info("model test:\n%s", tab.round(4).to_string())
        emit(tab, "final_model", r"Relative frequency of $|\zeta_1-\zeta_2|\leq\tau|\zeta_1|$ for simple eigenvalues.",
             paths, log)
        fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
        tt = np.geomspace(min(T), max(T), 60)
        for ax, kind in zip(axs, ("real", "nonreal")):
            g = mt[(mt.kind == kind) & (mt.fmt == "fp64")].groupby(["id", "solver"]).mean(numeric_only=True)
            for pre, col, mk, lab in (("m1", "#f47230", "o", "1 permutation"), ("m2", "#257de0", "s", "2 permutations"),
                                      ("T", "#00b894", "^", "Transpose"), ("pcomp", "#ee7fac", "D", "Perturbation")):
                if len(g):
                    y = np.array([g[f"{pre}_{t}"].mean() for t in T])
                    ax.loglog(T, np.where(y > 0, y, np.nan), color=col, marker=mk, ms=4, label=lab)
            ax.loglog(tt, [model(t, kind) for t in tt], color=INK, ls="--", lw=1, label="Model, 1 solve")
            ax.set(title=f"{kind} eigenvalues, fp64", xlabel=r"$\tau$")
            ax.set_xticks(T, [f"{t:g}" for t in T])
            ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
        axs[0].set_ylabel("Relative frequency")
        axs[1].legend(loc="center left", bbox_to_anchor=(1, .5))
        save(fig, paths.figures, "fig9_model_test", log)

    d = df[(df.set == "confirm") & (df.fmt == "fp64") & df.e_A.notna()]
    ms = "torch_cuda" if "torch_cuda" in set(d.solver) else "scipy_geev"
    d = d[d.solver == ms]
    es = [e for e in ("T", "perm", "pcomp", "sce_cr3", "sce_nb3", "bound") if "est_" + e in d]
    if len(d):
        u = d.u.iloc[0]
        fig, axs = plt.subplots(2, 3, figsize=(7.4, 5), sharex=True, sharey=True)
        for ax, e, col in zip(axs.flat, es, ("#257de0", "#f47230", "#00b894", "#f2a600", "#008a17", "#ee7fac")):
            ax.loglog(np.clip(d.e_A, u, 2), np.clip(d["est_" + e], u, 2), ls="", marker="o", ms=4.5, color=col,
                      mec="white", mew=.5)
            ax.plot([u, 2], [u, 2], color=MUTED, lw=1, ls="--")
            ax.axvline(1000 * u, color=MUTED, lw=.7, ls=":")
            ax.axhline(1000 * u, color=MUTED, lw=.7, ls=":")
            ax.set_title(EST[e])
        for ax in axs[1]:
            ax.set_xlabel(r"Error $e_A/\|A\|_2$")
        for ax in axs[:, 0]:
            ax.set_ylabel("Estimate")
        save(fig, paths.figures, "fig10_confirmation", log)


def model(t, kind):
    """Theorem 4.3 with s = 1 and independent errors; (b) in its exact form."""
    if kind == "real":
        return (np.arctan(1 + t) - np.arctan(1 - t)) / np.pi
    x = np.linspace(0, t, 400)  # P(|1 - w| <= t) by integration in polar coordinates about 1
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    r2 = 1 + 2 * x[:, None] * np.cos(th) + x[:, None] ** 2
    ring = (1 / (np.pi * (1 + r2) ** 2)).mean(1) * 2 * np.pi * x
    return float(((ring[1:] + ring[:-1]) / 2 * np.diff(x)).sum())


if __name__ == "__main__":
    main()
