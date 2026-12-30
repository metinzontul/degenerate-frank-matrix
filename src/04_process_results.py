"""Step 4: turn the stored eigenvalues into error tables. No solver is run here."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import common as C
from metrics import match, errors, auc
from precision import unit_roundoff


def fit(k, e, u):
    """log10(err/u) = a + b log10(kappa), least squares where kappa*u < 0.1.

    Beyond that the error is saturated near its maximum and carries no slope.
    """
    use = k * u < 0.1
    k, e = k[use], e[use]
    if len(k) < 3 or np.ptp(np.log10(k)) < 0.5:
        return None
    b, a = np.polyfit(np.log10(k), np.log10(e), 1)
    return a, b


def main():
    args, cfg, paths, log = C.start("04_process")
    man = C.read_csv(C.MANIFEST if not args.quick else paths.raw / "manifest.csv")
    rows, theory = [], []
    for m in man.to_dict("records"):
        refs = {}
        for fmt in cfg["formats"]:
            with np.load(C.REFS / f"{m['id']}__{fmt}.npz") as z:
                refs[fmt] = {k: z[k] for k in z.files}
        A = np.load(C.MATS / f"{m['id']}.npy")
        symmetric = np.abs(A - A.T).max() <= 1e-12 * np.abs(A).max()
        kap = refs["fp64"].get("kappa")
        kmax = float(np.max(kap)) if kap is not None else np.nan
        for d in sorted(paths.eigs.iterdir()):
            backend, fmt = d.name.rsplit("__", 1)
            f = d / f"{m['id']}.npz"
            if fmt not in refs or not f.exists():
                continue
            with np.load(f) as z:
                r = {k: z[k] for k in z.files}
            row = dict(id=m["id"], family=m["family"], n=m["n"], x=m.get("x"), f=m.get("f"),
                       backend=backend, fmt=fmt, u=unit_roundoff(fmt), kappa_max=kmax,
                       ref_status=str(refs[fmt]["status"]), status=str(r["A_status"]),
                       status_T=str(r["T_status"]), seconds=float(r["A_sec"]))
            if row["ref_status"] == "ok" and row["status"] == "ok":
                row.update(errors(r["A"], refs[fmt]))
                if backend == "emulated_qr":  # complex arithmetic: imaginary dust is normal
                    row["n_nonreal"] = np.nan
            # For a symmetric matrix A = A^T and the test is void.
            if not symmetric and row["status"] == "ok" and row["status_T"] == "ok":
                v, j = match(r["A"], r["T"], False)
                row["transpose_gap"] = np.abs(v - r["T"][j]).max() / float(refs[fmt]["norm2"])
                if row["ref_status"] == "ok":
                    row["err_norm_T"] = errors(r["T"], refs[fmt])["err_norm"]
            rows.append(row)
        s = paths.raw / "sturm_eigenvalues" / f"{m['id']}.npy"
        ex = C.REFS / f"{m['id']}__exact.npz"
        if m["family"] == "dfm" and s.exists() and ex.exists():
            with np.load(ex) as z:
                r = {k: z[k] for k in z.files}
            if str(r["status"]) != "ok":
                log.warning("no exact reference for %s", m["id"])
                continue
            w = np.sort(np.load(s))
            o = np.argsort(r["hi"].real)
            e = np.abs((w - r["hi"].real[o]) - r["lo"].real[o]) / np.abs(r["hi"][o])
            theory.append(dict(id=m["id"], n=m["n"], x=m["x"], lam=m["lam"], f=m["f"],
                               kappa_max=kmax, sturm_err_rel_max=e.max(),
                               max_imag_ref=np.abs(r["hi"].imag).max(), min_real_ref=r["hi"].real.min()))
    df = pd.DataFrame(rows)
    C.write_csv(df, paths.processed / "accuracy.csv")
    C.write_csv(pd.DataFrame(theory), paths.processed / "dfm_reference_check.csv")
    log.info("%d rows; references not usable: %d; solver failures: %d", len(df),
             (df.ref_status != "ok").sum(), (df.status != "ok").sum())

    # Does a family calibrated on (kappa, error) predict the errors on real matrices?
    good = df[df.err_norm.notna() & np.isfinite(df.kappa_max)].copy()
    good["y"] = np.maximum(good.err_norm / good.u, 1e-3)
    calib, pred = [], []
    for (b, fmt), g in good.groupby(["backend", "fmt"]):
        real = g[g.family == "suitesparse"]
        rules = {fam: fit(h.kappa_max.values, h.y.values, unit_roundoff(fmt)) for fam, h in g.groupby("family")
                 if fam in ("dfm", "random")}
        rules["bound"] = (0.0, 1.0)      # err = kappa * u
        rules["constant"] = (0.0, 0.0)   # err = u, i.e. kappa carries no information
        for rule, ab in rules.items():
            if ab is None:
                continue
            row = dict(backend=b, fmt=fmt, rule=rule, intercept=ab[0], slope=ab[1], n_real=len(real))
            if len(real):
                lg = ab[0] + ab[1] * np.log10(real.kappa_max.values)
                r = lg - np.log10(real.y.values)
                row.update(median_abs_log10=np.median(np.abs(r)), p90_abs_log10=np.quantile(np.abs(r), .9),
                           spearman_kappa_error=spearmanr(real.kappa_max, real.y).statistic
                           if len(real) > 2 else np.nan)
                pred += [dict(id=i, backend=b, fmt=fmt, rule=rule, predicted=10 ** p * u, actual=e)
                         for i, p, u, e in zip(real.id, lg, real.u, real.err_norm)]
            calib.append(row)
    C.write_csv(pd.DataFrame(calib), paths.processed / "calibration.csv")
    C.write_csv(pd.DataFrame(pred, columns=["id", "backend", "fmt", "rule", "predicted", "actual"]),
                paths.processed / "predictions.csv")

    # Libraries can call the same routine underneath: compare their raw output bit by bit.
    rows = []
    dirs = sorted(d.name for d in paths.eigs.iterdir())
    for i, a in enumerate(dirs):
        for b in dirs[i + 1:]:
            (na, fa), (nb, fb) = a.rsplit("__", 1), b.rsplit("__", 1)
            if fa != fb:
                continue
            same = total = 0
            for mid in man.id:
                pa, pb = paths.eigs / a / f"{mid}.npz", paths.eigs / b / f"{mid}.npz"
                if pa.exists() and pb.exists():
                    with np.load(pa) as x, np.load(pb) as y:
                        total += 1
                        same += np.array_equal(x["A"], y["A"], equal_nan=True)
            rows.append(dict(backend_1=na, backend_2=nb, fmt=fa, matrices=total, identical=same))
    C.write_csv(pd.DataFrame(rows), paths.processed / "backend_agreement.csv")
    for r in rows:
        if r["matrices"] and r["identical"] == r["matrices"]:
            log.warning("%(backend_1)s and %(backend_2)s give bitwise identical %(fmt)s results: "
                        "they are one solver, not two independent ones", r)

    # Oracle-free check: the gap between eig(A) and eig(A^T).
    rows = []
    for (b, fmt, fam), g in df[df.transpose_gap.notna() & df.err_norm.notna()].groupby(
            ["backend", "fmt", "family"]):
        worst = g[["err_norm", "err_norm_T"]].max(axis=1)
        bad = (worst > cfg["fail_factor"] * g.u).values
        rows.append(dict(backend=b, fmt=fmt, family=fam, n=len(g), n_failed=int(bad.sum()),
                         auc=auc(g.transpose_gap.values, bad),
                         spearman=spearmanr(g.transpose_gap, worst).statistic if len(g) > 2 else np.nan,
                         median_gap_over_error=(g.transpose_gap / worst.replace(0, np.nan)).median()))
    C.write_csv(pd.DataFrame(rows), paths.processed / "transpose_test.csv")
    c = C.read_csv(paths.raw / "conjecture.csv")
    log.info("Remark 3.15: %d samples, %d violations beyond 1e-13", len(c),
             (c.min_relative_decrease < -1e-13).sum())


if __name__ == "__main__":
    main()
