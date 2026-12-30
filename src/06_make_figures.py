"""Step 6: figures (.pdf and .png) from results/ only."""
import numpy as np, pandas as pd
import common as C
from plotting import plt, save, FMT, BACKEND, FAMILY, BLUES, LABEL, INK, MUTED


def panels(k, w=2.6, h=2.6, **kw):
    fig, ax = plt.subplots(1, k, figsize=(max(w * k, 3.4), h), squeeze=False, **kw)
    return fig, ax[0]


def main():
    args, cfg, paths, log = C.start("06_figures")
    P, out = paths.processed, paths.figures
    df = C.read_csv(P / "accuracy.csv")
    dfm = df[(df.family == "dfm")]
    have = set(df.backend)
    main_b = next(b for b in ("torch_cuda", "cupy_cuda", "jax_gpu", "scipy_geev") if b in have)
    log.info("main native solver in the figures: %s", main_b)
    series = [(main_b, "fp64"), (main_b, "fp32"), ("emulated_qr", "fp16"), ("emulated_qr", "bf16")]
    series = [s for s in series if len(df[(df.backend == s[0]) & (df.fmt == s[1])])]
    rlab = r"$r=\lambda(n-1)/(x-1)$"

    # 1. conditioning against lambda
    k = dfm.drop_duplicates("id")
    xs = sorted(k.x.unique())
    ns = [n for n in (8, 16, 24, 32, 48) if n in set(k.n)] if not args.quick else sorted(k.n.unique())
    fig, axs = panels(len(xs), sharey=True)
    for ax, x in zip(axs, xs):
        for i, n in enumerate(ns):
            g = k[(k.x == x) & (k.n == n)].sort_values("f")
            col = BLUES[i + len(BLUES) - len(ns)] if len(ns) <= 5 else BLUES[-1]
            ax.semilogy(g.f, g.kappa_max, color=col, marker="o", ms=3, label=f"$n={n}$")
        ax.set(title=f"$x={x:g}$", xlabel=rlab)
    axs[0].set_ylabel(r"$\max_i\,\kappa(\delta_i)$")
    axs[-1].legend(handlelength=1.4, loc="center left", bbox_to_anchor=(1, .5))
    save(fig, out, "fig1_conditioning", log)

    # 2. error against lambda for each format
    # PyTorch, CuPy and JAX return bitwise identical results; the paper calls them "GPU"
    def name(b, f):
        return f"{dict(bf16='bfloat16').get(f, f)} ({'GPU' if b in ('torch_cuda', 'cupy_cuda', 'jax_gpu') else LABEL[b]})"

    ref = C.read_csv(P / "dfm_reference_check.csv")
    pick = [n for n in (12, 20, 32) if n in set(dfm.n)]
    fig, axs = panels(len(pick), sharey=True)
    for ax, n in zip(axs, pick):
        for b, f in series:
            g = dfm[(dfm.x == 2) & (dfm.n == n) & (dfm.backend == b) & (dfm.fmt == f)].sort_values("f")
            ax.semilogy(g.f, g.err_rel_max, color=FMT[f][0], marker=FMT[f][1], ms=4,
                        label=name(b, f))
        g = ref[(ref.x == 2) & (ref.n == n)].sort_values("f")
        ax.semilogy(g.f, g.sturm_err_rel_max, color=INK, marker="*", ms=5, ls="--", label="fp64 (Sturm bisection)")
        ax.axhline(0.1, color=MUTED, lw=.8, ls=":")
        ax.set(title=f"$n={n}$", xlabel=rlab)
    axs[0].set_ylabel("Largest relative error")
    axs[-1].legend(loc="center left", bbox_to_anchor=(1, .5))
    save(fig, out, "fig2_dfm_error_formats", log)

    # 3. backends compared
    n = max(k for k in dfm.n.unique() if k <= 20)
    fig, axs = panels(2, w=3.0, sharey=True)
    for ax, f in zip(axs, ("fp64", "fp32")):
        for b in BACKEND:
            g = dfm[(dfm.x == 2) & (dfm.n == n) & (dfm.backend == b) & (dfm.fmt == f)].sort_values("f")
            if len(g):
                ax.semilogy(g.f, g.err_rel_max, color=BACKEND[b][0], marker=BACKEND[b][1], ms=4, label=LABEL[b])
        ax.set(title=f"{f}, $n={n}$, $x=2$", xlabel=rlab)
    axs[0].set_ylabel("Largest relative error")
    axs[1].legend(loc="center left", bbox_to_anchor=(1, .5))
    save(fig, out, "fig3_dfm_error_backends", log)

    # 4. error against conditioning: do real matrices follow the DFM trend?
    kk = np.geomspace(1, 1e40, 400)
    fig, axs = panels(len(series), w=2.4)
    for ax, (b, f) in zip(axs, series):
        g = df[(df.backend == b) & (df.fmt == f) & (df.err_norm > 0) & np.isfinite(df.kappa_max)]
        for fam in ("dfm", "random", "suitesparse"):
            h = g[g.family == fam]
            col, m, lab = FAMILY[fam]
            ax.loglog(h.kappa_max, h.err_norm, ls="", marker=m, color=col, ms=4.5, mec="white", mew=.5, label=lab)
        u = 2.0 ** -{"fp64": 53, "fp32": 24, "fp16": 11, "bf16": 8}[f]
        ax.loglog(kk, np.minimum(kk * u, 1), color=MUTED, lw=1, ls="--", label=r"$\min(\kappa u,1)$")
        ax.set(title=f"{f} ({LABEL[b]})", xlabel=r"$\max_i\,\kappa(\delta_i)$")
        if len(g):
            ax.set_xlim(.7, g.kappa_max.max() * 3)
    axs[0].set_ylabel(r"$\max_i|\hat\delta_i-\delta_i|\,/\,\|A\|_2$")
    axs[-1].legend(loc="center left", bbox_to_anchor=(1, .5))
    save(fig, out, "fig4_error_vs_conditioning", log)

    # 5. prediction for real matrices
    p = C.read_csv(P / "predictions.csv")
    p = p[(p.rule == "dfm") & (p.actual > 0)]
    if len(p):
        fig, axs = panels(len(series), w=2.4)
        for ax, (b, f) in zip(axs, series):
            h = p[(p.backend == b) & (p.fmt == f)]
            ax.loglog(h.predicted, h.actual, ls="", marker="s", color=FAMILY["suitesparse"][0],
                      ms=4.5, mec="white", mew=.5)
            if len(h):
                l = [min(h.predicted.min(), h.actual.min()) / 2, max(h.predicted.max(), h.actual.max()) * 2]
                ax.plot(l, l, color=MUTED, lw=1, ls="--")
            ax.set(title=f"{f} ({LABEL[b]})", xlabel="Predicted from DFM")
        axs[0].set_ylabel("Observed error, real matrices")
        save(fig, out, "fig5_prediction_real", log)
    else:
        log.warning("fig5 skipped: no real matrices")

    # 6. transpose test
    fig, axs = panels(2, w=3.0)
    for ax, f in zip(axs, ("fp64", "fp32")):
        g = df[(df.backend == main_b) & (df.fmt == f) & (df.transpose_gap > 0)]
        for fam in ("dfm", "random", "suitesparse"):
            h = g[g.family == fam]
            col, m, lab = FAMILY[fam]
            ax.loglog(h[["err_norm", "err_norm_T"]].max(axis=1), h.transpose_gap, ls="", marker=m,
                      color=col, ms=4.5, mec="white", mew=.5, label=lab)
        l = np.array(ax.get_xlim())
        ax.plot(l, l, color=MUTED, lw=1, ls="--")
        ax.set(title=f"{f} ({LABEL[main_b]})", xlabel="True error (worse of $A$, $A^T$)")
    axs[0].set_ylabel(r"Distance between spectra of $A$ and $A^T$")
    axs[1].legend(loc="center left", bbox_to_anchor=(1, .5))
    save(fig, out, "fig6_transpose_test", log)

    # 7. timing
    t = C.read_csv(paths.raw / "timing.csv").groupby(["backend", "fmt", "n"]).seconds.median().reset_index()
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    for b in BACKEND:
        g = t[(t.backend == b) & (t.fmt == "fp64")]
        if len(g):
            ax.loglog(g.n, g.seconds, color=BACKEND[b][0], marker=BACKEND[b][1], ms=4, label=LABEL[b])
    ticks = sorted(t.n.unique())
    ax.set_xticks(ticks, [str(k) for k in ticks])
    ax.minorticks_off()
    ax.set(xlabel="$n$", ylabel="Seconds (median, fp64)")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    save(fig, out, "fig7_timing", log)


if __name__ == "__main__":
    main()
