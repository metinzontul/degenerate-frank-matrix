"""Figure style. Colour is tied to the entity (format, backend or family), never to rank."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FMT = {"fp64": ("#257de0", "o"), "fp32": ("#f47230", "s"),
       "fp16": ("#00b894", "^"), "bf16": ("#f2a600", "D")}
BACKEND = {"scipy_geev": ("#257de0", "o"), "torch_cuda": ("#f47230", "s"),
           "cupy_cuda": ("#00b894", "^"), "jax_gpu": ("#f2a600", "D"),
           "torch_cpu": ("#ee7fac", "v"), "scipy_gees": ("#008a17", "P"),
           "emulated_qr": ("#6a4ce2", "X"), "sturm": ("#ec4647", "*")}
FAMILY = {"dfm": ("#257de0", "o", "DFM"), "suitesparse": ("#f47230", "s", "SuiteSparse"),
          "random": ("#00b894", "^", "Random")}
BLUES = ["#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]
LABEL = {"scipy_geev": "LAPACK GEEV", "scipy_gees": "LAPACK GEES", "torch_cpu": "PyTorch CPU",
         "torch_cuda": "PyTorch GPU", "cupy_cuda": "CuPy GPU", "jax_gpu": "JAX GPU",
         "emulated_qr": "Emulated QR", "sturm": "Sturm bisection"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "lines.markersize": 5, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "figure.constrained_layout.use": True})


def save(fig, folder, name, log):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(folder / f"{name}.{ext}", **kw)
    plt.close(fig)
    log.info("figure %s", name)
