"""Eigenvalue backends. Each entry: name -> (formats, solve(matrix, fmt) -> complex array).

NumPy is deliberately absent: numpy.linalg.eigvals converts float32 input to double
precision internally, so it would report fp64 accuracy under an fp32 label.
"""
import platform, time
import numpy as np, scipy, scipy.linalg as sl
from precision import emulated_eigvals

NP = {"fp64": np.float64, "fp32": np.float32}
CPLX = {"fp64": np.complex128, "fp32": np.complex64}


def _checked(w, fmt):
    if w.dtype != CPLX[fmt]:
        raise TypeError(f"backend returned {w.dtype} for {fmt}")
    return w


def scipy_geev(A, fmt):
    return _checked(sl.eigvals(A.astype(NP[fmt]), check_finite=False), fmt)


def scipy_gees(A, fmt):
    """Schur-based routine without scaling (LAPACK xGEES)."""
    T = sl.schur(A.astype(NP[fmt]), output="real", check_finite=False)[0]
    assert T.dtype == NP[fmt]
    w, n, i = np.zeros(len(T), complex), len(T), 0
    while i < n:
        if i + 1 < n and T[i + 1, i] != 0:  # standardized 2x2 block: equal diagonal
            r = np.sqrt(abs(T[i, i + 1])) * np.sqrt(abs(T[i + 1, i])) \
                * (1j if T[i, i + 1] * np.sign(T[i + 1, i]) < 0 else 1)
            w[i], w[i + 1] = T[i, i] + r, T[i + 1, i + 1] - r
            i += 2
        else:
            w[i] = T[i, i]
            i += 1
    return w


def discover(log):
    env = {"platform": platform.platform(), "python": platform.python_version(),
           "processor": platform.processor(), "numpy": np.__version__, "scipy": scipy.__version__}
    B = {"scipy_geev": (["fp64", "fp32"], scipy_geev),
         "scipy_gees": (["fp64", "fp32"], scipy_gees)}
    try:
        env["scipy_blas_lapack"] = scipy.show_config(mode="dicts")["Build Dependencies"]
    except Exception:
        pass
    try:
        import torch
        dt = {"fp64": torch.float64, "fp32": torch.float32}

        def solver(dev):
            def f(A, fmt):
                w = torch.linalg.eigvals(torch.as_tensor(A, dtype=dt[fmt], device=dev))
                return _checked(w.cpu().numpy(), fmt)  # the copy waits for the GPU
            return f
        env["torch"] = torch.__version__
        env["torch_config"] = torch.__config__.show()
        B["torch_cpu"] = (["fp64", "fp32"], solver("cpu"))
        if torch.cuda.is_available():
            env.update(gpu=torch.cuda.get_device_name(0), torch_cuda=torch.version.cuda,
                       torch_magma=bool(torch.cuda.has_magma),
                       torch_linalg_preference=str(torch.backends.cuda.preferred_linalg_library()))
            B["torch_cuda"] = (["fp64", "fp32"], solver("cuda"))
        else:
            log.warning("PyTorch sees no CUDA device; no torch GPU results")
    except Exception as e:
        log.warning("PyTorch not used: %s", e)
    try:
        import cupy as cp
        if not hasattr(cp.linalg, "eigvals"):
            raise RuntimeError("this CuPy has no linalg.eigvals; upgrade to version 14 or later")
        cp.linalg.eigvals(cp.eye(3))
        env["cupy"] = cp.__version__
        env["cupy_cuda_runtime"] = cp.cuda.runtime.runtimeGetVersion()

        def f_cupy(A, fmt):
            return _checked(cp.asnumpy(cp.linalg.eigvals(cp.asarray(A, dtype=NP[fmt]))), fmt)
        B["cupy_cuda"] = (["fp64", "fp32"], f_cupy)
    except Exception as e:
        log.warning("CuPy not used: %s", str(e)[:200])
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        if jax.default_backend() != "gpu":
            raise RuntimeError("JAX has no GPU backend here")
        jnp.linalg.eigvals(jnp.eye(3)).block_until_ready()
        env["jax"] = jax.__version__
        B["jax_gpu"] = (["fp64", "fp32"], lambda A, fmt: _checked(
            np.asarray(jnp.linalg.eigvals(jnp.asarray(A, dtype=NP[fmt]))), fmt))
    except Exception as e:
        log.warning("JAX not used: %s", str(e)[:200])
    B["emulated_qr"] = (["fp32", "bf16", "fp16"], emulated_eigvals)
    return B, env


def timed(solve, A, fmt):
    t = time.perf_counter()
    w = solve(A, fmt)
    return np.asarray(w).astype(complex), time.perf_counter() - t
