"""Resource caps: keep CPU threads and GPU memory at <= 50% of the machine.

Call ``limit_resources()`` at the very top of every entry-point script, *before*
importing numpy / torch, so BLAS thread pools pick up the env vars.
"""
from __future__ import annotations

import os

DEFAULT_FRACTION = 0.5


def _n_threads(fraction: float) -> int:
    return max(1, int((os.cpu_count() or 2) * fraction))


def limit_resources(fraction: float = DEFAULT_FRACTION) -> dict:
    n = str(_n_threads(fraction))
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(var, n)
    info = {"cpu_threads": int(os.environ["OMP_NUM_THREADS"]), "gpu_mem_fraction": None}

    # GPU cap only applies if torch is installed (later milestones).
    try:
        import torch  # noqa: WPS433

        torch.set_num_threads(info["cpu_threads"])
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            info["gpu_mem_fraction"] = fraction
    except ImportError:
        pass
    return info
