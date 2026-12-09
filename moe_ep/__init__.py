"""Expert-parallel MoE training pipeline (CPU / gloo).

Design goals:
- Bit-exact reproducibility of routing and final parameters across
  worker counts (1/2/4/8) and token->shard orders.
- Deterministic capacity handling: dropped token ids, counts and load
  statistics are exact integers and identical on every rank.
- Numerical-stability-first: float64 everywhere, canonical-order
  reductions; extra communication is traded for determinism.
"""

from .config import Config

__all__ = ["Config"]


def _force_single_thread_blas() -> None:
    """Set BLAS thread env vars before numpy initialises its backend.

    Single-threaded GEMMs keep results bit-reproducible and avoid CPU
    oversubscription when several workers share one machine.
    """
    import os

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")


_force_single_thread_blas()
