from __future__ import annotations

import numpy as np
import jax.numpy as jnp
from jax import jit

from .jax_fspl import jax_fspl_magnification


@jit
def A_pspl_from_u(u: jnp.ndarray) -> jnp.ndarray:
    # u can be scalar or array
    return (u**2 + 2) / (u * jnp.sqrt(u**2 + 4))


def A_fspl_from_u(u, rho):
    return jax_fspl_magnification(u, rho)


def _native_fspl_magnification(u: np.ndarray, rho: float) -> np.ndarray:
    """Use the same finite-source kernel for detector templates and fits."""
    from .fitters import _cpp_fspl_magnification
    return _cpp_fspl_magnification(u, rho, espl_table_path=None, tol=1e-4, reltol=1e-4)
