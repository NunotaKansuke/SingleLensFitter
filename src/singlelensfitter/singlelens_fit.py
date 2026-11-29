"""Shared result container for the canonical single-lens fitters.

The concrete fitters live in :mod:`singlelensfitter.fitters`. Keeping the result
type in this small module avoids coupling downstream pipeline code to a
particular numerical backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import jax.numpy as jnp


@dataclass(frozen=True)
class SingleLensFitResult:
    """Result of a PSPL, FSPL, or parallax single-lens fit."""

    time: np.ndarray
    flux: np.ndarray
    ferr: np.ndarray

    params: np.ndarray | jnp.ndarray
    param_names: Tuple[str, ...]
    chi2: np.ndarray | jnp.ndarray
    chi2_dof: np.ndarray | jnp.ndarray
    fs: np.ndarray | jnp.ndarray
    fb: np.ndarray | jnp.ndarray
    model_flux: np.ndarray | jnp.ndarray
    residual: np.ndarray | jnp.ndarray

    # Optional optimizer coordinates, e.g. log(tE) and log(rho).
    raw_params: Optional[np.ndarray | jnp.ndarray] = None
    # For parallax fits this is the C++ trajectory/magnification evaluator.
    parallax_projector: Optional[Any] = None
    # Optional evaluator used for plotting/re-evaluating non-parallax models.
    model_evaluator: Optional[Any] = None
    # Canonical model family, e.g. ``"pspl"`` or ``"fspl_parallax"``.
    model_kind: Optional[str] = None
    optimizer_success: Optional[bool] = None
    optimizer_status: Optional[str] = None
    diagnostics: Optional[Any] = None
    linear_limb_darkening: float = 0.0
    # Lower-chi-square automatic candidate that still lacks confirmed convergence.
    unfinished_candidate: Optional[SingleLensFitResult] = None

    mask: Optional[np.ndarray] = None  # True for observations excluded from fitting.

    prior_penalty: float = 0.0

    @property
    def objective(self):
        return self.chi2 + self.prior_penalty


__all__ = ["SingleLensFitResult"]
