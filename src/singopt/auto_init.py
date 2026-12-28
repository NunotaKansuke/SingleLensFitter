"""Automatic initial guesses shared by the single-lens fitters."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from types import SimpleNamespace
from typing import Optional, Sequence

import numpy as np

from .init_config import InitConfig
from .pspl_fft import PSPLFFTScanner

# Degeneracy-family grid shared by every automatic multistart (and by the
# detector fallback's FallbackConfig defaults).
SEED_TE_FACTORS = (0.75, 1.0, 1.5)
SEED_U0_FACTORS = (0.7, 1.0, 1.4)
SEED_MAX = 24
# A t0 hint is a rough "this brightening" locator: an FFT candidate matches it
# when its t0 lies within this many of its own Einstein times of the hint,
# but never farther than this fraction of the data span (so that a very wide
# template centred on another brightening cannot match).
T0_HINT_TE_COEFF = 1.0
T0_HINT_SPAN_FRACTION = 0.05
T0_HINT_PEAKS_PER_TEMPLATE = 8
_last_search = None



def fspl_initial_guesses(time, flux, ferr, *, top_k=4, pspl_params=None,
                         observed_scale=None, magnification_tol=1e-4,
                         magnification_reltol=1e-4, espl_table_path=None,
                         parallax=False, config=None, linear_limb_darkening=0.):
    """Scan the mixed FFT bank, using observed widths if no supported peak exists."""
    from .fspl_fft import fft_seeds

    cfg = replace(config or InitConfig(), auto_init_fspl_template_top_k=top_k)
    settings = SimpleNamespace(espl_table_path=espl_table_path,
                               magnification_tol=magnification_tol,
                               magnification_reltol=magnification_reltol,
                               linear_limb_darkening=linear_limb_darkening)
    seeds = fft_seeds(*(np.asarray(a, dtype=float) for a in (time, flux, ferr)), settings, cfg)
    if not seeds:
        seeds = duration_seeds(time, flux, ferr, top_k=top_k, observed_scale=observed_scale,
                               magnification_tol=magnification_tol, magnification_reltol=magnification_reltol,
                               espl_table_path=espl_table_path)
    return tuple(np.r_[seed, 0., 0.] for seed in seeds) if parallax else seeds


def duration_seeds(
    time,
    flux,
    ferr,
    *,
    top_k: int = 4,
    pspl_params=None,
    observed_scale=None,
    magnification_tol: float = 1.0e-4,
    magnification_reltol: float = 1.0e-4,
    espl_table_path: Optional[str] = None,
    parallax: bool = False,
) -> tuple[np.ndarray, ...]:
    """Return the ``top_k`` lowest-chi-square FSPL seeds.

    Seeds are ``(t0, tE, u0, ln rho)``; with ``parallax=True`` they are
    extended with ``(piEN, piEE) = (0, 0)``, the parallax-free point that the
    data constrain before any parallax is fitted.
    """
    # fspl_initialization imports the fitters, so import it lazily.
    from .fspl_initialization import fspl_template_initial_guesses

    proxy = SimpleNamespace(
        time=np.asarray(time, dtype=float),
        flux=np.asarray(flux, dtype=float),
        ferr=np.asarray(ferr, dtype=float),
        params=pspl_params,
    )
    seeds = fspl_template_initial_guesses(
        proxy,
        top_k=max(1, int(top_k)),
        pspl_params=pspl_params,
        observed_scale=observed_scale,
        magnification_tol=float(magnification_tol),
        magnification_reltol=float(magnification_reltol),
        espl_table_path=espl_table_path,
    )
    result = tuple(np.asarray(seed, dtype=float) for seed in seeds)
    if not result:
        raise RuntimeError("FSPL duration initializer returned no seeds.")
    if parallax:
        result = tuple(np.concatenate([seed, [0.0, 0.0]]) for seed in result)
    return result


def _pspl_seed(t0: float, tE: float, u0: float, parallax: bool) -> np.ndarray:
    values = [t0, tE, u0] + ([0.0, 0.0] if parallax else [])
    return np.asarray(values, dtype=float)


def pspl_initial_guesses(
    time,
    flux,
    ferr,
    *,
    config: Optional[InitConfig] = None,
    parallax: bool = False,
    t0_hint: Optional[float] = None,
) -> tuple[np.ndarray, ...]:
    """Return PSPL seeds ``(t0, tE, u0)`` from a profiled ``tE -> (u0, t0)`` FFT bank.

    The scan ranks templates by profiled chi-square with free source and
    blend fluxes.  With ``parallax=True`` each seed is extended with
    ``(piEN, piEE) = (0, 0)``.  A rough ``t0_hint`` keeps only candidates
    within ``min(T0_HINT_TE_COEFF * tE, T0_HINT_SPAN_FRACTION * span)`` of it (all candidates if none match), so a
    different brightening cannot win the ranking.  ``config`` supplies the ``auto_init_*`` scan
    settings and defaults to :class:`InitConfig`.
    """
    time = np.asarray(time, dtype=float)
    flux_np = np.asarray(flux, dtype=float)
    ferr_np = np.asarray(ferr, dtype=float)
    cfg = config if config is not None else InitConfig()
    if cfg.auto_init_u0_min <= 0 or cfg.auto_init_u0_max <= 0:
        raise ValueError("auto_init_u0_min and auto_init_u0_max must be positive.")
    if cfg.auto_init_u0_max < cfg.auto_init_u0_min:
        raise ValueError("auto_init_u0_max must be >= auto_init_u0_min.")
    if cfg.auto_init_tE_min <= 0 or cfg.auto_init_tE_max <= 0:
        raise ValueError("auto_init_tE_min and auto_init_tE_max must be positive.")
    if cfg.auto_init_tE_max < cfg.auto_init_tE_min:
        raise ValueError("auto_init_tE_max must be >= auto_init_tE_min.")

    n_u0 = int(cfg.auto_init_u0_grid_n)
    n_tE = int(cfg.auto_init_fft_tE_grid_n)
    top_k = int(cfg.auto_init_fft_top_k)
    if n_tE < 1 or n_u0 < 1:
        raise ValueError("PSPL FFT template-grid sizes must be at least one.")
    if top_k < 1:
        raise ValueError("auto_init_fft_top_k must be at least one.")

    u0_grid = np.geomspace(
        float(cfg.auto_init_u0_min),
        float(cfg.auto_init_u0_max),
        n_u0,
    )
    tE_grid = np.geomspace(
        float(cfg.auto_init_tE_min),
        float(cfg.auto_init_tE_max),
        n_tE,
    )
    scanner = PSPLFFTScanner(
        grid_dt=cfg.auto_init_fft_grid_dt,
        max_grid_points=int(cfg.auto_init_fft_max_grid_points),
        fft_workers=int(cfg.auto_init_fft_workers),
    )
    # ``top_k`` is only a post-ranking truncation inside the FFT scanner.
    # Ask for the complete one-peak-per-template pool here so a handful of
    # gap/cancellation artefacts cannot hide the first usable seed.
    # With a t0 hint the global best peak of a template may be another
    # brightening, so keep several local peaks per template to find the hinted one.
    peaks = T0_HINT_PEAKS_PER_TEMPLATE if t0_hint is not None else 1
    candidate_pool_size = max(1, n_u0 * n_tE * peaks, int(cfg.auto_init_fft_top_k))
    # PSPL and parallax frequently use the same bank on the same observations.
    # Compare the complete inputs, including changes to a mask or an array in place.
    digest = hashlib.blake2b(digest_size=16)
    for values in (time, flux_np, ferr_np):
        digest.update(np.ascontiguousarray(values))
    key = (time.shape, flux_np.shape, ferr_np.shape, digest.digest(),
           u0_grid.tobytes(), tE_grid.tobytes(), candidate_pool_size, peaks,
           cfg.auto_init_fft_grid_dt, cfg.auto_init_fft_max_grid_points,
           cfg.auto_init_fft_workers)
    global _last_search
    cached = _last_search
    if cached is not None and cached[0] == key:
        search = cached[1]
    else:
        search = scanner.search_tE(
            time,
            flux_np,
            ferr_np,
            u0_grid=u0_grid,
            tE_grid=tE_grid,
            top_k=candidate_pool_size,
            peaks_per_template=peaks,
        )
        _last_search = (key, search)

    candidates = filter_pspl_fft_candidates(
        search.candidates,
        config=cfg,
        time_np=time,
        flux_np=flux_np,
        limit=top_k,
        t0_hint=t0_hint,
    )
    if candidates:
        return tuple(
            _pspl_seed(candidate.t0, candidate.tE, candidate.u0, parallax)
            for candidate in candidates
        )

    # Keep the automatic workflow recoverable for flat or numerically
    # singular light curves. The subsequent fitter will decide whether
    # this conservative seed is usable.
    i_peak = int(np.nanargmax(flux_np))
    t0 = float(time[i_peak])
    teff = float(np.sqrt(float(cfg.auto_init_teff_min) * float(cfg.auto_init_teff_max)))
    u0 = float(np.sqrt(float(cfg.auto_init_u0_min) * float(cfg.auto_init_u0_max)))
    return (_pspl_seed(t0, teff / u0, u0, parallax),)



def filter_pspl_fft_candidates(
    candidates: Sequence,
    *,
    time_np: np.ndarray,
    flux_np: np.ndarray,
    limit: int,
    config: InitConfig,
    t0_hint: Optional[float] = None,
) -> list:
    """Reject FFT seeds that are not supported by actual observations.

    The profiled FFT score can be dominated by a tiny PSPL wing in a long
    seasonal gap when the source and blend fluxes nearly cancel.  Apply the
    fitter's support condition before ranking, and reject that cancellation
    pathology at the initializer boundary.
    """
    cfg = config
    minimum_support = int(cfg.auto_init_min_t0_support_points)
    support_coeff = float(cfg.auto_init_t0_support_tE_coeff)
    nearest_coeff = float(cfg.auto_init_nearest_support_tE_coeff)
    cancellation_limit = float(cfg.auto_init_max_flux_cancellation_ratio)
    if minimum_support < 1 or support_coeff <= 0.0:
        raise ValueError(
            "PSPL automatic-initialization support settings must be positive."
        )
    if nearest_coeff <= 0.0:
        raise ValueError(
            "auto_init_nearest_support_tE_coeff must be positive."
        )

    time_values = np.asarray(time_np, dtype=float)
    flux_values = np.asarray(flux_np, dtype=float)
    median_flux = float(np.median(np.abs(flux_values)))
    selected = []
    max_selected = max(1, int(limit))
    span = float(np.ptp(time_values))

    for candidate in candidates:
        t0 = float(candidate.t0)
        t_e = abs(float(candidate.tE))
        u0 = abs(float(candidate.u0))
        fs = float(candidate.fs)
        fb = float(candidate.fb)
        if not all(np.isfinite(value) for value in (t0, t_e, u0, fs, fb)):
            continue
        if t_e <= 0.0 or u0 < float(cfg.auto_init_u0_min):
            continue

        distances = np.abs(time_values - t0)
        support = int(np.count_nonzero(distances <= support_coeff * t_e))
        if support < minimum_support:
            continue
        if float(np.min(distances)) > nearest_coeff * t_e:
            continue

        baseline = max(abs(fs + fb), median_flux, 1.0e-30)
        cancellation = (abs(fs) + abs(fb)) / baseline
        if np.isfinite(cancellation_limit) and cancellation > cancellation_limit:
            continue

        if t0_hint is not None and abs(t0 - float(t0_hint)) > min(
            T0_HINT_TE_COEFF * t_e, T0_HINT_SPAN_FRACTION * span
        ):
            continue

        selected.append(candidate)
        if len(selected) >= max_selected:
            break

    if not selected and t0_hint is not None:
        return filter_pspl_fft_candidates(
            candidates, time_np=time_np, flux_np=flux_np, limit=limit, config=config
        )

    return selected



def seed_family(
    anchor,
    *,
    tE_factors: Sequence[float],
    u0_factors: Sequence[float],
    u0_sign_flip: bool,
    t_star_factors: Sequence[float] = (),
    rho_over_u0: Sequence[float] = (),
    t0_offsets: Sequence[float] = (0.0,),
) -> list[np.ndarray]:
    """Degeneracy family around one anchor seed, in a fixed priority order.

    * ``tE x u0`` rescalings, each also with the opposite ``u0`` sign.  The sign
      is a genuine degeneracy for point lenses and, with parallax, selects
      physically different solutions, so both signs are always tried.
    * For finite-source anchors (pass ``t_star_factors``), a ``rho`` grid built
      from ``rho = sqrt((rho/u0) * (t_star / tE))`` with ``t0`` offsets in units
      of ``tE * u0`` (the 4th entry of ``anchor`` is ``ln rho``).
    """
    anchor = np.asarray(anchor, dtype=float).reshape(-1)
    seeds: list[np.ndarray] = []
    finite_source = len(tuple(t_star_factors)) > 0
    tstar0 = max(abs(anchor[1]) * np.exp(anchor[3]), 1.0e-8) if finite_source else 0.0
    for factor in tE_factors:
        for u0_factor in u0_factors:
            candidate = anchor.copy()
            candidate[1] *= float(factor)
            candidate[2] *= float(u0_factor)
            seeds.append(candidate)
            if u0_sign_flip:
                flipped = candidate.copy()
                flipped[2] *= -1.0
                seeds.append(flipped)
            for tstar_factor in t_star_factors:
                for ratio in rho_over_u0:
                    fspl_seed = candidate.copy()
                    rho_ratio = max(float(ratio) * abs(fspl_seed[2]), 1.0e-6)
                    rho_tstar = max(
                        float(tstar_factor) * tstar0 / max(abs(fspl_seed[1]), 1.0e-8),
                        1.0e-6,
                    )
                    fspl_seed[3] = np.log(np.sqrt(rho_ratio * rho_tstar))
                    for offset in t0_offsets:
                        shifted = fspl_seed.copy()
                        shifted[0] += float(offset) * max(abs(float(candidate[1] * candidate[2])), 1.0e-6)
                        seeds.append(shifted)
    return seeds


def automatic_seeds(
    time,
    flux,
    ferr,
    *,
    finite_source: bool,
    parallax: bool = False,
    max_seeds: int = SEED_MAX,
    pspl_params=None,
    observed_scale=None,
    magnification_tol: float = 1.0e-4,
    magnification_reltol: float = 1.0e-4,
    espl_table_path: Optional[str] = None,
    linear_limb_darkening: float = 0.,
    config: Optional[InitConfig] = None,
) -> tuple[np.ndarray, ...]:
    """The one automatic multistart set used by every fitter when no seed is given.

    Anchors are the data-driven initial guesses (PSPL FFT bank, or the FSPL
    mixed FFT bank, with an observed-width fallback), followed by
    (with ``parallax=True`` only) the ``tE x u0`` degeneracy family -- each with
    both ``u0`` signs -- around each anchor in priority order, capped at
    ``max_seeds``.  Assumptions:
    ``rho`` is not re-gridded around finite-source anchors, and parallax
    starts at ``piE = 0`` (no direction hint exists without a detector).
    ``pspl_params`` contributes only its ``t0``, as a rough locator of the
    brightening to fit (its ``tE`` and ``u0`` are never used).
    """
    if finite_source:
        top_k = int((config or InitConfig()).auto_init_fspl_template_top_k)
        if top_k < 1:
            raise ValueError("auto_init_fspl_template_top_k must be positive.")
        anchors = fspl_initial_guesses(
            time, flux, ferr, top_k=top_k,
            pspl_params=pspl_params,
            observed_scale=observed_scale,
            magnification_tol=magnification_tol,
            magnification_reltol=magnification_reltol,
            espl_table_path=espl_table_path, parallax=parallax, config=config,
            linear_limb_darkening=linear_limb_darkening,
        )
    else:
        t0_hint = None
        if pspl_params is not None and np.size(pspl_params) >= 1 and np.isfinite(pspl_params[0]):
            t0_hint = float(pspl_params[0])
        anchors = pspl_initial_guesses(
            time, flux, ferr, config=config, parallax=parallax, t0_hint=t0_hint
        )
    if parallax:
        # Give each anchor its mirror before varying the shape. For the first
        # two variations, approximately preserve the observed width tE*|u0|.
        scales = [(1., 1.), (SEED_TE_FACTORS[0], SEED_U0_FACTORS[-1]),
                  (SEED_TE_FACTORS[-1], SEED_U0_FACTORS[0])]
        scales += [(te, u) for te in SEED_TE_FACTORS for u in SEED_U0_FACTORS
                   if (te, u) not in scales]

        def paired_seeds():
            for te_scale, u_scale in scales:
                for anchor in anchors:
                    for sign in (1., -1.):
                        seed = anchor.copy()
                        seed[1] *= te_scale
                        seed[2] *= sign * u_scale
                        yield seed

        seeds = paired_seeds()
    else:
        seeds = anchors
    unique: list[np.ndarray] = []
    for seed in seeds:
        if not any(np.allclose(seed, other, rtol=0.0, atol=1.0e-12) for other in unique):
            unique.append(np.asarray(seed, dtype=float))
        if len(unique) >= max(1, int(max_seeds)):
            break
    return tuple(unique)


def best_fit_over_seeds(fit_one, seeds, label: str, *, seed_from_fit=None, incumbent=None):
    """Prefer a converged fit; continue the best competitive unfinished fit once.

    If every finite fit is unfinished, preserve the lowest chi-square result
    with its original optimizer status. Older callbacks without a status field
    retain chi-square-only ranking.
    """
    best = unfinished = None
    errors = []

    def objective(candidate):
        return float(getattr(candidate, "objective", candidate.chi2))

    def consider(candidate):
        nonlocal best, unfinished
        score = objective(candidate)
        if not np.isfinite(score):
            return
        status = getattr(candidate, "optimizer_success", None)
        if status is None or status:
            if best is None or score < objective(best):
                best = candidate
        elif unfinished is None or score < objective(unfinished):
            unfinished = candidate

    if incumbent is not None:
        consider(incumbent)
    for seed in seeds:
        try:
            consider(fit_one(seed))
        except Exception as exc:
            errors.append(exc)
    if (seed_from_fit is not None and unfinished is not None and unfinished is not incumbent
            and (best is None or objective(unfinished) < objective(best))):
        try:
            consider(fit_one(seed_from_fit(unfinished)))
        except Exception as exc:
            errors.append(exc)
    if best is not None:
        # Later FSPL gap probes can replace the incumbent. Carry its unresolved
        # competitor forward only while it still beats the winning fit.
        previous = getattr(incumbent, "unfinished_candidate", None)
        if previous is not None and (unfinished is None or objective(previous) < objective(unfinished)):
            unfinished = previous
        if unfinished is not None and objective(unfinished) < objective(best) and hasattr(best, "unfinished_candidate"):
            return replace(best, unfinished_candidate=unfinished)
        return best
    if unfinished is not None:
        return unfinished
    message = f"All automatic {label} initial guesses failed."
    if errors:
        message += f" First error: {errors[0]}"
    raise RuntimeError(message)
