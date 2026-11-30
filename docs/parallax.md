# Fitting microlens parallax

A parallax fit returns the dimensionless north and east components `piEN` and
`piEE`. Both point-source and finite-source fits solve for the source and blend
fluxes at each trial trajectory.

## Annual parallax

Suppose your photometry arrays are `time`, `flux`, and `ferr`, with times in
JD − 2450000. Supply the source RA and Dec in degrees and choose a fixed
reference epoch near the peak. Here `tref=9000` means JD 2459000. The fitted
peak time `t0` is a separate parameter, reported in the same units as `time`.

```python
from singlelensfitter import PSPLParallaxFitter, TimeSpec

spec = TimeSpec(scale="jd", offset=2450000)
sky = dict(ra_deg=268.4, dec_deg=-29.2, tref=9000.0, time_spec=spec)
annual = PSPLParallaxFitter(**sky)
fit = annual.fit(time, flux, ferr)
print(fit.optimizer_success, dict(zip(fit.param_names, fit.params)))
```

The annual fit uses the bundled Earth ephemeris. Use offset zero for full
Julian dates and `scale="hjd"` for heliocentric Julian dates. Keep the same
reference epoch and observer convention when comparing parallax components.

## Satellite parallax

For satellite photometry, the default space convention adds the spacecraft’s
Earth-relative position to the annual displacement. For an RTModel/VBM table,
`satellite_path` points to a file with columns **full JD, RA (deg), Dec (deg),
distance from Earth (AU)**. Use the same `spec` as the light curve. The offset
applies to the input photometry and `tref`; the ephemeris epochs must already
be absolute and cover both the observations and the reference epoch.

```python
from singlelensfitter import FSPLParallaxFitter
from singlelensfitter.parallax_backend import load_vbm_satellite_ephemeris

satellite = load_vbm_satellite_ephemeris(satellite_path, time_spec=spec)
space = FSPLParallaxFitter(**sky, geometry="space",
                          satellite_or_observer_ephemeris=satellite)
fit = space.fit(time, flux, ferr)
```

For a Cartesian table, construct `Ephemeris(full_jd, xyz_au, origin="earth",
time_spec=spec)` with increasing epochs and ICRF/J2000 positions of shape
`(N, 3)`. For GULLS simulations the convention is different: pass the complete
observer orbit and the reference orbit explicitly. See the [RMDC example](../tests/test_rmdc.py).

## How the automatic starts work

With `q0` omitted and `max_piE` at its default of 1 or smaller, the fitter
first uses the FFT template search and an ordinary PSPL or FSPL fit to obtain
a zero-parallax solution. It then asks how much north and east parallax could
explain the residual light curve.

### Why try both signs of the impact parameter?

At epoch $i$, let $(d_N,d_E)$ be the projected observer displacement in AU
and $\tau_0$ the rectilinear time coordinate in units of $t_E$, with the
timing correction for the chosen convention. Suppressing the epoch index,
the trajectory obeys

$$
\begin{aligned}
\tau &= \tau_0-\pi_{E,N}d_N-\pi_{E,E}d_E,\\
\beta &= u_0-\pi_{E,N}d_E+\pi_{E,E}d_N,\qquad u^2=\tau^2+\beta^2 .
\end{aligned}
$$

At zero parallax, $u^2=\tau_0^2+u_0^2$ gives exactly the same light curve for
either sign of $u_0$. Its first-order response to parallax, however, depends
on that sign:

$$
\left.\frac{\partial u^2}{\partial\pi_{E,N}}\right|_{\boldsymbol\pi_E=0}
=-2(\tau_0 d_N+u_0 d_E),\qquad
\left.\frac{\partial u^2}{\partial\pi_{E,E}}\right|_{\boldsymbol\pi_E=0}
=-2(\tau_0 d_E-u_0 d_N).
$$

Through the magnification $A_i$, these derivatives give two distinct patterns
of flux change across the observations. The fitter computes a starting
estimate separately at $+|u_0|$ and $-|u_0|$.

### Estimating the two parallax components

At every trial geometry, solve for the source and blend fluxes by weighted
linear least squares. The resulting residual and data chi-square are

$$
r_i=\frac{F_i-(\widehat F_s A_i+\widehat F_b)}{\sigma_i},
\qquad \chi^2_{\rm data}=\sum_i r_i^2 .
$$

Let $\boldsymbol r_0$ be this residual vector at one signed zero-parallax
solution. Let $J_\pi$ contain its north and east derivative columns, and
$J_\theta$ its derivatives with respect to $t_0,\log t_E,u_0$ and, for FSPL,
$\log\rho$. Both Jacobians include the response of the fitted fluxes. The
local approximation to the data chi-square is

$$
\chi^2_{\rm lin}(\delta\theta,\boldsymbol\pi_E)
=\left\|\boldsymbol r_0+J_\theta\delta\theta+J_\pi\boldsymbol\pi_E\right\|^2 .
$$

For any proposed parallax, minimizing over $\delta\theta$ removes the residual
patterns that an adjustment of the ordinary lens parameters can explain.
For example, a small shift of the peak time can account for part of an
asymmetric residual. With $P=I-J_\theta J_\theta^+$, where $+$ denotes the
pseudoinverse, the remaining problem has just two unknowns:

$$
\widehat{\boldsymbol\pi}_E
=\underset{\|\boldsymbol\pi_E\|_\infty\leq\pi_{\max}}{\arg\min}
\left\|P\boldsymbol r_0+(P J_\pi)\boldsymbol\pi_E\right\|^2 .
$$

Here $\pi_{\max}$ is `max_piE`, the bound on each component. In code, the
projection is a least-squares subtraction on three columns (the residual
and the two parallax derivatives).

### From the estimate to the full fit

For each signed geometry $\theta_0$, the two starts are
$(\theta_0,\boldsymbol 0)$ and $(\theta_0,\widehat{\boldsymbol\pi}_E)$.
Only the estimated parallax components are copied into the second start.
The full nonlinear fit then varies all lens parameters from each distinct
start, up to four in total. Zero remains a starting point even when the
local approximation gives a poor estimate. The optional prior below enters
the nonlinear fit and candidate ranking; the linear estimate uses the
photometry alone.

For `max_piE > 1`, the fitter uses the template-based multistart. Passing
`q0` explicitly selects a single start.

## Weakly constrained parallax

The default fit minimizes photometric χ². For automated screening, a
zero-mean Gaussian prior with width 0.3 per component can stabilize a
weakly constrained trajectory:

```python
screen = PSPLParallaxFitter(**sky, parallax_prior_sigma=0.3)
fit = screen.fit(time, flux, ferr)
print(fit.chi2, fit.prior_penalty, fit.objective)
```

The optimizer and start selection use
$\mathrm{objective}=\chi^2_{\rm data}+(\pi_{E,N}^2+\pi_{E,E}^2)/\sigma_\pi^2$.
`fit.chi2` always reports the photometry alone. To assess how strongly the
data favor parallax, compare photometric χ² against a fit with parallax fixed
to zero and the other parameters refitted under the same timing convention.
A small regularized amplitude alone gives neither a detection nor an upper limit.
