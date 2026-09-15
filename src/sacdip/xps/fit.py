"""Fitting peak amplitudes into an experimental XPS envelope: PDF Eq. 9.

The model is a sum of area-normalised line shapes at *fixed* positions -- the
extrapolated Delta-SCF binding energies of :mod:`sacdip.xps.extrapolate` -- whose
amplitudes are the only free parameters:

    G_calc(x) = sum_i A_i * shape(x - mu_i)   ~=   G_exp(x)

subject to ``A_i >= 0`` and ``sum_i A_i = 1``.  With unit-area shapes and an
area-normalised target, ``A_i`` is the fractional peak area, which is what the
"% of summed peak" column of PDF Table 4 reports and what the site distribution
is read off from.

Two solvers:

``exact`` (the default)
    Active-set enumeration.  For each candidate support the problem is an
    equality-constrained linear least-squares solved through its KKT system with
    a least-norm (pseudo-inverse) solve, so a degenerate case -- two perturbed
    peaks landing on the same position -- is handled without any regularisation
    bias.  With four peaks there are fifteen supports, so enumerating them is
    trivial and the answer is the global optimum, reached deterministically.
    Ported verbatim from
    ``reviewer_response_sensitivity/xps_sensitivity.py::fit_weights``.

``slsqp``
    Multi-start SLSQP, which is what the paper's text describes (PDF section
    3.1).  Kept for parity.  It is seeded, but it is still a local method
    started from random points, so it is not the default: a sensitivity sweep
    that re-solves a few hundred perturbed problems must not have its answer
    depend on where the optimiser happened to start.

Both agree to better than 1e-10 on the published case.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from ..errors import SacdipError
from .lineshape import Shape

#: Weights below this are treated as zero when reporting the active support.
#: Well above the KKT solve's numerical noise and far below any amplitude that
#: would round to a reported 1 %.
SUPPORT_TOLERANCE: float = 1e-9

#: Default number of SLSQP restarts.  The published fit is reached from the
#: first start; the rest are there to show it is not a local optimum.
DEFAULT_SLSQP_STARTS: int = 24

#: Seed for the SLSQP start points, so that even the non-default solver is
#: reproducible run to run.
DEFAULT_SLSQP_SEED: int = 20240731

#: Solvers ``solve`` accepts; the input file's ``xps.solver``.
SOLVERS: tuple[str, ...] = ("exact", "slsqp")


class FitError(SacdipError, ValueError):
    """The amplitudes cannot be fitted from the inputs as given."""


@dataclass(frozen=True)
class FitResult:
    """The outcome of one amplitude fit.

    Attributes
    ----------
    weights:
        Fitted amplitudes, one per position, non-negative and summing to 1.
    r_squared:
        Coefficient of determination against the target, the number PDF
        section 3.1 quotes as R^2 = 0.9830.
    sse:
        Residual sum of squares, the quantity actually minimised.
    positions:
        The peak centres the fit was made at, in eV.  Carried so that a
        sensitivity row is self-describing.
    solver:
        ``exact`` or ``slsqp``.
    support:
        Indices of the peaks that came out above :data:`SUPPORT_TOLERANCE`.  An
        amplitude driven to exactly zero is a statement about the data, so the
        report says which peaks those were.
    """

    weights: np.ndarray
    r_squared: float
    sse: float
    positions: np.ndarray
    solver: str
    support: tuple[int, ...]


def design_matrix(
    x: np.ndarray, positions: Sequence[float] | np.ndarray, shape: Shape
) -> np.ndarray:
    """Return the ``(len(x), len(positions))`` matrix of unit-area peaks.

    Column ``i`` is ``shape(x - positions[i])``, so the model is ``A @ weights``.
    """
    return np.stack([shape(np.asarray(x, float) - float(p)) for p in positions], axis=1)


def _r_squared(y: np.ndarray, model: np.ndarray) -> float:
    """Coefficient of determination of ``model`` against ``y``."""
    total = float(np.sum((y - y.mean()) ** 2))
    if total == 0.0:
        return 1.0
    return 1.0 - float(np.sum((y - model) ** 2)) / total


def _check(
    x: np.ndarray, y: np.ndarray, positions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and coerce the fit inputs."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    positions = np.asarray(positions, float)
    if x.shape != y.shape:
        raise FitError(
            "x and y differ in length: " + str(x.size) + " vs " + str(y.size)
        )
    if positions.size == 0:
        raise FitError("no peak positions to fit")
    if x.size < positions.size:
        raise FitError(
            "fewer data points (" + str(x.size) + ") than peaks ("
            + str(positions.size) + "); the amplitudes are not determined"
        )
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise FitError("the target spectrum holds a non-finite value")
    if not np.all(np.isfinite(positions)):
        raise FitError("the peak positions hold a non-finite value")
    return x, y, positions


def fit_weights(
    x: np.ndarray, y: np.ndarray, positions: Sequence[float] | np.ndarray, shape: Shape
) -> FitResult:
    """Fit the amplitudes by exact active-set enumeration.

    Minimises ``||y - A w||^2`` over ``w >= 0``, ``sum w = 1``, by solving the
    equality-constrained problem on every subset of the peaks and keeping the
    feasible solution with the lowest residual.  Deterministic and global.

    ``2^n - 1`` subsets are tried, so this is meant for the handful of peaks a
    real M-N-C envelope has; past about twenty peaks use ``slsqp``.

    Raises
    ------
    FitError
        If the inputs are unusable, or -- which cannot happen for a non-empty
        peak list, since every single-peak support is feasible -- if no feasible
        support was found.
    """
    x, y, positions = _check(x, y, positions)
    a = design_matrix(x, positions, shape)
    n = a.shape[1]

    best_weights: np.ndarray | None = None
    best_sse = np.inf

    for size in range(1, n + 1):
        for support in itertools.combinations(range(n), size):
            columns = list(support)
            a_s = a[:, columns]
            k = len(columns)
            # KKT system of  min ||y - A_s w||^2  s.t.  sum w = 1,
            # solved in least-norm form so that a rank-deficient A_s (two peaks
            # at the same position) still gives an unbiased answer.
            kkt = np.zeros((k + 1, k + 1))
            kkt[:k, :k] = 2.0 * a_s.T @ a_s
            kkt[:k, k] = 1.0
            kkt[k, :k] = 1.0
            rhs = np.concatenate([2.0 * a_s.T @ y, [1.0]])
            solution = np.linalg.lstsq(kkt, rhs, rcond=None)[0][:k]
            if np.any(solution < -SUPPORT_TOLERANCE):
                continue  # infeasible support: some amplitude wants to go negative
            weights = np.zeros(n)
            weights[columns] = np.clip(solution, 0.0, None)
            sse = float(np.sum((y - a @ weights) ** 2))
            if sse < best_sse - 1e-15:
                best_weights, best_sse = weights, sse

    if best_weights is None:  # pragma: no cover - unreachable for n >= 1
        raise FitError("no feasible support found")

    return FitResult(
        weights=best_weights,
        r_squared=_r_squared(y, a @ best_weights),
        sse=best_sse,
        positions=positions,
        solver="exact",
        support=tuple(int(i) for i in np.flatnonzero(best_weights > SUPPORT_TOLERANCE)),
    )


def fit_weights_slsqp(
    x: np.ndarray,
    y: np.ndarray,
    positions: Sequence[float] | np.ndarray,
    shape: Shape,
    *,
    n_starts: int = DEFAULT_SLSQP_STARTS,
    seed: int = DEFAULT_SLSQP_SEED,
) -> FitResult:
    """Fit the amplitudes by multi-start SLSQP, the paper's stated method.

    Starts from the uniform weights and then from ``n_starts - 1`` Dirichlet
    draws, keeping the best converged run.  Offered for parity with PDF section
    3.1; :func:`fit_weights` is the default because it is exact and does not
    depend on a seed.

    Raises
    ------
    FitError
        If the inputs are unusable, or if no start converged.
    """
    x, y, positions = _check(x, y, positions)
    if n_starts < 1:
        raise FitError("n_starts must be at least 1; got " + str(n_starts))
    a = design_matrix(x, positions, shape)
    n = a.shape[1]

    def objective(w: np.ndarray) -> float:
        """Residual sum of squares of the model against the target."""
        return float(np.sum((y - a @ w) ** 2))

    def gradient(w: np.ndarray) -> np.ndarray:
        """Analytic gradient of :func:`objective`, so SLSQP need not difference it."""
        return -2.0 * a.T @ (y - a @ w)

    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)
    bounds = [(0.0, 1.0)] * n
    rng = np.random.default_rng(seed)

    best_weights: np.ndarray | None = None
    best_sse = np.inf
    for start in range(n_starts):
        w0 = np.full(n, 1.0 / n) if start == 0 else rng.dirichlet(np.ones(n))
        result = minimize(
            objective, w0, jac=gradient, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"maxiter": 500, "ftol": 1e-14},
        )
        if not result.success:
            continue
        weights = np.clip(np.asarray(result.x, float), 0.0, None)
        total = weights.sum()
        if total <= 0.0:
            continue
        weights /= total
        sse = objective(weights)
        if sse < best_sse:
            best_weights, best_sse = weights, sse

    if best_weights is None:
        raise FitError(
            "SLSQP did not converge from any of " + str(n_starts) + " starts; "
            "the exact solver has no such failure mode"
        )

    return FitResult(
        weights=best_weights,
        r_squared=_r_squared(y, a @ best_weights),
        sse=best_sse,
        positions=positions,
        solver="slsqp",
        support=tuple(int(i) for i in np.flatnonzero(best_weights > SUPPORT_TOLERANCE)),
    )


def solve(
    x: np.ndarray,
    y: np.ndarray,
    positions: Sequence[float] | np.ndarray,
    shape: Shape,
    *,
    solver: str = "exact",
    n_starts: int = DEFAULT_SLSQP_STARTS,
    seed: int = DEFAULT_SLSQP_SEED,
) -> FitResult:
    """Fit the amplitudes with the solver named by the input file.

    Raises
    ------
    FitError
        If ``solver`` is not one of :data:`SOLVERS`.
    """
    if solver == "exact":
        return fit_weights(x, y, positions, shape)
    if solver == "slsqp":
        return fit_weights_slsqp(x, y, positions, shape, n_starts=n_starts, seed=seed)
    raise FitError(
        "unknown solver " + repr(solver) + "; expected one of " + ", ".join(SOLVERS)
    )


def fit_voigt_gamma(
    x: np.ndarray,
    y: np.ndarray,
    positions: Sequence[float] | np.ndarray,
    *,
    total_fwhm_ev: float,
    n_grid: int = 241,
) -> tuple[FitResult, float]:
    """Fit a Voigt profile of fixed total FWHM, scanning the Lorentzian width.

    Reproduces PDF Figure S11: one shared Lorentzian ``gamma`` is scanned on a
    dense grid, the Gaussian width is derived from it so that the total FWHM
    stays at ``total_fwhm_ev``, and the amplitudes are solved exactly at each
    step.  A 1-D scan rather than a joint optimisation because the amplitudes
    are exact given ``gamma``, so the profile in ``gamma`` alone is what is
    being searched, and a scan cannot land in a local optimum.

    Returns
    -------
    tuple
        ``(fit, gamma_ev)`` for the best ``gamma``.

    Raises
    ------
    FitError
        If ``total_fwhm_ev`` is not positive or ``n_grid`` is below 2.
    """
    from .lineshape import voigt  # local: avoids a cycle at import time

    if not total_fwhm_ev > 0.0:
        raise FitError(
            "total FWHM must be positive; got " + format(total_fwhm_ev, ".4f")
        )
    if n_grid < 2:
        raise FitError("n_grid must be at least 2; got " + str(n_grid))

    # gamma is capped just below total_fwhm/2: at gamma = total_fwhm/2 the
    # profile is already pure Lorentzian and the Gaussian width has collapsed.
    best: tuple[FitResult, float] | None = None
    for gamma in np.linspace(1e-4, 0.999 * total_fwhm_ev / 2.0, n_grid):
        shape = voigt(0.0, float(gamma), total_fwhm_ev=total_fwhm_ev)
        candidate = fit_weights(x, y, positions, shape)
        if best is None or candidate.r_squared > best[0].r_squared:
            best = (candidate, float(gamma))

    assert best is not None  # n_grid >= 2 guarantees at least one evaluation
    return best
