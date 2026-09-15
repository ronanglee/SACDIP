"""The XANES R-factor of paper Eq. 1, and the energy-shift calibration.

Step [B] of the identification pipeline (work plan section 1.1).  Eq. 1 is

    R = sum_i [mu_exp(E_i) - mu_calc(E_i)]^2 / sum_i [mu_exp(E_i)]^2

with both spectra min-max normalised onto [0, 1] and the calculated spectrum
interpolated onto the experimental energy grid.  The sum runs over the
*experimental* points, which is what makes the denominator a constant of the
sample rather than of the candidate.

The R-factor is a sanity check and is reported for every candidate.  **It never
removes a site** (PDF section 2.1.1; the screen is Delta G_f <= 0).  Nothing in
this module returns a pass/fail; that belongs to
:func:`sacdip.xanes.screen.screen`, which also never filters on it.

Order of operations, which matters and is the baseline's:

1. min-max normalise the experimental spectrum over its whole range;
2. shift the calculated energies by ``energy_shift_ev``;
3. min-max normalise the calculated spectrum over its **whole** range, not over
   the part that overlaps the experiment -- so the normalisation of a candidate
   does not depend on where the experimental window happens to fall;
4. interpolate the normalised calculated spectrum onto the experimental grid;
5. form Eq. 1.

Two documented departures from the baseline notebook (cell 0):

* The notebook interpolates with ``fill_value="extrapolate"`` and so invents
  calculated intensity outside the computed range.  This module masks instead,
  and says how many points it dropped.  For the published Pd case the
  experimental window lies wholly inside the calculated range, so the two agree
  exactly and the deviation costs nothing there.
* The notebook's FDMNES reader drops the first data row; the package's keeps it
  (Phase 1 decision 2).  That moves each R-factor by at most 0.9 %, inside the
  5 % acceptance tolerance, and leaves the ordering unchanged.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from ..errors import SacdipError
from ..io.spectra import Spectrum, SpectrumError, minmax_normalise

#: Interpolation kinds accepted for step 4.  The baseline and the paper use
#: cubic; linear is offered because a coarse calculated grid can make a cubic
#: spline ring, and the report states which was used.
INTERPOLATIONS: tuple[str, ...] = ("cubic", "linear")

#: The value of ``xanes.energy_shift_ev`` that asks for :func:`auto_energy_shift`.
AUTO_SHIFT: str = "auto"


class RFactorError(SacdipError, ValueError):
    """The R-factor cannot be formed from the spectra as given."""


@dataclass(frozen=True)
class RFactorResult:
    """One candidate's agreement with the experimental spectrum.

    Attributes
    ----------
    r_factor:
        Eq. 1.  Dimensionless, smaller is better; zero would be exact.
        Comparable between candidates only when ``n_masked`` is the same, since
        a shorter comparison window is an easier one.
    energy_shift_ev:
        The shift added to the calculated energies before interpolation.
    n_points:
        Number of experimental points the sum ran over.
    n_masked:
        Number of experimental points dropped because they lay outside the
        shifted calculated range.  Non-zero means the comparison covered less
        than the whole experimental window, and the report must say so.
    overlap_ev:
        The energy window actually compared, in eV.
    """

    r_factor: float
    energy_shift_ev: float
    n_points: int
    n_masked: int
    overlap_ev: tuple[float, float]


def _as_spectrum(obj: Spectrum | Mapping[str, Sequence[float]]) -> Spectrum:
    """Accept either a :class:`Spectrum` or an ASE row ``data`` dict.

    ``xanes_periodic.db`` stores spectra as ``data["energy_ev"]`` and
    ``data["mu"]`` (work plan section 4.2), so the common caller passes the
    ``data`` dict straight through.
    """
    if isinstance(obj, Spectrum):
        # Sorted here too, not just in the mapping branch: Spectrum is a public
        # dataclass a caller can build by hand, and _interpolator passes
        # assume_sorted=True. An unsorted one used to reach scipy and either
        # raise a bare ValueError that is not an RFactorError, or -- with linear
        # interpolation -- produce a confident "the ranges do not overlap"
        # diagnosis blaming the energy shift.
        if np.any(np.diff(obj.x) < 0.0):
            order = np.argsort(obj.x, kind="stable")
            return Spectrum(
                x=obj.x[order], y=obj.y[order], source=obj.source,
                was_reordered=True,
            )
        return obj
    try:
        x = np.asarray(obj["energy_ev"], dtype=float)
        y = np.asarray(obj["mu"], dtype=float)
    except (KeyError, TypeError) as exc:
        raise RFactorError(
            "expected a Spectrum or a mapping with 'energy_ev' and 'mu' keys; "
            "got " + type(obj).__name__
        ) from exc
    order = np.argsort(x, kind="stable")
    return Spectrum(x=x[order], y=y[order], source="db")


def _interpolator(x: np.ndarray, y: np.ndarray, kind: str):
    """Return an interpolating callable over ``x``, ``y``.

    Raises
    ------
    RFactorError
        If ``kind`` is not one of :data:`INTERPOLATIONS`, or the grid is too
        short for it (a cubic spline needs four points).
    """
    if kind not in INTERPOLATIONS:
        raise RFactorError(
            "interpolation " + repr(kind) + " is not supported; use one of "
            + ", ".join(INTERPOLATIONS)
        )
    needed = 4 if kind == "cubic" else 2
    if x.size < needed:
        raise RFactorError(
            kind + " interpolation needs at least " + str(needed)
            + " calculated points; the spectrum has " + str(x.size)
        )
    from scipy.interpolate import interp1d

    # bounds_error=False with NaN fill: every out-of-range point is masked
    # before the sum, so no extrapolated value can reach Eq. 1.
    return interp1d(
        x, y, kind=kind, bounds_error=False, fill_value=np.nan, assume_sorted=True
    )


def r_factor(
    experimental: Spectrum,
    calculated: Spectrum | Mapping[str, Sequence[float]],
    *,
    energy_shift_ev: float,
    interpolation: str = "cubic",
) -> RFactorResult:
    """Return the Eq. 1 R-factor between an experimental and a calculated spectrum.

    Parameters
    ----------
    experimental:
        The measured spectrum, from ``xanes.file``.  Its energies are relative
        to the edge, in eV.
    calculated:
        A :class:`~sacdip.io.spectra.Spectrum`, or an ASE ``data`` mapping with
        ``energy_ev`` and ``mu`` as ``xanes_periodic.db`` stores them.
    energy_shift_ev:
        Added to the calculated energies before interpolation.  This is a
        calibration of the calculated edge onto the measured one, not a fitted
        parameter per site: one shift is used for every candidate, so that the
        R-factors remain comparable.  :func:`auto_energy_shift` derives it.
    interpolation:
        ``cubic`` (the paper's) or ``linear``.

    Raises
    ------
    RFactorError
        If the spectra do not overlap at all, if either is constant, or if the
        experimental intensities are all zero, which would divide Eq. 1 by zero.
    """
    calc = _as_spectrum(calculated)
    if len(experimental) == 0 or len(calc) == 0:
        raise RFactorError("cannot form an R-factor from an empty spectrum")

    try:
        exp_y = minmax_normalise(experimental.y)
        calc_y = minmax_normalise(calc.y)
    except SpectrumError as exc:
        raise RFactorError(str(exc)) from exc

    calc_x = calc.x + float(energy_shift_ev)
    interpolate = _interpolator(calc_x, calc_y, interpolation)
    values = interpolate(experimental.x)

    inside = np.isfinite(values)
    n_masked = int((~inside).sum())
    if not inside.any():
        raise RFactorError(
            "the shifted calculated range ["
            + format(float(calc_x[0]), ".2f") + ", "
            + format(float(calc_x[-1]), ".2f")
            + "] eV does not overlap the experimental range ["
            + format(float(experimental.x[0]), ".2f") + ", "
            + format(float(experimental.x[-1]), ".2f")
            + "] eV; check xanes.energy_shift_ev"
        )
    if n_masked:
        warnings.warn(
            str(n_masked) + " of " + str(len(experimental))
            + " experimental points lie outside the calculated range shifted by "
            + format(float(energy_shift_ev), ".3f")
            + " eV and were excluded from the R-factor; the notebook "
            "extrapolated instead",
            RuntimeWarning,
            stacklevel=2,
        )

    residual = exp_y[inside] - values[inside]
    denominator = float(np.sum(np.abs(exp_y[inside]) ** 2))
    if denominator == 0.0:
        raise RFactorError(
            "the normalised experimental spectrum is zero at every compared "
            "point, so Eq. 1 has no denominator"
        )

    compared = experimental.x[inside]
    return RFactorResult(
        r_factor=float(np.sum(np.abs(residual) ** 2) / denominator),
        energy_shift_ev=float(energy_shift_ev),
        n_points=int(inside.sum()),
        n_masked=n_masked,
        overlap_ev=(float(compared.min()), float(compared.max())),
    )


def r_factors(
    experimental: Spectrum,
    calculated: Mapping[str, Spectrum | Mapping[str, Sequence[float]]],
    *,
    energy_shift_ev: float,
    interpolation: str = "cubic",
) -> dict[str, RFactorResult]:
    """Return ``{site_id: RFactorResult}`` for every candidate, one shared shift.

    Ordered by increasing R-factor, which is the order PDF Fig. 1 plots them in.
    """
    out = {
        site: r_factor(
            experimental,
            spectrum,
            energy_shift_ev=energy_shift_ev,
            interpolation=interpolation,
        )
        for site, spectrum in calculated.items()
    }
    return dict(sorted(out.items(), key=lambda kv: kv[1].r_factor))


def auto_energy_shift(
    experimental: Spectrum,
    calculated: Spectrum | Mapping[str, Sequence[float]],
    *,
    bounds_ev: tuple[float, float] = (-20.0, 20.0),
    interpolation: str = "cubic",
    tolerance_ev: float = 1e-4,
) -> float:
    """Return the energy shift that best aligns one calculated spectrum.

    The shift is a calibration of the calculated edge onto the measured one.
    The baseline fixed it at a single hand-tuned value chosen so that *the most
    stable structure* aligns best -- its own comment on the line says so -- and
    then used that value for every candidate; ``auto`` reproduces that
    procedure rather than the number, by minimising the R-factor of whichever
    spectrum it is given.  The caller is responsible for passing the
    lowest-Delta G_f candidate -- see
    :func:`sacdip.xanes.screen.resolve_energy_shift`, which does.

    Minimising per *candidate* would be wrong: it would let each structure buy
    agreement with its own shift, and the R-factors would stop being
    comparable.

    The search is constrained to shifts that keep the comparison as wide as it
    can be.  Without that it has a second way to buy a low R-factor: sliding
    the calculated spectrum until most of the experimental window falls off its
    end, leaving a handful of points that happen to agree.  A shift is
    therefore only admissible if it masks no more experimental points than the
    best shift in the bracket does, and the R-factor decides between the
    admissible ones.  For a calculated range that comfortably spans the
    experiment -- the published case -- nothing is ever masked and the
    constraint is inert.

    Parameters
    ----------
    bounds_ev:
        The bracket searched, in eV.
    tolerance_ev:
        Absolute convergence tolerance on the shift.

    Raises
    ------
    RFactorError
        If ``bounds_ev`` is not an increasing pair, or no shift in the bracket
        produces any overlap.
    """
    low, high = float(bounds_ev[0]), float(bounds_ev[1])
    if not high > low:
        raise RFactorError(
            "bounds_ev must be increasing; got ("
            + format(low, ".3f") + ", " + format(high, ".3f") + ")"
        )

    from scipy.optimize import minimize_scalar

    def evaluate(shift: float) -> RFactorResult | None:
        """The R-factor at ``shift``, or ``None`` where it cannot be formed."""
        try:
            with warnings.catch_warnings():
                # Masking warnings are expected while the search sweeps the
                # bracket; only the chosen shift's masking is worth reporting.
                warnings.simplefilter("ignore", RuntimeWarning)
                return r_factor(
                    experimental,
                    calculated,
                    energy_shift_ev=shift,
                    interpolation=interpolation,
                )
        except RFactorError:
            return None

    # One coarse sweep to find how wide the comparison can be made at all.
    # Brent alone cannot discover this: it sees only the objective value.
    probes = np.linspace(low, high, 81)
    coverage = [(s, evaluate(float(s))) for s in probes]
    usable = [(s, r) for s, r in coverage if r is not None]
    if not usable:
        raise RFactorError(
            "no energy shift in [" + format(low, ".2f") + ", "
            + format(high, ".2f") + "] eV makes the spectra overlap"
        )
    fewest_masked = min(r.n_masked for _, r in usable)

    def objective(shift: float) -> float:
        """R-factor at ``shift``, rejecting shifts that narrow the comparison."""
        result = evaluate(shift)
        if result is None or result.n_masked > fewest_masked:
            return float("inf")
        return result.r_factor

    best_probe = min(
        (s for s, r in usable if r.n_masked == fewest_masked),
        key=lambda s: objective(float(s)),
    )
    result = minimize_scalar(
        objective,
        bounds=(low, high),
        method="bounded",
        options={"xatol": tolerance_ev},
    )
    if np.isfinite(result.fun) and result.fun <= objective(float(best_probe)):
        return float(result.x)
    # The admissible region is not an interval Brent can stay inside; fall back
    # to the best point the sweep found rather than returning an excluded one.
    return float(best_probe)


__all__ = [
    "AUTO_SHIFT",
    "INTERPOLATIONS",
    "RFactorError",
    "RFactorResult",
    "auto_energy_shift",
    "r_factor",
    "r_factors",
]
