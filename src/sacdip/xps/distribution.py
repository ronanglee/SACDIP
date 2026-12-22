"""The site distribution: step [D] of the identification pipeline.

The extrapolated Delta-SCF binding energies of :mod:`sacdip.xps.extrapolate` fix
*where* each candidate's N 1s peak sits.  This module turns those positions into
*how much* of the sample each candidate accounts for, by fitting PDF Eq. 9 into
one experimental peak and reading the fitted areas as a distribution.

The order of operations is the paper's, and it matters:

1. Build one peak per unique core-excited environment whose ``env_type`` matches
   the experimental peak being fitted (``xps.fit_peak``).  Environments of
   another type -- a graphitic environment of a site whose other environments
   are pyridinic, say -- are extrapolated and reported with their own
   ``Delta_exp``, but they are not fitted into the pyridinic envelope.
2. Add the **metal-free reference peak** named by ``xps.metal_free_reference``.
   It is part of the fit: the experimental pyridinic envelope contains
   metal-free nitrogen as well as N-metal, and leaving it out would force its
   area onto the candidate peaks.
3. Fit the amplitudes (:mod:`sacdip.xps.fit`).
4. **Then** remove the reference peak and renormalise the rest.  PDF section 3.1:
   metal-free N-doped pyridinic sites are inactive in acidic media, so they are
   dropped from the distribution -- but only after they have absorbed their
   share of the envelope.  Removing before the fit, or never adding it, both
   change the answer.
   The fit's share of the reference peak is kept as well: ``fractions_with_reference``
   is the same distribution before step 4, with the metal-free pyridinic N as
   an entry of its own, so the report can give both.
5. Sum the peaks of a site that has more than one unique N-Pd environment
   (PDF section 2.1.3: "if a structure contains more than one unique N-Pd peak
   ...), their respective distributions are summed").

Positions are placed on a 0.1 eV grid by rounding ``Delta_exp`` and rebuilding
the absolute energy from it (``xps.round_positions_to_ev``), which is what the
baseline did and what PDF Table 4 tabulates.

:func:`sensitivity` re-runs the whole fit under the perturbations PDF section
3.1 and Table S3 report.  Read its docstring before quoting an envelope: the
published range is the union of the *one-at-a-time* sweeps, not of the combined
grid.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.integrate import trapezoid

from ..errors import SacdipError
from . import fit as fit_module
from .extrapolate import BindingEnergy
from .lineshape import (
    GAUSSIAN_FWHM_PER_SIGMA,
    LineshapeError,
    Shape,
    fwhm_from_sigma,
    make_shape,
    voigt_fwhm,
)

#: Two peaks closer than this fraction of the line's total FWHM are not
#: resolvable.  Their *combined* area is still determined by the data; what is
#: not is the split between them -- it comes out determined but not meaningfully
#: determined, and transfers wholesale under a shift far smaller than the
#: Delta-SCF accuracy.  Only the sum should be reported.
#:
#: The value is the paper's own criterion restated without its numbers: PDF
#: section 3.1 puts the resolution limit at 0.44 of the total FWHM.  Expressed
#: as a ratio it carries over to any sample and any width the input file sets,
#: where the paper's own eV figure would not.
RESOLUTION_LIMIT_PER_FWHM: float = 0.44

#: The same limit in units of the Gaussian ``sigma``, which is what the input
#: file states: ``0.44 * 2 sqrt(2 ln 2)``, about 1.04 sigma.
RESOLUTION_LIMIT_PER_SIGMA: float = RESOLUTION_LIMIT_PER_FWHM * GAUSSIAN_FWHM_PER_SIGMA

#: The limit is a rule of thumb, so it is applied as a band rather than a
#: threshold.  A pair closer than this multiple of it is unresolvable and only
#: its combined area should be quoted.
UNRESOLVABLE_RESOLUTION_FACTOR: float = 0.8

#: A pair anywhere between ``UNRESOLVABLE_RESOLUTION_FACTOR`` and this multiple
#: of the limit is reported as *marginal*: the split is determined, but it is
#: the first thing a systematic binding-energy error moves.  The published case
#: sits here -- its two sites are separated by almost exactly the limit -- and
#: saying so is the point, since that fragility is the paper's own finding.
MARGINAL_RESOLUTION_FACTOR: float = 1.2

#: Default relative perturbation of the peak width in :func:`sensitivity`
#: (PDF section 3.1 and Table S3 vary sigma by +-10 %).
DEFAULT_SIGMA_FRACTIONS: tuple[float, ...] = (-0.10, 0.10)


class DistributionError(SacdipError, ValueError):
    """The distribution cannot be assembled or fitted from the inputs as given."""


@dataclass(frozen=True)
class Peak:
    """One Gaussian of PDF Eq. 9.

    Attributes
    ----------
    label:
        What this peak is attributed to: a ``site_id`` for a candidate, or the
        metal-free reference's own label.  Peaks sharing a label are summed
        into one entry of the final distribution.
    env_label, env_type:
        The unique environment this peak came from and which experimental peak
        it is referred to.  Empty and the fitted type for the reference peak,
        which has no cluster calculation behind it.
    e_b_ev:
        The extrapolated ``E_B^VBM``, unrounded -- or, for the reference peak,
        the experimental binding energy taken from the input file.
    position_ev:
        Where the peak is actually placed in the fit: ``reference_peak_ev -
        delta_exp_ev``, i.e. ``e_b_ev`` snapped to the rounding grid.
    delta_exp_ev:
        ``reference_peak_ev - e_b_ev``, rounded when rounding is on.  The
        ``Delta_exp`` column of PDF Table 4.
    reference_peak_ev:
        The experimental anchor this peak is referred to.
    is_reference:
        True for the metal-free peak that is fitted and then removed.
    in_fit:
        False for an environment that is extrapolated and reported but whose
        ``env_type`` is not the one being fitted.
    """

    label: str
    env_label: str
    env_type: str
    e_b_ev: float
    position_ev: float
    delta_exp_ev: float
    reference_peak_ev: float
    is_reference: bool = False
    in_fit: bool = True


@dataclass(frozen=True)
class DistributionResult:
    """The fitted distribution and everything it stood on.

    Attributes
    ----------
    peaks:
        The peaks that were fitted, in the order of ``weights``.
    reported_peaks:
        Environments that were extrapolated but not fitted, because their
        ``env_type`` is not the one being fitted.  PDF Table 4 lists these
        (the graphitic row) with a ``Delta_exp,graph`` and no percentage.
    weights:
        Fitted amplitudes, aligned with ``peaks``; non-negative, summing to 1.
        As fractions of the whole fitted envelope these are the "% of summed
        peak" column of PDF Table 4 once multiplied by 100.
    fractions:
        ``site_id -> percent`` after the reference peak is removed and the rest
        renormalised, with a site's several environments summed.  This is the
        published distribution.
    fractions_with_reference:
        The same, but before the reference peak is removed: percent of the whole
        fitted envelope, with the metal-free peak as an entry under its own
        label, summing to 100 over every peak.  Identical to ``fractions`` when
        no reference peak was fitted.
    r_squared:
        Fit quality against the area-normalised experimental peak.
    sigma_ev, fwhm_ev, lineshape, gamma_ev, solver:
        What the fit was made with, for the report's list of assumptions.
    fit:
        The underlying :class:`~sacdip.xps.fit.FitResult`.
    warnings:
        Unresolvable peak pairs and amplitudes driven to zero.
    """

    peaks: tuple[Peak, ...]
    reported_peaks: tuple[Peak, ...]
    weights: np.ndarray
    fractions: Mapping[str, float]
    fractions_with_reference: Mapping[str, float]
    r_squared: float
    sigma_ev: float
    fwhm_ev: float
    lineshape: str
    gamma_ev: float | None
    solver: str
    fit: fit_module.FitResult
    warnings: tuple[str, ...]

    @property
    def amplitudes_percent(self) -> tuple[float, ...]:
        """``weights`` as percentages, aligned with ``peaks``."""
        return tuple(100.0 * float(w) for w in self.weights)


# --------------------------------------------------------------------------
# Target preparation
# --------------------------------------------------------------------------
def normalise_area(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return ``y`` scaled to unit area under ``x``.

    The fit target must be area-normalised because the line shapes are: only
    then is a fitted amplitude a fractional peak area, and only then do the
    amplitudes summing to 1 mean what PDF Table 4's percentages say they mean.

    Raises
    ------
    DistributionError
        If ``x`` and ``y`` differ in length, if ``x`` is not strictly ascending
        (a descending spectrum integrates to a negative area, which would
        otherwise be reported as a background-subtraction problem), or if the
        spectrum encloses no positive area, which means it is not a peak and
        nothing can be read off it.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.shape != y.shape:
        raise DistributionError(
            "x and y differ in length: " + str(x.size) + " vs " + str(y.size)
        )
    if x.size > 1 and not np.all(np.diff(x) > 0.0):
        raise DistributionError(
            "the experimental peak must be ascending in x before it can be "
            "normalised; read it through sacdip.io.spectra.read_spectrum, which "
            "sorts and refuses a file that is neither ascending nor descending"
        )
    # scipy's trapezoid, not numpy's: the numpy spelling only exists from
    # numpy 2.0, and pyproject.toml supports numpy 1.24 upwards.  Guarded by
    # tests/test_hygiene.py::test_no_numpy_2_only_functions.
    area = float(trapezoid(y, x))
    if not area > 0.0:
        raise DistributionError(
            "the experimental peak encloses no positive area (got "
            + format(area, ".3e") + "); check the background subtraction and "
            "that the file is the deconvoluted component, not the raw spectrum"
        )
    return y / area


def shirley_background(
    x: np.ndarray, y: np.ndarray, *, n_iter: int = 40
) -> np.ndarray:
    """Return the iterative Shirley background of an ascending-``x`` spectrum.

    For the ``xps.background: raw`` branch of the input file.  The Pd example
    ships a spectrum the original authors had already Shirley-corrected and
    deconvoluted (``shirley_applied``), so this is not on the published path;
    it is here so that a user with a raw spectrum is not stuck.

    Ported from ``reviewer_response_sensitivity/xps_sensitivity.py``.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if x.shape != y.shape:
        raise DistributionError(
            "x and y differ in length: " + str(x.size) + " vs " + str(y.size)
        )
    if x.size < 2:
        raise DistributionError("need at least two points for a Shirley background")

    y_first, y_last = float(y[0]), float(y[-1])
    background = np.full_like(y, y_last)
    for _ in range(n_iter):
        integrand = np.clip(y - background, 0.0, None)
        cumulative = np.concatenate(
            [[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(x))]
        )
        total = cumulative[-1]
        if total <= 0.0:
            break
        background = y_last + (y_first - y_last) * (1.0 - cumulative / total)
    return background


# --------------------------------------------------------------------------
# Peak assembly
# --------------------------------------------------------------------------
def _snap(delta_ev: float, step_ev: float | None) -> float:
    """Round ``delta_ev`` onto a grid of ``step_ev``; ``None`` leaves it alone."""
    if step_ev is None:
        return float(delta_ev)
    if not step_ev > 0.0:
        raise DistributionError(
            "xps.round_positions_to_ev must be positive or absent; got "
            + format(step_ev, ".4f")
        )
    return float(np.round(float(delta_ev) / step_ev) * step_ev)


def build_peaks(
    binding_energies: Iterable[BindingEnergy],
    *,
    reference_peaks: Mapping[str, float],
    fit_peak: str,
    metal_free_reference: tuple[str, float] | None = None,
    round_positions_to_ev: float | None = 0.1,
) -> tuple[list[Peak], list[Peak]]:
    """Turn extrapolated binding energies into the peaks of PDF Eq. 9.

    Parameters
    ----------
    binding_energies:
        From :func:`sacdip.xps.extrapolate.binding_energies`.
    reference_peaks:
        ``xps.reference_peaks``: ``env_type -> experimental binding energy``.
        Every ``env_type`` present among the candidates must have one, because
        ``Delta_exp`` is undefined without it.
    fit_peak:
        ``xps.fit_peak``: which experimental peak the candidate peaks are
        fitted into.  Environments of another type go to the second return
        value instead.
    metal_free_reference:
        ``(label, binding_energy_ev)`` for the metal-free peak that is fitted
        and then removed.  ``None`` omits it, which changes the answer
        materially; the report must say so.
    round_positions_to_ev:
        Grid the positions are snapped to, by rounding ``Delta_exp`` and
        rebuilding the absolute energy.  ``None`` keeps the raw intercepts.

    Returns
    -------
    tuple
        ``(fitted, reported)``.  ``fitted`` is sorted by position, with the
        metal-free reference last, matching PDF Table 4's row order.

    Raises
    ------
    DistributionError
        If ``fit_peak`` has no entry in ``reference_peaks``, if an environment's
        ``env_type`` has none, or if no candidate peak is left to fit.
    """
    if fit_peak not in reference_peaks:
        raise DistributionError(
            "xps.fit_peak is " + repr(fit_peak) + " but xps.reference_peaks has no "
            "entry for it; known peaks are "
            + (", ".join(sorted(reference_peaks)) or "none")
        )

    fitted: list[Peak] = []
    reported: list[Peak] = []
    for binding_energy in binding_energies:
        env_type = binding_energy.env_type
        anchor = reference_peaks.get(env_type)
        if anchor is None:
            raise DistributionError(
                binding_energy.site_id + " / " + binding_energy.env_label
                + " is of env_type " + repr(env_type) + ", which has no entry in "
                "xps.reference_peaks; known peaks are "
                + (", ".join(sorted(reference_peaks)) or "none")
            )
        delta = _snap(anchor - binding_energy.e_b_vbm_ev, round_positions_to_ev)
        peak = Peak(
            label=binding_energy.site_id,
            env_label=binding_energy.env_label,
            env_type=env_type,
            e_b_ev=binding_energy.e_b_vbm_ev,
            position_ev=anchor - delta,
            delta_exp_ev=delta,
            reference_peak_ev=float(anchor),
            is_reference=False,
            in_fit=env_type == fit_peak,
        )
        (fitted if peak.in_fit else reported).append(peak)

    if not fitted:
        raise DistributionError(
            "no candidate environment is of env_type " + repr(fit_peak)
            + ", so there is nothing to fit into that experimental peak"
        )

    fitted.sort(key=lambda p: (p.position_ev, p.label, p.env_label))

    if metal_free_reference is not None:
        label, energy_ev = metal_free_reference
        anchor = float(reference_peaks[fit_peak])
        delta = _snap(anchor - float(energy_ev), round_positions_to_ev)
        fitted.append(
            Peak(
                label=str(label),
                env_label="",
                env_type=fit_peak,
                e_b_ev=float(energy_ev),
                position_ev=anchor - delta,
                delta_exp_ev=delta,
                reference_peak_ev=anchor,
                is_reference=True,
                in_fit=True,
            )
        )

    return fitted, reported


def site_fractions(
    weights: Sequence[float] | np.ndarray,
    peaks: Sequence[Peak],
    *,
    keep_reference: bool = False,
) -> dict[str, float]:
    """Remove the reference peak, renormalise, and sum each site's peaks.

    Steps 4 and 5 of the module docstring, in that order.  Returns
    ``site_id -> percent``, summing to 100 over the non-reference peaks, in
    decreasing order of contribution.

    ``keep_reference`` skips step 4: the reference peak stays in under its own
    label and the percentages are of the whole fitted envelope.

    Generalised from
    ``reviewer_response_sensitivity/xps_sensitivity.py::two_site_fractions``,
    which hard-coded the two Pd labels; grouping is by ``Peak.label`` here, so
    any number of sites with any number of environments works.

    Raises
    ------
    DistributionError
        If no non-reference amplitude survived the fit -- the whole envelope was
        assigned to metal-free nitrogen, and there is no site distribution to
        report.
    """
    w = np.asarray(weights, float)
    if w.size != len(peaks):
        raise DistributionError(
            "weights and peaks differ in length: " + str(w.size) + " vs "
            + str(len(peaks))
        )

    kept = [keep_reference or not peak.is_reference for peak in peaks]
    total = float(sum(wi for wi, keep in zip(w, kept) if keep))
    if not total > 0.0:
        raise DistributionError(
            "every candidate amplitude was fitted to zero; the experimental peak "
            "was assigned entirely to the metal-free reference, so no site "
            "distribution can be reported"
        )

    summed: dict[str, float] = {}
    for weight, peak, keep in zip(w, peaks, kept):
        if not keep:
            continue
        summed[peak.label] = summed.get(peak.label, 0.0) + 100.0 * float(weight) / total
    return dict(sorted(summed.items(), key=lambda kv: (-kv[1], kv[0])))


def _effective_total_fwhm(
    lineshape: str, sigma_ev: float, gamma_ev: float | None, fix_total_fwhm: bool
) -> float:
    """Return the total FWHM in eV of the profile a fit will actually use.

    The resolution limit is a fraction of the *line's* width, so it has to be
    measured on the profile being fitted rather than on the input ``sigma_ev``.
    For a Gaussian, and for a Voigt whose total width is pinned, the two
    coincide.  They do not when a Voigt is given an explicit ``gamma_ev`` with
    ``fix_total_fwhm=False``: the profile is then wider than ``sigma_ev`` alone,
    and a sigma-based limit would understate it.
    """
    gaussian_fwhm = fwhm_from_sigma(sigma_ev)
    if lineshape == "gaussian":
        return gaussian_fwhm
    lorentzian_fwhm = 2.0 * (gamma_ev if gamma_ev else gaussian_fwhm / 2.0)
    if lineshape == "lorentzian":
        return lorentzian_fwhm
    if fix_total_fwhm:
        return gaussian_fwhm
    return voigt_fwhm(gaussian_fwhm, lorentzian_fwhm)


def _resolution_warnings(peaks: Sequence[Peak], total_fwhm_ev: float) -> list[str]:
    """Flag peak pairs the line width cannot separate, or barely can.

    The metal-free reference peak is included in the scan.  It is removed from
    the *distribution* after the fit, but while the fit is running it competes
    for area like any other peak -- in the published case it is the largest
    component and sits within the resolution limit of the leading candidate, and
    that is exactly the degeneracy the independent-shift corner exploits.
    Excluding it would hide the most consequential pair in the fit.
    """
    limit = RESOLUTION_LIMIT_PER_FWHM * total_fwhm_ev
    out: list[str] = []
    for left, right in itertools.combinations(peaks, 2):
        if left.label == right.label:
            continue  # same site: the two are summed anyway, so the split is moot
        separation = abs(left.position_ev - right.position_ev)
        if separation >= MARGINAL_RESOLUTION_FACTOR * limit:
            continue
        pair = (
            "peaks " + left.label + " (" + format(left.position_ev, ".2f")
            + " eV) and " + right.label + " (" + format(right.position_ev, ".2f")
            + " eV) are " + format(separation, ".2f") + " eV apart, "
        )
        context = (
            " the " + format(limit, ".2f") + " eV resolution limit at a total "
            "FWHM of " + format(total_fwhm_ev, ".2f") + " eV (PDF section 3.1)."
        )
        if separation < UNRESOLVABLE_RESOLUTION_FACTOR * limit:
            out.append(
                pair + "well inside" + context + " Their combined area is "
                "determined by the data but the split between them is not; "
                "report them together."
            )
        elif separation < limit:
            out.append(
                pair + "just below" + context + " The split between them is "
                "determined, but weakly: it is the first quantity a systematic "
                "binding-energy error moves."
            )
        else:
            out.append(
                pair + "only just above" + context + " The split between them "
                "is determined, but weakly: it is the first quantity a "
                "systematic binding-energy error moves."
            )
    return out


def distribution(
    x: np.ndarray,
    y: np.ndarray,
    peaks: Sequence[Peak],
    *,
    sigma_ev: float,
    lineshape: str = "gaussian",
    solver: str = "exact",
    gamma_ev: float | None = None,
    fix_total_fwhm: bool = True,
    reported_peaks: Sequence[Peak] = (),
    normalise: bool = True,
    shift_ev: float = 0.0,
) -> DistributionResult:
    """Fit PDF Eq. 9 and reduce it to a site distribution.

    Parameters
    ----------
    x, y:
        The experimental peak being fitted.  ``y`` is area-normalised here
        unless ``normalise`` is False (it already is).
    peaks:
        From :func:`build_peaks`, reference peak included.
    sigma_ev:
        ``xps.sigma_ev``, or the sigma of ``xps.fwhm_ev``.  The paper takes it
        from the FWHM of the Shirley-corrected experimental N-metal peak (PDF
        section 3.1).
    lineshape:
        ``xps.lineshape``: ``gaussian`` (published) or ``voigt``.
    solver:
        ``xps.solver``: ``exact`` (default, deterministic) or ``slsqp``.
        Ignored when the Voigt branch scans ``gamma_ev``, which always solves
        the amplitudes exactly at each step; the result reports ``exact``.
    gamma_ev:
        Lorentzian half-width for the Voigt branch.  ``None`` scans it, which
        with ``fix_total_fwhm`` is the PDF Figure S11 construction.
    fix_total_fwhm:
        Voigt only: keep the total FWHM at the Gaussian fit's
        ``2 sqrt(2 ln 2) * sigma_ev``, so that a Gaussian-vs-Voigt comparison
        isolates the line shape from the width.
    reported_peaks:
        Carried through to the result unchanged; the second return value of
        :func:`build_peaks`.
    shift_ev:
        A coherent shift applied to every peak position.  Used by
        :func:`sensitivity`; zero on the published path.

    Raises
    ------
    DistributionError
        If there are no peaks, or if the fit leaves no candidate amplitude.
    """
    if not peaks:
        raise DistributionError("no peaks to fit")

    x = np.asarray(x, float)
    y = normalise_area(x, y) if normalise else np.asarray(y, float)
    positions = np.array([p.position_ev for p in peaks], float) + float(shift_ev)
    fwhm_ev = fwhm_from_sigma(sigma_ev)

    gamma_used: float | None = None
    if lineshape == "voigt" and gamma_ev is None:
        if not fix_total_fwhm:
            raise DistributionError(
                "a Voigt fit needs either an explicit gamma_ev or "
                "fix_total_fwhm=True, which pins the total width and scans gamma"
            )
        result, gamma_used = fit_module.fit_voigt_gamma(
            x, y, positions, total_fwhm_ev=fwhm_ev
        )
    else:
        try:
            shape: Shape = make_shape(
                lineshape,
                sigma_ev,
                gamma_ev=gamma_ev or 0.0,
                total_fwhm_ev=fwhm_ev if (lineshape == "voigt" and fix_total_fwhm) else None,
            )
        except LineshapeError as error:
            raise DistributionError(str(error)) from None
        gamma_used = gamma_ev
        result = fit_module.solve(x, y, positions, shape, solver=solver)

    fractions = site_fractions(result.weights, peaks)
    fractions_with_reference = site_fractions(
        result.weights, peaks, keep_reference=True
    )

    warnings = _resolution_warnings(
        list(peaks),
        _effective_total_fwhm(lineshape, sigma_ev, gamma_used, fix_total_fwhm),
    )
    zeroed = [
        peak.label + " / " + (peak.env_label or "reference")
        for index, peak in enumerate(peaks)
        if index not in result.support
    ]
    if zeroed:
        warnings.append(
            "the fit assigned no area to " + ", ".join(zeroed)
            + "; an amplitude at exactly zero is a boundary solution, not a "
            "measurement that the environment is absent"
        )

    return DistributionResult(
        peaks=tuple(peaks),
        reported_peaks=tuple(reported_peaks),
        weights=result.weights,
        fractions=fractions,
        fractions_with_reference=fractions_with_reference,
        r_squared=result.r_squared,
        sigma_ev=float(sigma_ev),
        fwhm_ev=fwhm_ev,
        lineshape=lineshape,
        gamma_ev=gamma_used,
        solver=result.solver,
        fit=result,
        warnings=tuple(warnings),
    )


# --------------------------------------------------------------------------
# Sensitivity (PDF section 3.1, Table S3, Figure 3 shading)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SensitivityRow:
    """One perturbed refit.

    Attributes
    ----------
    group:
        ``coherent``, ``width``, ``combined`` or ``independent``.
    variant:
        Human-readable description, for the report table.
    shift_ev:
        Coherent shift applied to every peak, in eV.  Zero for the ``width``
        group and meaningless for ``independent``, which uses ``shifts``.
    sigma_ev:
        The width used.
    shifts:
        Per-peak shifts for the ``independent`` group, aligned with the peaks;
        ``None`` elsewhere.
    fractions:
        The resulting distribution.
    fractions_with_reference:
        The same before the reference peak is removed
        (:attr:`DistributionResult.fractions_with_reference`).
    r_squared:
        Fit quality of the perturbed fit.  Worth reading: several perturbed
        fits agree with experiment *better* than the published one, which is
        the point of the exercise.
    """

    group: str
    variant: str
    shift_ev: float
    sigma_ev: float
    shifts: tuple[float, ...] | None
    fractions: Mapping[str, float]
    fractions_with_reference: Mapping[str, float]
    r_squared: float


@dataclass(frozen=True)
class SensitivityResult:
    """The published sensitivity analysis.

    Attributes
    ----------
    reference:
        The unperturbed fit.
    rows:
        Every perturbed refit, in the order they were run.
    envelope:
        ``site_id -> (low, high)`` over the **one-at-a-time** sweeps: the
        coherent binding-energy shifts and the width variations, each applied
        alone, together with the reference fit.  This is the range PDF section
        3.1 reports, and the reason it is defined this way rather than over
        everything is spelled out in :func:`sensitivity`.
    envelope_with_reference:
        The same one-at-a-time span over ``fractions_with_reference``, so the
        metal-free peak has a range too.
    combined_extremes:
        ``site_id -> (low, high)`` over the combined shift x width grid.  Wider
        than ``envelope``; its lower corner is the paper's separately reported
        worst case.
    independent_extremes:
        ``site_id -> (low, high)`` over the 2^n corners of independent +-delta
        shifts.  Much wider still: the decomposition is close to
        non-identifiable at this level of binding-energy accuracy.
    warnings:
        Carried from the reference fit, plus anything the sweep itself found.
    """

    reference: DistributionResult
    rows: tuple[SensitivityRow, ...]
    envelope: Mapping[str, tuple[float, float]]
    envelope_with_reference: Mapping[str, tuple[float, float]]
    combined_extremes: Mapping[str, tuple[float, float]]
    independent_extremes: Mapping[str, tuple[float, float]]
    warnings: tuple[str, ...]

    def rows_in(self, group: str) -> tuple[SensitivityRow, ...]:
        """Return the rows of one ``group``."""
        return tuple(row for row in self.rows if row.group == group)


def _span(
    fractions: Iterable[Mapping[str, float]], labels: Sequence[str]
) -> dict[str, tuple[float, float]]:
    """Return ``label -> (min, max)`` over a series of distributions."""
    collected: dict[str, list[float]] = {label: [] for label in labels}
    for entry in fractions:
        for label in labels:
            collected[label].append(float(entry.get(label, 0.0)))
    return {label: (min(values), max(values)) for label, values in collected.items()}


def sensitivity(
    x: np.ndarray,
    y: np.ndarray,
    peaks: Sequence[Peak],
    *,
    sigma_ev: float,
    be_uncertainty_ev: float = 0.1,
    sigma_fractions: Sequence[float] = DEFAULT_SIGMA_FRACTIONS,
    lineshape: str = "gaussian",
    solver: str = "exact",
    reported_peaks: Sequence[Peak] = (),
) -> SensitivityResult:
    """Re-run the fit under the perturbations PDF section 3.1 reports.

    Four groups, matching work plan section 3's mapping of
    ``xps_sensitivity.py::run``:

    ``coherent``
        Every peak shifted together by ``+-be_uncertainty_ev``.  The Delta-SCF
        error is systematic across chemically similar sites, so this is the
        physically expected perturbation.
    ``width``
        ``sigma`` scaled by each of ``sigma_fractions``.  PDF section 3.1: "the
        largest divergence from the best-fit distribution is observed by
        perturbing the peak width by +10 %".
    ``combined``
        The full grid of ``coherent`` x ``width``, varying the two dominant
        systematic errors at once.
    ``independent``
        All ``2^n`` corners of ``+-be_uncertainty_ev`` applied to each peak
        separately.  Reported through ``independent_extremes``; its extreme is
        the near-total redistribution PDF section 3.1 warns about.

    **On the envelope.**  ``envelope`` spans the reference fit and the
    ``coherent`` and ``width`` groups only -- each perturbation applied alone.
    That is what reproduces the range PDF section 3.1 reports: its upper bound
    is the widened-sigma row and its lower bound is the positive coherent shift.
    The ``combined`` grid reaches further -- its positive-shift, narrowed-sigma
    corner is the worst case the paper reports *separately* -- so folding it
    into ``envelope`` would silently widen the published range.  A report
    quoting a range must say which of the three it is quoting.

    Monte-Carlo propagation is out of scope for v1 (work plan section 8,
    question 5).

    Raises
    ------
    DistributionError
        If ``be_uncertainty_ev`` is negative, or a perturbed fit is unusable.
    """
    if be_uncertainty_ev < 0.0:
        raise DistributionError(
            "xps.be_uncertainty_ev must not be negative; got "
            + format(be_uncertainty_ev, ".4f")
        )

    x = np.asarray(x, float)
    y_normalised = normalise_area(x, y)

    def run(
        shift_ev: float = 0.0,
        sigma: float | None = None,
        shifts: Sequence[float] | None = None,
    ) -> DistributionResult:
        """Refit under one perturbation: a coherent shift, a width, or per-peak shifts."""
        if shifts is None:
            return distribution(
                x, y_normalised, peaks,
                sigma_ev=sigma if sigma is not None else sigma_ev,
                lineshape=lineshape, solver=solver,
                normalise=False, shift_ev=shift_ev,
            )
        moved = [
            Peak(**{**peak.__dict__, "position_ev": peak.position_ev + float(d)})
            for peak, d in zip(peaks, shifts)
        ]
        return distribution(
            x, y_normalised, moved,
            sigma_ev=sigma if sigma is not None else sigma_ev,
            lineshape=lineshape, solver=solver, normalise=False,
        )

    reference = distribution(
        x, y_normalised, peaks,
        sigma_ev=sigma_ev, lineshape=lineshape, solver=solver,
        reported_peaks=reported_peaks, normalise=False,
    )
    labels = list(reference.fractions)
    labels_with_reference = list(reference.fractions_with_reference)

    rows: list[SensitivityRow] = []
    one_at_a_time: list[Mapping[str, float]] = [reference.fractions]
    one_at_a_time_with_reference: list[Mapping[str, float]] = [
        reference.fractions_with_reference
    ]

    shifts_to_try = (
        (-be_uncertainty_ev, be_uncertainty_ev) if be_uncertainty_ev > 0.0 else ()
    )
    for shift in shifts_to_try:
        result = run(shift_ev=shift)
        rows.append(
            SensitivityRow(
                group="coherent",
                variant="all peaks shifted " + format(shift, "+.2f") + " eV",
                shift_ev=float(shift), sigma_ev=float(sigma_ev), shifts=None,
                fractions=result.fractions,
                fractions_with_reference=result.fractions_with_reference,
                r_squared=result.r_squared,
            )
        )
        one_at_a_time.append(result.fractions)
        one_at_a_time_with_reference.append(result.fractions_with_reference)

    for fraction in sigma_fractions:
        sigma = float(sigma_ev) * (1.0 + float(fraction))
        result = run(sigma=sigma)
        rows.append(
            SensitivityRow(
                group="width",
                variant="sigma " + format(sigma, ".3f") + " eV ("
                + format(100.0 * fraction, "+.0f") + " %, FWHM "
                + format(GAUSSIAN_FWHM_PER_SIGMA * sigma, ".2f") + " eV)",
                shift_ev=0.0, sigma_ev=sigma, shifts=None,
                fractions=result.fractions,
                fractions_with_reference=result.fractions_with_reference,
                r_squared=result.r_squared,
            )
        )
        one_at_a_time.append(result.fractions)
        one_at_a_time_with_reference.append(result.fractions_with_reference)

    combined: list[Mapping[str, float]] = []
    for shift in shifts_to_try:
        for fraction in sigma_fractions:
            sigma = float(sigma_ev) * (1.0 + float(fraction))
            result = run(shift_ev=shift, sigma=sigma)
            rows.append(
                SensitivityRow(
                    group="combined",
                    variant="all peaks " + format(shift, "+.2f") + " eV and sigma "
                    + format(sigma, ".3f") + " eV ("
                    + format(100.0 * fraction, "+.0f") + " %)",
                    shift_ev=float(shift), sigma_ev=sigma, shifts=None,
                    fractions=result.fractions,
                    fractions_with_reference=result.fractions_with_reference,
                    r_squared=result.r_squared,
                )
            )
            combined.append(result.fractions)

    independent: list[Mapping[str, float]] = []
    if be_uncertainty_ev > 0.0:
        for signs in itertools.product((-1.0, 1.0), repeat=len(peaks)):
            shifts = tuple(be_uncertainty_ev * s for s in signs)
            result = run(shifts=shifts)
            rows.append(
                SensitivityRow(
                    group="independent",
                    variant="independent " + ", ".join(
                        peak.label + " " + format(d, "+.2f")
                        for peak, d in zip(peaks, shifts)
                    ),
                    shift_ev=float("nan"), sigma_ev=float(sigma_ev), shifts=shifts,
                    fractions=result.fractions,
                    fractions_with_reference=result.fractions_with_reference,
                    r_squared=result.r_squared,
                )
            )
            independent.append(result.fractions)

    return SensitivityResult(
        reference=reference,
        rows=tuple(rows),
        envelope=_span(one_at_a_time, labels),
        envelope_with_reference=_span(
            one_at_a_time_with_reference, labels_with_reference
        ),
        combined_extremes=_span(combined or one_at_a_time, labels),
        independent_extremes=_span(independent or one_at_a_time, labels),
        warnings=reference.warnings,
    )
