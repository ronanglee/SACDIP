"""Area-normalised XPS line shapes.

Every shape here is a callable ``f(dx)`` returning the profile evaluated at an
offset ``dx`` from its own centre, normalised so that ``int f(dx) d(dx) = 1``.
Area normalisation is what makes the fitted amplitudes of
:mod:`sacdip.xps.fit` directly interpretable as the "% of summed peak" column of
PDF Table 4: with unit-area shapes the weight *is* the peak area, and peak areas
are what the distribution is read off from (PDF section 2.1.3).

The Gaussian is the published default (PDF section 3.1).  The Voigt profile is
offered with its *total* FWHM pinned, which is how PDF Figure S11 was produced:
the Lorentzian width is fitted and the Gaussian width is adjusted to keep the
total FWHM at the Gaussian fit's own value, "so that any differences between
the two fits arise solely from the line shape".

Ported from ``reviewer_response_sensitivity/xps_sensitivity.py::make_shape``.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.special import voigt_profile
from scipy.stats import norm

from ..errors import SacdipError

#: A profile: offset from the peak centre in eV -> amplitude density in 1/eV.
Shape = Callable[[np.ndarray], np.ndarray]

#: FWHM of a Gaussian divided by its sigma: 2 * sqrt(2 ln 2).
GAUSSIAN_FWHM_PER_SIGMA: float = 2.0 * math.sqrt(2.0 * math.log(2.0))

#: Line shapes ``make_shape`` accepts, in the order the input file documents.
LINESHAPES: tuple[str, ...] = ("gaussian", "voigt", "lorentzian")

#: Gaussian standard deviation below which a shape is refused.  Far narrower
#: than any core-level line, and it keeps ``norm.pdf`` away from a zero scale.
MIN_SIGMA_EV: float = 1e-6


class LineshapeError(SacdipError, ValueError):
    """A line shape cannot be built from the parameters as given."""


def sigma_from_fwhm(fwhm_ev: float) -> float:
    """Return the Gaussian sigma of a peak whose FWHM is ``fwhm_ev``.

    This is the ``sigma_ev: from_fwhm`` branch of the input file: PDF section 3.1
    quotes its sigma as coming "from the FWHM of the Shirley corrected
    experimental" N-metal peak, so the input file may state either one.
    """
    if not fwhm_ev > 0.0:
        raise LineshapeError("FWHM must be positive; got " + format(fwhm_ev, ".4f"))
    return float(fwhm_ev) / GAUSSIAN_FWHM_PER_SIGMA


def fwhm_from_sigma(sigma_ev: float) -> float:
    """Return the FWHM of a Gaussian of standard deviation ``sigma_ev``."""
    if not sigma_ev > 0.0:
        raise LineshapeError("sigma must be positive; got " + format(sigma_ev, ".4f"))
    return float(sigma_ev) * GAUSSIAN_FWHM_PER_SIGMA


def voigt_fwhm(gaussian_fwhm_ev: float, lorentzian_fwhm_ev: float) -> float:
    """Return the total FWHM of a Voigt profile (Olivero-Longbothum, 0.02 % max error).

        f_V ~= 0.5346 f_L + sqrt(0.2166 f_L^2 + f_G^2)
    """
    f_l = float(lorentzian_fwhm_ev)
    f_g = float(gaussian_fwhm_ev)
    return 0.5346 * f_l + math.sqrt(0.2166 * f_l**2 + f_g**2)


def gaussian_fwhm_for_total(total_fwhm_ev: float, lorentzian_fwhm_ev: float) -> float:
    """Invert :func:`voigt_fwhm` for the Gaussian FWHM.

    Returns the ``f_G`` that, combined with ``f_L``, gives ``total_fwhm_ev``.
    When ``f_L`` alone already exceeds the requested total the inversion has no
    real root and ``0.0`` is returned, leaving the caller to clamp: that is the
    edge of the gamma scan of :func:`sacdip.xps.fit.fit_voigt`, not an error.
    """
    f_l = float(lorentzian_fwhm_ev)
    value = (float(total_fwhm_ev) - 0.5346 * f_l) ** 2 - 0.2166 * f_l**2
    return math.sqrt(value) if value > 0.0 else 0.0


def gaussian(sigma_ev: float) -> Shape:
    """Return a unit-area Gaussian of standard deviation ``sigma_ev``.

    The published line shape (PDF Eq. 9, section 3.1).
    """
    sigma = float(sigma_ev)
    if not sigma >= MIN_SIGMA_EV:
        raise LineshapeError(
            "gaussian sigma must be at least " + format(MIN_SIGMA_EV, ".0e")
            + " eV; got " + format(sigma, ".6f")
        )
    return lambda dx: norm.pdf(dx, loc=0.0, scale=sigma)


def lorentzian(gamma_ev: float) -> Shape:
    """Return a unit-area Lorentzian of half-width at half-maximum ``gamma_ev``.

    Built as a Voigt profile with a vanishing Gaussian width rather than from
    the closed form, so that it shares the numerics of :func:`voigt` exactly and
    a Gaussian-vs-Lorentzian comparison cannot pick up an implementation
    difference along the way.
    """
    gamma = float(gamma_ev)
    if not gamma > 0.0:
        raise LineshapeError(
            "lorentzian gamma must be positive; got " + format(gamma, ".6f")
        )
    return lambda dx: voigt_profile(dx, MIN_SIGMA_EV, gamma)


def voigt(
    sigma_ev: float, gamma_ev: float, *, total_fwhm_ev: float | None = None
) -> Shape:
    """Return a unit-area Voigt profile.

    Parameters
    ----------
    sigma_ev:
        Gaussian standard deviation.  Ignored when ``total_fwhm_ev`` is given.
    gamma_ev:
        Lorentzian half-width at half-maximum.
    total_fwhm_ev:
        When given, the Gaussian width is *derived* so that the total FWHM of
        the profile equals this value, rather than taken from ``sigma_ev``.
        This is the PDF Figure S11 construction: the total width is pinned to
        the Gaussian fit's own total width so that the Gaussian-vs-Voigt
        comparison isolates the line shape from the width.
    """
    gamma = float(gamma_ev)
    if gamma < 0.0:
        raise LineshapeError(
            "voigt gamma must not be negative; got " + format(gamma, ".6f")
        )
    if total_fwhm_ev is None:
        sigma = float(sigma_ev)
        if not sigma >= MIN_SIGMA_EV:
            raise LineshapeError(
                "voigt sigma must be at least " + format(MIN_SIGMA_EV, ".0e")
                + " eV; got " + format(sigma, ".6f")
            )
    else:
        if not total_fwhm_ev > 0.0:
            raise LineshapeError(
                "voigt total FWHM must be positive; got "
                + format(total_fwhm_ev, ".6f")
            )
        gaussian_fwhm = gaussian_fwhm_for_total(total_fwhm_ev, 2.0 * gamma)
        sigma = max(gaussian_fwhm / GAUSSIAN_FWHM_PER_SIGMA, MIN_SIGMA_EV)
    return lambda dx: voigt_profile(dx, sigma, gamma)


def make_shape(
    kind: str,
    sigma_ev: float,
    *,
    gamma_ev: float = 0.0,
    total_fwhm_ev: float | None = None,
) -> Shape:
    """Return the line shape named by ``kind``.

    ``kind`` is the input file's ``xps.lineshape``.  ``gamma_ev`` and
    ``total_fwhm_ev`` are ignored by the Gaussian branch, so a caller sweeping
    line shapes can pass the same arguments to all three.

    Raises
    ------
    LineshapeError
        If ``kind`` is not one of :data:`LINESHAPES`, or if the parameters that
        branch needs are unusable.
    """
    if kind == "gaussian":
        return gaussian(sigma_ev)
    if kind == "lorentzian":
        gamma = gamma_ev if gamma_ev > 0.0 else fwhm_from_sigma(sigma_ev) / 2.0
        return lorentzian(gamma)
    if kind == "voigt":
        return voigt(sigma_ev, gamma_ev, total_fwhm_ev=total_fwhm_ev)
    raise LineshapeError(
        "unknown lineshape " + repr(kind) + "; expected one of "
        + ", ".join(LINESHAPES)
    )
