"""The two limiting-potential envelopes, as functions of the one descriptor.

The work plan asks for **one** figure carrying both the 4- and the 2-electron
limiting potentials against Delta G(OOH*), with each identified site on it and
the ensemble as a weighted point.  This module computes what that figure draws;
:func:`sacdip.plotting.volcano_figure` draws it.  Nothing here reads a database.

An envelope is what a site *could* reach at a given descriptor if it obeyed the
scaling relations exactly:

    U_L(4e-) = min(4.92 - dG_OOH, dG_OOH - 3.2)    peak 0.86 V at 4.06 eV
    U_L(2e-) = min(4.92 - dG_OOH, dG_OOH - 3.52)   peak 0.70 V at 4.22 eV

The left leg is shared -- it is the same first reduction, O2 + (H+ + e-) ->
OOH*, in both reactions -- so the two envelopes coincide for every weak-binding
site and separate only on the strong-binding side.  The 2-electron peak is the
lower of the two and sits at the 2-electron equilibrium potential exactly,
because a peroxide catalyst that obeys scaling can at best be thermoneutral.

**A site is drawn at its own computed U_L, not on the envelope**, and the two
are different numbers.  The 4-electron envelope's right leg assumes
dG(OH*) = dG(OOH*) - 3.2 eV, whereas a site's U_L(4e-) is a minimum over four
steps built from three separately computed free energies.  A site therefore
lands on or below the envelope, and the gap is how far its own scaling departs
from the universal one -- which is worth seeing rather than hiding by plotting
the envelope value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..constants import (
    DG_OOH_2E_LEG_EV,
    DG_OOH_OH_SCALING_EV,
    DG_ORR_4E_TOTAL_EV,
)
from .orr import Ensemble, OrrResult, SitePerformance

#: Points used to sample each envelope.  The envelopes are piecewise linear, so
#: this is about drawing a clean corner, not about accuracy.
ENVELOPE_POINTS: int = 401

#: How far either side of the plotted sites the envelopes extend, in eV, when
#: the caller does not give a range.
ENVELOPE_MARGIN_EV: float = 0.6


@dataclass(frozen=True)
class VolcanoPoint:
    """One site on the volcano.

    Attributes
    ----------
    label:
        What to write beside it: the ``site_id``, or ``ensemble``.
    descriptor_ev:
        Delta G(OOH*).
    u_l_4e_v, u_l_2e_v:
        The site's own limiting potentials, or ``None``.
    selectivity:
        ``2e``, ``4e``, ``tie`` or ``unknown``.
    weight:
        The site's fraction of the sample, or ``None`` for a site plotted
        without a weight and for the ensemble point itself.
    is_ensemble:
        ``True`` for the single weighted point.
    """

    label: str
    descriptor_ev: float
    u_l_4e_v: float | None
    u_l_2e_v: float | None
    selectivity: str
    weight: float | None
    is_ensemble: bool


@dataclass(frozen=True)
class Volcano:
    """Everything the one performance figure needs.

    Attributes
    ----------
    descriptor_ev:
        The abscissa the envelopes are sampled on.
    envelope_4e_v, envelope_2e_v:
        The two envelopes on that abscissa.
    points:
        The sites, then the ensemble if there is one.
    peak_4e, peak_2e:
        ``(descriptor, U_L)`` of each envelope's maximum, in closed form rather
        than as the largest sample.
    """

    descriptor_ev: tuple[float, ...]
    envelope_4e_v: tuple[float, ...]
    envelope_2e_v: tuple[float, ...]
    points: tuple[VolcanoPoint, ...]
    peak_4e: tuple[float, float]
    peak_2e: tuple[float, float]


def envelope_4e_v(descriptor_ev: float) -> float:
    """Return the scaling-relation 4-electron limiting potential in V."""
    return min(
        DG_ORR_4E_TOTAL_EV - descriptor_ev,
        descriptor_ev - DG_OOH_OH_SCALING_EV,
    )


def envelope_2e_v(descriptor_ev: float) -> float:
    """Return the 2-electron limiting potential in V at this descriptor.

    Exact rather than an envelope: the 2-electron path has only the two steps
    and both are fixed by Delta G(OOH*), so this *is* ``U_L(2e-)`` for any site
    at that descriptor.
    """
    return min(
        DG_ORR_4E_TOTAL_EV - descriptor_ev,
        descriptor_ev - DG_OOH_2E_LEG_EV,
    )


def build(
    result: OrrResult,
    *,
    weights: Mapping[str, float] | None = None,
    descriptor_range: tuple[float, float] | None = None,
    points: int = ENVELOPE_POINTS,
) -> Volcano:
    """Return the volcano of one :class:`~sacdip.performance.orr.OrrResult`.

    Parameters
    ----------
    result:
        A finished step [F].
    weights:
        ``site_id -> fraction`` for the marker sizes and the labels; the
        ensemble point comes from ``result.ensemble`` and not from these.
    descriptor_range:
        Abscissa limits in eV.  By default the sites' own span, widened by
        :data:`ENVELOPE_MARGIN_EV` and always wide enough to contain both
        peaks, so the figure shows the shape rather than a piece of one leg.
    points:
        Samples across that range.

    Raises
    ------
    ValueError
        If ``points`` is less than two, or the range is empty or inverted.
    """
    if points < 2:
        raise ValueError("an envelope needs at least two points; got " + str(points))

    plotted = _points(result, weights)
    low, high = _range(plotted, descriptor_range)
    step = (high - low) / (points - 1)
    abscissa = tuple(low + step * i for i in range(points))

    return Volcano(
        descriptor_ev=abscissa,
        envelope_4e_v=tuple(envelope_4e_v(x) for x in abscissa),
        envelope_2e_v=tuple(envelope_2e_v(x) for x in abscissa),
        points=plotted,
        peak_4e=_peak(DG_OOH_OH_SCALING_EV),
        peak_2e=_peak(DG_OOH_2E_LEG_EV),
    )


def _peak(leg_offset_ev: float) -> tuple[float, float]:
    """Return ``(descriptor, U_L)`` where the two legs of an envelope cross.

    ``4.92 - x = x - offset`` gives ``x = (4.92 + offset) / 2``, so the peak is
    in closed form and does not depend on how finely the envelope was sampled.
    """
    descriptor = (DG_ORR_4E_TOTAL_EV + leg_offset_ev) / 2.0
    return descriptor, DG_ORR_4E_TOTAL_EV - descriptor


def _points(
    result: OrrResult, weights: Mapping[str, float] | None
) -> tuple[VolcanoPoint, ...]:
    """Return the site markers and, when there is one, the ensemble marker."""
    out: list[VolcanoPoint] = []
    for site_id, site in sorted(result.sites.items()):
        if site.descriptor_ev is None:
            continue
        out.append(_site_point(site, None if weights is None else weights.get(site_id)))
    ensemble = result.ensemble
    if ensemble is not None and ensemble.descriptor_ev is not None:
        out.append(_ensemble_point(ensemble))
    return tuple(out)


def _site_point(site: SitePerformance, weight: float | None) -> VolcanoPoint:
    """Return the marker for one site."""
    return VolcanoPoint(
        label=site.site_id,
        descriptor_ev=float(site.descriptor_ev),
        u_l_4e_v=site.u_l_4e_v,
        u_l_2e_v=site.u_l_2e_v,
        selectivity=site.selectivity,
        weight=None if weight is None else float(weight),
        is_ensemble=False,
    )


def _ensemble_point(ensemble: Ensemble) -> VolcanoPoint:
    """Return the marker for the weighted mixture."""
    return VolcanoPoint(
        label="ensemble",
        descriptor_ev=float(ensemble.descriptor_ev),
        u_l_4e_v=ensemble.u_l_4e_v,
        u_l_2e_v=ensemble.u_l_2e_v,
        selectivity=ensemble.selectivity,
        weight=None,
        is_ensemble=True,
    )


def _range(
    points: Sequence[VolcanoPoint], given: tuple[float, float] | None
) -> tuple[float, float]:
    """Return the abscissa limits, defaulting to the sites plus both peaks."""
    if given is not None:
        low, high = float(given[0]), float(given[1])
        if not high > low:
            raise ValueError(
                "descriptor_range must be increasing; got "
                + format(low, ".4g") + " to " + format(high, ".4g")
            )
        return low, high
    interesting = [_peak(DG_OOH_OH_SCALING_EV)[0], _peak(DG_OOH_2E_LEG_EV)[0]]
    interesting.extend(p.descriptor_ev for p in points)
    return min(interesting) - ENVELOPE_MARGIN_EV, max(interesting) + ENVELOPE_MARGIN_EV


__all__ = [
    "ENVELOPE_MARGIN_EV",
    "ENVELOPE_POINTS",
    "Volcano",
    "VolcanoPoint",
    "build",
    "envelope_2e_v",
    "envelope_4e_v",
]
