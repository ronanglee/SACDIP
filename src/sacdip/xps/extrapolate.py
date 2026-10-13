"""Extrapolated Delta-SCF core-level binding energies: step [C] of the pipeline.

A finite cluster cut out of an extended M-N-C sheet does not have the sheet's
core-level binding energy: the screening response of the missing environment
falls off like the inverse cluster radius, so the cluster value approaches the
extended-system value as ``N^(-1/2)`` in the number of atoms.  PDF Eqs. 6-7
therefore fit

    E_cluster(N) = E_XPS + m / sqrt(N)

over a series of cluster sizes and take the intercept at ``N -> infinity`` as
the binding energy to compare with experiment.

Three per-cluster schemes are defined by the paper, all built from ADF total
("Bond") energies of three runs on the same geometry:

===========  ===============================================  =================
PDF Eq.      definition                                        this module
===========  ===============================================  =================
Eq. 4        ``E_{N-1}^ch - E_{N-1}^gs``  (VBM scheme)          :func:`binding_energy_vbm`
Eq. 5        ``E_{N-1}^ch - E_N^gs - eps_max``                  :func:`binding_energy_epsilon_max`
Eq. 8        ``E_{N-1}^ch - E_N^gs``      (gas-phase)           :func:`binding_energy_gas`
===========  ===============================================  =================

``E_{N-1}^ch`` is the ``hole`` run (core hole, one electron removed),
``E_{N-1}^gs`` the ``valence_hole`` run (the same electron removed from the
valence band instead) and ``E_N^gs`` the neutral ``sp`` run.

**The VBM scheme is the primary one** and the only one that is fitted: PDF
section 2.2 uses it exclusively and reports MAE 0.10 eV against experiment,
against 0.16 eV for the eps_max scheme (PDF Table 1).  The eps_max intercept is
computed and carried in :class:`BindingEnergy` for the report, and the gas-phase
scheme is offered for the small-molecule validation set only.

Rule 4.4.3 of the work plan: an environment needs all three run types at three
or more cluster sizes, otherwise its extrapolation is skipped with a warning
rather than fitted through two points.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..db import schema
from ..db.link import Candidate, Environment
from ..errors import SacdipError

#: Degree of the polynomial in ``N^(-1/2)``: PDF Eq. 6 is a straight line.
FIT_DEGREE: int = 1


class ExtrapolationError(SacdipError, ValueError):
    """An environment's binding energy cannot be extrapolated as asked."""


@dataclass(frozen=True)
class BindingEnergy:
    """One unique core-excited environment's extrapolated binding energy.

    One of these is one row of PDF Table 4 and one panel of PDF Figure S10.

    Attributes
    ----------
    site_id, env_label, env_type:
        Which environment of which candidate this is, and which experimental
        reference peak applies to it (``pyridinic`` / ``graphitic`` / ...).
    excited_element, core_level:
        What was excited, e.g. ``N`` and ``1s``.
    e_b_vbm_ev:
        The PDF Eq. 6-7 intercept of the Eq. 4 series: the reported
        ``E_B^VBM``.  This is the number that becomes a peak position.
    slope_vbm_ev:
        The fitted ``m`` of ``E_XPS + m / sqrt(N)``, in eV.  Reported because
        its sign and size say how converged the cluster series is; it is not
        used downstream.
    r_squared_vbm:
        Coefficient of determination of the straight-line fit.  A poor value
        means the series is not in the asymptotic regime and the intercept
        should not be trusted, whatever its tolerance.
    e_b_epsilon_max_ev:
        The Eq. 5 intercept, or ``None`` when the ``sp`` rows carry no HOMO
        eigenvalues.  Stored, never fitted with (PDF section 2.2).
    cluster_sizes:
        The ``cluster_index`` values used, ascending.
    natoms:
        Atom count of each of those clusters, in the same order.
    e_b_vbm_per_cluster, e_b_epsilon_max_per_cluster:
        The per-cluster values the fits were made through, same order.  Kept so
        that the report can draw PDF Figure S10 without recomputing anything,
        and so that a test can check the fit rather than trust it.
    """

    site_id: str
    env_label: str
    env_type: str
    excited_element: str
    core_level: str
    e_b_vbm_ev: float
    slope_vbm_ev: float
    r_squared_vbm: float
    e_b_epsilon_max_ev: float | None
    cluster_sizes: tuple[int, ...]
    natoms: tuple[int, ...]
    e_b_vbm_per_cluster: tuple[float, ...]
    e_b_epsilon_max_per_cluster: tuple[float, ...] | None

    @property
    def key(self) -> tuple[str, str]:
        """``(site_id, env_label)``, the identity of this environment."""
        return self.site_id, self.env_label


def binding_energy_vbm(hole_ev: float, valence_hole_ev: float) -> float:
    """Return ``E_B^VBM`` for one cluster: PDF Eq. 4.

        E_B^VBM = E_{N-1}^ch - E_{N-1}^gs

    Both runs carry the same charge, so the reference level cancels and the
    difference is the core-level binding energy referred to the valence-band
    maximum.  The result is positive and of the order of the core level itself
    (~398 eV for N 1s); a negative result means the two run types were swapped.
    """
    return float(hole_ev) - float(valence_hole_ev)


def binding_energy_gas(hole_ev: float, sp_ev: float) -> float:
    """Return ``E_B^gas`` for one cluster: PDF Eq. 8.

        E_B^gas = E_{N-1}^ch - E_N^gs

    The neutral-reference difference, appropriate to an isolated molecule.  The
    paper uses it for the small-molecule validation set only; it is not part of
    the M-N-C identification pipeline.
    """
    return float(hole_ev) - float(sp_ev)


def binding_energy_epsilon_max(
    hole_ev: float, sp_ev: float, homo_alpha_ev: float, homo_beta_ev: float
) -> float:
    """Return ``E_B^eps_max`` for one cluster: PDF Eq. 5.

        E_B^eps_max = E_{N-1}^ch - E_N^gs - eps_max

    ``eps_max`` is the highest occupied eigenvalue of the neutral ``sp`` run,
    averaged over the two spin channels, as the cluster's stand-in for the
    valence-band maximum.

    Sign convention: ADF prints that eigenvalue as a *negative* number (an
    occupied level below the vacuum reference), while ``eps_max`` in Eq. 5 is
    the positive distance below vacuum, so ``eps_max = -mean(HOMO)`` and the
    arithmetic below reduces to ``hole - sp + mean(HOMO)``.  That is exactly
    what the baseline notebook cell 5 evaluates
    (``hole - sp + (homo_spin_a + homo_spin_b) / 2``); this function is written
    in the paper's sign convention so that the docstring and Eq. 5 agree.
    """
    epsilon_max = -0.5 * (float(homo_alpha_ev) + float(homo_beta_ev))
    return float(hole_ev) - float(sp_ev) - epsilon_max


def extrapolate(
    natoms: Sequence[int] | np.ndarray, e_b_ev: Sequence[float] | np.ndarray
) -> tuple[float, float, float]:
    """Fit PDF Eq. 6 and return ``(intercept, slope, r_squared)``.

    The regressor is ``N^(-1/2)``, not ``N^(-1)``: the paper's Eqs. 6-7 are in
    the inverse square root, and the intercept is the ``N -> infinity`` limit
    (Eq. 7).  (The baseline notebook's
    ``plot_extrapolation_e_max_vs_lischner`` uses ``N^(-1)``; that variant is a
    draft-era alternative and is not what the published numbers came from.)

    ``r_squared`` is ``1`` for an exact two-point fit, which is why rule 4.4.3
    demands at least three cluster sizes before an intercept is reported.

    Raises
    ------
    ExtrapolationError
        If fewer than two points are given, if the two sequences differ in
        length, if any atom count is not positive, or if every cluster has the
        same size (the straight line is then vertical and has no intercept).
    """
    n = np.asarray(natoms, dtype=float)
    y = np.asarray(e_b_ev, dtype=float)
    if n.shape != y.shape:
        raise ExtrapolationError(
            "natoms and e_b_ev differ in length: "
            + str(n.size) + " vs " + str(y.size)
        )
    if n.size < 2:
        raise ExtrapolationError(
            "need at least two cluster sizes to extrapolate; got " + str(n.size)
        )
    if np.any(n <= 0.0):
        raise ExtrapolationError("every cluster must have a positive atom count")
    if not np.all(np.isfinite(y)):
        raise ExtrapolationError("binding energies must all be finite")

    x = n**-0.5
    if np.ptp(x) == 0.0:
        raise ExtrapolationError(
            "every cluster has the same size, so the fit has no intercept"
        )

    slope, intercept = np.polyfit(x, y, deg=FIT_DEGREE)
    residual = y - (slope * x + intercept)
    total = y - y.mean()
    denominator = float(np.sum(total**2))
    r_squared = 1.0 if denominator == 0.0 else 1.0 - float(np.sum(residual**2)) / denominator
    return float(intercept), float(slope), float(r_squared)


def environment_binding_energy(
    site_id: str,
    environment: Environment,
    *,
    min_cluster_sizes: int = schema.MIN_CLUSTER_SIZES,
) -> BindingEnergy:
    """Extrapolate one :class:`~sacdip.db.link.Environment` to ``N -> infinity``.

    Only cluster indices with all three run types are used; a cluster missing
    one of them cannot give an Eq. 4 difference at all.

    Raises
    ------
    ExtrapolationError
        If fewer than ``min_cluster_sizes`` cluster indices are complete (work
        plan rule 4.4.3).  :func:`binding_energies` turns this into a warning
        and skips the environment; it is an error here so that a caller asking
        for one specific environment cannot get silence.
    """
    sizes = environment.complete_sizes
    if len(sizes) < min_cluster_sizes:
        raise ExtrapolationError(
            site_id + " / " + environment.env_label + ": only " + str(len(sizes))
            + " complete cluster size(s) " + repr(sizes) + ", need "
            + str(min_cluster_sizes) + " to extrapolate (work plan rule 4.4.3)"
        )

    natoms: list[int] = []
    vbm: list[float] = []
    epsilon_max: list[float] = []
    have_epsilon_max = True

    for index in sizes:
        runs = environment.runs[index]
        natoms.append(environment.natoms(index))
        hole = float(runs["hole"]["bond_energy_ev"])
        vbm.append(binding_energy_vbm(hole, runs["valence_hole"]["bond_energy_ev"]))

        sp = runs.get("sp")
        alpha = sp.get("homo_alpha_ev") if sp is not None else None
        beta = sp.get("homo_beta_ev") if sp is not None else None
        if alpha is None or beta is None:
            have_epsilon_max = False
        elif have_epsilon_max:
            epsilon_max.append(
                binding_energy_epsilon_max(
                    hole, sp["bond_energy_ev"], float(alpha), float(beta)
                )
            )

    intercept, slope, r_squared = extrapolate(natoms, vbm)

    e_b_epsilon_max: float | None = None
    if have_epsilon_max and len(epsilon_max) == len(natoms):
        e_b_epsilon_max = extrapolate(natoms, epsilon_max)[0]

    return BindingEnergy(
        site_id=site_id,
        env_label=environment.env_label,
        env_type=environment.env_type,
        excited_element=environment.excited_element,
        core_level=environment.core_level,
        e_b_vbm_ev=intercept,
        slope_vbm_ev=slope,
        r_squared_vbm=r_squared,
        e_b_epsilon_max_ev=e_b_epsilon_max,
        cluster_sizes=tuple(sizes),
        natoms=tuple(natoms),
        e_b_vbm_per_cluster=tuple(vbm),
        e_b_epsilon_max_per_cluster=tuple(epsilon_max) if e_b_epsilon_max is not None else None,
    )


def binding_energies(
    candidates: Iterable[Candidate],
    *,
    site_ids: Sequence[str] | None = None,
    min_cluster_sizes: int = schema.MIN_CLUSTER_SIZES,
) -> tuple[list[BindingEnergy], list[str]]:
    """Extrapolate every environment of the selected candidates.

    Parameters
    ----------
    candidates:
        From :func:`sacdip.db.link.resolve_candidates`.
    site_ids:
        Restrict to these sites, in this order; ``None`` takes every candidate
        in the order given.  The pipeline passes
        :attr:`sacdip.xanes.screen.ScreenResult.passing` here, so that only
        sites that survived the thermodynamic screen are extrapolated.
    min_cluster_sizes:
        Rule 4.4.3 threshold.

    Returns
    -------
    tuple
        ``(binding_energies, warnings)``.  Results are sorted by
        ``e_b_vbm_ev``, which is the order PDF Table 4 lists them in and the
        order the peaks are built in.  ``warnings`` names every environment
        that had to be skipped, and every site that was asked for and not
        found; nothing is ever dropped silently.

    Raises
    ------
    ExtrapolationError
        If no environment at all could be extrapolated -- the distribution fit
        has nothing to stand on and continuing would only fail later and less
        clearly.
    """
    by_site = {candidate.site_id: candidate for candidate in candidates}
    wanted = list(site_ids) if site_ids is not None else list(by_site)

    results: list[BindingEnergy] = []
    warnings: list[str] = []

    for site_id in wanted:
        candidate = by_site.get(site_id)
        if candidate is None:
            warnings.append(
                site_id + " has no rows in xps_clusters.db, so it contributes no "
                "peak to the distribution"
            )
            continue
        if not candidate.environments:
            warnings.append(site_id + " has no core-excited environments")
            continue
        for env_label in sorted(candidate.environments):
            environment = candidate.environments[env_label]
            try:
                results.append(
                    environment_binding_energy(
                        site_id, environment, min_cluster_sizes=min_cluster_sizes
                    )
                )
            except ExtrapolationError as error:
                warnings.append(str(error))

    if not results:
        raise ExtrapolationError(
            "no environment could be extrapolated for "
            + (", ".join(wanted) if wanted else "any site")
            + "; " + ("; ".join(warnings) if warnings else "no candidates were given")
        )

    results.sort(key=lambda be: (be.e_b_vbm_ev, be.site_id, be.env_label))
    return results, warnings


def by_environment_type(
    binding_energies_: Iterable[BindingEnergy],
) -> Mapping[str, list[BindingEnergy]]:
    """Group extrapolated environments by ``env_type``.

    The distribution is fitted into one experimental peak at a time (the input
    file's ``xps.fit_peak``), so the pyridinic environments and the graphitic
    ones are never mixed into the same fit.
    """
    grouped: dict[str, list[BindingEnergy]] = {}
    for binding_energy in binding_energies_:
        grouped.setdefault(binding_energy.env_type, []).append(binding_energy)
    return grouped
