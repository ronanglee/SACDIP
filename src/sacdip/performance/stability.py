"""Stability of an identified site under the electrolyte: Delta G_f, both ways.

The screening half of the procedure (Phase 2) computes Eq. 2 from vacuum
energies, because that is what the published Table 3 reports.  A site that has
been identified is then asked a different question -- will it survive in the
cell? -- and the answer should be measured in the environment the cell provides.
So the same Eq. 2 is evaluated again from the implicit-solvent energies and both
numbers are reported side by side (work plan Phase 6).

**The two are not interchangeable and neither supersedes the other.**  The
vacuum value is the published one and the one the screen was run on; the
solvated value is the relevant one for an electrode.  Reporting only the second
would silently change a published table, and reporting only the first would
answer the wrong question, so :func:`compare` returns both with the difference
made explicit.

**The references are the honest weak point.**  Eq. 2 prices carbon against the
graphene sheet and the metal against its bulk, and neither was ever run in
implicit solvent -- there is one graphene row in ``performance.db`` and it is a
vacuum calculation.  A solvated Delta G_f therefore measures solvated site
energies against vacuum references, which is a mixed quantity: the solvation
energy of the *site* is in it and the solvation energy of the reference is not.
:func:`compare` says so in its warnings every single time rather than only when
something looks wrong, because nothing about the number looks wrong.
"""

from __future__ import annotations

import warnings as _warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from ..thermo import formation
from ..thermo.formation import ChemicalPotentials, FormationEnergy

#: The treatment the published Table 3 was computed in.
PUBLISHED_SOLVATION: str = "vacuum"

#: The treatment an electrode question should be asked in.
ELECTRODE_SOLVATION: str = "implicit"


@dataclass(frozen=True)
class SiteStability:
    """Delta G_f of one site in both treatments.

    Attributes
    ----------
    site_id:
        The canonical key.
    vacuum_ev:
        Delta G_f from the vacuum energies -- the published quantity.
    implicit_ev:
        Delta G_f from the implicit-solvent energies, or ``None`` when the site
        has no solvated clean slab.
    difference_ev:
        ``implicit_ev - vacuum_ev``, the net solvation stabilisation, or
        ``None``.  Negative means the solvent stabilises the site.
    """

    site_id: str
    vacuum_ev: float
    implicit_ev: float | None
    difference_ev: float | None


@dataclass(frozen=True)
class StabilityResult:
    """Both formation-energy tables and what separates them.

    Attributes
    ----------
    sites:
        ``site_id -> SiteStability``, sorted.
    reference_solvation:
        ``solvation -> the treatment the chemical potentials actually came
        from`` for each of the two runs.  Where these differ from the key, the
        run mixed treatments.
    without_solvated_energy:
        Sites that have no implicit-solvent clean slab, so no solvated
        Delta G_f could be formed.
    warnings:
        Everything the report must repeat, mixing disclosure first.
    """

    sites: Mapping[str, SiteStability]
    reference_solvation: Mapping[str, str]
    without_solvated_energy: tuple[str, ...]
    warnings: tuple[str, ...]


def compare(
    performance_db: str | Path,
    *,
    metal: str,
    nh3_richness_n: float,
    synthesis_temperature_c: float,
    only: Sequence[str] | None = None,
) -> StabilityResult:
    """Return Delta G_f of every site in both solvation treatments.

    Parameters
    ----------
    performance_db:
        Path to ``performance.db``.
    metal, nh3_richness_n, synthesis_temperature_c:
        As for :func:`sacdip.thermo.formation.chemical_potentials`.  The
        temperature here is the **synthesis** temperature and stays so: Eq. 2
        prices the atoms that went into making the site against the atmosphere
        it was made in.  The experiment temperature belongs to the ORR free
        energies and never enters this function.
    only:
        Restrict to these ``site_id`` values.  Ordinarily the identified sites.

    Raises
    ------
    sacdip.thermo.formation.FormationError
        If the vacuum references are absent, or a structure cannot be priced.
    """
    messages: list[str] = []
    tables: dict[str, dict[str, FormationEnergy]] = {}
    reference_solvation: dict[str, str] = {}

    for treatment in (PUBLISHED_SOLVATION, ELECTRODE_SOLVATION):
        potentials, caught = _potentials(
            performance_db,
            metal=metal,
            nh3_richness_n=nh3_richness_n,
            synthesis_temperature_c=synthesis_temperature_c,
            solvation=treatment,
        )
        reference_solvation[treatment] = potentials.reference_solvation
        messages.extend(caught)
        try:
            tables[treatment] = formation.formation_energies(
                performance_db, potentials, solvation=treatment, only=only
            )
        except formation.FormationError as error:
            if treatment == PUBLISHED_SOLVATION:
                raise
            messages.append(
                "no site has an implicit-solvent clean slab, so no solvated "
                "formation energy could be computed at all (" + str(error) + ")"
            )
            tables[treatment] = {}

    vacuum = tables[PUBLISHED_SOLVATION]
    implicit = tables[ELECTRODE_SOLVATION]
    sites = {
        site_id: SiteStability(
            site_id=site_id,
            vacuum_ev=entry.dg_f_ev,
            implicit_ev=(
                None
                if site_id not in implicit
                else implicit[site_id].dg_f_ev
            ),
            difference_ev=(
                None
                if site_id not in implicit
                else implicit[site_id].dg_f_ev - entry.dg_f_ev
            ),
        )
        for site_id, entry in sorted(vacuum.items())
    }
    without = tuple(site_id for site_id, s in sites.items() if s.implicit_ev is None)
    if without:
        messages.append(
            "no solvated formation energy for " + ", ".join(without)
            + ": these sites have no implicit-solvent clean slab, so their "
            "stability is reported in vacuum only and cannot be compared with "
            "the solvated sites"
        )
    if implicit and reference_solvation[ELECTRODE_SOLVATION] != ELECTRODE_SOLVATION:
        messages.insert(
            0,
            "the solvated Delta G_f measures implicit-solvent site energies "
            "against " + repr(reference_solvation[ELECTRODE_SOLVATION])
            + " references: graphene, the bulk metal and the gases were never "
            "run in implicit solvent. The site's solvation energy is therefore "
            "in the number and the references' is not, so the solvated column "
            "is a mixed quantity -- read the vacuum-to-solvated difference as "
            "an indication, not as a solvation energy.",
        )
    return StabilityResult(
        sites=sites,
        reference_solvation=dict(sorted(reference_solvation.items())),
        without_solvated_energy=without,
        warnings=tuple(dict.fromkeys(messages)),
    )


def _potentials(
    performance_db: str | Path, **kwargs: object
) -> tuple[ChemicalPotentials, list[str]]:
    """Build the chemical potentials, capturing the reference-mixing warning.

    :func:`~sacdip.thermo.formation.chemical_potentials` reports a missing
    solvated reference through :mod:`warnings`, which suits a library call but
    leaves nothing for the report to print.  Catching it here turns it into a
    string the pipeline can carry, without changing the behaviour every other
    caller already relies on.
    """
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        potentials = formation.chemical_potentials(performance_db, **kwargs)  # type: ignore[arg-type]
    return potentials, [str(w.message) for w in caught]


__all__ = [
    "ELECTRODE_SOLVATION",
    "PUBLISHED_SOLVATION",
    "SiteStability",
    "StabilityResult",
    "compare",
]
