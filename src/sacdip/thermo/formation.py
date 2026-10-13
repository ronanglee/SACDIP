"""Formation free energies of candidate sites, and the Boltzmann check.

This is step [A] of the identification pipeline (work plan section 1.1) and the
*only* screening criterion: a candidate site is kept when its formation free
energy with respect to graphene is at or below zero (PDF section 2.1.1, Table 3
caption).  The XANES R-factor of step [B] is reported next to it and never
filters.

Everything the formation energy needs is read from ``performance.db``:

=========================  ==================================================
quantity                   where it comes from
=========================  ==================================================
E of a candidate site      the site's ``clean`` row, ``energy_ev``
E(graphene), mu_C          the ``_ref``/``graphene`` row: ``energy_ev`` divided
                           by the number of C atoms in its stored structure
mu_M                       the ``_ref``/``<metal>_ref`` row, ``energy_ev``
mu_N, mu_H                 derived here from the ``_ref`` gas rows via
                           :mod:`sacdip.thermo.nist`
=========================  ==================================================

No structure name, energy or chemical potential is written into this module
(work plan section 9 rule 1).  ``mu_M`` in particular is a database row, not a
literal: the baseline hard-coded its metal potential as a module constant,
and that is exactly what makes the baseline single-metal.

Temperature convention: every function here takes the *synthesis* temperature,
which is the input file's ``sample.synthesis_temperature_c``.  It is the T of
Eq. 3, of the gas-phase G(T), and of the Eq. 10 Boltzmann populations.  It is
never the experiment temperature, which belongs to the performance calculation
(work plan Phase 6).  No function in this module defaults it.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

from ..constants import CELSIUS_TO_KELVIN, KB_EV_PER_K, STANDARD_TEMPERATURE_K
from ..db import query, schema
from ..errors import SacdipError
from . import nist

#: The ``adsorbate`` value of the row holding a candidate site's bare structure.
CLEAN_ADSORBATE: str = "clean"

#: The ``adsorbate`` value of the graphene sheet that Eq. 2 references.
GRAPHENE_REFERENCE: str = "graphene"

#: Suffix marking the ``_ref`` row that carries the metal chemical potential.
METAL_REFERENCE_SUFFIX: str = "_ref"


class FormationError(SacdipError, ValueError):
    """``performance.db`` lacks a reference or a site row that Eq. 2 needs."""


@dataclass(frozen=True)
class ChemicalPotentials:
    """The chemical potentials entering Eq. 2, and what they were built from.

    Attributes
    ----------
    mu_c_ev:
        Carbon chemical potential, E(graphene) / N_C.
    mu_metal_ev:
        Metal chemical potential, straight from the ``<metal>_ref`` row.
    mu_n_ev:
        Nitrogen chemical potential from Eq. 3 at ``nh3_richness_n``.
    mu_h_ev:
        Hydrogen chemical potential, G(H2)/2 (PDF section 2.1.1).
    gas_free_energies_ev:
        G(T) of each gas reference, for the report.
    graphene_energy_ev, graphene_carbon_count:
        The graphene reference itself, so Eq. 2's ``E(C_e)`` term and ``mu_C``
        are traceable to one row.
    nh3_richness_n, synthesis_temperature_c:
        The two adjustable inputs, carried so that a result can state them.
    metal:
        The metal whose ``_ref`` row supplied ``mu_metal_ev``.
    reference_solvation:
        The solvation treatment of the ``_ref`` rows these potentials were built
        from.  Compare it with the solvation of the site energies before
        reading a Delta G_f: mixing the two is a defect unless it is stated.
    """

    mu_c_ev: float
    mu_metal_ev: float
    mu_n_ev: float
    mu_h_ev: float
    gas_free_energies_ev: Mapping[str, float]
    graphene_energy_ev: float
    graphene_carbon_count: int
    nh3_richness_n: float
    synthesis_temperature_c: float
    metal: str
    reference_solvation: str = "vacuum"


@dataclass(frozen=True)
class FormationEnergy:
    """The formation free energy of one candidate site.

    Attributes
    ----------
    site_id:
        The canonical site key.
    dg_f_ev:
        Delta G_f from Eq. 2, in eV.  The screening criterion is ``<= 0``.
    composition:
        Element symbol -> count in the site's stored structure.
    solvation:
        The solvation treatment of the row the energy came from.
    energy_ev:
        The site's DFT total energy, for the report's audit trail.
    base_site:
        ``None`` when the energy is the site's own.  Under
        ``screening.dgf_base_only`` an adsorbate-bearing site carries its
        bare base's energy, and this names that base; ``composition`` and
        ``energy_ev`` are then the base's (see
        :func:`formation_energies_from_bases`).
    """

    site_id: str
    dg_f_ev: float
    composition: Mapping[str, int]
    solvation: str
    energy_ev: float
    base_site: str | None = None

    @property
    def passes_screen(self) -> bool:
        """True when the site satisfies the PDF section 2.1.1 criterion."""
        return self.dg_f_ev <= 0.0


def nitrogen_chemical_potential_ev(
    gas_free_energies_ev: Mapping[str, float], nh3_richness_n: float
) -> float:
    """Return mu_N(n) in eV from paper Eq. 3.

    Eq. 3 reads

        mu_N(n) = n * [G(NH3) - 3/2 G(H2)] + 1/2 * [(1 - n) * G(N2)]

    where ``n`` is the adjustable NH3-richness of the synthesis: ``n > 2`` is an
    NH3-rich atmosphere.  The published Pd analysis states the ``n`` and the
    synthesis temperature it used, and the mu_N they give (PDF section 3.1,
    Fig. 1 caption); both inputs come from the input file, and the published
    value is asserted in ``tests/test_thermo.py``.

    Both terms are implemented.  The N2 term is retained deliberately: the
    baseline ``thermo_sensitivity.py::chemical_potentials`` carries a docstring
    claiming the manuscript omits it, but that comment refers to an earlier
    draft -- the published Eq. 3 has it, and dropping it does not reproduce the
    published mu_N or the Table 3 formation energies.

    Sensitivity: d(mu_N)/dn is of order one eV per unit ``n``, so the
    formation-energy gap between a site and its ``+1N`` counterpart moves by
    minus that per unit ``n``.  For the Pd case the gap between the two sites
    that are identified is about thirty times smaller than the shift a single
    unit of ``n`` would cause, which is why ``n`` is the most consequential
    number in the input file and why the report must state it.
    """
    g_nh3 = gas_free_energies_ev["NH3"]
    g_h2 = gas_free_energies_ev["H2"]
    g_n2 = gas_free_energies_ev["N2"]
    return nh3_richness_n * (g_nh3 - 1.5 * g_h2) + 0.5 * (
        (1.0 - nh3_richness_n) * g_n2
    )


def hydrogen_chemical_potential_ev(
    gas_free_energies_ev: Mapping[str, float]
) -> float:
    """Return mu_H = G(H2)/2 in eV (PDF section 2.1.1)."""
    return gas_free_energies_ev["H2"] / 2.0


def _reference_rows(
    path: str | Path, solvation: str
) -> tuple[dict[str, query.Row], str]:
    """Return ``({adsorbate: Row}, solvation_used)`` for the ``_ref`` rows.

    Falls back to ``vacuum`` with a warning when the requested treatment has no
    reference rows; see :func:`chemical_potentials`.
    """
    everything: dict[str, dict[str, query.Row]] = {}
    for row in query.iter_rows(
        path, with_atoms=True, site_id=schema.REFERENCE_SITE_ID
    ):
        everything.setdefault(str(row["solvation"]), {})[
            str(row["adsorbate"])
        ] = row

    if not everything:
        raise FormationError(
            str(path) + " has no " + repr(schema.REFERENCE_SITE_ID)
            + " rows; the formation energy has nothing to reference"
        )
    if solvation in everything:
        return everything[solvation], solvation
    if "vacuum" not in everything:
        raise FormationError(
            str(path) + " has no " + repr(schema.REFERENCE_SITE_ID)
            + " rows with solvation " + repr(solvation) + " and none with "
            "'vacuum' to fall back to; available: "
            + ", ".join(sorted(everything))
        )
    warnings.warn(
        "performance.db has no " + repr(schema.REFERENCE_SITE_ID) + " rows with "
        "solvation " + repr(solvation) + ", so the chemical potentials -- "
        "graphene, the metal and the gases -- come from the vacuum references. "
        "A Delta G_f computed from " + repr(solvation) + " site energies "
        "against vacuum references mixes two treatments; the report must say "
        "so (work plan Phase 6 gate).",
        RuntimeWarning,
        stacklevel=3,
    )
    return everything["vacuum"], "vacuum"


def _kvp(row: query.Row, key: str, adsorbate: str) -> float:
    """Return a required numeric kvp of a reference row, or explain its absence.

    Without this a gas row that was built without ``zpe_ev`` raises a bare
    ``KeyError('zpe_ev')`` from deep inside the free-energy call, which says
    nothing about which row is at fault or how to repair it.
    """
    try:
        return float(row[key])
    except KeyError:
        raise FormationError(
            "the " + repr(schema.REFERENCE_SITE_ID) + "/" + repr(adsorbate)
            + " row (id " + str(row.id) + ") has no " + repr(key)
            + ", which G(" + adsorbate + ", T) needs. Rebuild the database "
            "with scripts/build_dbs.py perf; the manifest carries the "
            "zero-point and enthalpy corrections for each gas reference."
        ) from None


def _require(rows: Mapping[str, query.Row], adsorbate: str, why: str) -> query.Row:
    """Return one reference row, or explain what its absence blocks."""
    try:
        return rows[adsorbate]
    except KeyError:
        raise FormationError(
            "performance.db has no " + repr(schema.REFERENCE_SITE_ID) + "/"
            + repr(adsorbate) + " row, which " + why
            + ". Rebuild the database with scripts/build_dbs.py perf; the "
            "reference entries are listed in the manifest."
        ) from None


def _check_enthalpy_offset_temperature(row: query.Row, species: str) -> None:
    """Warn if a gas row's ``cp_ev`` was evaluated away from the NIST reference.

    ``cp_ev`` is used as H(T_ref) - H(0), the constant that puts the NIST
    enthalpy column -- which is referenced to the thermochemical standard
    temperature -- onto the DFT zero.  A row whose ``corr_temperature_k`` is
    some other temperature carries a different quantity, and adding it to the
    tabulated enthalpy change would double-count part of the heating.  The
    shipped references are all at the standard temperature, so this is silent
    today; it exists so that a database built elsewhere cannot quietly produce
    a wrong mu_N.
    """
    stored = row.get("corr_temperature_k")
    if stored is None:
        return
    if abs(float(stored) - STANDARD_TEMPERATURE_K) > 1.0:
        warnings.warn(
            "the " + species + " reference row records corr_temperature_k = "
            + format(float(stored), ".2f") + " K, but its cp_ev is used as the "
            "enthalpy offset from the NIST reference temperature ("
            + format(STANDARD_TEMPERATURE_K, ".2f")
            + " K). G(" + species + ", T) will be wrong by the difference. "
            "Rebuild the gas references with corrections at the standard "
            "temperature.",
            RuntimeWarning,
            stacklevel=3,
        )


def chemical_potentials(
    performance_db: str | Path,
    *,
    metal: str,
    nh3_richness_n: float,
    synthesis_temperature_c: float,
    solvation: str = "vacuum",
) -> ChemicalPotentials:
    """Build every chemical potential Eq. 2 needs from ``performance.db``.

    Parameters
    ----------
    performance_db:
        Path to ``performance.db``.
    metal:
        The sample's metal, e.g. ``Pd``.  Its potential is read from the
        ``<metal>_ref`` row.
    nh3_richness_n:
        The adjustable ``n`` of Eq. 3, from ``sample.nh3_richness_n``.
    synthesis_temperature_c:
        From ``sample.synthesis_temperature_c``.  No default.
    solvation:
        Which ``_ref`` rows to build the potentials from.  A treatment with no
        reference rows at all falls back to ``vacuum`` **with a warning** rather
        than failing, because the published Table 3 is a vacuum quantity and
        most databases will only ever carry vacuum references; but the fallback
        is recorded in ``reference_solvation`` so that a caller computing a
        solvated Delta G_f can see that its references are not solvated.

    Notes
    -----
    Phase 6's stability analysis repeats Eq. 2 with implicit-solvation site
    energies.  Its QA gate asks that *all* terms, the graphene reference
    included, use solvated energies or that the deviation be documented.  This
    is that documentation: pass ``solvation="implicit"`` once the database
    carries solvated reference rows, and until it does, a solvated Delta G_f is
    solvated site energies against vacuum references and says so.

    Raises
    ------
    FormationError
        If a reference row is missing, or the graphene reference has no stored
        structure to count carbon atoms in.
    """
    rows, reference_solvation = _reference_rows(performance_db, solvation)

    graphene = _require(
        rows, GRAPHENE_REFERENCE, "Eq. 2 references for both E(C_e) and mu_C"
    )
    if graphene.atoms is None:
        raise FormationError(
            "the graphene reference row has no stored structure, so mu_C = "
            "E(graphene)/N_C cannot be formed"
        )
    carbon_count = sum(
        1 for s in graphene.atoms.get_chemical_symbols() if s == "C"
    )
    if carbon_count == 0:
        raise FormationError(
            "the graphene reference structure holds no carbon atoms"
        )
    graphene_energy = float(graphene["energy_ev"])
    mu_c = graphene_energy / carbon_count

    metal_row = _require(
        rows,
        metal + METAL_REFERENCE_SUFFIX,
        "supplies mu_" + metal + " for Eq. 2",
    )
    mu_metal = float(metal_row["energy_ev"])

    gas: dict[str, float] = {}
    for species in nist.SPECIES:
        row = _require(
            rows, species, "supplies G(" + species + ", T) for Eq. 3"
        )
        _check_enthalpy_offset_temperature(row, species)
        gas[species] = nist.gas_free_energy_ev(
            species,
            energy_ev=_kvp(row, "energy_ev", species),
            zpe_ev=_kvp(row, "zpe_ev", species),
            enthalpy_offset_ev=_kvp(row, "cp_ev", species),
            temperature_c=synthesis_temperature_c,
        )

    return ChemicalPotentials(
        mu_c_ev=mu_c,
        mu_metal_ev=mu_metal,
        mu_n_ev=nitrogen_chemical_potential_ev(gas, nh3_richness_n),
        mu_h_ev=hydrogen_chemical_potential_ev(gas),
        gas_free_energies_ev=dict(sorted(gas.items())),
        graphene_energy_ev=graphene_energy,
        graphene_carbon_count=carbon_count,
        nh3_richness_n=float(nh3_richness_n),
        synthesis_temperature_c=float(synthesis_temperature_c),
        metal=metal,
        reference_solvation=reference_solvation,
    )


def formation_energy_ev(
    composition: Mapping[str, int],
    energy_ev: float,
    potentials: ChemicalPotentials,
) -> float:
    """Return Delta G_f of one structure in eV, from paper Eq. 2.

    Eq. 2 reads

        Delta G_f = E(M_a N_b C_c H_d) - E(C_e)
                    + (e - c) mu_C - a mu_M - b mu_N - d mu_H

    i.e. the site's energy measured against the graphene sheet, with every atom
    that is not part of that sheet paid for at its own chemical potential and
    every carbon vacancy credited at mu_C.

    ``composition`` is the element -> count mapping of the site's structure;
    elements the expression does not name contribute nothing, which is checked
    by the caller rather than silently ignored here.
    """
    carbon = int(composition.get("C", 0))
    nitrogen = int(composition.get("N", 0))
    hydrogen = int(composition.get("H", 0))
    metal_count = int(composition.get(potentials.metal, 0))

    dg = energy_ev - potentials.graphene_energy_ev
    dg += (potentials.graphene_carbon_count - carbon) * potentials.mu_c_ev
    dg -= metal_count * potentials.mu_metal_ev
    dg -= nitrogen * potentials.mu_n_ev
    dg -= hydrogen * potentials.mu_h_ev
    return dg


def formation_energies(
    performance_db: str | Path,
    potentials: ChemicalPotentials,
    *,
    solvation: str = "vacuum",
    only: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
) -> dict[str, FormationEnergy]:
    """Return ``{site_id: FormationEnergy}`` for every candidate site.

    One ``clean`` row per site is used.  ``solvation`` selects which treatment;
    the published Table 3 values are the ``vacuum`` ones, and Phase 6's
    stability analysis repeats this with ``implicit`` (work plan Phase 6).

    Parameters
    ----------
    performance_db:
        Path to ``performance.db``.
    potentials:
        From :func:`chemical_potentials`, built at the synthesis temperature.
    solvation:
        ``vacuum`` or ``implicit``.
    only:
        If non-empty, read only these ``site_id`` values.
    exclude:
        Drop these ``site_id`` values, after ``only``.

    Notes
    -----
    ``only`` and ``exclude`` are row filters on the database: they decide which
    formation energies are computed at all.  They are **not** the input file's
    ``screening.sites.include`` / ``exclude``, which are additive overrides on
    the *passing* set and belong to :func:`sacdip.xanes.screen.screen`.  Wiring
    the YAML key into ``only`` would turn the published three-site sensitivity
    case into a one-site run (work plan section 6.2).

    Raises
    ------
    FormationError
        If no site has a ``clean`` row under ``solvation``, if a row has no
        stored structure, or if a structure holds an element Eq. 2 cannot price.
    """
    keep = set(only) if only else None
    drop = set(exclude) if exclude else set()
    priced = {"C", "N", "H", potentials.metal}

    out: dict[str, FormationEnergy] = {}
    for row in query.iter_rows(
        performance_db,
        with_atoms=True,
        with_data=False,
        adsorbate=CLEAN_ADSORBATE,
        solvation=solvation,
    ):
        site = row.site_id
        if site == schema.REFERENCE_SITE_ID:
            continue
        if keep is not None and site not in keep:
            continue
        if site in drop:
            continue
        if row.atoms is None:
            raise FormationError(
                "performance.db row " + str(row.id) + " (" + site
                + ") has no stored structure, so its composition is unknown"
            )
        composition = dict(Counter(row.atoms.get_chemical_symbols()))
        unpriced = sorted(set(composition) - priced)
        if unpriced:
            raise FormationError(
                "site " + site + " contains " + ", ".join(unpriced)
                + ", which Eq. 2 has no chemical potential for (it prices "
                + ", ".join(sorted(priced)) + ")"
            )
        out[site] = FormationEnergy(
            site_id=site,
            dg_f_ev=formation_energy_ev(
                composition, float(row["energy_ev"]), potentials
            ),
            composition=composition,
            solvation=str(row["solvation"]),
            energy_ev=float(row["energy_ev"]),
        )

    if not out:
        raise FormationError(
            "performance.db has no " + repr(CLEAN_ADSORBATE) + " rows with "
            "solvation " + repr(solvation)
            + (
                " matching the requested sites"
                if keep is not None or drop
                else ""
            )
        )
    return dict(sorted(out.items()))


#: Separator between a base site_id and its adsorbate suffix: ``X_O2`` is ``X``
#: carrying ``O2``.  ``+`` is not one -- ``X+1N`` is a different structure, not
#: an adsorbate state.
ADSORBATE_SEPARATOR: str = "_"


def base_site_of(site_id: str, bases: Sequence[str]) -> str | None:
    """Return the base of ``site_id`` among ``bases``, or ``None``.

    The base is the longest ``b`` in ``bases`` for which ``site_id`` is
    ``b + "_" + <suffix>``.  Longest wins so that ``X_porp_O2`` maps to
    ``X_porp`` rather than to an ``X`` that happens to exist.  A site is never
    its own base.
    """
    matches = [
        b for b in bases
        if b != site_id and site_id.startswith(b + ADSORBATE_SEPARATOR)
    ]
    return max(matches, key=len) if matches else None


def formation_energies_from_bases(
    performance_db: str | Path,
    potentials: ChemicalPotentials,
    site_ids: Sequence[str],
    *,
    solvation: str = "vacuum",
) -> tuple[dict[str, FormationEnergy], dict[str, str]]:
    """Return Delta G_f computed on bare structures only, inherited by the rest.

    This is ``screening.dgf_base_only``.  Eq. 2 is evaluated only for the
    *base* sites -- the ``clean`` rows whose ``site_id`` is not another clean
    row's ``site_id`` plus an ``_<adsorbate>`` suffix.  Every site in
    ``site_ids`` that is such a variant of a base (``X_O2`` and
    ``X_O2_bridge`` of ``X``) gets the base's Delta G_f, so it
    passes the screen exactly when its base does.  The adsorbate is treated as
    free once the site exists; its own binding energy is the performance
    stage's business, not the formation screen's.

    A variant's own ``clean`` row, if one exists, is ignored -- Eq. 2 has no
    chemical potential for the adsorbate's elements anyway.

    Returns
    -------
    tuple
        ``(energies, inherited)``: ``{site_id: FormationEnergy}`` over the
        bases and every variant that found one, ordered by ``site_id``; and
        ``{variant: base}`` for the variants.  A site in ``site_ids`` with
        neither its own base row nor a base is absent from both, as it would
        be from :func:`formation_energies`.
    """
    clean_ids = sorted(
        {
            row.site_id
            for row in query.iter_rows(
                performance_db,
                with_data=False,
                adsorbate=CLEAN_ADSORBATE,
                solvation=solvation,
            )
        }
        - {schema.REFERENCE_SITE_ID}
    )
    bases = [s for s in clean_ids if base_site_of(s, clean_ids) is None]
    if not bases:
        raise FormationError(
            "performance.db has no " + repr(CLEAN_ADSORBATE) + " rows with "
            "solvation " + repr(solvation) + " for a bare site"
        )
    energies = formation_energies(
        performance_db, potentials, solvation=solvation, only=bases
    )

    # Search the bases only: a variant added below must not become another
    # variant's base (X_O2_bridge -> X, not -> X_O2).
    priced = list(energies)
    inherited: dict[str, str] = {}
    for site in site_ids:
        if site in energies:
            continue
        base = base_site_of(site, priced)
        if base is None:
            continue
        energies[site] = replace(
            energies[base], site_id=site, base_site=base
        )
        inherited[site] = base
    return dict(sorted(energies.items())), dict(sorted(inherited.items()))


def passing_sites(
    energies: Mapping[str, FormationEnergy]
) -> list[str]:
    """Return the sites that pass the screen, ordered by increasing Delta G_f.

    The criterion is the PDF's, and the only one in v1: ``Delta G_f <= 0``
    (section 2.1.1, Table 3 caption).
    """
    passing = [e for e in energies.values() if e.passes_screen]
    return [e.site_id for e in sorted(passing, key=lambda e: e.dg_f_ev)]


def boltzmann_populations(
    energies: Mapping[str, float],
    *,
    synthesis_temperature_c: float,
    sites: Sequence[str] | None = None,
) -> dict[str, float]:
    """Return ``{site_id: fraction}`` from paper Eq. 10.

    Eq. 10 is the thermodynamic check of step [E]:

        P(i) = exp(-Delta G_f(i) / kB T) / sum_j exp(-Delta G_f(j) / kB T)

    evaluated at the *synthesis* temperature.  It supports the XPS distribution
    of step [D]; it does not replace it (PDF section 3.1).

    The smallest energy is subtracted before exponentiating.  That is an exact
    algebraic identity -- the offset cancels between numerator and denominator
    -- and it makes the sum safe for energies of any offset.  For the Pd data
    itself the unsubtracted exponents run from e^+42 to e^-113, which float64
    handles, so the subtraction changes nothing there; it matters as soon as
    the energies are not referenced near zero, and the test for it is
    translation invariance rather than this dataset.  The baseline notebook's
    comment says to do this and its code does not; the reviewer-response
    script does.

    Parameters
    ----------
    energies:
        ``{site_id: Delta G_f in eV}``.
    synthesis_temperature_c:
        From ``sample.synthesis_temperature_c``.  No default.
    sites:
        Restrict the population to this subset, renormalised over it.  The
        published 58/42 split is over the two sites that pass the screen, not
        over all nine (PDF section 3.1).

    Returns
    -------
    dict
        Fractions in ``[0, 1]`` summing to 1, ordered by decreasing population.

    Raises
    ------
    FormationError
        If ``sites`` names a site absent from ``energies``, or the set is empty.
    """
    keys = list(energies) if sites is None else list(sites)
    if not keys:
        raise FormationError("Boltzmann populations need at least one site")
    missing = [k for k in keys if k not in energies]
    if missing:
        raise FormationError(
            "no formation energy for " + ", ".join(missing)
            + "; cannot form the Boltzmann population"
        )

    kt = KB_EV_PER_K * (synthesis_temperature_c + CELSIUS_TO_KELVIN)
    if kt <= 0.0:
        raise FormationError(
            "synthesis temperature " + format(synthesis_temperature_c, ".2f")
            + " degC is at or below absolute zero"
        )

    lowest = min(energies[k] for k in keys)
    weights = {k: math.exp(-(energies[k] - lowest) / kt) for k in keys}
    total = sum(weights.values())
    populations = {k: w / total for k, w in weights.items()}
    return dict(
        sorted(populations.items(), key=lambda kv: (-kv[1], kv[0]))
    )


__all__ = [
    "ADSORBATE_SEPARATOR",
    "CLEAN_ADSORBATE",
    "ChemicalPotentials",
    "FormationEnergy",
    "FormationError",
    "GRAPHENE_REFERENCE",
    "base_site_of",
    "boltzmann_populations",
    "chemical_potentials",
    "formation_energies",
    "formation_energies_from_bases",
    "formation_energy_ev",
    "hydrogen_chemical_potential_ev",
    "nitrogen_chemical_potential_ev",
    "passing_sites",
]
