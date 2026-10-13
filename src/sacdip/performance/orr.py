"""The oxygen reduction reaction on an identified site: Delta G, U_L, selectivity.

Step [F] of the procedure.  Everything here is the computational hydrogen
electrode of Noerskov et al. (J. Phys. Chem. B 108 (2004) 17886): each
(H+ + e-) pair is priced as 1/2 G(H2) at 0 V vs RHE, so a proton-electron
transfer at potential U costs an extra -eU and no solvated proton ever has to be
computed.

**The adsorbate free energies are referenced to H2 and H2O, never to O2.**

    Delta G(OOH*) = G(OOH*) - G(*) - 2 G(H2O) + 3/2 G(H2)
    Delta G(O*)   = G(O*)   - G(*) -   G(H2O) +     G(H2)
    Delta G(OH*)  = G(OH*)  - G(*) -   G(H2O) + 1/2 G(H2)

which is the stoichiometry of the group's own ORR baseline
(``mkm_analysis/ORR_MKM/base_model/grep_values.py``) with its empirical
``o2_christensen`` O2 correction left out, because the O2 level is fixed here by
the experimental 4.92 eV rather than computed.  The four elementary steps of the
associative 4-electron path follow from those three numbers alone:

    [1] O2 + (H+ + e-) -> OOH*            Delta G_1 = Delta G(OOH*) - 4.92
    [2] OOH* + (H+ + e-) -> O* + H2O      Delta G_2 = Delta G(O*) - Delta G(OOH*)
    [3] O* + (H+ + e-) -> OH*             Delta G_3 = Delta G(OH*) - Delta G(O*)
    [4] OH* + (H+ + e-) -> H2O + *        Delta G_4 = -Delta G(OH*)

and the limiting potential is the potential at which the worst of them stops
being downhill, U_L = min_i(-Delta G_i / e).  The 2-electron path shares step
[1] and ends at hydrogen peroxide, whose free energy in the same reference is
4.92 - 2 x 0.70 = 3.52 eV, giving the work plan's

    U_L(2e-) = min(4.92 - Delta G(OOH*), Delta G(OOH*) - 3.52)

A site is 2-electron selective where U_L(2e-) > U_L(4e-): at any potential
between the two, the peroxide path still runs and the water path does not.
That comparison is the work plan's criterion and is tried first -- but it is
silent on the weak-binding leg, where the shared first step limits both paths
and the two limiting potentials are equal by construction.  Every site of the
published Pd case lands there, so the verdict falls back to the overpotential
against each path's own equilibrium potential, and :func:`_selectivity` records
which of the two comparisons produced it.

**Water is referenced as liquid**, realised as gas-phase H2O at the saturation
pressure (Ronan's ruling on open question C, 2026-09-15).  It has to be: the
4.92 eV and 3.52 eV above, and the 1.23 V and 0.70 V they came from, are
liquid-water quantities.  Referencing to gas-phase H2O at 1 bar instead shifts
every one of the three adsorbate free energies -- Delta G(OOH*) by +0.172 eV --
and drags the 4-electron equilibrium potential to 1.187 V, at which point the
constants in the formulas above no longer describe the reaction being modelled.

Every free energy is evaluated at the input file's ``experiment_temperature_c``.
The two equilibrium potentials are the 25 degC values and are **not** re-derived
at other temperatures; :func:`evaluate` says so in its warnings whenever the run
is not at 25 degC, rather than quietly reporting an overpotential against the
wrong baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..constants import (
    CELSIUS_TO_KELVIN,
    DG_OOH_2E_LEG_EV,
    DG_OOH_OH_SCALING_EV,
    DG_ORR_4E_TOTAL_EV,
    STANDARD_TEMPERATURE_K,
    U0_ORR_2E_V,
    U0_ORR_4E_V,
)
from ..db.link import References
from ..db.query import Row
from ..errors import SacdipError
from .thermal import FreeEnergy, free_energy, water_saturation_pressure_bar

#: The CHE stoichiometry: adsorbate -> (H2O coefficient, H2 coefficient).
#: ``Delta G(X*) = G(X*) - G(*) - n_H2O G(H2O) + n_H2 G(H2)``.
CHE_REFERENCE_COEFFICIENTS: dict[str, tuple[float, float]] = {
    "OOH": (2.0, 1.5),
    "O": (1.0, 1.0),
    "OH": (1.0, 0.5),
}

#: Labels of the four elementary steps of the associative 4-electron path.
FOUR_ELECTRON_STEPS: tuple[str, ...] = (
    "O2 + (H+ + e-) -> OOH*",
    "OOH* + (H+ + e-) -> O* + H2O",
    "O* + (H+ + e-) -> OH*",
    "OH* + (H+ + e-) -> H2O + *",
)

#: Labels of the two elementary steps of the 2-electron path.
TWO_ELECTRON_STEPS: tuple[str, ...] = (
    "O2 + (H+ + e-) -> OOH*",
    "OOH* + (H+ + e-) -> H2O2",
)


class OrrError(SacdipError, ValueError):
    """The ORR energetics cannot be formed from what the database holds."""


@dataclass(frozen=True)
class SitePerformance:
    """The ORR energetics of one identified site.

    Attributes
    ----------
    site_id, solvation:
        Which site, and which solvation treatment its rows came from.
    dg_ooh_ev, dg_o_ev, dg_oh_ev:
        The three CHE adsorbate free energies in eV; ``None`` where the state
        has no row.
    descriptor_ev:
        Delta G(OOH*), the volcano abscissa.
    descriptor_source:
        ``OOH`` when it is the computed value, ``scaling`` when it was inferred
        from Delta G(OH*) + 3.2 eV because no OOH* row exists.
    steps_4e_ev, steps_2e_ev:
        The elementary-step free energies in eV, in the order of
        :data:`FOUR_ELECTRON_STEPS` and :data:`TWO_ELECTRON_STEPS`.  Empty when
        the path could not be formed.
    u_l_4e_v, u_l_2e_v:
        Limiting potentials in V; ``None`` where the path is incomplete.
    limiting_step_4e, limiting_step_2e:
        The label of the step that sets each limiting potential.
    overpotential_4e_v, overpotential_2e_v:
        ``U_eq - U_L`` against the 25 degC equilibrium potentials.
    selectivity:
        ``2e``, ``4e``, ``tie`` or ``unknown``.
    selectivity_basis:
        ``limiting_potential`` when the ``U_L(2e-)`` vs ``U_L(4e-)`` comparison
        decided it, and ``shared_limiting_step`` when it could not -- the shared
        first step limiting both makes the two potentials equal by construction,
        and the verdict then follows from the two equilibrium potentials alone
        and is always ``2e``.  ``None`` when the verdict is ``unknown``.
    free_energies:
        ``state -> FreeEnergy`` for every row that went into the numbers,
        including the ``H2`` and ``H2O`` references, so the arithmetic can be
        checked from the result alone.
    warnings:
        Everything the report must repeat.
    """

    site_id: str
    solvation: str | None
    dg_ooh_ev: float | None
    dg_o_ev: float | None
    dg_oh_ev: float | None
    descriptor_ev: float | None
    descriptor_source: str | None
    steps_4e_ev: tuple[float, ...]
    steps_2e_ev: tuple[float, ...]
    u_l_4e_v: float | None
    u_l_2e_v: float | None
    limiting_step_4e: str | None
    limiting_step_2e: str | None
    overpotential_4e_v: float | None
    overpotential_2e_v: float | None
    selectivity: str
    selectivity_basis: str | None
    free_energies: Mapping[str, FreeEnergy]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class Ensemble:
    """The weighted mixture of identified sites the sample actually is.

    The distribution of Phase 4 says what fraction of the metal sites each
    identified structure accounts for; a measurement of the sample sees that
    mixture, not any one site.  The descriptor is therefore averaged over the
    sites with the fitted weights and the limiting potentials are evaluated
    *at* that averaged descriptor -- the volcano is not linear, so averaging the
    descriptor and averaging U_L are different operations, and the first is the
    one that corresponds to a single effective site.

    Attributes
    ----------
    weights:
        ``site_id -> weight``, renormalised over the sites that have a
        descriptor, and summing to 1 within 1e-9.
    dropped:
        Sites that carry a weight but no descriptor, whose weight was
        redistributed.  Empty in the ordinary case.
    descriptor_ev, u_l_4e_v, u_l_2e_v, selectivity, selectivity_basis:
        As for a single site, evaluated at the weighted descriptor.
    """

    weights: Mapping[str, float]
    dropped: tuple[str, ...]
    descriptor_ev: float | None
    u_l_4e_v: float | None
    u_l_2e_v: float | None
    selectivity: str
    selectivity_basis: str | None


@dataclass(frozen=True)
class OrrResult:
    """Everything step [F] produced.

    Attributes
    ----------
    sites:
        ``site_id -> SitePerformance``, in the order they were given.
    ensemble:
        The weighted mixture, or ``None`` when no weights were supplied.
    temperature_k, water_pressure_bar:
        What the free energies were evaluated at.
    water_reference:
        ``saturation`` or ``explicit``, saying where the pressure came from.
    warnings:
        De-duplicated, in site order, with the run-wide ones first.
    """

    sites: Mapping[str, SitePerformance]
    ensemble: Ensemble | None
    temperature_k: float
    water_pressure_bar: float
    water_reference: str
    warnings: tuple[str, ...]


def evaluate(
    performance: Mapping[str, Mapping[str, Row]],
    references: References,
    *,
    temperature_k: float,
    solvation: Mapping[str, str | None] | None = None,
    weights: Mapping[str, float] | None = None,
    water_pressure_bar: float | None = None,
) -> OrrResult:
    """Return the ORR energetics of every site in ``performance``.

    Parameters
    ----------
    performance:
        ``site_id -> {adsorbate: Row}``, as :class:`~sacdip.db.link.Candidate`
        carries it.  Rows must have been read with their structures attached.
    references:
        The ``_ref`` rows.  ``H2`` and ``H2O`` are required.
    temperature_k:
        The experiment temperature.  No default anywhere in this module.
    solvation:
        ``site_id -> the treatment its rows came from``, for the report.
    weights:
        ``site_id -> fraction``, from the Phase 4 distribution.  When given, the
        ensemble point is computed.
    water_pressure_bar:
        Overrides the saturation pressure.  The saturation pressure is the
        default because the CHE references *liquid* water; an explicit value is
        for reproducing a published number that used one, and is reported as
        such.

    Raises
    ------
    OrrError
        If a reference row is missing, or the temperature is not positive.
    """
    if temperature_k <= 0.0:
        raise OrrError(
            "experiment temperature must be positive; got "
            + format(float(temperature_k), ".4g") + " K"
        )
    missing = references.missing(("H2", "H2O"))
    if missing:
        raise OrrError(
            "the computational hydrogen electrode needs reference rows for "
            + ", ".join(missing) + ", which performance.db does not have. "
            "Build them with scripts/build_dbs.py before running step [F]."
        )

    if water_pressure_bar is None:
        pressure = water_saturation_pressure_bar(temperature_k)
        water_reference = "saturation"
    else:
        pressure = float(water_pressure_bar)
        water_reference = "explicit"

    run_warnings: list[str] = []
    if abs(temperature_k - STANDARD_TEMPERATURE_K) > 1.0:
        run_warnings.append(
            "the free energies are evaluated at "
            + format(temperature_k - CELSIUS_TO_KELVIN, ".1f") + " degC, but the "
            "equilibrium potentials 1.23 V (4e-) and 0.70 V (2e-) are the 25 degC "
            "values and are not re-derived at other temperatures; the limiting "
            "potentials move with temperature and the overpotentials against "
            "them are therefore approximate"
        )
    if water_reference == "explicit":
        run_warnings.append(
            "the water reference is evaluated at an explicit "
            + format(pressure, ".5g") + " bar rather than at the saturation "
            "pressure of " + format(water_saturation_pressure_bar(temperature_k), ".5g")
            + " bar; liquid water is the convention the 4.92 eV and 3.52 eV in "
            "the limiting-potential formulas belong to"
        )

    gas = {
        "H2": free_energy(references["H2"], temperature_k),
        "H2O": free_energy(references["H2O"], temperature_k, pressure_bar=pressure),
    }
    for reference in gas.values():
        run_warnings.extend(reference.warnings)

    sites = {
        site_id: _evaluate_site(
            site_id,
            rows,
            gas,
            temperature_k,
            None if solvation is None else solvation.get(site_id),
        )
        for site_id, rows in performance.items()
    }

    messages = list(run_warnings)
    for site in sites.values():
        messages.extend(site.warnings)

    return OrrResult(
        sites=sites,
        ensemble=None if weights is None else ensemble(sites, weights),
        temperature_k=float(temperature_k),
        water_pressure_bar=pressure,
        water_reference=water_reference,
        warnings=tuple(dict.fromkeys(messages)),
    )


def ensemble(
    sites: Mapping[str, SitePerformance], weights: Mapping[str, float]
) -> Ensemble:
    """Return the weighted point of the identified mixture.

    A site that has a weight but no descriptor is dropped and the remaining
    weights renormalised, rather than being treated as a zero: a site whose ORR
    calculations are missing is unknown, not inactive, and averaging it in as
    zero would place the ensemble at a descriptor no site has.
    """
    usable = {
        site_id: float(w)
        for site_id, w in weights.items()
        if sites.get(site_id) is not None
        and sites[site_id].descriptor_ev is not None
    }
    dropped = tuple(sorted(set(weights) - set(usable)))
    total = sum(usable.values())
    if not usable or total <= 0.0:
        return Ensemble(
            weights={},
            dropped=dropped,
            descriptor_ev=None,
            u_l_4e_v=None,
            u_l_2e_v=None,
            selectivity="unknown",
            selectivity_basis=None,
        )
    normalised = {site_id: w / total for site_id, w in usable.items()}
    descriptor = sum(
        w * float(sites[site_id].descriptor_ev) for site_id, w in normalised.items()
    )
    u_4e, step_4e = _limiting_potential_4e_from_descriptor(
        descriptor, sites, normalised
    )
    u_2e, step_2e = _limiting_potential_2e(descriptor)
    verdict, basis = _selectivity(u_2e, u_4e, step_2e, step_4e)
    return Ensemble(
        weights=dict(sorted(normalised.items())),
        dropped=dropped,
        descriptor_ev=descriptor,
        u_l_4e_v=u_4e,
        u_l_2e_v=u_2e,
        selectivity=verdict,
        selectivity_basis=basis,
    )


# --------------------------------------------------------------------------
# One site
# --------------------------------------------------------------------------
def _evaluate_site(
    site_id: str,
    rows: Mapping[str, Row],
    gas: Mapping[str, FreeEnergy],
    temperature_k: float,
    solvation: str | None,
) -> SitePerformance:
    """Return the ORR energetics of one site, degrading rather than failing."""
    messages: list[str] = []
    free_energies: dict[str, FreeEnergy] = dict(gas)

    if "clean" not in rows:
        solvations = ", ".join(sorted({str(r["solvation"]) for r in rows.values()}))
        messages.append(
            site_id + " has no clean-slab row under "
            + (repr(solvation) if solvation else "the treatment its adsorbates use")
            + (
                " (its adsorbate rows are " + solvations + ")"
                if solvations
                else ""
            )
            + ", so no adsorption free energy can be formed for it. Pairing the "
            "adsorbates with a clean slab from a different solvation treatment "
            "would put a solvation energy into every Delta G, so it is not done."
        )
        return _empty(site_id, solvation, free_energies, messages)

    clean = free_energy(rows["clean"], temperature_k)
    free_energies["clean"] = clean
    messages.extend(clean.warnings)

    adsorbate_g: dict[str, float] = {}
    for state in CHE_REFERENCE_COEFFICIENTS:
        row = rows.get(state)
        if row is None:
            continue
        result = free_energy(row, temperature_k)
        free_energies[state] = result
        messages.extend(result.warnings)
        if result.method == "electronic":
            messages.append(
                site_id + "/" + state + " has neither vibrational energies nor a "
                "cached dg_corr_ev, so its free energy is the bare DFT total "
                "energy: no zero-point or entropy term is included, while the "
                "states that do have them carry theirs"
            )
        adsorbate_g[state] = result.value_ev

    dg = {
        state: (
            value
            - clean.value_ev
            - CHE_REFERENCE_COEFFICIENTS[state][0] * gas["H2O"].value_ev
            + CHE_REFERENCE_COEFFICIENTS[state][1] * gas["H2"].value_ev
        )
        for state, value in adsorbate_g.items()
    }

    descriptor, descriptor_source = _descriptor(site_id, dg, messages)
    steps_4e, u_4e, step_4e = _four_electron(dg, messages, site_id)
    steps_2e, u_2e, step_2e = _two_electron(descriptor)
    verdict, basis = _selectivity(u_2e, u_4e, step_2e, step_4e)
    if basis == "shared_limiting_step":
        messages.append(
            site_id + ": both the 2- and 4-electron paths are limited by the "
            "same first step, " + SHARED_FIRST_STEP + ", so their limiting "
            "potentials are equal by construction and U_L(2e-) > U_L(4e-) "
            "decides nothing. The selectivity reported is from the "
            "overpotential against each path's own equilibrium potential "
            "instead: eta(2e-) = "
            + format(U0_ORR_2E_V - float(u_2e), ".3f") + " V against eta(4e-) = "
            + format(U0_ORR_4E_V - float(u_4e), ".3f") + " V."
        )

    return SitePerformance(
        site_id=site_id,
        solvation=solvation,
        dg_ooh_ev=dg.get("OOH"),
        dg_o_ev=dg.get("O"),
        dg_oh_ev=dg.get("OH"),
        descriptor_ev=descriptor,
        descriptor_source=descriptor_source,
        steps_4e_ev=steps_4e,
        steps_2e_ev=steps_2e,
        u_l_4e_v=u_4e,
        u_l_2e_v=u_2e,
        limiting_step_4e=step_4e,
        limiting_step_2e=step_2e,
        overpotential_4e_v=None if u_4e is None else U0_ORR_4E_V - u_4e,
        overpotential_2e_v=None if u_2e is None else U0_ORR_2E_V - u_2e,
        selectivity=verdict,
        selectivity_basis=basis,
        free_energies=free_energies,
        warnings=tuple(dict.fromkeys(messages)),
    )


def _descriptor(
    site_id: str, dg: Mapping[str, float], messages: list[str]
) -> tuple[float | None, str | None]:
    """Return Delta G(OOH*) and where it came from.

    The OOH*/OH* scaling relation is a documented fallback, not a shortcut: it
    is a fit across many surfaces with a spread of about +/-0.2 eV, so a
    limiting potential built on it is worth roughly that much less than one
    built on a calculation.  It is used only when there is no OOH* row, and it
    is always flagged.
    """
    if "OOH" in dg:
        return dg["OOH"], "OOH"
    if "OH" in dg:
        messages.append(
            site_id + " has no OOH* row, so its descriptor is inferred from "
            "Delta G(OH*) through the scaling relation Delta G(OOH*) = "
            "Delta G(OH*) + " + format(DG_OOH_OH_SCALING_EV, ".1f") + " eV. That "
            "relation carries a spread of about 0.2 eV across surfaces, which is "
            "the uncertainty on every limiting potential reported for this site."
        )
        return dg["OH"] + DG_OOH_OH_SCALING_EV, "scaling"
    messages.append(
        site_id + " has neither an OOH* nor an OH* row, so it has no volcano "
        "descriptor and no limiting potential"
    )
    return None, None


def _four_electron(
    dg: Mapping[str, float], messages: list[str], site_id: str
) -> tuple[tuple[float, ...], float | None, str | None]:
    """Return the four step energies, U_L(4e-) and the limiting step.

    All three adsorbates are needed.  There is no partial answer: U_L is a
    *minimum* over the four steps, so leaving one out can only overestimate it,
    and an overestimated limiting potential is the error that makes a bad
    catalyst look good.
    """
    absent = [s for s in ("OOH", "O", "OH") if s not in dg]
    if absent:
        messages.append(
            site_id + " has no " + ", ".join(absent) + " row, so the 4-electron "
            "path cannot be closed and only the 2-electron leg is reported. "
            "U_L(4e-) is a minimum over all four steps; computing it from the "
            "steps that are available would overestimate it."
        )
        return (), None, None
    steps = (
        dg["OOH"] - DG_ORR_4E_TOTAL_EV,
        dg["O"] - dg["OOH"],
        dg["OH"] - dg["O"],
        -dg["OH"],
    )
    worst = max(range(len(steps)), key=lambda i: steps[i])
    return steps, -steps[worst], FOUR_ELECTRON_STEPS[worst]


def _two_electron(
    descriptor: float | None,
) -> tuple[tuple[float, ...], float | None, str | None]:
    """Return the two step energies, U_L(2e-) and the limiting step."""
    if descriptor is None:
        return (), None, None
    steps = (
        descriptor - DG_ORR_4E_TOTAL_EV,
        DG_OOH_2E_LEG_EV - descriptor,
    )
    worst = max(range(len(steps)), key=lambda i: steps[i])
    return steps, -steps[worst], TWO_ELECTRON_STEPS[worst]


def _limiting_potential_2e(descriptor: float) -> tuple[float, str]:
    """Return U_L(2e-) and its limiting step at one descriptor value."""
    _, potential, step = _two_electron(descriptor)
    assert potential is not None and step is not None
    return potential, step


def _limiting_potential_4e_from_descriptor(
    descriptor: float,
    sites: Mapping[str, SitePerformance],
    weights: Mapping[str, float],
) -> tuple[float | None, str | None]:
    """Return U_L(4e-) of the ensemble at the weighted descriptor.

    The 4-electron leg needs three free energies, not one, so unlike the
    2-electron leg it cannot be read off a descriptor value.  The ensemble's
    Delta G(O*) and Delta G(OH*) are therefore averaged with the same weights,
    which is the same linear operation the descriptor itself undergoes.  Sites
    that have no complete 4-electron path drop out, and if any does the result
    is ``None`` rather than a potential built on a subset of the mixture.
    """
    averaged: dict[str, float] = {"OOH": descriptor}
    for state in ("O", "OH"):
        values = [
            (weight, getattr(sites[site_id], "dg_" + state.lower() + "_ev"))
            for site_id, weight in weights.items()
        ]
        if any(value is None for _, value in values):
            return None, None
        averaged[state] = sum(weight * float(value) for weight, value in values)
    _, potential, step = _four_electron(averaged, [], "the ensemble")
    return potential, step


#: The one elementary step the 2- and 4-electron paths have in common.  When it
#: limits both, their limiting potentials are equal by construction and the
#: U_L comparison cannot discriminate -- see :func:`_selectivity`.
SHARED_FIRST_STEP: str = FOUR_ELECTRON_STEPS[0]


def _selectivity(
    u_2e: float | None,
    u_4e: float | None,
    step_2e: str | None = None,
    step_4e: str | None = None,
) -> tuple[str, str | None]:
    """Return ``(verdict, basis)``: which path the site favours, and on what.

    The work plan's criterion is ``U_L(2e-) > U_L(4e-)``, and it is tried first.
    But the two paths share their first step, ``O2 + (H+ + e-) -> OOH*``, and
    on the weak-binding side of the volcano that step limits both -- so the two
    limiting potentials are then *equal by construction*, not by coincidence,
    and the comparison decides nothing.  Every site in the published Pd case
    lands there.

    In that case the verdict comes from the overpotential instead: each path is
    measured against its own equilibrium potential, 1.23 V against 0.70 V.  A
    site stuck at the first reduction is much nearer to driving the 2-electron
    reaction than the 4-electron one.

    **That branch is a constant, not a comparison**, and is written as one.  For
    equal U_L the two overpotentials differ by exactly U0(4e-) - U0(2e-) =
    0.53 V, always in the same direction, so a shared limiting step *always*
    favours peroxide; there is no input for which it could answer ``4e``.  That
    is the physical content of the weak-binding leg and it is what the published
    Pd-N-C analysis concludes qualitatively -- but a reader is entitled to know
    that no comparison took place, so ``basis`` comes back as
    ``shared_limiting_step`` rather than as the name of a comparison.

    The condition can only fire where the 2-electron path is step-1 limited,
    i.e. Delta G(OOH*) > 4.22 eV, which is the weak-binding leg and nowhere
    else.  On the strong-binding side U_L decides, and it can return ``4e``.
    """
    if u_2e is None or u_4e is None:
        return "unknown", None
    shared = step_2e == SHARED_FIRST_STEP and step_4e == SHARED_FIRST_STEP
    if not shared:
        if u_2e > u_4e:
            return "2e", "limiting_potential"
        if u_2e < u_4e:
            return "4e", "limiting_potential"
        # Equal potentials from *different* limiting steps is a genuine tie and
        # is reported as one.  Falling through to the branch below would answer
        # "2e" on a coincidence, because that branch cannot answer anything
        # else -- see its docstring.
        return "tie", "limiting_potential"
    # The shared step limits both, so U_L(2e-) and U_L(4e-) are the same number
    # and eta(2e-) - eta(4e-) = U0(2e-) - U0(4e-) = -0.53 V whatever that number
    # is.  The verdict is therefore "2e" by construction, and the basis is named
    # for the *reason* rather than for a comparison that decides nothing.
    return "2e", "shared_limiting_step"


def _empty(
    site_id: str,
    solvation: str | None,
    free_energies: Mapping[str, FreeEnergy],
    messages: Sequence[str],
) -> SitePerformance:
    """Return a site whose energetics could not be formed at all."""
    return SitePerformance(
        site_id=site_id,
        solvation=solvation,
        dg_ooh_ev=None,
        dg_o_ev=None,
        dg_oh_ev=None,
        descriptor_ev=None,
        descriptor_source=None,
        steps_4e_ev=(),
        steps_2e_ev=(),
        u_l_4e_v=None,
        u_l_2e_v=None,
        limiting_step_4e=None,
        limiting_step_2e=None,
        overpotential_4e_v=None,
        overpotential_2e_v=None,
        selectivity="unknown",
        selectivity_basis=None,
        free_energies=dict(free_energies),
        warnings=tuple(dict.fromkeys(messages)),
    )


__all__ = [
    "CHE_REFERENCE_COEFFICIENTS",
    "Ensemble",
    "FOUR_ELECTRON_STEPS",
    "OrrError",
    "OrrResult",
    "SHARED_FIRST_STEP",
    "SitePerformance",
    "TWO_ELECTRON_STEPS",
    "ensemble",
    "evaluate",
]
