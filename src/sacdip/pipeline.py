"""The inverted-exploration pipeline: steps [A] to [F] of the paper's Scheme 1.

One public entry point, :func:`run`, which takes a validated
:class:`~sacdip.input.SacdipInput` and returns one :class:`SacdipResult`.  The
stages are also callable on their own, and each returns its own dataclass:

======  ====================================  =========================
step    stage                                 returns
======  ====================================  =========================
[A][B]  :func:`screen` -- Delta G_f and the   :class:`ScreenStage`
        Eq. 1 R-factor for every candidate
[C]     :func:`extrapolate` -- E_B^VBM        :class:`ExtrapolationStage`
[D]     :func:`fit_distribution` -- Eq. 9     :class:`DistributionStage`
[E]     :func:`boltzmann_check` -- Eq. 10     :class:`BoltzmannStage`
[F]     :func:`performance` -- ORR volcano    :class:`PerformanceStage`
======  ====================================  =========================

Two rules hold throughout, and both are work plan non-negotiables.

**Nothing is hidden in a plot.**  Every number a figure could show is on one of
these dataclasses, so :mod:`sacdip.plotting` is given results and computes
nothing.  A function that both computed and plotted would make the figure the
only record of part of the analysis.

**No number about the sample lives here.**  Temperatures, reference peaks,
widths, the NH3 richness and the site names all arrive through the input file
or the databases.  The only literals in this module are the names of the
database roles and of the reaction steps.

Step [F] is Phase 6 and is not built.  :func:`performance` therefore reports
*why* it is unavailable, per site, rather than being absent: the identification
half of the paper stands on its own and a user must be able to see exactly what
is missing before the ORR half can run.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .constants import (
    CELSIUS_TO_KELVIN,
    KB_EV_PER_K,
    U0_ORR_2E_V,
    U0_ORR_4E_V,
)
from .db import link, query, schema
from .db.link import Candidate, References
from .errors import SacdipError
from .input import SacdipInput, candidate_filter_extras, dropped_variants
from .io.spectra import Spectrum, read_spectrum
from .performance import orr
from .performance import stability as stability_module
from .performance import volcano as volcano_module
from .thermo import formation
from .thermo.formation import ChemicalPotentials, FormationEnergy
from .xanes import rfactor, screen as screen_module
from .xanes.rfactor import RFactorResult
from .xanes.screen import ScreenResult
from .xps import distribution as distribution_module
from .xps import extrapolate as extrapolate_module
from .xps.distribution import DistributionResult, Peak, SensitivityResult
from .xps.extrapolate import BindingEnergy

#: The fractional perturbation of mu_N whose effect on Eq. 10 the paper reports
#: (PDF section 3.1: a 5 % change in mu_N drives the Boltzmann population to a
#: single site).  Reported, never used to decide anything.
MU_N_PERTURBATION: float = 0.05


class PipelineError(SacdipError, RuntimeError):
    """The pipeline cannot proceed on the inputs and data as given."""


# --------------------------------------------------------------------------
# Stage results
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ScreenStage:
    """Steps [A] and [B]: the thermodynamic screen and the XANES sanity check.

    Attributes
    ----------
    candidates:
        Every candidate the databases could be joined on, in ``site_id`` order.
    references:
        The ``_ref`` rows of ``performance.db`` (gases, graphene, the metal).
    potentials:
        The Eq. 2 chemical potentials at the *synthesis* temperature.
    formation_energies:
        ``site_id -> FormationEnergy``, PDF Table 3.
    r_factors:
        ``site_id -> RFactorResult``, PDF Eq. 1, ordered best first.  A site
        with no spectrum is simply absent here and is still screened.
    result:
        The assembled screening table and the passing set.
    experimental:
        The measured XANES the R-factors were taken against.
    calculated:
        ``site_id -> {"energy_ev": [...], "mu": [...]}`` as stored, unshifted
        and unnormalised, so a figure can redo exactly what Eq. 1 did.
    warnings:
        From the database join and from the screen itself.
    """

    candidates: tuple[Candidate, ...]
    references: References
    potentials: ChemicalPotentials
    formation_energies: Mapping[str, FormationEnergy]
    r_factors: Mapping[str, RFactorResult]
    result: ScreenResult
    experimental: Spectrum
    calculated: Mapping[str, Mapping[str, Sequence[float]]]
    warnings: tuple[str, ...]

    @property
    def passing(self) -> tuple[str, ...]:
        """The sites carried into step [C]."""
        return self.result.passing


@dataclass(frozen=True)
class ExtrapolationStage:
    """Step [C]: E_B^VBM per unique environment of every passing site.

    ``by_env_type`` groups the same objects by ``env_type``; the fit uses one
    experimental peak at a time, so pyridinic and graphitic environments are
    never mixed into one fit.
    """

    binding_energies: tuple[BindingEnergy, ...]
    by_env_type: Mapping[str, tuple[BindingEnergy, ...]]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class DistributionStage:
    """Step [D]: the Eq. 9 fit and the sensitivity sweep around it.

    Attributes
    ----------
    experimental:
        The spectrum as read from the file.
    x, y:
        The target actually fitted.  Identical to ``experimental`` unless
        ``xps.background: raw`` asked for a Shirley subtraction.
    background:
        The subtracted Shirley background, or ``None``.
    peaks, reported_peaks:
        The peaks that were fitted, and the extrapolated environments of
        another ``env_type`` that are reported beside them (PDF Table 4's
        graphitic row).
    result:
        The fit: amplitudes, R^2 and the site distribution.
    sensitivity:
        The PDF section 3.1 sweep, or ``None`` when it was switched off.
    warnings:
        Unresolvable peak pairs, zeroed amplitudes, and the background note.
    """

    experimental: Spectrum
    x: np.ndarray
    y: np.ndarray
    background: np.ndarray | None
    peaks: tuple[Peak, ...]
    reported_peaks: tuple[Peak, ...]
    result: DistributionResult
    sensitivity: SensitivityResult | None
    warnings: tuple[str, ...]

    @property
    def fractions(self) -> Mapping[str, float]:
        """``site_id -> percent``, the published distribution."""
        return self.result.fractions

    @property
    def fractions_with_reference(self) -> Mapping[str, float]:
        """The same before the metal-free peak is removed, which is kept as an entry."""
        return self.result.fractions_with_reference


@dataclass(frozen=True)
class BoltzmannStage:
    """Step [E]: the Eq. 10 thermodynamic check.

    Attributes
    ----------
    populations:
        ``site_id -> fraction`` over the passing sites at the synthesis
        temperature.
    perturbed:
        ``"+5%" / "-5%" -> populations`` with mu_N scaled by
        :data:`MU_N_PERTURBATION`.  PDF section 3.1 reports that a change of
        this size collapses the population onto one site; it is in the report
        to show how soft this check is, and it decides nothing.
    synthesis_temperature_c, sites:
        What it was evaluated at, and over which set.
    """

    populations: Mapping[str, float]
    perturbed: Mapping[str, Mapping[str, float]]
    synthesis_temperature_c: float
    sites: tuple[str, ...]


@dataclass(frozen=True)
class PerformanceStage:
    """Step [F]: the ORR volcano and the solvated stability.

    Attributes
    ----------
    available:
        ``True`` when at least one identified site produced a limiting
        potential.  ``False`` does not mean the stage failed: it means the
        database does not yet hold what the reaction needs, and ``missing``
        and ``missing_references`` say exactly what.
    reason:
        One sentence saying why the stage is unavailable, or ``None``.
    result:
        The ORR energetics, or ``None`` when nothing could be computed.
    volcano:
        The one figure's data, or ``None``.
    stability:
        Delta G_f in both solvation treatments for the identified sites, or
        ``None``.  Computed whenever the identified set is non-empty, even when
        the ORR half is not available: a formation energy needs no adsorbates.
    missing:
        ``site_id -> the adsorbate states the reaction needs and the database
        does not have``, for every identified site.  Measured against the full
        set the free-energy diagram needs (``clean, OOH, O, OH`` for ORR), not
        against the smaller set below which nothing at all can be reported:
        supplying only the latter would leave U_L(4e-) uncomputable, so a list
        built from it would understate the work.
    missing_references:
        The gas reference rows the reaction needs and the ``_ref`` site does not
        hold -- H2O for ORR in this release.  Separate from ``missing`` because
        it is absent once for the whole database rather than once per site, and
        because no number of adsorbate runs substitutes for it.
    solvation:
        ``site_id -> the treatment its performance rows were taken from``, or
        absent when it has none.  Carried because a site without an
        implicit-solvent calculation falls back to vacuum and a stability
        number must say which it is.
    """

    available: bool
    reason: str | None
    result: "orr.OrrResult | None"
    volcano: "volcano_module.Volcano | None"
    stability: "stability_module.StabilityResult | None"
    missing: Mapping[str, tuple[str, ...]]
    missing_references: tuple[str, ...]
    solvation: Mapping[str, str]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class SacdipResult:
    """Everything one ``sacdip run`` produced.

    Attributes
    ----------
    input:
        The input file this came from, as parsed.
    screen, extrapolation, distribution, boltzmann, performance:
        The five stages.
    assumptions:
        Every choice the answer depends on, collected in one place so the
        report can list them without reaching back into the stages: the two
        temperatures, n, sigma, the line shape, the solver, the XANES shift and
        whether it was calibrated, the rounding grid, and whether the
        metal-free reference peak was used.
    disclosures:
        Statements the report is *required* to make: published values this
        package does not reproduce, and analysis steps that were withdrawn.
        These are findings, not warnings -- they do not depend on the input.
    warnings:
        Everything the stages flagged, de-duplicated, in stage order.
    version:
        The ``sacdip`` version that produced the result.
    """

    input: SacdipInput
    screen: ScreenStage
    extrapolation: ExtrapolationStage
    distribution: DistributionStage
    boltzmann: BoltzmannStage
    performance: PerformanceStage
    assumptions: Mapping[str, object]
    disclosures: tuple[str, ...]
    warnings: tuple[str, ...]
    version: str


# --------------------------------------------------------------------------
# [A] + [B] -- screen
# --------------------------------------------------------------------------
def load_candidates(inp: SacdipInput) -> tuple[list[Candidate], References]:
    """Join the three databases on ``site_id`` under the input file's filters.

    Raises
    ------
    PipelineError
        If no candidate matches the metal and core level asked for.
    """
    candidates, references = link.resolve_candidates(
        inp.databases.xps_clusters,
        inp.databases.xanes_periodic,
        inp.databases.performance,
        metal=inp.sample.metal,
        core_level=inp.xps.level,
        reaction=inp.sample.reaction,
        solvation=inp.performance.solvation,
        candidate_filter=candidate_filter_extras(inp),
    )
    if not candidates:
        raise PipelineError(
            "no candidate site matches metal " + repr(inp.sample.metal)
            + " and core level " + repr(inp.xps.core_level) + " in "
            + str(inp.databases.xps_clusters)
        )
    return candidates, references


def screen(
    inp: SacdipInput,
    candidates: Sequence[Candidate],
    references: References,
) -> ScreenStage:
    """Steps [A] and [B]: Delta G_f (Eq. 2) and the R-factor (Eq. 1).

    The screen is on Delta G_f <= 0 and nothing else (PDF section 2.1.1).  The
    R-factor is computed for every candidate that has a spectrum and reported
    beside it -- PDF Fig. 1 and Table 3 -- but it never removes a site.  A
    candidate with no spectrum keeps its place in the table with ``r_factor =
    None``; dropping it would let a missing file change the answer.

    The chemical potentials are built at the **synthesis** temperature.  That
    is the only temperature that enters this stage.
    """
    potentials = formation.chemical_potentials(
        inp.databases.performance,
        metal=inp.sample.metal,
        nh3_richness_n=inp.sample.nh3_richness_n,
        synthesis_temperature_c=inp.sample.synthesis_temperature_c,
    )
    # screening.variants: an unlisted adsorbate site is removed before anything
    # is computed for it, so it appears nowhere downstream.
    dropped = dropped_variants(inp, [c.site_id for c in candidates])
    candidates = [c for c in candidates if c.site_id not in dropped]
    warnings: list[str] = [w for c in candidates for w in c.warnings]
    if dropped:
        warnings.append(
            "screening.variants: " + ", ".join(dropped) + " not listed, so they "
            "are left out of every step (no R-factor, screen, peak or performance)"
        )
    force_pass = list(inp.screening.include)

    if inp.screening.dgf_base_only:
        energies, inherited = formation.formation_energies_from_bases(
            inp.databases.performance,
            potentials,
            [c.site_id for c in candidates],
        )
        # Unlisted variants are already gone; a listed one must have a priced base.
        not_variants = sorted(set(inp.screening.variants or ()) - set(inherited))
        if not_variants:
            raise PipelineError(
                "screening.variants names " + ", ".join(not_variants)
                + ", which is not a variant of a priced base; the variants "
                "are " + (", ".join(inherited) or "none")
            )
        if inherited:
            warnings.append(
                "screening.dgf_base_only: Delta G_f is computed on the bare "
                "structures only, and "
                + ", ".join(v + " <- " + b for v, b in inherited.items())
                + " take their base's value, so each passes exactly when its "
                "base does. The adsorbate is not priced, and the Eq. 10 "
                "Boltzmann check splits a base's weight evenly over it and its "
                "variants."
            )
        # A forced base forces its variants too, as a passing base passes them.
        carried = sorted(
            v for v, b in inherited.items() if b in force_pass and v not in force_pass
        )
        if carried:
            force_pass += carried
            warnings.append(
                "screening.dgf_base_only: screening.sites.include also forces "
                + ", ".join(v + " (via " + inherited[v] + ")" for v in carried)
                + ", because a variant follows its base."
            )
    else:
        energies = formation.formation_energies(
            inp.databases.performance, potentials
        )

    experimental = read_spectrum(inp.xanes.file)
    calculated = {
        candidate.site_id: dict(candidate.xanes.data)
        for candidate in candidates
        if candidate.xanes is not None
    }

    without_spectrum = sorted(
        c.site_id for c in candidates if c.xanes is None and c.site_id in energies
    )
    for site in without_spectrum:
        warnings.append(
            site + " has no spectrum in xanes_periodic.db, so it has no "
            "R-factor; it is screened on its formation energy exactly as any "
            "other candidate"
        )

    shift_ev, was_auto = screen_module.resolve_energy_shift(
        inp.xanes.energy_shift_ev, experimental, calculated, energies
    )
    results = rfactor.r_factors(experimental, calculated, energy_shift_ev=shift_ev)

    screened = screen_module.screen(
        energies,
        results,
        energy_shift_ev=shift_ev,
        shift_was_auto=was_auto,
        warn_ratio=inp.xanes.rfactor_warn_ratio,
        force_pass=force_pass,
        exclude=inp.screening.exclude,
    )
    warnings.extend(screened.warnings)

    return ScreenStage(
        candidates=tuple(candidates),
        references=references,
        potentials=potentials,
        formation_energies=energies,
        r_factors=results,
        result=screened,
        experimental=experimental,
        calculated=calculated,
        warnings=tuple(dict.fromkeys(warnings)),
    )


# --------------------------------------------------------------------------
# [C] -- extrapolate
# --------------------------------------------------------------------------
def extrapolate(
    inp: SacdipInput, stage: ScreenStage
) -> ExtrapolationStage:
    """Step [C]: E_B^VBM for every environment of every passing site.

    Only the sites that passed step [A] are extrapolated: a site the screen
    rejected contributes no peak, so fitting it would be work with no place to
    go.  The input file's ``screening.sites.include`` has already been applied
    inside :func:`screen`, so a forced site arrives here like any other.
    """
    energies, warnings = extrapolate_module.binding_energies(
        stage.candidates, site_ids=list(stage.passing)
    )
    grouped = {
        env_type: tuple(items)
        for env_type, items in extrapolate_module.by_environment_type(energies).items()
    }
    return ExtrapolationStage(
        binding_energies=tuple(energies),
        by_env_type=grouped,
        warnings=tuple(warnings),
    )


# --------------------------------------------------------------------------
# [D] -- distribution
# --------------------------------------------------------------------------
def _fit_target(inp: SacdipInput) -> tuple[Spectrum, np.ndarray, np.ndarray, np.ndarray | None, list[str]]:
    """Read the XPS file and apply ``xps.background``.

    ``shirley_applied`` takes the file as it is -- the Pd example ships a
    spectrum the original authors had already corrected and deconvoluted.
    ``raw`` subtracts an iterative Shirley background here and says so, because
    the fitted amplitudes then depend on a step the input file chose.
    """
    spectrum = read_spectrum(inp.xps.file)
    notes: list[str] = []
    if inp.xps.background == "raw":
        background = distribution_module.shirley_background(spectrum.x, spectrum.y)
        y = spectrum.y - background
        notes.append(
            "xps.background: raw -- an iterative Shirley background was "
            "subtracted in-package before the fit; the amplitudes depend on it"
        )
        return spectrum, spectrum.x, y, background, notes
    return spectrum, spectrum.x, spectrum.y, None, notes


def fit_distribution(
    inp: SacdipInput,
    stage: ExtrapolationStage,
    *,
    sensitivity: bool = True,
) -> DistributionStage:
    """Step [D]: fit PDF Eq. 9 and reduce it to a site distribution.

    The metal-free reference peak is included in the fit and then removed, and
    the remaining weights renormalised (PDF section 3.1); a structure with more
    than one unique environment has its peaks summed (PDF section 2.1.3).  Both
    happen inside :func:`sacdip.xps.distribution.site_fractions`.

    ``sensitivity`` runs the PDF section 3.1 sweep.  It is on by default: the
    headline split is 59/41 with a one-at-a-time range of 51-67 %, and a report
    that gave the first without the second would overstate what the data fix.
    """
    experimental, x, y, background, notes = _fit_target(inp)

    peaks, reported = distribution_module.build_peaks(
        stage.binding_energies,
        reference_peaks=inp.xps.reference_peaks,
        fit_peak=inp.xps.fit_peak,
        metal_free_reference=inp.xps.metal_free_reference,
        round_positions_to_ev=inp.xps.round_positions_to_ev,
    )

    result = distribution_module.distribution(
        x,
        y,
        peaks,
        sigma_ev=inp.xps.sigma_ev,
        lineshape=inp.xps.lineshape,
        solver=inp.xps.solver,
        gamma_ev=inp.xps.gamma_ev,
        reported_peaks=reported,
    )

    sweep: SensitivityResult | None = None
    if sensitivity:
        sweep = distribution_module.sensitivity(
            x,
            y,
            peaks,
            sigma_ev=inp.xps.sigma_ev,
            be_uncertainty_ev=inp.xps.be_uncertainty_ev,
            lineshape=inp.xps.lineshape,
            solver=inp.xps.solver,
            reported_peaks=reported,
        )

    warnings = list(notes) + list(result.warnings)
    if inp.xps.metal_free_reference is None:
        warnings.append(
            "no xps.metal_free_reference was given, so no metal-free peak was "
            "fitted and removed; the site fractions are over the metal sites "
            "alone and are not comparable with a run that included one"
        )

    return DistributionStage(
        experimental=experimental,
        x=np.asarray(x, float),
        y=np.asarray(y, float),
        background=background,
        peaks=tuple(peaks),
        reported_peaks=tuple(reported),
        result=result,
        sensitivity=sweep,
        warnings=tuple(dict.fromkeys(warnings)),
    )


# --------------------------------------------------------------------------
# [E] -- Boltzmann check
# --------------------------------------------------------------------------
def boltzmann_check(inp: SacdipInput, stage: ScreenStage) -> BoltzmannStage:
    """Step [E]: Eq. 10 over the passing sites, at the synthesis temperature.

    Also evaluated with mu_N scaled by +-:data:`MU_N_PERTURBATION`.  PDF section
    3.1 reports that a 5 % change in mu_N moves the population onto a single
    site; showing both is the honest way to present a check this soft beside a
    spectroscopic distribution that does not move nearly so far.

    Perturbing mu_N is done by rebuilding Eq. 2 from the stored compositions,
    not by re-reading the database: the energies and compositions are already
    on each :class:`~sacdip.thermo.formation.FormationEnergy`, so the two
    populations differ in exactly one number.
    """
    sites = tuple(stage.passing)
    energies = {s: e.dg_f_ev for s, e in stage.formation_energies.items()}
    populations = formation.boltzmann_populations(
        energies,
        synthesis_temperature_c=inp.sample.synthesis_temperature_c,
        sites=list(sites),
    )

    perturbed: dict[str, Mapping[str, float]] = {}
    for label, factor in (
        ("+5%", 1.0 + MU_N_PERTURBATION),
        ("-5%", 1.0 - MU_N_PERTURBATION),
    ):
        potentials = dataclasses.replace(
            stage.potentials, mu_n_ev=stage.potentials.mu_n_ev * factor
        )
        shifted = {
            site: formation.formation_energy_ev(
                energy.composition, energy.energy_ev, potentials
            )
            for site, energy in stage.formation_energies.items()
        }
        perturbed[label] = formation.boltzmann_populations(
            shifted,
            synthesis_temperature_c=inp.sample.synthesis_temperature_c,
            sites=list(sites),
        )

    return BoltzmannStage(
        populations=populations,
        perturbed=perturbed,
        synthesis_temperature_c=inp.sample.synthesis_temperature_c,
        sites=sites,
    )


# --------------------------------------------------------------------------
# [F] -- performance
# --------------------------------------------------------------------------
def performance(
    inp: SacdipInput,
    stage: ScreenStage,
    distribution_stage: "DistributionStage | None" = None,
) -> PerformanceStage:
    """Step [F]: the ORR volcano and the solvated stability of the identified sites.

    Only the sites that **passed** the screen are evaluated.  A site the
    procedure did not identify has no claim on the report's performance table,
    and computing one for it would invite exactly the comparison the screen
    exists to prevent.

    What the stage can report degrades with what the database holds, rather than
    failing:

    * every state present -> both limiting potentials and the selectivity;
    * no ``clean`` row at the adsorbates' own solvation -> nothing for that
      site, because an adsorption energy formed across two solvation treatments
      carries a solvation energy in it;
    * no ``O``/``OH`` -> the 2-electron leg only, because U_L(4e-) is a minimum
      over four steps and a minimum over a subset can only be too high;
    * no ``OOH`` -> the descriptor comes from the OH* scaling relation, flagged.

    ``missing`` is measured against :data:`~sacdip.db.query.REACTION_ADSORBATES`,
    the states the free-energy diagram needs, rather than
    :data:`~sacdip.db.query.REACTION_REQUIRED`, the smaller set below which
    nothing at all can be said -- so it names the calculations that would make
    the stage complete, not the ones that would make it start.

    The stability half is computed whether or not the ORR half is available: it
    needs no adsorbate, only the clean slab that every identified site has.
    """
    needed = query.REACTION_ADSORBATES.get(inp.sample.reaction, ())
    by_site = {c.site_id: c for c in stage.candidates}

    missing: dict[str, tuple[str, ...]] = {}
    solvation: dict[str, str] = {}
    rows: dict[str, Mapping[str, query.Row]] = {}
    for site in stage.passing:
        candidate = by_site.get(site)
        if candidate is None:
            continue
        missing[site] = tuple(a for a in needed if a not in candidate.performance)
        rows[site] = candidate.performance
        if candidate.solvation is not None:
            solvation[site] = candidate.solvation

    missing_references = tuple(
        gas
        for gas in query.REACTION_REFERENCES.get(inp.sample.reaction, ())
        if gas not in stage.references
    )

    messages: list[str] = []
    stability_result: stability_module.StabilityResult | None = None
    if stage.passing:
        stability_result = stability_module.compare(
            inp.databases.performance,
            metal=inp.sample.metal,
            nh3_richness_n=inp.sample.nh3_richness_n,
            synthesis_temperature_c=inp.sample.synthesis_temperature_c,
            only=list(stage.passing),
        )
        messages.extend(stability_result.warnings)

    if missing_references:
        return PerformanceStage(
            available=False,
            reason=(
                "performance.db has no " + ", ".join(missing_references)
                + " reference row, and the computational hydrogen electrode "
                "cannot be formed without it"
            ),
            result=None,
            volcano=None,
            stability=stability_result,
            missing=missing,
            missing_references=missing_references,
            solvation=solvation,
            warnings=tuple(dict.fromkeys(messages)),
        )
    if not rows:
        return PerformanceStage(
            available=False,
            reason=(
                "no site passed the screen, so there is nothing to evaluate the "
                "reaction on"
            ),
            result=None,
            volcano=None,
            stability=stability_result,
            missing=missing,
            missing_references=missing_references,
            solvation=solvation,
            warnings=tuple(dict.fromkeys(messages)),
        )

    weights = (
        None
        if distribution_stage is None
        else _performance_weights(distribution_stage, stage.passing)
    )
    result = orr.evaluate(
        rows,
        stage.references,
        temperature_k=inp.sample.experiment_temperature_c + CELSIUS_TO_KELVIN,
        solvation=solvation,
        weights=weights,
        water_pressure_bar=inp.performance.water_pressure_bar,
    )
    messages.extend(result.warnings)

    usable = [s for s in result.sites.values() if s.descriptor_ev is not None]
    if not usable:
        return PerformanceStage(
            available=False,
            reason=(
                "no identified site has the rows the reaction needs: "
                + "; ".join(
                    site + " is missing " + ", ".join(states)
                    for site, states in sorted(missing.items())
                    if states
                )
                or "every identified site is missing an adsorbate state"
            ),
            result=result,
            volcano=None,
            stability=stability_result,
            missing=missing,
            missing_references=missing_references,
            solvation=solvation,
            warnings=tuple(dict.fromkeys(messages)),
        )

    return PerformanceStage(
        available=True,
        reason=None,
        result=result,
        volcano=volcano_module.build(result, weights=weights),
        stability=stability_result,
        missing=missing,
        missing_references=missing_references,
        solvation=solvation,
        warnings=tuple(dict.fromkeys(messages)),
    )


def _performance_weights(
    distribution_stage: "DistributionStage", passing: Sequence[str]
) -> dict[str, float]:
    """Return the Phase 4 site weights, restricted to the screened sites.

    The distribution is over the *identified* sites, which is the same set the
    screen passed, so the restriction is ordinarily a no-op.  It is done anyway
    because a weight for a site the screen rejected would put that site into the
    ensemble descriptor through the back door, and the ensemble is supposed to
    be the sample as identified.
    """
    kept = set(passing)
    return {
        site_id: float(percent) / 100.0
        for site_id, percent in distribution_stage.result.fractions.items()
        if site_id in kept
    }


# --------------------------------------------------------------------------
# Assumptions and disclosures
# --------------------------------------------------------------------------
def _assumptions(
    inp: SacdipInput,
    screen_stage: ScreenStage,
    distribution_stage: DistributionStage,
) -> dict[str, object]:
    """Collect every choice the answer depends on.

    The QA gate for this phase is that the report lists every assumption.  They
    are gathered here, from the stages rather than from the input file alone,
    so that a value the pipeline resolved -- a calibrated XANES shift, a scanned
    Voigt gamma -- is reported as what was *used* and not as what was asked for.
    """
    result = distribution_stage.result
    return {
        "sample_name": inp.sample.name,
        "metal": inp.sample.metal,
        "reaction": inp.sample.reaction,
        "synthesis_temperature_c": inp.sample.synthesis_temperature_c,
        "experiment_temperature_c": inp.sample.experiment_temperature_c,
        "nh3_richness_n": inp.sample.nh3_richness_n,
        "screening_criterion": inp.screening.criterion,
        "screening_include": list(inp.screening.include),
        "screening_exclude": list(inp.screening.exclude),
        "screening_dgf_base_only": inp.screening.dgf_base_only,
        "screening_variants": (
            None if inp.screening.variants is None else list(inp.screening.variants)
        ),
        "xanes_energy_shift_ev": screen_stage.result.energy_shift_ev,
        "xanes_shift_was_auto": screen_stage.result.shift_was_auto,
        "xanes_normalisation": inp.xanes.normalisation,
        "rfactor_warn_ratio": inp.xanes.rfactor_warn_ratio,
        "xps_core_level": inp.xps.core_level,
        "xps_background": inp.xps.background,
        "xps_reference_peaks_ev": dict(inp.xps.reference_peaks),
        "xps_fit_peak": inp.xps.fit_peak,
        "metal_free_reference": (
            None
            if inp.xps.metal_free_reference is None
            else {
                "label": inp.xps.metal_free_reference[0],
                "binding_energy_ev": inp.xps.metal_free_reference[1],
            }
        ),
        "sigma_ev": result.sigma_ev,
        "fwhm_ev": result.fwhm_ev,
        "sigma_source": "fwhm_ev" if inp.xps.fwhm_ev is not None else "sigma_ev",
        "lineshape": result.lineshape,
        "gamma_ev": result.gamma_ev,
        "solver": result.solver,
        "be_uncertainty_ev": inp.xps.be_uncertainty_ev,
        "round_positions_to_ev": inp.xps.round_positions_to_ev,
        "min_cluster_sizes": schema.MIN_CLUSTER_SIZES,
        "performance_solvation": inp.performance.solvation,
        "water_reference": inp.performance.water_reference,
        "water_pressure_bar": inp.performance.water_pressure_bar,
        "u0_orr_4e_v": U0_ORR_4E_V,
        "u0_orr_2e_v": U0_ORR_2E_V,
    }


def _disclosures(result_performance: PerformanceStage) -> tuple[str, ...]:
    """Statements the report must make, whatever the input file says.

    These are findings recorded in ``docs/open_questions.md`` under section 9
    rule 2 -- published values this package does not reproduce from the
    baseline data -- plus the one stage that is not built.  They are not
    warnings: nothing the user can change makes them go away, and a report that
    quietly omitted them would let a reader compare these numbers with the
    paper's and conclude the package is wrong.
    """
    return (
        "R-factors are recomputed from the shipped FDMNES output and differ "
        "from PDF Table 3 by -7 % to -20 % on seven of the nine sites. Two "
        "reproduce (the first and last of the series) and Table 3's top two "
        "rows are transposed relative to the data, which PDF Figure 1's x-axis "
        "agrees with. Nothing published moves: screening is on Delta G_f <= 0 "
        "and the R-factor is reported, never a filter (PDF section 2.1.1). "
        "See docs/open_questions.md item B.",
        "PDF Table 4's Delta_exp for the metal-free reference peak is printed "
        "as exactly twice the value the data give against the experimental "
        "anchor. The fit uses each peak's position and never its printed "
        "Delta_exp, so nothing downstream moves. See docs/open_questions.md "
        "item H.",
        "PDF section 3.1's three-site distribution was not produced by a "
        "least-squares fit: it comes from the superseded notebook cell 7, at a "
        "wider sigma and with hand-typed amplitudes that are not peak-area "
        "fractions. Forcing the third site in through screening.sites.include "
        "here returns the fitted result instead, with a resolution warning on "
        "the pair the data cannot separate. See docs/open_questions.md item I.",
        "The extrapolation regresses on N^(-1/2) with N the number of atoms, "
        "which is PDF section 2.2's own definition. PDF Table 1 was fitted on "
        "the electron count instead and is not reproduced by this package; the "
        "optional Table 1 validation set is withdrawn. See "
        "docs/open_questions.md item K.",
    ) + _performance_disclosures(result_performance)


def _performance_disclosures(stage: PerformanceStage) -> tuple[str, ...]:
    """The statements step [F] adds to the required list.

    When the stage ran, the water convention is the one that has to be said out
    loud: it departs from the group's own ORR baseline, whose ``dg_h2o`` is a
    1 bar value, so anyone comparing these limiting potentials with the
    baseline's will find a difference and deserves to know where it comes from
    before assuming one of the two is wrong.  The exact literal is deliberately
    not repeated here; ``tests/test_hygiene.py`` scans for it, and a guard that
    has to carry an exemption for its own documentation is a weaker guard.
    """
    if not stage.available or stage.result is None:
        return (str(stage.reason) + ".",)
    result = stage.result
    # Computed from the pressure actually used rather than quoted, so the figure
    # cannot drift from the run it describes. Open question C records +0.0861 eV
    # per H2O, which is this quantity at the literature's 0.035 bar; at the
    # saturation pressure of the run it is a few meV larger.
    per_water = (
        KB_EV_PER_K
        * result.temperature_k
        * math.log(1.0 / result.water_pressure_bar)
    )
    return (
        "The water reference is liquid water, evaluated as gas-phase H2O at "
        "the " + result.water_reference + " pressure of "
        + format(result.water_pressure_bar, ".4f") + " bar at "
        + format(result.temperature_k, ".2f") + " K. This departs from the "
        "group's ORR baseline, which hard-codes a 1 bar value; 1 bar would "
        "raise every adsorbate free energy by "
        + format(per_water, ".4f") + " eV per H2O in its reference, so "
        "Delta G(OOH*) by " + format(2.0 * per_water, ".4f") + " eV, and would "
        "drag the 4-electron equilibrium potential from 1.23 V to about "
        "1.19 V -- at which point the 4.92 eV and 3.52 eV in the "
        "limiting-potential formulas no longer match the reaction. See "
        "docs/open_questions.md item C.",
        "The gas references are priced twice over by two routes that differ by "
        "about 8 meV for H2: the identification half uses the cached zpe_ev and "
        "cp_ev of the _ref rows through the NIST tables, because the published "
        "formation energies were built from those rounded values, and the "
        "performance half uses the same runs' vibrational modes through "
        "IdealGasThermo. Neither is adjusted to match the other.",
    )


# --------------------------------------------------------------------------
# The whole run
# --------------------------------------------------------------------------
def run(inp: SacdipInput, *, sensitivity: bool = True) -> SacdipResult:
    """Run steps [A] to [F] and return everything they produced.

    Parameters
    ----------
    inp:
        A parsed input file.  Callers that took it from a user should run
        :func:`sacdip.input.validate` first: this function assumes the file is
        consistent with the databases and will fail less clearly if it is not.
    sensitivity:
        Run the PDF section 3.1 sweep.  Off makes a run roughly four times
        faster and leaves the report unable to state a range.

    Raises
    ------
    PipelineError
        If no candidate matches the input file's metal and core level.
    """
    from . import __version__

    candidates, references = load_candidates(inp)
    screen_stage = screen(inp, candidates, references)
    extrapolation_stage = extrapolate(inp, screen_stage)
    distribution_stage = fit_distribution(
        inp, extrapolation_stage, sensitivity=sensitivity
    )
    boltzmann_stage = boltzmann_check(inp, screen_stage)
    performance_stage = performance(inp, screen_stage, distribution_stage)

    warnings = tuple(
        dict.fromkeys(
            list(screen_stage.warnings)
            + list(extrapolation_stage.warnings)
            + list(distribution_stage.warnings)
            + list(performance_stage.warnings)
        )
    )

    return SacdipResult(
        input=inp,
        screen=screen_stage,
        extrapolation=extrapolation_stage,
        distribution=distribution_stage,
        boltzmann=boltzmann_stage,
        performance=performance_stage,
        assumptions=_assumptions(inp, screen_stage, distribution_stage),
        disclosures=_disclosures(performance_stage),
        warnings=warnings,
        version=__version__,
    )


__all__ = [
    "BoltzmannStage",
    "DistributionStage",
    "ExtrapolationStage",
    "MU_N_PERTURBATION",
    "PerformanceStage",
    "PipelineError",
    "SacdipResult",
    "ScreenStage",
    "boltzmann_check",
    "extrapolate",
    "fit_distribution",
    "load_candidates",
    "performance",
    "run",
    "screen",
]
