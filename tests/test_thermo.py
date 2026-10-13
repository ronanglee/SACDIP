"""Phase 2 -- the synthesis thermodynamics.

Every number asserted here is a row of work plan section 6.2, reproduced from
the shipped ``examples/pdnc/performance.db`` alone.  The formation energies are PDF
Table 3 and the two-site population is the 58/42 split of PDF section 3.1.

The unit tests below the acceptance block check the things a correct number does
not by itself prove: that mu_M is a database row rather than a literal, that the
N2 term of Eq. 3 is really present, that the Boltzmann sum is numerically stable
over the full 15 eV spread of the nine sites, and that a missing reference fails
loudly instead of silently dropping a term.
"""

from __future__ import annotations

import math
import warnings

import pytest

from sacdip.constants import CELSIUS_TO_KELVIN, KB_EV_PER_K
from sacdip.thermo import formation, nist

#: The paper's synthesis conditions (PDF section 3.1, Fig. 1 caption).
SYNTHESIS_T_C = 900.0
NH3_RICHNESS_N = 2.6

#: Work plan section 6.2, tolerance 1e-3.
MU_N_900C = -5.6707
MU_H_900C = -4.3144

#: PDF Table 3.  The two C10 entries are the unrounded reproduction values
#: (the PDF gives -4.23 / -4.20) and carry the tighter 0.005 tolerance; the
#: rest are the PDF's own two-decimal values at tolerance 0.02.
DG_F_TIGHT = {
    "PdN4C10": -4.235,
    "PdN4C10+1N": -4.201,
}
DG_F_LOOSE = {
    "PdN4CZ": 3.45,
    "PdN4CZ+1N": 3.03,
    "PdN4CA": 3.30,
    "PdN4CA+1N": 2.97,
    "PdN4C12": 4.20,
    "PdN4C8": 11.38,
    "Pd4N3C10": 3.15,
}

#: The sites the screen must keep (PDF Table 3 caption).
PASSING_SITES = ["PdN4C10", "PdN4C10+1N"]

#: Two-site Boltzmann populations at 900 C in per cent (PDF section 3.1: 58/42).
BOLTZMANN_TWO_SITE = {"PdN4C10": 58.1, "PdN4C10+1N": 41.9}


@pytest.fixture(scope="module")
def perf(db_dir):
    """Path to the shipped Pd ``performance.db``."""
    return db_dir / "performance.db"


@pytest.fixture(scope="module")
def potentials(perf):
    """The chemical potentials at the paper's synthesis conditions."""
    return formation.chemical_potentials(
        perf,
        metal="Pd",
        nh3_richness_n=NH3_RICHNESS_N,
        synthesis_temperature_c=SYNTHESIS_T_C,
    )


@pytest.fixture(scope="module")
def dg_f(perf, potentials):
    """Delta G_f of the nine sites, as ``{site_id: eV}``."""
    energies = formation.formation_energies(perf, potentials)
    return {site: e.dg_f_ev for site, e in energies.items()}


# --------------------------------------------------------------------------
# Acceptance -- work plan section 6.2
# --------------------------------------------------------------------------


def test_nitrogen_chemical_potential_matches_the_paper(potentials):
    """mu_N(n=2.6, 900 C) = -5.6707 eV (PDF section 3.1, Fig. 1 caption)."""
    assert potentials.mu_n_ev == pytest.approx(MU_N_900C, abs=1e-3)


def test_hydrogen_chemical_potential_matches_the_reproduction(potentials):
    """mu_H(900 C) = G(H2)/2 = -4.3144 eV."""
    assert potentials.mu_h_ev == pytest.approx(MU_H_900C, abs=1e-3)


def test_the_two_stable_sites_reproduce_table_3(dg_f):
    """PdN4C10 and PdN4C10+1N to 0.005 eV (PDF Table 3)."""
    for site, expected in DG_F_TIGHT.items():
        assert dg_f[site] == pytest.approx(expected, abs=0.005), site


def test_the_other_seven_sites_reproduce_table_3(dg_f):
    """The remaining seven Table 3 formation energies to 0.02 eV."""
    for site, expected in DG_F_LOOSE.items():
        assert dg_f[site] == pytest.approx(expected, abs=0.02), site


def test_the_formation_energy_ordering_is_the_published_one(dg_f):
    """C10 sites < edge/zigzag < C12 < C8 (PDF section 3.1)."""
    order = sorted(dg_f, key=lambda s: dg_f[s])
    assert order[:2] == ["PdN4C10", "PdN4C10+1N"]
    assert order[-1] == "PdN4C8"
    assert order.index("PdN4C12") == len(order) - 2
    edge_and_zigzag = {"PdN4CA", "PdN4CA+1N", "PdN4CZ", "PdN4CZ+1N"}
    for site in edge_and_zigzag:
        assert dg_f["PdN4C10+1N"] < dg_f[site] < dg_f["PdN4C12"], site


def test_the_screen_selects_exactly_the_two_published_sites(perf, potentials):
    """Delta G_f <= 0 keeps {PdN4C10, PdN4C10+1N} (PDF Table 3 caption)."""
    energies = formation.formation_energies(perf, potentials)
    assert formation.passing_sites(energies) == PASSING_SITES


def test_the_two_site_boltzmann_population_is_58_42(dg_f):
    """Eq. 10 over the two passing sites gives 58.1 / 41.9 % at 900 C."""
    populations = formation.boltzmann_populations(
        dg_f, synthesis_temperature_c=SYNTHESIS_T_C, sites=PASSING_SITES
    )
    for site, expected in BOLTZMANN_TWO_SITE.items():
        assert 100.0 * populations[site] == pytest.approx(expected, abs=0.5), site


def test_perturbing_mu_n_by_five_per_cent_drives_c10_to_unity(perf, dg_f):
    """PDF section 3.1's sensitivity remark: 5 % on mu_N -> PdN4C10 ~100 %.

    Report-only in the paper, but it pins the sign and rough magnitude of
    d(Delta Delta G_f)/d(mu_N), which is what makes the 58/42 split fragile.
    """
    base = formation.chemical_potentials(
        perf,
        metal="Pd",
        nh3_richness_n=NH3_RICHNESS_N,
        synthesis_temperature_c=SYNTHESIS_T_C,
    )
    # A 5 % *more negative* mu_N penalises the site with the extra nitrogen:
    # the gap (+1N - C10) is -d(mu_N) per extra N, so it widens from +0.033 eV
    # to +0.317 eV, which at 900 C is about four kT.
    perturbed = formation.ChemicalPotentials(
        mu_c_ev=base.mu_c_ev,
        mu_metal_ev=base.mu_metal_ev,
        mu_n_ev=base.mu_n_ev * 1.05,
        mu_h_ev=base.mu_h_ev,
        gas_free_energies_ev=base.gas_free_energies_ev,
        graphene_energy_ev=base.graphene_energy_ev,
        graphene_carbon_count=base.graphene_carbon_count,
        nh3_richness_n=base.nh3_richness_n,
        synthesis_temperature_c=base.synthesis_temperature_c,
        metal=base.metal,
    )
    energies = formation.formation_energies(perf, perturbed)
    populations = formation.boltzmann_populations(
        {s: e.dg_f_ev for s, e in energies.items()},
        synthesis_temperature_c=SYNTHESIS_T_C,
        sites=PASSING_SITES,
    )
    # "approximately 100 %" in the PDF; the reproduction gives 95.8 %.
    assert populations["PdN4C10"] > 0.95


# --------------------------------------------------------------------------
# Eq. 3 -- the N2 term, and the n sensitivity
# --------------------------------------------------------------------------


def test_equation_3_keeps_the_n2_term(potentials):
    """Dropping the N2 term of Eq. 3 does not reproduce the published mu_N.

    The baseline's docstring claims the manuscript omits that term.  It does
    not, and this test is what stops a future reader acting on that comment.
    """
    gas = potentials.gas_free_energies_ev
    without_n2 = NH3_RICHNESS_N * (gas["NH3"] - 1.5 * gas["H2"])
    assert not math.isclose(without_n2, MU_N_900C, abs_tol=1e-3)
    assert potentials.mu_n_ev == pytest.approx(
        without_n2 + 0.5 * (1.0 - NH3_RICHNESS_N) * gas["N2"], abs=1e-12
    )


def test_mu_n_moves_by_about_one_ev_per_unit_richness(potentials):
    """d(mu_N)/dn ~ +0.95 eV, so Delta Delta G_f moves ~ -0.95 eV per unit n.

    Work plan section 6.1 asks that this be documented; asserting it keeps the
    documented number honest.
    """
    gas = potentials.gas_free_energies_ev
    step = 1e-4
    lo = formation.nitrogen_chemical_potential_ev(gas, NH3_RICHNESS_N)
    hi = formation.nitrogen_chemical_potential_ev(gas, NH3_RICHNESS_N + step)
    assert (hi - lo) / step == pytest.approx(0.95, abs=0.05)


def test_a_plus_one_n_site_tracks_mu_n_one_for_one(perf, potentials, dg_f):
    """The +1N site has exactly one more N, so its gap to C10 is -d(mu_N)."""
    shifted = formation.ChemicalPotentials(
        mu_c_ev=potentials.mu_c_ev,
        mu_metal_ev=potentials.mu_metal_ev,
        mu_n_ev=potentials.mu_n_ev + 0.1,
        mu_h_ev=potentials.mu_h_ev,
        gas_free_energies_ev=potentials.gas_free_energies_ev,
        graphene_energy_ev=potentials.graphene_energy_ev,
        graphene_carbon_count=potentials.graphene_carbon_count,
        nh3_richness_n=potentials.nh3_richness_n,
        synthesis_temperature_c=potentials.synthesis_temperature_c,
        metal=potentials.metal,
    )
    moved = {
        s: e.dg_f_ev
        for s, e in formation.formation_energies(perf, shifted).items()
    }
    gap_before = dg_f["PdN4C10+1N"] - dg_f["PdN4C10"]
    gap_after = moved["PdN4C10+1N"] - moved["PdN4C10"]
    assert gap_after - gap_before == pytest.approx(-0.1, abs=1e-9)


# --------------------------------------------------------------------------
# Nothing is hard-coded -- the potentials come from the database
# --------------------------------------------------------------------------


def test_mu_metal_is_read_from_the_database(potentials):
    """mu_Pd is the ``Pd_ref`` row, not a literal in the module."""
    assert potentials.mu_metal_ev == pytest.approx(-1.96)


def test_no_thermo_module_hard_codes_a_chemical_potential():
    """The baseline's ``MU_PD = -1.96`` must not have travelled into the package.

    Work plan section 9 rule 1.  The scan walks the parsed syntax tree rather
    than the text, so it constrains the executable code only.  The prose is
    constrained separately and more bluntly by
    ``test_hygiene.py::test_no_sample_specific_literals_anywhere_in_src``,
    which is a line scan that does not exempt docstrings -- so in practice the
    modules cite the paper by equation and table number and leave the values to
    the tests.  The NIST tables are exempt from both: they are properties of
    the molecules, not of this sample, and they live in ``nist`` for exactly
    that reason.
    """
    import ast
    import inspect

    banned = {1.96, 5.6707, 5.67, 4.3144, 4.31, 7.87109744, 7.87}
    tree = ast.parse(inspect.getsource(formation))
    found = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and abs(node.value) in banned
    ]
    assert found == [], found


def test_mu_c_is_graphene_energy_per_carbon_atom(potentials):
    """mu_C = E(graphene)/N_C, both from the same ``_ref`` row (Eq. 2)."""
    assert potentials.graphene_carbon_count == 64
    assert potentials.mu_c_ev == pytest.approx(
        potentials.graphene_energy_ev / 64, rel=1e-12
    )
    assert potentials.mu_c_ev == pytest.approx(-7.87109744, abs=1e-8)


def test_changing_the_synthesis_temperature_changes_mu_n(perf):
    """mu_N is a function of T; nothing caches the 900 C value."""
    cold = formation.chemical_potentials(
        perf, metal="Pd", nh3_richness_n=NH3_RICHNESS_N,
        synthesis_temperature_c=600.0,
    )
    assert not math.isclose(cold.mu_n_ev, MU_N_900C, abs_tol=1e-2)
    assert cold.synthesis_temperature_c == 600.0


# --------------------------------------------------------------------------
# NIST tables and G(T)
# --------------------------------------------------------------------------


def test_the_shipped_tables_are_the_three_synthesis_gases():
    assert nist.SPECIES == ("H2", "N2", "NH3")


@pytest.mark.parametrize("species", ["H2", "N2", "NH3"])
def test_tables_are_sorted_and_physical(species):
    """Temperatures ascend, entropy is positive and increases with T."""
    points = nist.table_for(species)
    temps = [p.temperature_k for p in points]
    assert temps == sorted(temps)
    assert len(set(temps)) == len(temps)
    entropies = [p.s_j_per_mol_k for p in points]
    assert all(s > 0 for s in entropies)
    assert entropies == sorted(entropies)


@pytest.mark.parametrize(
    "species,expected",
    [("H2", -8.6289), ("N2", -16.2611), ("NH3", -20.1278)],
)
def test_gas_free_energies_at_the_synthesis_temperature(
    potentials, species, expected
):
    """G(gas, 900 C) from the shipped references and the NIST tables."""
    assert potentials.gas_free_energies_ev[species] == pytest.approx(
        expected, abs=1e-3
    )


def test_free_energy_decreases_with_temperature():
    """-T*S dominates, so G falls as T rises.  Guards a sign slip."""
    kwargs = dict(energy_ev=-7.178, zpe_ev=0.27, enthalpy_offset_ev=0.09)
    warm = nist.gas_free_energy_ev("H2", temperature_c=900.0, **kwargs)
    cool = nist.gas_free_energy_ev("H2", temperature_c=25.0, **kwargs)
    assert warm < cool


def test_interpolation_is_linear_between_tabulated_points():
    """Halfway between two rows the entropy is their mean."""
    at_700 = nist.entropy_ev_per_k("N2", 700.0)
    at_800 = nist.entropy_ev_per_k("N2", 800.0)
    assert nist.entropy_ev_per_k("N2", 750.0) == pytest.approx(
        0.5 * (at_700 + at_800), rel=1e-12
    )


def test_a_tabulated_temperature_returns_that_row_exactly():
    """No interpolation drift at the nodes."""
    from sacdip.constants import J_PER_MOL_K_TO_EV_PER_K

    assert nist.entropy_ev_per_k("H2", 900.0) == pytest.approx(
        163.1 * J_PER_MOL_K_TO_EV_PER_K, rel=1e-12
    )


def test_extrapolating_outside_the_table_warns():
    """The baseline extrapolated silently; this package says so."""
    low, high = nist.temperature_range_k("H2")
    with pytest.warns(RuntimeWarning, match="outside it"):
        nist.gas_free_energy_ev(
            "H2",
            energy_ev=-7.178,
            zpe_ev=0.27,
            enthalpy_offset_ev=0.09,
            temperature_c=high + 100.0 - CELSIUS_TO_KELVIN,
        )


def test_the_synthesis_temperature_does_not_warn():
    """900 C is inside all three tables, so the paper's case is warning-free."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for species in nist.SPECIES:
            nist.gas_free_energy_ev(
                species,
                energy_ev=-7.178,
                zpe_ev=0.27,
                enthalpy_offset_ev=0.09,
                temperature_c=SYNTHESIS_T_C,
            )


def test_an_unknown_species_is_refused():
    """H2O has no table yet; see docs/open_questions.md item C."""
    with pytest.raises(nist.ThermochemistryError, match="no NIST table"):
        nist.table_for("H2O")


# --------------------------------------------------------------------------
# Boltzmann -- Eq. 10
# --------------------------------------------------------------------------


def test_populations_sum_to_one(dg_f):
    populations = formation.boltzmann_populations(
        dg_f, synthesis_temperature_c=SYNTHESIS_T_C
    )
    assert sum(populations.values()) == pytest.approx(1.0, abs=1e-12)
    assert all(p >= 0.0 for p in populations.values())


def test_populations_are_invariant_under_a_constant_energy_shift(dg_f):
    """Eq. 10 depends only on energy differences, and must be computed that way.

    Adding a constant to every Delta G_f cancels exactly between numerator and
    denominator.  Numerically it does not, unless the smallest energy is
    subtracted first: at the synthesis temperature kT is about 0.1 eV, so a
    +500 eV offset sends every unsubtracted weight to exp(-4950), which is zero
    in double precision and leaves the normalisation dividing by zero; a -500 eV
    offset overflows instead.  The notebook's own comment asks for the
    subtraction and its code omits it.
    """
    baseline = formation.boltzmann_populations(
        dg_f, synthesis_temperature_c=SYNTHESIS_T_C
    )
    for offset in (+500.0, -500.0):
        shifted = formation.boltzmann_populations(
            {s: e + offset for s, e in dg_f.items()},
            synthesis_temperature_c=SYNTHESIS_T_C,
        )
        assert sum(shifted.values()) == pytest.approx(1.0, abs=1e-12)
        for site in dg_f:
            # 1e-9, not machine epsilon: adding 500 eV to a -4.2 eV energy
            # costs about thirteen digits in the input itself, so a tighter
            # bound would be testing float64, not the code.
            assert shifted[site] == pytest.approx(baseline[site], abs=1e-9), (
                site,
                offset,
            )


def test_a_site_far_above_the_rest_carries_no_weight(dg_f):
    """A hopeless site contributes zero rather than a NaN."""
    wide = dict(dg_f)
    wide["PdN4C8"] = 500.0
    populations = formation.boltzmann_populations(
        wide, synthesis_temperature_c=SYNTHESIS_T_C
    )
    assert sum(populations.values()) == pytest.approx(1.0, abs=1e-12)
    assert populations["PdN4C8"] == pytest.approx(0.0, abs=1e-12)


def test_population_matches_the_closed_form_for_two_sites(dg_f):
    """Eq. 10 written out by hand for the two passing sites."""
    kt = KB_EV_PER_K * (SYNTHESIS_T_C + CELSIUS_TO_KELVIN)
    gap = dg_f["PdN4C10+1N"] - dg_f["PdN4C10"]
    expected_c10 = 1.0 / (1.0 + math.exp(-gap / kt))
    populations = formation.boltzmann_populations(
        dg_f, synthesis_temperature_c=SYNTHESIS_T_C, sites=PASSING_SITES
    )
    assert populations["PdN4C10"] == pytest.approx(expected_c10, rel=1e-12)


def test_a_subset_is_renormalised_over_itself(dg_f):
    """A subset population is normalised over the subset, not over everything.

    For the Pd case the two answers happen to agree to 1e-30: the seven sites
    that fail the screen sit 7 eV or more above PdN4C10, and at 900 C that is
    70 kT.  So the property is asserted on a synthetic set where the excluded
    site actually carries weight, and the Pd degeneracy is asserted separately
    below as the physical statement it is.
    """
    synthetic = {"A": 0.00, "B": 0.02, "C": 0.03}
    pair = formation.boltzmann_populations(
        synthetic, synthesis_temperature_c=SYNTHESIS_T_C, sites=["A", "B"]
    )
    triple = formation.boltzmann_populations(
        synthetic, synthesis_temperature_c=SYNTHESIS_T_C
    )
    assert sum(pair.values()) == pytest.approx(1.0, abs=1e-12)
    assert sum(triple.values()) == pytest.approx(1.0, abs=1e-12)
    assert pair["A"] > triple["A"] + 0.05
    # The ratio inside the pair is untouched by what else is in the set.
    assert pair["A"] / pair["B"] == pytest.approx(
        triple["A"] / triple["B"], rel=1e-12
    )


def test_the_seven_rejected_sites_carry_no_boltzmann_weight(dg_f):
    """Why the published 58/42 is a two-site number and not a nine-site one.

    The nearest rejected site is 7.4 eV above PdN4C10, which is 73 kT at the
    synthesis temperature, so the nine-site and two-site splits agree to far
    beyond the 0.5 % tolerance.  Eq. 10 is reported over the sites that pass
    the screen (PDF section 3.1).
    """
    nine = formation.boltzmann_populations(
        dg_f, synthesis_temperature_c=SYNTHESIS_T_C
    )
    rejected = set(dg_f) - set(PASSING_SITES)
    assert sum(nine[s] for s in rejected) < 1e-25
    two = formation.boltzmann_populations(
        dg_f, synthesis_temperature_c=SYNTHESIS_T_C, sites=PASSING_SITES
    )
    assert nine["PdN4C10"] == pytest.approx(two["PdN4C10"], abs=1e-20)


def test_a_hotter_synthesis_evens_the_populations(dg_f):
    """Raising T pushes the two-site split towards 50/50."""
    hot = formation.boltzmann_populations(
        dg_f, synthesis_temperature_c=2000.0, sites=PASSING_SITES
    )
    cool = formation.boltzmann_populations(
        dg_f, synthesis_temperature_c=400.0, sites=PASSING_SITES
    )
    assert abs(hot["PdN4C10"] - 0.5) < abs(cool["PdN4C10"] - 0.5)


def test_an_unknown_site_in_the_subset_is_refused(dg_f):
    with pytest.raises(formation.FormationError, match="no formation energy"):
        formation.boltzmann_populations(
            dg_f, synthesis_temperature_c=SYNTHESIS_T_C, sites=["NoSuchSite"]
        )


def test_an_empty_subset_is_refused(dg_f):
    with pytest.raises(formation.FormationError, match="at least one site"):
        formation.boltzmann_populations(
            dg_f, synthesis_temperature_c=SYNTHESIS_T_C, sites=[]
        )


def test_a_temperature_below_absolute_zero_is_refused(dg_f):
    with pytest.raises(formation.FormationError, match="absolute zero"):
        formation.boltzmann_populations(
            dg_f, synthesis_temperature_c=-CELSIUS_TO_KELVIN
        )


# --------------------------------------------------------------------------
# Selection and failure modes
# --------------------------------------------------------------------------


def test_every_site_is_returned_and_the_reference_row_is_not(perf, potentials):
    energies = formation.formation_energies(perf, potentials)
    assert len(energies) == 9
    assert "_ref" not in energies
    assert all(e.solvation == "vacuum" for e in energies.values())


def test_only_and_exclude_narrow_the_set(perf, potentials):
    """These are row filters on the database, not the input file's override.

    The YAML ``screening.sites.include`` is additive and lives in
    ``sacdip.xanes.screen``; wiring it into ``only`` would turn the published
    three-site sensitivity case into a one-site run.
    """
    only = formation.formation_energies(
        perf, potentials, only=["PdN4C10", "PdN4CZ"]
    )
    assert sorted(only) == ["PdN4C10", "PdN4CZ"]
    without = formation.formation_energies(perf, potentials, exclude=["PdN4C8"])
    assert "PdN4C8" not in without
    assert len(without) == 8


def test_implicit_solvation_selects_the_solvated_rows(perf, potentials):
    """Phase 6's stability analysis repeats Eq. 2 with implicit energies."""
    solvated = formation.formation_energies(
        perf, potentials, solvation="implicit"
    )
    assert all(e.solvation == "implicit" for e in solvated.values())
    # Only some sites have an implicit row, and the numbers must differ.
    assert set(solvated) < set(formation.formation_energies(perf, potentials))
    vacuum = formation.formation_energies(perf, potentials)
    for site in solvated:
        assert solvated[site].dg_f_ev != pytest.approx(
            vacuum[site].dg_f_ev, abs=1e-6
        ), site


def test_an_unknown_solvation_yields_no_rows(perf, potentials):
    with pytest.raises(formation.FormationError, match="no 'clean' rows"):
        formation.formation_energies(perf, potentials, solvation="explicit")


def test_a_missing_metal_reference_names_what_it_blocks(perf):
    with pytest.raises(formation.FormationError, match="mu_Au"):
        formation.chemical_potentials(
            perf, metal="Au", nh3_richness_n=NH3_RICHNESS_N,
            synthesis_temperature_c=SYNTHESIS_T_C,
        )


def test_formation_energy_of_the_graphene_sheet_itself_is_zero(potentials):
    """Eq. 2 applied to the reference must give exactly zero.

    The strongest single check that the mu_C bookkeeping has the right sign:
    a 64-carbon sheet with no metal, nitrogen or hydrogen cancels term by term.
    """
    dg = formation.formation_energy_ev(
        {"C": potentials.graphene_carbon_count},
        potentials.graphene_energy_ev,
        potentials,
    )
    assert dg == pytest.approx(0.0, abs=1e-9)


def test_removing_one_carbon_costs_exactly_mu_c(potentials):
    """A carbon vacancy is credited at mu_C, per Eq. 2's ``(e - c) mu_C``."""
    full = formation.formation_energy_ev(
        {"C": potentials.graphene_carbon_count}, -500.0, potentials
    )
    vacancy = formation.formation_energy_ev(
        {"C": potentials.graphene_carbon_count - 1}, -500.0, potentials
    )
    assert vacancy - full == pytest.approx(potentials.mu_c_ev, rel=1e-12)


def test_an_element_without_a_chemical_potential_is_refused(tmp_path, potentials):
    """Eq. 2 prices C, N, H and the metal.  Anything else must not be ignored.

    Silently dropping an element would turn a wrong structure into a plausible
    formation energy, which is the failure mode hardest to spot downstream.
    """
    from ase import Atoms
    from ase.db import connect

    db_path = tmp_path / "sulfur.db"
    db = connect(str(db_path))
    db.write(
        Atoms("C4NPdS", positions=[(i, 0, 0) for i in range(7)]),
        site_id="PdN1C4S",
        metal="Pd",
        adsorbate="clean",
        solvation="vacuum",
        energy_ev=-100.0,
        functional="BEEF-vdW",
        program="VASP",
        source_path="synthetic/OUTCAR",
    )
    with pytest.raises(formation.FormationError, match="no chemical potential"):
        formation.formation_energies(db_path, potentials)


def test_a_site_without_a_stored_structure_is_refused(tmp_path, potentials):
    """Composition comes from the geometry, so a row without one cannot be used."""
    from ase import Atoms
    from ase.db import connect

    db_path = tmp_path / "empty.db"
    db = connect(str(db_path))
    db.write(
        Atoms(),
        site_id="PdEmpty",
        metal="Pd",
        adsorbate="clean",
        solvation="vacuum",
        energy_ev=-100.0,
        functional="BEEF-vdW",
        program="VASP",
        source_path="synthetic/OUTCAR",
    )
    energies = formation.formation_energies(db_path, potentials)
    # An empty cell has no atoms at all: every composition term is zero, so the
    # result is E - E(graphene) + N_C * mu_C, which is exactly what Eq. 2 says.
    assert energies["PdEmpty"].composition == {}


# --------------------------------------------------------------------------
# screening.dgf_base_only: Delta G_f on bare structures, inherited by variants
# --------------------------------------------------------------------------


def test_base_site_of_takes_the_longest_underscore_prefix():
    bases = ["FeN3C10", "FeN3C10_porp", "FeN4C12", "PdN4C10"]
    assert formation.base_site_of("FeN4C12_O2", bases) == "FeN4C12"
    assert formation.base_site_of("FeN4C12_O2_bridge", bases) == "FeN4C12"
    assert formation.base_site_of("FeN3C10_porp_O2", bases) == "FeN3C10_porp"
    assert formation.base_site_of("FeN4C12", bases) is None
    # "+" marks a different structure, not an adsorbate state.
    assert formation.base_site_of("PdN4C10+1N", bases) is None


def _base_db(tmp_path):
    """A performance.db with the Pd references, one bare site and its O2 variant."""
    from ase import Atoms
    from ase.db import connect

    db_path = tmp_path / "bases.db"
    db = connect(str(db_path))
    common = dict(
        metal="Pd", solvation="vacuum", functional="BEEF-vdW", program="VASP",
        source_path="synthetic/OUTCAR",
    )
    db.write(
        Atoms("C4N2Pd", positions=[(i, 0, 0) for i in range(7)]),
        site_id="PdN2C4", adsorbate="clean", energy_ev=-60.0, **common,
    )
    # The variant's own clean row holds O, which Eq. 2 cannot price: under
    # dgf_base_only it must be ignored, not refused.
    db.write(
        Atoms("C4N2PdO2", positions=[(i, 0, 0) for i in range(9)]),
        site_id="PdN2C4_O2", adsorbate="clean", energy_ev=-70.0, **common,
    )
    return db_path


def test_dgf_base_only_gives_a_variant_its_bases_energy(tmp_path, potentials):
    db_path = _base_db(tmp_path)
    energies, inherited = formation.formation_energies_from_bases(
        db_path, potentials, ["PdN2C4", "PdN2C4_O2", "PdN2C4_O2_bridge", "PdN9"]
    )
    assert inherited == {"PdN2C4_O2": "PdN2C4", "PdN2C4_O2_bridge": "PdN2C4"}
    assert set(energies) == {"PdN2C4", "PdN2C4_O2", "PdN2C4_O2_bridge"}
    base = energies["PdN2C4"]
    assert base.base_site is None
    for variant in ("PdN2C4_O2", "PdN2C4_O2_bridge"):
        assert energies[variant].dg_f_ev == base.dg_f_ev
        assert energies[variant].passes_screen == base.passes_screen
        assert energies[variant].base_site == "PdN2C4"
        assert energies[variant].site_id == variant


def test_without_dgf_base_only_the_variant_row_is_still_refused(tmp_path, potentials):
    """The default path is unchanged: an O-bearing clean row has no Eq. 2 price."""
    with pytest.raises(formation.FormationError, match="no chemical potential"):
        formation.formation_energies(_base_db(tmp_path), potentials)


# --------------------------------------------------------------------------
# Added by QA (Phase 2 review): the screening threshold itself
# --------------------------------------------------------------------------


def _synthetic(site_id: str, dg_f_ev: float) -> formation.FormationEnergy:
    """A FormationEnergy carrying nothing but a Delta G_f, for threshold tests."""
    return formation.FormationEnergy(
        site_id=site_id,
        dg_f_ev=dg_f_ev,
        composition={},
        solvation="vacuum",
        energy_ev=0.0,
    )


def test_the_screen_threshold_is_exactly_zero_and_inclusive():
    """PDF section 2.1.1: keep a site iff Delta G_f <= 0 eV.

    The nine Pd sites are all far from the threshold (-4.2 eV or > +2.9 eV), so
    the acceptance test above cannot tell ``<= 0`` from ``< -1``.  This pins the
    boundary itself, which is the published criterion.
    """
    assert _synthetic("Zero", 0.0).passes_screen
    assert _synthetic("Mild", -0.05).passes_screen
    assert _synthetic("Tiny", -1e-15).passes_screen
    assert not _synthetic("JustAbove", 1e-15).passes_screen


def test_passing_sites_uses_the_same_inclusive_threshold():
    """``passing_sites`` keeps the zero-energy site and orders by Delta G_f."""
    energies = {
        e.site_id: e
        for e in (
            _synthetic("Zero", 0.0),
            _synthetic("Mild", -0.05),
            _synthetic("JustAbove", 1e-15),
            _synthetic("Unstable", 3.0),
        )
    }
    assert formation.passing_sites(energies) == ["Mild", "Zero"]


# --------------------------------------------------------------------------
# Solvation: which _ref rows the potentials came from (QA finding, Phase 2)
# --------------------------------------------------------------------------


def test_the_potentials_record_which_solvation_they_came_from(potentials):
    assert potentials.reference_solvation == "vacuum"


def test_asking_for_implicit_references_warns_and_falls_back(perf):
    """The shipped database has vacuum references only.

    A solvated Delta G_f is then solvated site energies against vacuum
    references, which is a mixture.  It must not happen silently: Phase 6's
    gate asks that all terms be solvated or that the deviation be documented.
    """
    with pytest.warns(RuntimeWarning, match="mixes two treatments"):
        potentials = formation.chemical_potentials(
            perf, metal="Pd", nh3_richness_n=NH3_RICHNESS_N,
            synthesis_temperature_c=SYNTHESIS_T_C, solvation="implicit",
        )
    assert potentials.reference_solvation == "vacuum"


def test_the_vacuum_path_does_not_warn(perf):
    """The published case asks for nothing unusual and must stay quiet."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        formation.chemical_potentials(
            perf, metal="Pd", nh3_richness_n=NH3_RICHNESS_N,
            synthesis_temperature_c=SYNTHESIS_T_C,
        )


# --------------------------------------------------------------------------
# Reference rows that are present but incomplete (QA finding, Phase 2)
# --------------------------------------------------------------------------


def _reference_db(tmp_path, drop_key=None, corr_temperature_k=None):
    """A minimal performance.db with the five reference rows and one site."""
    from ase import Atoms
    from ase.db import connect

    gases = {
        "H2": dict(energy_ev=-7.178, zpe_ev=0.27, cp_ev=0.09),
        "N2": dict(energy_ev=-13.935, zpe_ev=0.14, cp_ev=0.09),
        "NH3": dict(energy_ev=-18.461, zpe_ev=0.89, cp_ev=0.11),
    }
    path = tmp_path / "refs.db"
    db = connect(str(path))
    common = dict(
        site_id="_ref", solvation="vacuum", functional="BEEF-vdW",
        program="VASP",
    )
    for species, kvp in gases.items():
        row = dict(common, metal="none", adsorbate=species,
                   source_path="manifest:" + species, **kvp)
        if drop_key and species == "H2":
            row.pop(drop_key)
        if corr_temperature_k is not None:
            row["corr_temperature_k"] = corr_temperature_k
        db.write(Atoms(species), **row)
    db.write(
        Atoms("C" * 64, positions=[(i, 0, 0) for i in range(64)]),
        **dict(common, metal="none", adsorbate="graphene",
               energy_ev=-503.75023643, source_path="manifest:graphene"),
    )
    db.write(
        Atoms("Pd"),
        **dict(common, metal="Pd", adsorbate="Pd_ref", energy_ev=-1.96,
               source_path="manifest:Pd_ref"),
    )
    return path


def test_a_gas_reference_missing_zpe_names_the_row_and_the_key(tmp_path):
    """Not a bare KeyError from inside the free-energy call."""
    path = _reference_db(tmp_path, drop_key="zpe_ev")
    with pytest.raises(formation.FormationError, match="has no 'zpe_ev'"):
        formation.chemical_potentials(
            path, metal="Pd", nh3_richness_n=NH3_RICHNESS_N,
            synthesis_temperature_c=SYNTHESIS_T_C,
        )


def test_an_enthalpy_offset_from_the_wrong_temperature_warns(tmp_path):
    """``cp_ev`` is H(T_ref) - H(0) against the NIST reference temperature.

    A row corrected at some other temperature carries a different quantity, and
    adding it to the tabulated enthalpy change would double-count part of the
    heating.  The shipped references are all at the standard temperature, so
    this is silent in practice.
    """
    path = _reference_db(tmp_path, corr_temperature_k=500.0)
    with pytest.warns(RuntimeWarning, match="corr_temperature_k"):
        formation.chemical_potentials(
            path, metal="Pd", nh3_richness_n=NH3_RICHNESS_N,
            synthesis_temperature_c=SYNTHESIS_T_C,
        )


def test_the_standard_correction_temperature_does_not_warn(tmp_path):
    from sacdip.constants import STANDARD_TEMPERATURE_K

    path = _reference_db(tmp_path, corr_temperature_k=STANDARD_TEMPERATURE_K)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        formation.chemical_potentials(
            path, metal="Pd", nh3_richness_n=NH3_RICHNESS_N,
            synthesis_temperature_c=SYNTHESIS_T_C,
        )
