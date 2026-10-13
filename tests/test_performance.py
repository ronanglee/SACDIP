"""Phase 6: the ORR free energies, the limiting potentials and the volcano.

The acceptance rows of work plan section 6.2 for this phase are "U_L(2e-) and
U_L(4e-) per site match hand-computed values from the db to 1e-6" and
"PdN4C10 reported as 2e- selective".  Both are here, with the hand computation
written out from the database rows rather than copied from a previous run of
the code under test: a test that recomputes with the same function it is
testing proves only that the function is deterministic.
"""

from __future__ import annotations

import math

import pytest

from sacdip.constants import (
    CELSIUS_TO_KELVIN,
    KB_EV_PER_K,
    DG_OOH_2E_LEG_EV,
    DG_OOH_OH_SCALING_EV,
    DG_ORR_4E_TOTAL_EV,
    STANDARD_TEMPERATURE_K,
    U0_ORR_2E_V,
    U0_ORR_4E_V,
)
from sacdip.db import link, query, schema
from sacdip.performance import orr, stability, thermal, volcano

IDENTIFIED = ("PdN4C10", "PdN4C10+1N")

#: The three sites whose adsorbates are solvated and whose clean slab is not.
UNPAIRABLE = ("Pd4N3C10", "PdN4C12", "PdN4C8")


@pytest.fixture(scope="module")
def dbs(examples_dir):
    """The three shipped databases."""
    return (
        examples_dir / "xps_clusters.db",
        examples_dir / "xanes_periodic.db",
        examples_dir / "performance.db",
    )


@pytest.fixture(scope="module")
def resolved(dbs):
    """``(performance rows by site, references, solvation by site)``."""
    candidates, references = link.resolve_candidates(
        *dbs, metal="Pd", core_level="1s"
    )
    rows = {c.site_id: c.performance for c in candidates}
    solvation = {c.site_id: c.solvation for c in candidates}
    return rows, references, solvation


@pytest.fixture(scope="module")
def evaluated(resolved):
    """Step [F] at 25 degC over every site the database holds."""
    rows, references, solvation = resolved
    return orr.evaluate(
        rows,
        references,
        temperature_k=25.0 + CELSIUS_TO_KELVIN,
        solvation=solvation,
    )


# --------------------------------------------------------------------------
# thermal: the water saturation pressure
# --------------------------------------------------------------------------
def test_the_saturation_pressure_reproduces_the_boiling_point():
    """At 1 atm the saturation line must land on 100 degC.

    The strongest single check available without a table: it uses no fitted
    quantity of ours and the answer is defined rather than measured.  A sign
    error or a transposed coefficient in the Wagner series moves it by whole
    percent.
    """
    at_boiling = thermal.water_saturation_pressure_bar(100.0 + CELSIUS_TO_KELVIN)
    assert at_boiling == pytest.approx(1.01325, rel=2e-3)


def test_the_literature_0_035_bar_is_the_300_k_value_not_the_standard_one():
    """0.035 bar is quoted everywhere; it is not the standard-temperature value.

    This is the reason the package evaluates a correlation instead of hard-coding
    the literature number, and the difference it records -- about 2.8 meV per
    H2O -- is small but is the kind of thing that is easier to assert once than
    to rediscover.
    """
    at_300 = thermal.water_saturation_pressure_bar(300.0)
    at_standard = thermal.water_saturation_pressure_bar(STANDARD_TEMPERATURE_K)
    assert at_300 == pytest.approx(0.035, abs=5e-4)
    assert at_standard == pytest.approx(0.0317, abs=5e-4)

    shift = STANDARD_TEMPERATURE_K * KB_EV_PER_K * math.log(at_300 / at_standard)
    assert shift == pytest.approx(0.0028, abs=2e-4)


def test_the_saturation_pressure_rises_with_temperature():
    """Monotonic over the whole liquid range, as a vapour pressure must be."""
    temperatures = [280.0, 298.15, 320.0, 350.0, 373.15, 450.0, 600.0]
    pressures = [thermal.water_saturation_pressure_bar(t) for t in temperatures]
    assert pressures == sorted(pressures)


@pytest.mark.parametrize("temperature_k", [273.0, 0.0, 700.0])
def test_the_saturation_pressure_refuses_to_extrapolate(temperature_k):
    """Outside the liquid range there is no saturation line to evaluate."""
    with pytest.raises(thermal.ThermalError, match="triple point|critical point"):
        thermal.water_saturation_pressure_bar(temperature_k)


# --------------------------------------------------------------------------
# thermal: the four routes
# --------------------------------------------------------------------------
def test_a_gas_reference_goes_through_ideal_gas_thermochemistry(dbs):
    """The Phase 6 gate: a row with ``geometry`` never uses its cached numbers.

    Checked by the size of the answer, not only by the label: the entropy term
    a cached assembly would omit is 0.40 eV for H2, so ``correction_ev`` being
    *negative* is the property that distinguishes the two routes.
    """
    _, _, performance = dbs
    row = _reference(performance, "H2")
    result = thermal.free_energy(row, STANDARD_TEMPERATURE_K)

    assert result.method == "ideal_gas"
    # Exactly 1 bar, the thermochemical standard state. This read 1.01325 --
    # the standard *atmosphere* -- until Phase 6 QA caught it, and the defect
    # was pinned right here by a test that asserted the wrong number.
    assert result.pressure_bar == 1.0
    assert result.entropy_term_ev == pytest.approx(0.40, abs=0.02)
    assert result.correction_ev < 0.0
    cached = float(row["zpe_ev"]) + float(row["cp_ev"])
    assert result.correction_ev == pytest.approx(cached - result.entropy_term_ev, abs=0.02)


def test_a_gas_reference_without_modes_raises_rather_than_guessing(dbs):
    """Rebuilding G from zpe_ev + cp_ev would be wrong by T*S, so it is refused."""
    _, _, performance = dbs
    row = _reference(performance, "H2")
    stripped = query.Row(
        id=row.id, kvp=dict(row.kvp), data={}, natoms=row.natoms, atoms=row.atoms
    )
    with pytest.raises(thermal.ThermalError, match="vib_energies_ev"):
        thermal.free_energy(stripped, STANDARD_TEMPERATURE_K)


def test_the_water_reference_is_priced_at_the_pressure_it_is_given(dbs):
    """1 bar instead of the saturation pressure is worth +0.086 eV per H2O.

    The figure the work plan's gate names.  It follows from the ideal-gas
    pressure term alone, kT ln(p/p0), so it is checked against that rather than
    against a stored number.
    """
    _, _, performance = dbs
    row = _reference(performance, "H2O")
    saturation = thermal.water_saturation_pressure_bar(STANDARD_TEMPERATURE_K)

    liquid = thermal.free_energy(
        row, STANDARD_TEMPERATURE_K, pressure_bar=saturation
    )
    at_one_bar = thermal.free_energy(row, STANDARD_TEMPERATURE_K, pressure_bar=1.0)

    expected = (
        STANDARD_TEMPERATURE_K * KB_EV_PER_K * math.log(1.0 / saturation)
    )
    # 1e-6 eV, not tighter: ASE carries its own kB and the two differ in the
    # last digits, which is a fact about the constants and not about the code.
    assert at_one_bar.value_ev - liquid.value_ev == pytest.approx(expected, abs=1e-6)
    assert at_one_bar.value_ev - liquid.value_ev == pytest.approx(0.0887, abs=5e-4)

    # The work plan and open question C quote +0.0861 eV. That is the same
    # quantity evaluated at the literature's 0.035 bar rather than at the
    # saturation pressure this package computes, and the 2.6 meV between them is
    # the 300 K / standard-temperature difference recorded above -- not a
    # disagreement about the physics.
    at_literature = thermal.free_energy(
        row, STANDARD_TEMPERATURE_K, pressure_bar=0.035
    )
    assert at_one_bar.value_ev - at_literature.value_ev == pytest.approx(
        0.0861, abs=5e-4
    )


def test_an_adsorbed_state_goes_through_the_harmonic_route(dbs):
    """And its correction is the ZPE-dominated positive number it should be."""
    _, _, performance = dbs
    row = _row(performance, "PdN4C10", "OOH")
    result = thermal.free_energy(row, STANDARD_TEMPERATURE_K)

    assert result.method == "harmonic"
    assert result.pressure_bar is None
    assert result.zpe_ev == pytest.approx(float(row["zpe_ev"]), abs=1e-9)
    assert result.correction_ev == pytest.approx(float(row["dg_corr_ev"]), abs=1e-6)


def test_a_bare_slab_has_no_thermal_data_and_is_priced_electronically(dbs):
    """G = E for the clean slab, which is the CHE convention, not an omission."""
    _, _, performance = dbs
    row = _row(performance, "PdN4C10", "clean")
    result = thermal.free_energy(row, STANDARD_TEMPERATURE_K)

    assert result.method == "electronic"
    assert result.correction_ev == 0.0
    assert result.value_ev == pytest.approx(float(row["energy_ev"]))


def test_a_cached_correction_warns_when_the_temperature_does_not_match(dbs):
    """Work plan section 4.3: a stored dg_corr_ev is not re-derived, so say so."""
    _, _, performance = dbs
    row = _row(performance, "PdN4C10", "OOH")
    without_modes = query.Row(
        id=row.id, kvp=dict(row.kvp), data={}, natoms=row.natoms, atoms=row.atoms
    )
    same = thermal.free_energy(without_modes, float(row["corr_temperature_k"]))
    assert same.method == "cached"
    assert same.warnings == ()

    elsewhere = thermal.free_energy(without_modes, 60.0 + CELSIUS_TO_KELVIN)
    assert elsewhere.method == "cached"
    assert any("not re-derived" in w for w in elsewhere.warnings)
    assert elsewhere.value_ev == pytest.approx(same.value_ev)


def test_a_pressure_for_something_that_is_not_a_gas_is_an_error(dbs):
    """Silently ignoring it would leave the caller believing a wrong number."""
    _, _, performance = dbs
    row = _row(performance, "PdN4C10", "OOH")
    with pytest.raises(thermal.ThermalError, match="not a gas reference"):
        thermal.free_energy(row, STANDARD_TEMPERATURE_K, pressure_bar=0.035)


def test_the_modes_are_sorted_before_ideal_gas_thermochemistry_sees_them(dbs):
    """``IdealGasThermo`` keeps the last 3N-6, which is right only if sorted.

    A database written by somebody else can hold them in any order, and the
    wrong subset gives a plausible number rather than an error -- so the order
    must not be trusted.  Reversing the stored list must change nothing.
    """
    _, _, performance = dbs
    row = _reference(performance, "H2O")
    modes = list(row.data[schema.PERFORMANCE_DATA_VIB_KEY])
    shuffled = query.Row(
        id=row.id,
        kvp=dict(row.kvp),
        data={schema.PERFORMANCE_DATA_VIB_KEY: list(reversed(modes))},
        natoms=row.natoms,
        atoms=row.atoms,
    )
    assert thermal.free_energy(
        shuffled, STANDARD_TEMPERATURE_K
    ).value_ev == pytest.approx(
        thermal.free_energy(row, STANDARD_TEMPERATURE_K).value_ev, abs=1e-12
    )


# --------------------------------------------------------------------------
# orr: the numbers, computed by hand from the rows
# --------------------------------------------------------------------------
@pytest.mark.parametrize("site_id", IDENTIFIED)
def test_the_limiting_potentials_match_a_hand_computation(dbs, evaluated, site_id):
    """Work plan section 6.2's performance acceptance row, to 1e-6.

    Rebuilt here from the database rows through the CHE stoichiometry written
    out in full, so that a change to either the stoichiometry or the free-energy
    route breaks this test rather than moving with it.
    """
    _, _, performance = dbs
    temperature = 25.0 + CELSIUS_TO_KELVIN
    pressure = thermal.water_saturation_pressure_bar(temperature)

    g_h2 = thermal.free_energy(_reference(performance, "H2"), temperature).value_ev
    g_h2o = thermal.free_energy(
        _reference(performance, "H2O"), temperature, pressure_bar=pressure
    ).value_ev
    g_clean = thermal.free_energy(
        _row(performance, site_id, "clean"), temperature
    ).value_ev

    def dg(state: str, n_water: float, n_hydrogen: float) -> float:
        value = thermal.free_energy(
            _row(performance, site_id, state), temperature
        ).value_ev
        return value - g_clean - n_water * g_h2o + n_hydrogen * g_h2

    dg_ooh = dg("OOH", 2.0, 1.5)
    dg_o = dg("O", 1.0, 1.0)
    dg_oh = dg("OH", 1.0, 0.5)

    steps = (
        dg_ooh - DG_ORR_4E_TOTAL_EV,
        dg_o - dg_ooh,
        dg_oh - dg_o,
        -dg_oh,
    )
    expected_4e = -max(steps)
    expected_2e = min(
        DG_ORR_4E_TOTAL_EV - dg_ooh, dg_ooh - DG_OOH_2E_LEG_EV
    )

    site = evaluated.sites[site_id]
    assert site.dg_ooh_ev == pytest.approx(dg_ooh, abs=1e-6)
    assert site.dg_o_ev == pytest.approx(dg_o, abs=1e-6)
    assert site.dg_oh_ev == pytest.approx(dg_oh, abs=1e-6)
    assert site.u_l_4e_v == pytest.approx(expected_4e, abs=1e-6)
    assert site.u_l_2e_v == pytest.approx(expected_2e, abs=1e-6)
    assert site.steps_4e_ev == pytest.approx(steps, abs=1e-6)


def test_the_overpotentials_are_measured_against_the_25_degc_potentials(evaluated):
    """eta = U_eq - U_L, with U_eq the constants and nothing else."""
    for site in evaluated.sites.values():
        if site.u_l_4e_v is None:
            continue
        assert site.overpotential_4e_v == pytest.approx(U0_ORR_4E_V - site.u_l_4e_v)
        assert site.overpotential_2e_v == pytest.approx(U0_ORR_2E_V - site.u_l_2e_v)


def test_pdn4c10_is_two_electron_selective(evaluated):
    """Work plan section 6.2: the paper's qualitative finding for Pd-N-C.

    It is on the weak-binding leg, where the shared first step limits both
    paths, so the U_L comparison is a tie by construction and the verdict comes
    from the overpotential -- which is what ``selectivity_basis`` records.  A
    site that cannot get past O2 + (H+ + e-) -> OOH* is nearer to driving the
    peroxide reaction than the water one.
    """
    site = evaluated.sites["PdN4C10"]
    assert site.selectivity == "2e"
    assert site.selectivity_basis == "shared_limiting_step"
    assert site.limiting_step_4e == orr.SHARED_FIRST_STEP
    assert site.limiting_step_2e == orr.SHARED_FIRST_STEP
    assert site.u_l_2e_v == pytest.approx(site.u_l_4e_v, abs=1e-12)
    assert site.overpotential_2e_v < site.overpotential_4e_v


def test_the_shared_limiting_step_always_favours_peroxide(evaluated):
    """Because the two equilibrium potentials differ by 0.53 V and U_L does not."""
    for site in evaluated.sites.values():
        if site.selectivity_basis != "shared_limiting_step":
            continue
        assert site.selectivity == "2e"
        assert site.overpotential_4e_v - site.overpotential_2e_v == pytest.approx(
            U0_ORR_4E_V - U0_ORR_2E_V, abs=1e-9
        )


def test_a_site_whose_clean_slab_is_a_different_solvation_gets_nothing(evaluated):
    """Mixing treatments would put a solvation energy into every Delta G.

    The three sites here have implicit adsorbates and a vacuum-only clean slab.
    Reporting them by pairing across treatments is the failure this refuses.
    """
    for site_id in UNPAIRABLE:
        site = evaluated.sites[site_id]
        assert site.descriptor_ev is None
        assert site.u_l_4e_v is None and site.u_l_2e_v is None
        assert site.selectivity == "unknown"
        assert any("clean-slab row" in w for w in site.warnings), site_id


def test_a_missing_o_or_oh_degrades_to_the_two_electron_leg(resolved):
    """U_L(4e-) is a minimum over four steps; a subset can only overestimate it."""
    rows, references, solvation = resolved
    trimmed = {
        "PdN4C10": {
            state: row
            for state, row in rows["PdN4C10"].items()
            if state in ("clean", "OOH")
        }
    }
    result = orr.evaluate(
        trimmed,
        references,
        temperature_k=25.0 + CELSIUS_TO_KELVIN,
        solvation=solvation,
    )
    site = result.sites["PdN4C10"]
    assert site.u_l_2e_v is not None
    assert site.u_l_4e_v is None
    assert site.steps_4e_ev == ()
    assert any("only the 2-electron leg" in w for w in site.warnings)


def test_a_missing_ooh_falls_back_to_the_scaling_relation_and_says_so(resolved):
    """The documented fallback of work plan Phase 6, never silent."""
    rows, references, solvation = resolved
    trimmed = {
        "PdN4C10": {
            state: row
            for state, row in rows["PdN4C10"].items()
            if state in ("clean", "OH")
        }
    }
    result = orr.evaluate(
        trimmed,
        references,
        temperature_k=25.0 + CELSIUS_TO_KELVIN,
        solvation=solvation,
    )
    site = result.sites["PdN4C10"]
    assert site.descriptor_source == "scaling"
    assert site.descriptor_ev == pytest.approx(
        site.dg_oh_ev + DG_OOH_OH_SCALING_EV, abs=1e-12
    )
    assert any("scaling relation" in w for w in site.warnings)


def test_a_missing_reference_row_is_refused_rather_than_worked_around(resolved):
    """No amount of adsorbate data substitutes for the water reference."""
    rows, references, _ = resolved
    without_water = link.References(
        rows={k: v for k, v in references.rows.items() if k != "H2O"}
    )
    with pytest.raises(orr.OrrError, match="H2O"):
        orr.evaluate(rows, without_water, temperature_k=25.0 + CELSIUS_TO_KELVIN)


# --------------------------------------------------------------------------
# orr: temperature
# --------------------------------------------------------------------------
def test_running_at_60_degc_moves_only_the_free_energies(resolved):
    """Work plan Phase 6's temperature test.

    Every Delta G moves, because each is a difference of free energies that are
    all temperature dependent; the constants it is compared against do not, and
    the code says so rather than silently re-deriving 1.23 V.  The site's own
    arithmetic must still close: U_L(2e-) is a function of the descriptor alone,
    at any temperature.
    """
    rows, references, solvation = resolved
    hot = orr.evaluate(
        rows,
        references,
        temperature_k=60.0 + CELSIUS_TO_KELVIN,
        solvation=solvation,
    )
    cold = orr.evaluate(
        rows,
        references,
        temperature_k=25.0 + CELSIUS_TO_KELVIN,
        solvation=solvation,
    )
    assert hot.temperature_k == pytest.approx(333.15)
    assert hot.water_pressure_bar > cold.water_pressure_bar

    for site_id in IDENTIFIED:
        warm, cool = hot.sites[site_id], cold.sites[site_id]
        assert warm.dg_ooh_ev != pytest.approx(cool.dg_ooh_ev, abs=1e-4)
        assert warm.u_l_2e_v == pytest.approx(
            min(
                DG_ORR_4E_TOTAL_EV - warm.dg_ooh_ev,
                warm.dg_ooh_ev - DG_OOH_2E_LEG_EV,
            ),
            abs=1e-12,
        )
    assert any("not re-derived at other temperatures" in w for w in hot.warnings)
    assert not any("not re-derived at other temperatures" in w for w in cold.warnings)


def test_an_explicit_water_pressure_is_used_and_disclosed(resolved):
    """For reproducing a published number that fixed one; never silently."""
    rows, references, solvation = resolved
    result = orr.evaluate(
        rows,
        references,
        temperature_k=25.0 + CELSIUS_TO_KELVIN,
        solvation=solvation,
        water_pressure_bar=0.035,
    )
    assert result.water_reference == "explicit"
    assert result.water_pressure_bar == 0.035
    assert any("explicit" in w for w in result.warnings)


# --------------------------------------------------------------------------
# orr: the ensemble
# --------------------------------------------------------------------------
def test_the_ensemble_is_the_weighted_descriptor(resolved):
    """Sum w_i dG_i, with the weights renormalised over usable sites."""
    rows, references, solvation = resolved
    weights = {"PdN4C10": 0.6, "PdN4C10+1N": 0.4}
    result = orr.evaluate(
        rows,
        references,
        temperature_k=25.0 + CELSIUS_TO_KELVIN,
        solvation=solvation,
        weights=weights,
    )
    ensemble = result.ensemble
    assert sum(ensemble.weights.values()) == pytest.approx(1.0, abs=1e-9)
    expected = sum(
        weight * result.sites[site_id].dg_ooh_ev
        for site_id, weight in weights.items()
    )
    assert ensemble.descriptor_ev == pytest.approx(expected, abs=1e-12)
    assert ensemble.u_l_2e_v == pytest.approx(
        min(
            DG_ORR_4E_TOTAL_EV - expected,
            expected - DG_OOH_2E_LEG_EV,
        ),
        abs=1e-12,
    )


def test_a_weighted_site_with_no_descriptor_is_dropped_not_zeroed(resolved):
    """Unknown is not inactive; averaging it as zero would move the ensemble."""
    rows, references, solvation = resolved
    weights = {"PdN4C10": 0.5, "PdN4C10+1N": 0.3, "PdN4C8": 0.2}
    result = orr.evaluate(
        rows,
        references,
        temperature_k=25.0 + CELSIUS_TO_KELVIN,
        solvation=solvation,
        weights=weights,
    )
    ensemble = result.ensemble
    assert ensemble.dropped == ("PdN4C8",)
    assert set(ensemble.weights) == {"PdN4C10", "PdN4C10+1N"}
    assert ensemble.weights["PdN4C10"] == pytest.approx(0.5 / 0.8)
    assert ensemble.descriptor_ev == pytest.approx(
        (0.5 * result.sites["PdN4C10"].dg_ooh_ev
         + 0.3 * result.sites["PdN4C10+1N"].dg_ooh_ev) / 0.8,
        abs=1e-12,
    )


# --------------------------------------------------------------------------
# volcano
# --------------------------------------------------------------------------
def test_the_envelope_peaks_are_where_the_two_legs_cross():
    """0.86 V at 4.06 eV for the 4-electron leg, 0.70 V at 4.22 eV for the 2.

    The 2-electron peak sitting exactly on its own equilibrium potential is the
    check that matters: it is what "a peroxide catalyst obeying scaling can at
    best be thermoneutral" means arithmetically.
    """
    assert volcano.envelope_4e_v(4.06) == pytest.approx(0.86, abs=1e-9)
    assert volcano.envelope_2e_v(4.22) == pytest.approx(U0_ORR_2E_V, abs=1e-9)
    for descriptor in (3.6, 4.0, 4.06, 4.22, 4.6, 5.2):
        assert volcano.envelope_4e_v(descriptor) <= 0.86 + 1e-12
        assert volcano.envelope_2e_v(descriptor) <= U0_ORR_2E_V + 1e-12


def test_the_two_envelopes_share_their_weak_binding_leg():
    """Above 4.22 eV both are 4.92 - dG: the same first step limits both."""
    for descriptor in (4.3, 4.6, 5.0):
        assert volcano.envelope_4e_v(descriptor) == pytest.approx(
            volcano.envelope_2e_v(descriptor), abs=1e-12
        )
    # ... and they separate on the strong-binding side.
    assert volcano.envelope_4e_v(3.9) > volcano.envelope_2e_v(3.9)


def test_the_volcano_carries_every_site_and_the_ensemble(resolved):
    """One figure, both envelopes, the sites and one weighted point."""
    rows, references, solvation = resolved
    weights = {"PdN4C10": 0.6, "PdN4C10+1N": 0.4}
    result = orr.evaluate(
        rows,
        references,
        temperature_k=25.0 + CELSIUS_TO_KELVIN,
        solvation=solvation,
        weights=weights,
    )
    built = volcano.build(result, weights=weights)

    labels = [p.label for p in built.points]
    assert set(labels) >= set(IDENTIFIED)
    assert labels[-1] == "ensemble"
    assert sum(1 for p in built.points if p.is_ensemble) == 1
    for site_id in UNPAIRABLE:
        assert site_id not in labels

    assert len(built.descriptor_ev) == len(built.envelope_4e_v)
    assert built.peak_4e == pytest.approx((4.06, 0.86), abs=1e-9)
    assert built.peak_2e == pytest.approx((4.22, 0.70), abs=1e-9)
    # Every sampled envelope value agrees with the closed form.
    for x, y4, y2 in zip(
        built.descriptor_ev, built.envelope_4e_v, built.envelope_2e_v
    ):
        assert y4 == pytest.approx(volcano.envelope_4e_v(x), abs=1e-12)
        assert y2 == pytest.approx(volcano.envelope_2e_v(x), abs=1e-12)


def test_a_site_sits_on_or_below_the_four_electron_envelope(resolved, evaluated):
    """The envelope assumes universal scaling; a real site can only do worse."""
    built = volcano.build(evaluated)
    for point in built.points:
        if point.u_l_4e_v is None:
            continue
        assert point.u_l_4e_v <= volcano.envelope_4e_v(point.descriptor_ev) + 1e-9


def test_a_site_lies_exactly_on_the_two_electron_curve(evaluated):
    """The 2-electron leg is a function of the descriptor, so it is not a bound."""
    built = volcano.build(evaluated)
    for point in built.points:
        if point.u_l_2e_v is None:
            continue
        assert point.u_l_2e_v == pytest.approx(
            volcano.envelope_2e_v(point.descriptor_ev), abs=1e-12
        )


# --------------------------------------------------------------------------
# stability
# --------------------------------------------------------------------------
def test_stability_reports_both_solvation_treatments(dbs):
    """Neither supersedes the other: vacuum is published, implicit is the cell."""
    _, _, performance = dbs
    result = stability.compare(
        performance,
        metal="Pd",
        nh3_richness_n=2.6,
        synthesis_temperature_c=900.0,
        only=list(IDENTIFIED),
    )
    assert set(result.sites) == set(IDENTIFIED)
    for site in result.sites.values():
        assert site.vacuum_ev < 0.0
        assert site.implicit_ev is not None
        assert site.difference_ev == pytest.approx(
            site.implicit_ev - site.vacuum_ev, abs=1e-12
        )


def test_stability_discloses_that_the_references_were_never_solvated(dbs):
    """The solvated column is a mixed quantity and must say so every time."""
    _, _, performance = dbs
    result = stability.compare(
        performance,
        metal="Pd",
        nh3_richness_n=2.6,
        synthesis_temperature_c=900.0,
        only=list(IDENTIFIED),
    )
    assert result.reference_solvation["implicit"] == "vacuum"
    assert any("mixed quantity" in w for w in result.warnings)


def test_stability_names_the_sites_it_could_not_solvate(dbs):
    """Three sites were never run solvated; the report must not just omit them."""
    _, _, performance = dbs
    result = stability.compare(
        performance,
        metal="Pd",
        nh3_richness_n=2.6,
        synthesis_temperature_c=900.0,
    )
    assert set(result.without_solvated_energy) == set(UNPAIRABLE)
    assert any("no solvated formation energy" in w for w in result.warnings)


def test_the_published_vacuum_column_is_unchanged_by_phase_6(dbs):
    """Phase 2's Table 3 numbers must survive the stability comparison verbatim.

    The whole risk of computing Delta G_f a second way is that the first way
    quietly moves with it.  Compared against :mod:`sacdip.thermo.formation`
    directly rather than against a stored literal, so the check is of the
    package's own consistency.
    """
    from sacdip.thermo import formation

    _, _, performance = dbs
    potentials = formation.chemical_potentials(
        performance, metal="Pd", nh3_richness_n=2.6, synthesis_temperature_c=900.0
    )
    published = formation.formation_energies(performance, potentials)
    result = stability.compare(
        performance,
        metal="Pd",
        nh3_richness_n=2.6,
        synthesis_temperature_c=900.0,
    )
    for site_id, entry in published.items():
        assert result.sites[site_id].vacuum_ev == pytest.approx(
            entry.dg_f_ev, abs=1e-12
        ), site_id


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _row(performance_db, site_id: str, adsorbate: str):
    """Return one site row, read with its structure and data."""
    rows = query.read_rows(
        performance_db, with_atoms=True, site_id=site_id, adsorbate=adsorbate
    )
    solvated = [r for r in rows if str(r["solvation"]) == "implicit"]
    chosen = solvated or rows
    assert chosen, site_id + "/" + adsorbate + " is not in the database"
    return chosen[0]


def _reference(performance_db, species: str):
    """Return one ``_ref`` row, read with its structure and data."""
    rows = query.read_rows(
        performance_db,
        with_atoms=True,
        site_id=schema.REFERENCE_SITE_ID,
        adsorbate=species,
    )
    assert rows, species + " is not in the database"
    return rows[0]


# --------------------------------------------------------------------------
# The two temperatures are never swapped (work plan Phase 6 gate)
# --------------------------------------------------------------------------
def test_the_experiment_temperature_moves_the_orr_and_not_the_formation_energy(
    examples_dir, tmp_path
):
    """Eq. 2 is a synthesis quantity; the volcano is an experiment one.

    The gate's "synthesis and experiment temperatures are never swapped" trap,
    tested from the input file down rather than by reading the code: raising the
    cell temperature by 35 K must move every Delta G(OOH*) and leave every
    Delta G_f exactly where it was, in both solvation treatments.
    """
    from sacdip import input as input_module, pipeline

    text = (examples_dir / "input.yaml").read_text()
    assert "experiment_temperature_c: 25" in text
    hot_file = tmp_path / "input.yaml"
    hot_file.write_text(text.replace("experiment_temperature_c: 25", "experiment_temperature_c: 60"))
    for name in (
        "xps_clusters.db",
        "xanes_periodic.db",
        "performance.db",
        "wang_et_al_xps_pyridinic_background_corrected.csv",
        "wang_exp_vals.csv",
    ):
        (tmp_path / name).write_bytes((examples_dir / name).read_bytes())

    cold = pipeline.run(
        input_module.load(examples_dir / "input.yaml"), sensitivity=False
    )
    hot = pipeline.run(input_module.load(hot_file), sensitivity=False)

    for site_id in IDENTIFIED:
        assert hot.performance.result.sites[site_id].dg_ooh_ev != pytest.approx(
            cold.performance.result.sites[site_id].dg_ooh_ev, abs=1e-4
        )
        warm = hot.performance.stability.sites[site_id]
        cool = cold.performance.stability.sites[site_id]
        assert warm.vacuum_ev == pytest.approx(cool.vacuum_ev, abs=1e-12)
        assert warm.implicit_ev == pytest.approx(cool.implicit_ev, abs=1e-12)

    # And the identification half is untouched from end to end.
    assert hot.distribution.result.fractions == pytest.approx(
        cold.distribution.result.fractions
    )


def test_the_free_energy_parts_add_up_to_the_whole(dbs):
    """G = E + ZPE + [H(T) - H(0)] - T*S, exactly, on every route that reports parts.

    The parts are what a reader checks the number by, so they must be the
    decomposition of *this* number and not a second calculation of roughly the
    same thing.  Asserted at 1e-9 across a gas reference and two adsorbed
    states, which covers both the ideal-gas and the harmonic routes.
    """
    _, _, performance = dbs
    cases = [
        (_reference(performance, "H2"), None),
        (
            _reference(performance, "H2O"),
            thermal.water_saturation_pressure_bar(STANDARD_TEMPERATURE_K),
        ),
        (_row(performance, "PdN4C10", "OOH"), None),
        (_row(performance, "PdN4C10", "OH"), None),
    ]
    for row, pressure in cases:
        result = thermal.free_energy(
            row, STANDARD_TEMPERATURE_K, pressure_bar=pressure
        )
        assembled = (
            result.energy_ev
            + result.zpe_ev
            + result.enthalpy_ev
            - result.entropy_term_ev
        )
        assert result.value_ev == pytest.approx(assembled, abs=1e-9), result
        assert result.correction_ev == pytest.approx(
            result.value_ev - result.energy_ev, abs=1e-12
        )
