"""THE acceptance test -- work plan section 6.2, from the input file alone.

Every row of section 6.2 that the built phases cover is asserted here against
one ``sacdip run examples/pdnc/input.yaml``.  Nothing about the sample is
written into this file that is not also in ``examples/pdnc/input.yaml`` or in
the shipped databases: the constants below are the *published* values being
checked, and the test's whole point is that the package reaches them from the
input file without being told them.

Three section 6.2 rows need a second run because they change an input:

* the Voigt line shape (``xps.lineshape: voigt``),
* the three-site override (``screening.sites.include: [PdN4CZ]``),
* the ``energy_shift_ev: auto`` calibration.

Each gets its own fixture that edits the shipped input file in a temporary
directory, so the shipped one stays the published case.

Two rows are asserted at values that differ from the printed PDF, both ruled by
Ronan on 2026-09-15 and both recorded in ``docs/open_questions.md``:
``Delta_exp`` of the metal-free reference peak (item H, +0.3 not +0.6) and the
three-site distribution (item I, the fitted 0.0/37.2/62.8 not section 3.1's
44/14/42).  The package was right in both cases; no tolerance was loosened.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from sacdip import input as input_module
from sacdip import pipeline
from sacdip.io import report as report_module

# --------------------------------------------------------------------------
# Published values under test (work plan section 6.2)
# --------------------------------------------------------------------------
#: PDF section 3.1, Figure 1 caption; and the reproduction's mu_H.
MU_N_EV = -5.6707
MU_H_EV = -4.3144

#: PDF Table 3.  The first two are the passing sites, at the tighter tolerance.
DG_F_PASSING_EV = {"PdN4C10": -4.235, "PdN4C10+1N": -4.201}
DG_F_REST_EV = {
    "PdN4CZ": 3.45,
    "PdN4CZ+1N": 3.03,
    "PdN4CA": 3.30,
    "PdN4CA+1N": 2.97,
    "PdN4C12": 4.20,
    "PdN4C8": 11.38,
    "Pd4N3C10": 3.15,
}

#: Baseline notebook cell 0, at 5 % (open question B: **not** PDF Table 3).
NOTEBOOK_R_FACTORS = {
    "PdN4C10": 0.002345,
    "PdN4C10+1N": 0.002224,
    "PdN4CZ": 0.002420,
    "PdN4CZ+1N": 0.003284,
    "PdN4CA": 0.004688,
    "PdN4CA+1N": 0.004859,
    "PdN4C12": 0.008488,
    "PdN4C8": 0.012743,
    "Pd4N3C10": 0.024042,
}

#: Exact, from the shipped database.  The gap between the top two is 5.4 %, so
#: the ordering row and not the value row is what pins them.
R_FACTOR_ORDER = [
    "PdN4C10+1N",
    "PdN4C10",
    "PdN4CZ",
    "PdN4CZ+1N",
    "PdN4CA",
    "PdN4CA+1N",
    "PdN4C12",
    "PdN4C8",
    "Pd4N3C10",
]

#: PDF Table 3 caption.
PASSING = ("PdN4C10", "PdN4C10+1N")

#: PDF Table 4 / Figure S10, keyed by (site, environment).
E_B_VBM_EV = {
    ("PdN4C10", "n_1s"): 398.495,
    ("PdN4C10+1N", "1_n_1s"): 399.082,
    ("PdN4C10+1N", "3_n_1s"): 399.272,
    ("PdN4C10+1N", "5_n_1s"): 401.575,
}

#: PDF Table 4's Delta_exp column, in the table's row order, with the
#: metal-free reference cell corrected from +0.6 to +0.3 (ruling H).
DELTA_EXP_EV = (-0.3, -0.9, -1.1, +0.3)

#: PDF Table 4's "% of summed peak", same row order.
AMPLITUDES_PERCENT = (33.3, 1.3, 21.6, 43.7)

#: PDF section 3.1 and Figure 3.
DISTRIBUTION_PERCENT = {"PdN4C10": 59.3, "PdN4C10+1N": 40.7}
R_SQUARED = 0.9830

#: Table S3 (reproduction): the coherent shifts, PdN4C10's share.
COHERENT_PERCENT = {-0.1: 60.0, +0.1: 51.4}

#: PDF abstract, section 3.1 and conclusion: the ONE-AT-A-TIME envelope.
ENVELOPE_PERCENT = {"PdN4C10": (51.0, 67.0), "PdN4C10+1N": (33.0, 49.0)}

#: PDF section 3.1, reported separately from the envelope.
WORST_COMBINED_PERCENT = {"PdN4C10": 47.0, "PdN4C10+1N": 53.0}

#: PDF section 3.1's independent extreme (ruling J: the value reproduces, the
#: sentence naming which peaks moved does not).
INDEPENDENT_EXTREME_PERCENT = {"PdN4C10": 17.0, "PdN4C10+1N": 83.0}

#: PDF section 3.1, Figure S11: Voigt at fixed total FWHM.
VOIGT_PERCENT = {"PdN4C10": 62.0, "PdN4C10+1N": 38.0}

#: PDF section 3.1, Eq. 10 over the two passing sites.
BOLTZMANN_PERCENT = {"PdN4C10": 58.1, "PdN4C10+1N": 41.9}

#: The fitted three-site distribution (ruling I), not section 3.1's 44/14/42.
THREE_SITE_PERCENT = {"PdN4C10": 0.0, "PdN4C10+1N": 37.2, "PdN4CZ": 62.8}
THIRD_SITE = "PdN4CZ"

#: The calibrated XANES shift, which ``auto`` must find (work plan Phase 3).
PUBLISHED_SHIFT_EV = 7.8


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture(scope="session")
def input_path(examples_dir: Path) -> Path:
    """The shipped input file -- the one a user runs."""
    return examples_dir / "input.yaml"


@pytest.fixture(scope="session")
def parsed(input_path: Path):
    return input_module.load(input_path)


@pytest.fixture(scope="session")
def result(parsed):
    """One full pipeline run of the published case."""
    return pipeline.run(parsed)


def _variant(examples_dir: Path, tmp_path: Path, **changes) -> Path:
    """Write a copy of the shipped input file with ``changes`` applied.

    The copy sits beside the originals so that every relative path in it still
    resolves; only the keys named are touched, which keeps a variant honest
    about being one edit away from the published case.
    """
    document = yaml.safe_load((examples_dir / "input.yaml").read_text())
    for dotted, value in changes.items():
        block, _, key = dotted.partition(".")
        target = document[block]
        while "." in key:
            head, _, key = key.partition(".")
            target = target[head]
        target[key] = value
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    for name in (
        "wang_et_al_xps_pyridinic_background_corrected.csv",
        "wang_exp_vals.csv",
        "xps_clusters.db",
        "xanes_periodic.db",
        "performance.db",
    ):
        (tmp_path / name).write_bytes((examples_dir / name).read_bytes())
    return path


@pytest.fixture(scope="module")
def voigt_result(examples_dir: Path, tmp_path_factory):
    """The published case refitted with a Voigt line shape at fixed total FWHM."""
    tmp = tmp_path_factory.mktemp("voigt")
    path = _variant(examples_dir, tmp, **{"xps.lineshape": "voigt"})
    return pipeline.run(input_module.load(path), sensitivity=False)


@pytest.fixture(scope="module")
def three_site_result(examples_dir: Path, tmp_path_factory):
    """The ``screening.sites.include`` case: an additive third site."""
    tmp = tmp_path_factory.mktemp("three_site")
    path = _variant(examples_dir, tmp, **{"screening.sites.include": [THIRD_SITE]})
    return pipeline.run(input_module.load(path), sensitivity=False)


@pytest.fixture(scope="module")
def auto_shift_result(examples_dir: Path, tmp_path_factory):
    """The same case with the XANES shift calibrated rather than given."""
    tmp = tmp_path_factory.mktemp("auto_shift")
    path = _variant(examples_dir, tmp, **{"xanes.energy_shift_ev": "auto"})
    return pipeline.run(input_module.load(path), sensitivity=False)


def _peaks_in_table_order(result):
    """The fitted peaks in PDF Table 4's row order (reference last)."""
    return list(result.distribution.result.peaks)


# --------------------------------------------------------------------------
# The input file itself
# --------------------------------------------------------------------------
def test_the_shipped_input_file_validates_against_the_shipped_data(parsed):
    """Work plan section 6.1: the example must pass its own validator."""
    report = input_module.validate(parsed)
    assert report.errors == (), report.errors
    assert report.ok


def test_both_temperatures_are_present_and_distinct(parsed):
    """The trap the work plan names twice: synthesis T is not experiment T.

    They enter different equations -- synthesis into Eqs. 3 and 10 and the gas
    free energies, experiment into every Phase 6 free energy -- and swapping
    them would leave every number in this file looking plausible.
    """
    assert parsed.sample.synthesis_temperature_c != parsed.sample.experiment_temperature_c
    assert parsed.sample.synthesis_temperature_k > parsed.sample.experiment_temperature_k


# --------------------------------------------------------------------------
# [A] Thermodynamics -- work plan section 6.2 rows 1-5
# --------------------------------------------------------------------------
def test_nitrogen_chemical_potential(result):
    """mu_N(n, T) from the input file's own n and synthesis temperature."""
    assert result.screen.potentials.mu_n_ev == pytest.approx(MU_N_EV, abs=1e-3)


def test_hydrogen_chemical_potential(result):
    assert result.screen.potentials.mu_h_ev == pytest.approx(MU_H_EV, abs=1e-3)


def test_formation_energies_of_the_two_passing_sites(result):
    """PDF Table 3's first two rows, at the tighter 0.005 eV tolerance."""
    energies = result.screen.formation_energies
    for site, expected in DG_F_PASSING_EV.items():
        assert energies[site].dg_f_ev == pytest.approx(expected, abs=0.005), site


def test_formation_energies_of_the_other_seven_sites(result):
    energies = result.screen.formation_energies
    for site, expected in DG_F_REST_EV.items():
        assert energies[site].dg_f_ev == pytest.approx(expected, abs=0.02), site


def test_formation_energy_ordering(result):
    """PDF section 3.1: C10 < edge/zigzag < C12 < C8, exactly."""
    energies = result.screen.formation_energies
    ordered = sorted(energies, key=lambda s: energies[s].dg_f_ev)
    assert ordered[:2] == list(PASSING)
    edge = {"PdN4CZ", "PdN4CZ+1N", "PdN4CA", "PdN4CA+1N"}
    assert edge.issubset(set(ordered[2:7]))
    assert ordered[-2:] == ["PdN4C12", "PdN4C8"]


def test_exactly_two_sites_pass_the_screen(result):
    """PDF Table 3 caption: Delta G_f <= 0 gives these two and no others."""
    assert result.screen.result.passing == PASSING


def test_a_high_r_factor_never_removes_a_site(result):
    """PDF section 2.1.1: the R-factor is reported, never a filter.

    The single most important assertion about step [B].  The worst R-factor in
    the set is nearly eleven times the best, and it belongs to a site that
    fails on thermodynamics anyway -- so the way to check the rule is that the
    *passing* set is decided by Delta G_f alone.
    """
    screen = result.screen.result
    for site in screen.sites:
        assert site.passes == (site.dg_f_ev <= 0.0), site.site_id
    worst = max(result.screen.r_factors.values(), key=lambda r: r.r_factor)
    best = min(result.screen.r_factors.values(), key=lambda r: r.r_factor)
    assert worst.r_factor > 5.0 * best.r_factor


# --------------------------------------------------------------------------
# [B] XANES -- rows 6-7
# --------------------------------------------------------------------------
def test_all_nine_r_factors_match_the_notebook(result):
    """Open question B: the notebook's values at 5 %, not PDF Table 3's."""
    factors = result.screen.r_factors
    assert set(factors) == set(NOTEBOOK_R_FACTORS)
    for site, expected in NOTEBOOK_R_FACTORS.items():
        assert factors[site].r_factor == pytest.approx(expected, rel=0.05), site


def test_the_r_factor_ordering_is_exact(result):
    """The top two are transposed relative to PDF Table 3; Figure 1 agrees with us."""
    factors = result.screen.r_factors
    assert sorted(factors, key=lambda s: factors[s].r_factor) == R_FACTOR_ORDER


def test_no_experimental_point_is_masked_by_the_shift(result):
    """A shorter comparison window is an easier one; here nothing is dropped."""
    assert all(r.n_masked == 0 for r in result.screen.r_factors.values())


def test_auto_calibrates_the_published_shift(auto_shift_result):
    """``energy_shift_ev: auto`` must land on the hand-tuned value."""
    screen = auto_shift_result.screen.result
    assert screen.shift_was_auto
    assert screen.energy_shift_ev == pytest.approx(PUBLISHED_SHIFT_EV, abs=0.2)
    assert screen.passing == PASSING


# --------------------------------------------------------------------------
# [C] Binding energies -- rows 8-10
# --------------------------------------------------------------------------
def test_every_extrapolated_binding_energy(result):
    """PDF Table 4 / Figure S10, all four environments at 0.01 eV."""
    found = {
        (be.site_id, be.env_label): be.e_b_vbm_ev
        for be in result.extrapolation.binding_energies
    }
    assert set(found) == set(E_B_VBM_EV)
    for key, expected in E_B_VBM_EV.items():
        assert found[key] == pytest.approx(expected, abs=0.01), key


def test_only_the_passing_sites_are_extrapolated(result):
    """A site the screen rejected contributes no peak, so it is not fitted."""
    assert {be.site_id for be in result.extrapolation.binding_energies} <= set(PASSING)


def test_the_graphitic_environment_is_reported_and_not_fitted(result):
    """PDF Table 4 lists the graphitic row with a Delta_exp and no percentage."""
    reported = result.distribution.reported_peaks
    assert [p.env_type for p in reported] == ["graphitic"]
    assert reported[0].delta_exp_ev == pytest.approx(-0.8, abs=0.05)
    assert all(p.env_type == "pyridinic" for p in result.distribution.peaks)


# --------------------------------------------------------------------------
# [D] Distribution -- rows 11-15
# --------------------------------------------------------------------------
def test_delta_exp_of_every_fitted_peak(result):
    """PDF Table 4, with the reference cell at +0.3 eV (ruling H, not +0.6)."""
    found = tuple(p.delta_exp_ev for p in _peaks_in_table_order(result))
    assert found == pytest.approx(DELTA_EXP_EV, abs=0.05)


def test_fitted_amplitudes(result):
    """PDF Table 4's "% of summed peak", reference peak included."""
    amplitudes = result.distribution.result.amplitudes_percent
    assert amplitudes == pytest.approx(AMPLITUDES_PERCENT, abs=0.5)


def test_the_amplitudes_are_non_negative_and_sum_to_one(result):
    weights = result.distribution.result.weights
    assert all(w >= 0.0 for w in weights)
    assert float(sum(weights)) == pytest.approx(1.0, abs=1e-9)


def test_the_published_distribution(result):
    """PDF section 3.1, after the metal-free peak is removed and the rest renormalised."""
    fractions = result.distribution.fractions
    assert set(fractions) == set(DISTRIBUTION_PERCENT)
    for site, expected in DISTRIBUTION_PERCENT.items():
        assert fractions[site] == pytest.approx(expected, abs=0.5), site
    assert sum(fractions.values()) == pytest.approx(100.0, abs=1e-9)


def test_the_reference_peak_is_removed_after_the_fit_not_before(result):
    """Its amplitude is fitted and large; it is absent from the distribution."""
    reference = [p for p in result.distribution.result.peaks if p.is_reference]
    assert len(reference) == 1
    index = result.distribution.result.peaks.index(reference[0])
    assert result.distribution.result.amplitudes_percent[index] > 1.0
    assert reference[0].label not in result.distribution.fractions


def test_a_site_with_two_environments_has_them_summed(result):
    """PDF section 2.1.3: one structure, several unique N-metal peaks, one share."""
    peaks = result.distribution.result.peaks
    amplitudes = result.distribution.result.amplitudes_percent
    multi = "PdN4C10+1N"
    contributing = [i for i, p in enumerate(peaks) if p.label == multi]
    assert len(contributing) == 2
    total = sum(amplitudes[i] for i in contributing)
    non_reference = sum(
        amplitudes[i] for i, p in enumerate(peaks) if not p.is_reference
    )
    assert result.distribution.fractions[multi] == pytest.approx(
        100.0 * total / non_reference, abs=1e-9
    )


def test_fit_quality(result):
    assert result.distribution.result.r_squared == pytest.approx(R_SQUARED, abs=1e-3)


def test_sigma_is_the_input_files_own(result, parsed):
    """Not a fitted parameter here: the input file gives it and nothing moves it."""
    assert result.distribution.result.sigma_ev == parsed.xps.sigma_ev
    assert result.distribution.result.fwhm_ev == pytest.approx(
        parsed.xps.sigma_ev * 2.0 * math.sqrt(2.0 * math.log(2.0)), abs=1e-12
    )


# --------------------------------------------------------------------------
# Sensitivity -- rows 16-20
# --------------------------------------------------------------------------
def test_coherent_shifts(result):
    """Table S3 (reproduction): every peak moved together by +-0.1 eV."""
    rows = {
        round(row.shift_ev, 3): row
        for row in result.distribution.sensitivity.rows_in("coherent")
    }
    for shift, expected in COHERENT_PERCENT.items():
        assert rows[shift].fractions["PdN4C10"] == pytest.approx(expected, abs=0.5)


def test_the_one_at_a_time_envelope(result):
    """The range PDF section 3.1 quotes: each perturbation applied alone."""
    envelope = result.distribution.sensitivity.envelope
    for site, (low, high) in ENVELOPE_PERCENT.items():
        assert envelope[site][0] == pytest.approx(low, abs=1.0), site
        assert envelope[site][1] == pytest.approx(high, abs=1.0), site


def test_the_envelope_is_not_the_combined_grid(result):
    """Guard against the two ranges being conflated.

    The combined grid reaches below the envelope -- that lower corner is the
    worst case PDF section 3.1 reports *separately* -- so folding it into the
    envelope would silently widen the published range.
    """
    sweep = result.distribution.sensitivity
    site = "PdN4C10"
    assert sweep.combined_extremes[site][0] < sweep.envelope[site][0]


def test_the_worst_combined_case(result):
    """PDF section 3.1: +0.1 eV with sigma narrowed 10 %."""
    sweep = result.distribution.sensitivity
    low = sweep.combined_extremes["PdN4C10"][0]
    assert low == pytest.approx(WORST_COMBINED_PERCENT["PdN4C10"], abs=1.0)
    assert sweep.combined_extremes["PdN4C10+1N"][1] == pytest.approx(
        WORST_COMBINED_PERCENT["PdN4C10+1N"], abs=1.0
    )


def test_the_independent_extreme(result):
    """PDF section 3.1's 17/83: the corner of the per-peak +-0.1 eV scan.

    Ruling J: the value reproduces; the sentence naming which peaks moved does
    not, and only that sentence would need rewording.
    """
    sweep = result.distribution.sensitivity
    assert sweep.independent_extremes["PdN4C10"][0] == pytest.approx(
        INDEPENDENT_EXTREME_PERCENT["PdN4C10"], abs=1.0
    )
    assert sweep.independent_extremes["PdN4C10+1N"][1] == pytest.approx(
        INDEPENDENT_EXTREME_PERCENT["PdN4C10+1N"], abs=1.0
    )


def test_voigt_at_fixed_total_width(voigt_result):
    """PDF section 3.1, Figure S11: 62/38 with the total FWHM pinned."""
    fractions = voigt_result.distribution.fractions
    for site, expected in VOIGT_PERCENT.items():
        assert fractions[site] == pytest.approx(expected, abs=1.0), site
    fitted = voigt_result.distribution.result
    assert fitted.lineshape == "voigt"
    assert fitted.gamma_ev is not None and fitted.gamma_ev > 0.0


# --------------------------------------------------------------------------
# [E] Boltzmann -- rows 21-22
# --------------------------------------------------------------------------
def test_boltzmann_populations(result):
    """PDF Eq. 10 at the synthesis temperature over the two passing sites."""
    populations = result.boltzmann.populations
    for site, expected in BOLTZMANN_PERCENT.items():
        assert 100.0 * populations[site] == pytest.approx(expected, abs=0.5), site


def test_a_five_percent_change_in_mu_n_collapses_the_population(result):
    """PDF section 3.1, report only: the check is far softer than the fit.

    A 5 % change in mu_N moves Eq. 10 to nearly a single site while the
    spectroscopic distribution stays near 59/41.  That is why Eq. 10 supports
    the XPS distribution rather than replacing it.
    """
    perturbed = result.boltzmann.perturbed["+5%"]
    assert 100.0 * perturbed["PdN4C10"] > 90.0
    assert result.distribution.fractions["PdN4C10"] == pytest.approx(
        DISTRIBUTION_PERCENT["PdN4C10"], abs=0.5
    )


# --------------------------------------------------------------------------
# The user override -- row 23
# --------------------------------------------------------------------------
def test_sites_include_is_additive(three_site_result):
    """It forces a site in; it does not restrict the run to that site."""
    screen = three_site_result.screen.result
    assert set(screen.passing) == set(PASSING) | {THIRD_SITE}
    forced = screen[THIRD_SITE]
    assert forced.forced_by_user
    assert not forced.passes_thermodynamic


def test_the_three_site_distribution_is_the_fitted_one(three_site_result):
    """Ruling I: the fitted 0.0/37.2/62.8, not PDF section 3.1's 44/14/42.

    Section 3.1's triple comes from the superseded notebook cell 7 and is not a
    least-squares result at any width; no fit reaches it.  The paper itself
    disregards this case on thermodynamic grounds.
    """
    fractions = three_site_result.distribution.fractions
    assert set(fractions) == set(THREE_SITE_PERCENT)
    for site, expected in THREE_SITE_PERCENT.items():
        assert fractions[site] == pytest.approx(expected, abs=1.0), site


def test_the_three_site_case_warns_about_the_unresolvable_pair(three_site_result):
    """Two peaks 0.1 eV apart under a 1.37 eV FWHM fix their sum, not their split."""
    warnings = " ".join(three_site_result.distribution.warnings).lower()
    assert "resolve" in warnings or "resolution" in warnings
    assert THIRD_SITE.lower() in warnings


def test_the_override_does_not_disturb_the_published_case(result):
    """With an empty override nothing is forced and nothing is excluded."""
    assert all(
        not site.forced_by_user and not site.excluded_by_user
        for site in result.screen.result.sites
    )


# --------------------------------------------------------------------------
# [F] Performance -- not built
# --------------------------------------------------------------------------
def test_performance_is_available_for_both_identified_sites(result):
    """Step [F] runs, on exactly the sites the screen passed and no others.

    The inverse of the test this replaces, which asserted the stage was not
    built.  ``missing`` is still measured against the states the free-energy
    diagram needs rather than the smaller set below which nothing can be said,
    so an empty tuple here means all four states are present, not merely enough
    to start.
    """
    performance = result.performance
    assert performance.available
    assert performance.reason is None
    assert set(performance.missing) == set(PASSING)
    for site, states in performance.missing.items():
        assert states == (), site
    assert set(performance.result.sites) == set(PASSING)
    for site in PASSING:
        assert performance.solvation[site] == "implicit"


def test_both_water_and_hydrogen_references_are_present(result):
    """The CHE references every intermediate to H2 and H2O (work plan Phase 6).

    Both rows are in ``performance.db`` since 2026-09-15.  A missing one is
    reported on its own rather than among the adsorbates, because it is absent
    once for the whole database rather than once per site -- so the assertion
    that the list is empty is also the assertion that nothing is being hidden
    in the per-site list.
    """
    assert result.performance.missing_references == ()
    references = result.performance.result.sites[PASSING[0]].free_energies
    assert {"H2", "H2O"} <= set(references)
    assert all(references[gas].method == "ideal_gas" for gas in ("H2", "H2O"))


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------
def test_the_report_lists_every_assumption(result):
    """Phase 5 QA gate: n, T, sigma, shift and solver must all be stated."""
    assumptions = result.assumptions
    for key in (
        "synthesis_temperature_c",
        "experiment_temperature_c",
        "nh3_richness_n",
        "sigma_ev",
        "lineshape",
        "solver",
        "xanes_energy_shift_ev",
        "xanes_shift_was_auto",
        "round_positions_to_ev",
        "metal_free_reference",
    ):
        assert key in assumptions, key
    markdown = report_module.to_markdown(result)
    for key in assumptions:
        assert key in markdown, key


def test_the_report_discloses_the_r_factor_discrepancy(result):
    """Phase 5 must say the shipped R-factors differ from PDF Table 3."""
    markdown = report_module.to_markdown(result)
    joined = " ".join(result.disclosures)
    assert "Table 3" in joined
    assert "-7 % to -20 %" in joined
    assert "Table 3" in markdown


def test_the_report_names_all_three_sensitivity_ranges(result):
    """Quoting the widest as "the" uncertainty would misstate the analysis."""
    markdown = report_module.to_markdown(result)
    assert "one-at-a-time" in markdown
    assert "combined grid" in markdown
    assert "independent corners" in markdown


def test_writing_the_report_produces_json_markdown_and_figures(result, tmp_path):
    paths = report_module.write(result, tmp_path / "out", figures=True)
    assert paths.result_json.exists()
    assert paths.report_md.exists()
    assert len(paths.figures) == 5
    assert all(p.exists() and p.stat().st_size > 0 for p in paths.figures)
    json.loads(paths.result_json.read_text())


def test_figures_can_be_switched_off(result, tmp_path):
    paths = report_module.write(result, tmp_path / "nofig", figures=False)
    assert paths.figures == ()
    assert not (tmp_path / "nofig" / report_module.FIGURES_DIR).exists()


# --------------------------------------------------------------------------
# The regression lock
# --------------------------------------------------------------------------
#: Keys of ``result.json`` that are about this particular run rather than about
#: the science, and so are not compared with the shipped expectation.
_NOT_COMPARED = frozenset({"sacdip_version", "input_file"})


def _compare(actual, expected, path: str, failures: list[str]) -> None:
    """Walk two JSON trees, comparing floats with a tolerance and the rest exactly."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            failures.append(path + ": expected an object, got " + type(actual).__name__)
            return
        missing = sorted(set(expected) - set(actual) - _NOT_COMPARED)
        added = sorted(set(actual) - set(expected) - _NOT_COMPARED)
        if missing:
            failures.append(path + ": missing key(s) " + ", ".join(missing))
        if added:
            failures.append(path + ": unexpected key(s) " + ", ".join(added))
        for key in sorted(set(expected) & set(actual) - _NOT_COMPARED):
            _compare(actual[key], expected[key], path + "." + str(key), failures)
        return
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            failures.append(
                path + ": expected a list of " + str(len(expected)) + ", got "
                + (str(len(actual)) if isinstance(actual, list) else type(actual).__name__)
            )
            return
        for index, (a, e) in enumerate(zip(actual, expected)):
            _compare(a, e, path + "[" + str(index) + "]", failures)
        return
    if isinstance(expected, bool) or expected is None:
        if actual != expected:
            failures.append(path + ": " + repr(actual) + " != " + repr(expected))
        return
    if isinstance(expected, (int, float)):
        if not isinstance(actual, (int, float)) or not math.isclose(
            float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9
        ):
            failures.append(path + ": " + repr(actual) + " != " + repr(expected))
        return
    if actual != expected:
        failures.append(path + ": " + repr(actual) + " != " + repr(expected))


def test_the_run_reproduces_the_shipped_expected_output(result, examples_dir):
    """``examples/pdnc/expected_output.json`` must still be what the run produces.

    The published rows above are asserted at the work plan's tolerances, which
    are loose enough that a small drift in an intermediate could hide inside
    them.  This compares the whole result tree at 1e-9, so anything that moves
    -- a slope, a per-cluster energy, a sensitivity row, a warning -- has to be
    looked at and the file deliberately regenerated.

    Two keys are skipped: the version, which changes on every release without
    changing an answer, and the input file's path, which depends on where the
    run was started.
    """
    expected = json.loads((examples_dir / "expected_output.json").read_text())
    failures: list[str] = []
    _compare(report_module.to_dict(result), expected, "result", failures)
    assert not failures, "\n".join(failures[:20])
