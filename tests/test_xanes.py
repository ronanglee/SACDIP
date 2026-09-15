"""Phase 3 -- the XANES sanity check and the screen.

The R-factor targets are the baseline notebook's, not PDF Table 3's: Ronan's
ruling on open question B, 2026-09-14.  Seven of the nine Table 3 values do not
reproduce from the raw FDMNES output by any normalisation, shift or
interpolation tried, and Table 3's top two rows are transposed relative to the
data (PDF Fig. 1's x-axis agrees with the data).  See ``docs/open_questions.md``.

The package's FDMNES reader keeps the first data row that the notebook's
``lines[2:]`` slice drops, which moves each R-factor by at most 0.9 % -- inside
the 5 % tolerance of work plan section 6.2, and it leaves the ordering
unchanged.  Both sets of targets are asserted below: the notebook values at the
5 % tolerance the work plan sets, and the exact db-side values at 1e-6 so that
a silent change to the reader or the interpolation cannot pass.

The single most important assertion in this file is
``test_a_terrible_r_factor_does_not_remove_a_site``: the R-factor is reported
and never filters (PDF section 2.1.1).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from sacdip.io.spectra import Spectrum, SpectrumError, minmax_normalise, read_spectrum
from sacdip.thermo import formation
from sacdip.xanes import rfactor, screen

#: The paper's synthesis conditions, needed for the formation energies the
#: screen runs on.
SYNTHESIS_T_C = 900.0
NH3_RICHNESS_N = 2.6

#: The calibrated XANES shift of the baseline, in eV (work plan section 6.1).
PUBLISHED_SHIFT_EV = 7.8

#: Work plan section 6.2: notebook cell 0 run on the raw run_conv.txt files,
#: at 5 % relative tolerance.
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

#: The same nine computed from the shipped ``xanes_periodic.db``, which is what
#: this package must produce exactly.  Work plan section 6.2 lists these too.
DB_R_FACTORS = {
    "PdN4C10": 0.002324,
    "PdN4C10+1N": 0.002205,
    "PdN4CZ": 0.002407,
    "PdN4CZ+1N": 0.003280,
    "PdN4CA": 0.004685,
    "PdN4CA+1N": 0.004857,
    "PdN4C12": 0.008486,
    "PdN4C8": 0.012762,
    "Pd4N3C10": 0.024062,
}

#: Work plan section 6.2, "R-factor ordering", exact.  Note the first two are
#: transposed relative to PDF Table 3 and agree with PDF Fig. 1's x-axis.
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

#: The sites the thermodynamic screen keeps (PDF Table 3 caption).
PASSING_SITES = ("PdN4C10", "PdN4C10+1N")


@pytest.fixture(scope="module")
def experimental(examples_dir):
    """The measured Pd K-edge XANES that the R-factor is taken against."""
    return read_spectrum(examples_dir / "wang_exp_vals.csv")


@pytest.fixture(scope="module")
def spectra(data_dir):
    """``{site_id: data dict}`` from the shipped ``xanes_periodic.db``."""
    from ase.db import connect

    db = connect(str(data_dir / "xanes_periodic.db"))
    return {r.key_value_pairs["site_id"]: dict(r.data) for r in db.select()}


@pytest.fixture(scope="module")
def formation_energies(data_dir):
    """Delta G_f of the nine sites at the paper's synthesis conditions."""
    potentials = formation.chemical_potentials(
        data_dir / "performance.db",
        metal="Pd",
        nh3_richness_n=NH3_RICHNESS_N,
        synthesis_temperature_c=SYNTHESIS_T_C,
    )
    return formation.formation_energies(data_dir / "performance.db", potentials)


@pytest.fixture(scope="module")
def results(experimental, spectra):
    """R-factors of all nine sites at the published shift."""
    return rfactor.r_factors(
        experimental, spectra, energy_shift_ev=PUBLISHED_SHIFT_EV
    )


# --------------------------------------------------------------------------
# Acceptance -- work plan section 6.2
# --------------------------------------------------------------------------


def test_all_nine_r_factors_match_the_notebook(results):
    """The nine notebook values, at the 5 % relative tolerance of section 6.2."""
    assert set(results) == set(NOTEBOOK_R_FACTORS)
    for site, expected in NOTEBOOK_R_FACTORS.items():
        assert results[site].r_factor == pytest.approx(expected, rel=0.05), site


def test_all_nine_r_factors_match_the_shipped_database_exactly(results):
    """Tighter than the acceptance tolerance, to pin the reader and the spline.

    A change to the FDMNES reader, the interpolation kind or the normalisation
    order would move these by more than 1e-6 while still passing the 5 % row.
    """
    for site, expected in DB_R_FACTORS.items():
        assert results[site].r_factor == pytest.approx(expected, abs=1e-6), site


def test_the_reader_difference_stays_inside_the_tolerance(results):
    """The package keeps a data row the notebook drops; that is worth <= 0.9 %."""
    deviations = {
        site: abs(results[site].r_factor - NOTEBOOK_R_FACTORS[site])
        / NOTEBOOK_R_FACTORS[site]
        for site in NOTEBOOK_R_FACTORS
    }
    assert max(deviations.values()) < 0.01, deviations


def test_the_r_factor_ordering_is_the_notebooks(results):
    """Exact ordering, section 6.2.  The top two are transposed in Table 3."""
    assert sorted(results, key=lambda s: results[s].r_factor) == R_FACTOR_ORDER


def test_r_factors_comes_back_ordered_by_agreement(results):
    """``r_factors`` returns best-first, the order PDF Fig. 1 plots."""
    assert list(results) == R_FACTOR_ORDER


def test_the_top_two_are_separated_by_only_a_few_per_cent(results):
    """Why the ordering row, not the value row, is what pins the top two.

    They differ by about 5 %, which is the acceptance tolerance itself, so the
    values alone could not distinguish them.
    """
    best, second = results["PdN4C10+1N"].r_factor, results["PdN4C10"].r_factor
    assert 0.0 < (second - best) / best < 0.10


def test_auto_shift_reproduces_the_published_calibration(
    experimental, spectra, formation_energies
):
    """``energy_shift_ev: auto`` lands within 0.2 eV of the baseline's 7.8 eV."""
    shift, was_auto = screen.resolve_energy_shift(
        "auto", experimental, spectra, formation_energies
    )
    assert was_auto
    assert shift == pytest.approx(PUBLISHED_SHIFT_EV, abs=0.2)


def test_the_screen_selects_exactly_the_two_published_sites(
    formation_energies, results
):
    """Delta G_f <= 0 gives {PdN4C10, PdN4C10+1N} (PDF Table 3 caption)."""
    result = screen.screen(
        formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    assert result.passing == PASSING_SITES


# --------------------------------------------------------------------------
# The R-factor never filters (PDF section 2.1.1) -- the central rule
# --------------------------------------------------------------------------


def test_a_terrible_r_factor_does_not_remove_a_site(formation_energies, results):
    """The screen is thermodynamic. A ruinous R-factor changes nothing.

    This is the rule the whole module exists to keep: the R-factor is "a
    complementary sanity check on the thermodynamic analysis" and is reported,
    never used as a filter.  If this test ever fails, the published result has
    been changed by code, not by data.
    """
    wrecked = dict(results)
    wrecked["PdN4C10"] = rfactor.RFactorResult(
        r_factor=1.0e6,
        energy_shift_ev=PUBLISHED_SHIFT_EV,
        n_points=74,
        n_masked=0,
        overlap_ev=(0.0, 40.0),
    )
    result = screen.screen(
        formation_energies, wrecked, energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    assert result.passing == PASSING_SITES
    assert result["PdN4C10"].passes
    assert result["PdN4C10"].r_factor_outlier


def test_an_excellent_r_factor_does_not_rescue_a_site(formation_energies, results):
    """The converse: perfect agreement cannot save a thermodynamically dead site."""
    flattered = dict(results)
    flattered["PdN4C8"] = rfactor.RFactorResult(
        r_factor=0.0,
        energy_shift_ev=PUBLISHED_SHIFT_EV,
        n_points=74,
        n_masked=0,
        overlap_ev=(0.0, 40.0),
    )
    result = screen.screen(
        formation_energies, flattered, energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    assert "PdN4C8" not in result.passing
    assert not result["PdN4C8"].passes


def test_a_site_without_a_spectrum_is_still_screened(formation_energies, results):
    """A missing spectrum must not silently drop a candidate."""
    partial = {s: r for s, r in results.items() if s != "PdN4C10"}
    result = screen.screen(
        formation_energies, partial, energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    assert result.passing == PASSING_SITES
    assert result["PdN4C10"].r_factor is None
    assert any("no XANES spectrum" in w for w in result.warnings)


def test_the_screen_runs_with_no_r_factors_at_all(formation_energies):
    """Thermodynamics alone identifies the same two sites."""
    result = screen.screen(
        formation_energies, None, energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    assert result.passing == PASSING_SITES
    assert all(s.r_factor is None for s in result.sites)


# --------------------------------------------------------------------------
# The outlier warning -- reported, never acted on
# --------------------------------------------------------------------------


def test_the_outlier_warning_fires_on_a_synthetic_case(formation_energies, results):
    """A passing site more than warn_ratio x the best passing R-factor."""
    doctored = dict(results)
    doctored["PdN4C10"] = rfactor.RFactorResult(
        r_factor=results["PdN4C10+1N"].r_factor * 2.5,
        energy_shift_ev=PUBLISHED_SHIFT_EV,
        n_points=74,
        n_masked=0,
        overlap_ev=(0.0, 40.0),
    )
    result = screen.screen(
        formation_energies, doctored, energy_shift_ev=PUBLISHED_SHIFT_EV,
        warn_ratio=2.0,
    )
    assert result["PdN4C10"].r_factor_outlier
    assert any("never removes a site" in w for w in result.warnings)


def test_the_published_case_raises_no_outlier_warning(formation_energies, results):
    """The two identified sites agree with each other to well inside 2x."""
    result = screen.screen(
        formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
        warn_ratio=2.0,
    )
    assert not any(s.r_factor_outlier for s in result.sites)
    assert result.warnings == ()


def test_the_outlier_check_ignores_rejected_sites(formation_energies, results):
    """Pd4N3C10's R-factor is 10x the best, but it fails the screen anyway.

    Comparing against rejected sites would make the warning fire constantly and
    mean nothing.
    """
    result = screen.screen(
        formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
        warn_ratio=2.0,
    )
    assert results["Pd4N3C10"].r_factor > 2.0 * results["PdN4C10+1N"].r_factor
    assert not result["Pd4N3C10"].r_factor_outlier


def test_a_non_positive_warn_ratio_is_refused(formation_energies, results):
    with pytest.raises(screen.ScreenError, match="must be positive"):
        screen.screen(
            formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
            warn_ratio=0.0,
        )


# --------------------------------------------------------------------------
# Eq. 1 itself
# --------------------------------------------------------------------------


def test_an_identical_spectrum_scores_zero(experimental):
    """R = 0 when the calculated spectrum is the experimental one."""
    same = Spectrum(x=experimental.x.copy(), y=experimental.y.copy())
    result = rfactor.r_factor(experimental, same, energy_shift_ev=0.0)
    assert result.r_factor == pytest.approx(0.0, abs=1e-20)


def test_both_spectra_are_minmax_normalised(experimental, spectra):
    """Scaling either spectrum by a constant must not move the R-factor.

    This is what "both min-max normalised" means operationally, and it is the
    check that catches a normalisation applied to only one of the two.
    """
    base = rfactor.r_factor(
        experimental, spectra["PdN4C10"], energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    scaled_exp = Spectrum(x=experimental.x, y=experimental.y * 37.0 + 5.0)
    from_exp = rfactor.r_factor(
        scaled_exp, spectra["PdN4C10"], energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    scaled_calc = {
        "energy_ev": spectra["PdN4C10"]["energy_ev"],
        "mu": np.asarray(spectra["PdN4C10"]["mu"]) * 11.0 - 3.0,
    }
    from_calc = rfactor.r_factor(
        experimental, scaled_calc, energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    assert from_exp.r_factor == pytest.approx(base.r_factor, rel=1e-12)
    assert from_calc.r_factor == pytest.approx(base.r_factor, rel=1e-12)


def test_the_calculated_spectrum_is_normalised_over_its_whole_range(
    experimental, spectra
):
    """Not over the experimental window.

    The baseline normalises the calculated spectrum before masking, so its
    scale is a property of the calculation, not of where the experimental
    window falls.  Truncating the calculated spectrum to the compared window
    therefore *must* change the R-factor; if it did not, the normalisation had
    silently moved after the mask.
    """
    full = rfactor.r_factor(
        experimental, spectra["PdN4C10"], energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    energy = np.asarray(spectra["PdN4C10"]["energy_ev"])
    mu = np.asarray(spectra["PdN4C10"]["mu"])
    window = (energy + PUBLISHED_SHIFT_EV >= experimental.x[0] - 1.0) & (
        energy + PUBLISHED_SHIFT_EV <= experimental.x[-1] + 1.0
    )
    truncated = rfactor.r_factor(
        experimental,
        {"energy_ev": energy[window], "mu": mu[window]},
        energy_shift_ev=PUBLISHED_SHIFT_EV,
    )
    assert truncated.r_factor != pytest.approx(full.r_factor, rel=1e-6)


def test_the_energy_shift_is_applied_to_the_calculated_spectrum(
    experimental, spectra
):
    """Shifting calc by +d and exp by +d must give the same R-factor."""
    shifted_exp = Spectrum(x=experimental.x + 3.0, y=experimental.y)
    a = rfactor.r_factor(
        experimental, spectra["PdN4C10"], energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    b = rfactor.r_factor(
        shifted_exp, spectra["PdN4C10"], energy_shift_ev=PUBLISHED_SHIFT_EV + 3.0
    )
    assert b.r_factor == pytest.approx(a.r_factor, rel=1e-9)


def test_cubic_and_linear_interpolation_differ(experimental, spectra):
    """The paper uses cubic; linear is offered and must actually be different."""
    cubic = rfactor.r_factor(
        experimental, spectra["PdN4C10"], energy_shift_ev=PUBLISHED_SHIFT_EV,
        interpolation="cubic",
    )
    linear = rfactor.r_factor(
        experimental, spectra["PdN4C10"], energy_shift_ev=PUBLISHED_SHIFT_EV,
        interpolation="linear",
    )
    assert cubic.r_factor != pytest.approx(linear.r_factor, rel=1e-9)
    # ... but not by enough to change the answer, on a 0.1 eV calculated grid.
    assert cubic.r_factor == pytest.approx(linear.r_factor, rel=0.05)


def test_an_unknown_interpolation_is_refused(experimental, spectra):
    with pytest.raises(rfactor.RFactorError, match="not supported"):
        rfactor.r_factor(
            experimental, spectra["PdN4C10"],
            energy_shift_ev=PUBLISHED_SHIFT_EV, interpolation="quintic",
        )


def test_the_published_case_masks_nothing(results):
    """The experimental window lies wholly inside the shifted calculated range.

    So the deviation from the notebook -- masking rather than extrapolating --
    costs nothing for the published case, which is what lets these numbers be
    compared to the notebook's at all.
    """
    assert all(r.n_masked == 0 for r in results.values())
    assert all(r.n_points == 74 for r in results.values())


def test_points_outside_the_calculated_range_are_masked_not_extrapolated(
    experimental, spectra
):
    """The documented deviation from notebook cell 0, which extrapolates."""
    energy = np.asarray(spectra["PdN4C10"]["energy_ev"])
    mu = np.asarray(spectra["PdN4C10"]["mu"])
    # Keep only the lower half of the calculated spectrum, so the upper part of
    # the experimental window has nothing to compare against.
    half = energy <= 10.0
    with pytest.warns(RuntimeWarning, match="outside the calculated range"):
        result = rfactor.r_factor(
            experimental,
            {"energy_ev": energy[half], "mu": mu[half]},
            energy_shift_ev=PUBLISHED_SHIFT_EV,
        )
    assert result.n_masked > 0
    assert result.n_points + result.n_masked == len(experimental)
    assert np.isfinite(result.r_factor)
    assert result.overlap_ev[1] <= 10.0 + PUBLISHED_SHIFT_EV


def test_spectra_that_do_not_overlap_at_all_are_refused(experimental, spectra):
    with pytest.raises(rfactor.RFactorError, match="does not overlap"):
        rfactor.r_factor(
            experimental, spectra["PdN4C10"], energy_shift_ev=10_000.0
        )


def test_a_constant_calculated_spectrum_is_refused(experimental):
    with pytest.raises(rfactor.RFactorError, match="constant spectrum"):
        rfactor.r_factor(
            experimental,
            {"energy_ev": np.linspace(0.0, 40.0, 50), "mu": np.ones(50)},
            energy_shift_ev=0.0,
        )


def test_a_db_data_mapping_and_a_spectrum_agree(experimental, spectra):
    """The two accepted calculated-spectrum forms must give the same number."""
    data = spectra["PdN4C10"]
    as_spectrum = Spectrum(
        x=np.asarray(data["energy_ev"]), y=np.asarray(data["mu"])
    )
    a = rfactor.r_factor(
        experimental, data, energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    b = rfactor.r_factor(
        experimental, as_spectrum, energy_shift_ev=PUBLISHED_SHIFT_EV
    )
    assert a.r_factor == pytest.approx(b.r_factor, rel=1e-15)


def test_a_mapping_without_the_expected_keys_is_refused(experimental):
    with pytest.raises(rfactor.RFactorError, match="energy_ev"):
        rfactor.r_factor(
            experimental, {"x": [1.0, 2.0], "y": [1.0, 2.0]}, energy_shift_ev=0.0
        )


# --------------------------------------------------------------------------
# The energy shift is one calibration, shared by every candidate
# --------------------------------------------------------------------------


def test_auto_calibrates_on_the_most_stable_site(formation_energies):
    """Not on each candidate, which would make the R-factors incomparable."""
    assert screen.most_stable_site(formation_energies) == "PdN4C10"


def test_the_auto_shift_minimises_the_anchor_site(experimental, spectra):
    """Whatever ``auto`` returns is a minimum of the anchor's R-factor."""
    shift = rfactor.auto_energy_shift(experimental, spectra["PdN4C10"])
    at_minimum = rfactor.r_factor(
        experimental, spectra["PdN4C10"], energy_shift_ev=shift
    ).r_factor
    for delta in (-0.5, -0.1, 0.1, 0.5):
        nearby = rfactor.r_factor(
            experimental, spectra["PdN4C10"], energy_shift_ev=shift + delta
        ).r_factor
        assert nearby >= at_minimum


def test_one_shift_is_used_for_every_candidate(results):
    """Every R-factor in a run carries the same shift."""
    assert {r.energy_shift_ev for r in results.values()} == {PUBLISHED_SHIFT_EV}


def test_a_numeric_shift_is_passed_through(experimental, spectra, formation_energies):
    shift, was_auto = screen.resolve_energy_shift(
        7.8, experimental, spectra, formation_energies
    )
    assert shift == 7.8
    assert not was_auto


def test_an_unrecognised_shift_string_is_refused(
    experimental, spectra, formation_energies
):
    with pytest.raises(screen.ScreenError, match="must be a number"):
        screen.resolve_energy_shift(
            "best", experimental, spectra, formation_energies
        )


def test_auto_without_a_spectrum_for_the_anchor_is_refused(
    experimental, spectra, formation_energies
):
    without_anchor = {s: d for s, d in spectra.items() if s != "PdN4C10"}
    with pytest.raises(screen.ScreenError, match="no spectrum"):
        screen.resolve_energy_shift(
            "auto", experimental, without_anchor, formation_energies
        )


def test_reversed_auto_bounds_are_refused(experimental, spectra):
    with pytest.raises(rfactor.RFactorError, match="must be increasing"):
        rfactor.auto_energy_shift(
            experimental, spectra["PdN4C10"], bounds_ev=(10.0, -10.0)
        )


# --------------------------------------------------------------------------
# The user override -- the only other thing that changes the candidate set
# --------------------------------------------------------------------------


def test_include_is_additive_not_restrictive(formation_energies, results):
    """Work plan section 6.2: ``sites.include: [PdN4CZ]`` -> a THREE-site result.

    The published sensitivity case names one site and expects the two sites
    that pass on their own to still be there.  Reading the key as "consider only
    these" would give a one-site distribution and quietly discard that case, so
    the argument is named ``force_pass`` and adds to the passing set.

    What the three-site distribution then *is* belongs to Phase 4, not here:
    section 6.2's 44/14/42 was never a fit and the row now carries the fitted
    0.0 / 37.2 / 62.8 (open question I).  This test is only about the arity of
    the passing set.
    """
    result = screen.screen(
        formation_energies,
        results,
        energy_shift_ev=PUBLISHED_SHIFT_EV,
        force_pass=["PdN4CZ"],
    )
    assert set(result.passing) == {"PdN4C10", "PdN4C10+1N", "PdN4CZ"}
    assert len(result.sites) == 9


def test_a_forced_site_is_marked_as_a_user_choice(formation_energies, results):
    """A forced site must never read as a thermodynamic result."""
    result = screen.screen(
        formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
        force_pass=["PdN4CZ"],
    )
    forced = result["PdN4CZ"]
    assert forced.passes
    assert not forced.passes_thermodynamic
    assert forced.forced_by_user
    assert forced.dg_f_ev > 0.0
    assert any("user choice" in w for w in result.warnings)


def test_forcing_a_site_that_already_passes_changes_nothing(
    formation_energies, results
):
    """And says so, rather than implying the override did something."""
    result = screen.screen(
        formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
        force_pass=["PdN4C10"],
    )
    assert result.passing == PASSING_SITES
    assert not result["PdN4C10"].forced_by_user
    assert any("changed nothing" in w for w in result.warnings)


def test_exclude_removes_a_passing_site_and_says_so(formation_energies, results):
    result = screen.screen(
        formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
        exclude=["PdN4C10"],
    )
    assert result.passing == ("PdN4C10+1N",)
    assert result["PdN4C10"].excluded_by_user
    assert not result["PdN4C10"].passes
    assert result["PdN4C10"].passes_thermodynamic
    assert any("user choice, not a result" in w for w in result.warnings)


def test_exclude_beats_include_for_a_site_named_in_both(
    formation_energies, results
):
    result = screen.screen(
        formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
        force_pass=["PdN4CZ"], exclude=["PdN4CZ"],
    )
    assert "PdN4CZ" not in result.passing


def test_every_candidate_stays_in_the_table_whatever_the_override(
    formation_energies, results
):
    """The override changes the passing set, never what is reported."""
    for kwargs in (
        {},
        {"force_pass": ["PdN4CZ"]},
        {"exclude": ["PdN4C10"]},
        {"force_pass": ["PdN4C8"], "exclude": ["PdN4C10+1N"]},
    ):
        result = screen.screen(
            formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
            **kwargs,
        )
        assert len(result.sites) == 9, kwargs
        assert {s.site_id for s in result.sites} == set(formation_energies)


def test_the_thermodynamic_verdict_survives_the_override(
    formation_energies, results
):
    """``passes_thermodynamic`` is what the published criterion said, always."""
    result = screen.screen(
        formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
        force_pass=["PdN4CZ"], exclude=["PdN4C10"],
    )
    thermodynamic = {
        s.site_id for s in result.sites if s.passes_thermodynamic
    }
    assert thermodynamic == set(PASSING_SITES)


def test_an_unknown_site_in_the_override_is_refused(formation_energies, results):
    with pytest.raises(screen.ScreenError, match="not a candidate"):
        screen.screen(
            formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
            force_pass=["PdN4C99"],
        )


def test_an_override_that_leaves_nothing_passing_is_refused(
    formation_energies, results
):
    with pytest.raises(screen.ScreenError, match="nothing passes"):
        screen.screen(
            formation_energies, results, energy_shift_ev=PUBLISHED_SHIFT_EV,
            exclude=list(formation_energies),
        )


def test_the_screen_records_what_it_stood_on(formation_energies, results):
    """The report needs the shift and whether it was calibrated."""
    result = screen.screen(
        formation_energies, results, energy_shift_ev=7.8, shift_was_auto=True
    )
    assert result.energy_shift_ev == 7.8
    assert result.shift_was_auto
    assert len(result.sites) == 9
    assert [s.dg_f_ev for s in result.sites] == sorted(
        s.dg_f_ev for s in result.sites
    )


# --------------------------------------------------------------------------
# The spectrum reader
# --------------------------------------------------------------------------


def test_the_shipped_experimental_spectrum_reads(experimental):
    """74 points, ascending, over the published window."""
    assert len(experimental) == 74
    assert not experimental.was_reordered
    assert np.all(np.diff(experimental.x) > 0)
    assert experimental.x_range[0] == pytest.approx(0.238, abs=0.001)
    assert experimental.x_range[1] == pytest.approx(39.931, abs=0.001)


@pytest.mark.parametrize(
    "text",
    [
        "x y\n1.0 2.0\n2.0 3.0\n",
        "x,y\n1.0,2.0\n2.0,3.0\n",
        "x\ty\n1.0\t2.0\n2.0\t3.0\n",
        "1.0 2.0\n2.0 3.0\n",
        "# a comment\n\n1.0 2.0\n2.0 3.0\n",
        "energy,mu\n1.0,2.0\n2.0,3.0\n",
    ],
)
def test_the_reader_is_header_and_delimiter_tolerant(tmp_path, text):
    path = tmp_path / "s.csv"
    path.write_text(text)
    spectrum = read_spectrum(path)
    assert np.allclose(spectrum.x, [1.0, 2.0])
    assert np.allclose(spectrum.y, [2.0, 3.0])


def test_a_descending_file_is_reversed_and_the_pairing_is_kept(tmp_path):
    """The usual XPS binding-energy convention. Not a problem, not a warning."""
    path = tmp_path / "s.csv"
    path.write_text("x y\n404.0 3.0\n403.0 2.0\n402.0 1.0\n")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spectrum = read_spectrum(path)
    assert np.allclose(spectrum.x, [402.0, 403.0, 404.0])
    assert np.allclose(spectrum.y, [1.0, 2.0, 3.0])
    assert spectrum.was_reordered


def test_an_ascending_file_is_not_marked_as_reordered(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("x y\n1.0 10.0\n2.0 20.0\n3.0 30.0\n")
    assert not read_spectrum(path).was_reordered


def test_a_scrambled_file_is_refused_rather_than_sorted(tmp_path):
    """Work plan section 6.1: reject non-monotonic x.

    Two scans concatenated is the common case, and sorting them together
    interleaves them into a comb that looks like a spectrum and is not -- a
    failure no later stage can detect.  This is the one place it can be caught.
    """
    path = tmp_path / "s.csv"
    path.write_text(
        "x y\n1.0 1.0\n2.0 2.0\n3.0 3.0\n1.5 99.0\n2.5 99.0\n"
    )
    with pytest.raises(SpectrumError, match="not monotonic"):
        read_spectrum(path)


def test_the_non_monotonic_error_says_where_it_turns(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("x y\n1.0 1.0\n2.0 2.0\n3.0 3.0\n1.5 99.0\n")
    with pytest.raises(SpectrumError, match=r"first reversing at row 3"):
        read_spectrum(path)


def test_a_duplicated_x_is_refused(tmp_path):
    """``sacdip validate`` must reject duplicate x (work plan section 6.1)."""
    path = tmp_path / "s.csv"
    path.write_text("x y\n1.0 10.0\n1.0 11.0\n2.0 20.0\n")
    with pytest.raises(SpectrumError, match="repeats"):
        read_spectrum(path)


def test_an_x_duplicated_only_in_the_last_digits_is_refused(tmp_path):
    """A round-trip through text can leave two copies of a point not equal.

    Phase 4 fits on the XPS abscissa, where a near-duplicate is a singular
    design matrix rather than a harmless extra evaluation point.
    """
    path = tmp_path / "s.csv"
    path.write_text("x y\n1.0 10.0\n1.0000000000000002 11.0\n2.0 20.0\n")
    with pytest.raises(SpectrumError, match="repeats"):
        read_spectrum(path)


def test_a_dense_but_genuine_grid_is_accepted(tmp_path):
    """The duplicate tolerance must not reject real high-resolution data."""
    path = tmp_path / "s.csv"
    rows = "\n".join(
        f"{1.0 + i * 1e-6} {i}" for i in range(50)
    )
    path.write_text("x y\n" + rows + "\n")
    assert len(read_spectrum(path)) == 50


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(SpectrumError, match="not found"):
        read_spectrum(tmp_path / "absent.csv")


def test_a_file_with_no_data_rows_is_refused(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("x y\n")
    with pytest.raises(SpectrumError, match="data row"):
        read_spectrum(path)


def test_a_non_finite_value_is_refused(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("x y\n1.0 10.0\n2.0 nan\n")
    with pytest.raises(SpectrumError, match="non-finite"):
        read_spectrum(path)


def test_minmax_normalise_spans_zero_to_one():
    normalised = minmax_normalise(np.array([3.0, 5.0, 7.0]))
    assert normalised.min() == 0.0
    assert normalised.max() == 1.0
    assert np.allclose(normalised, [0.0, 0.5, 1.0])


def test_minmax_normalise_refuses_a_flat_array():
    with pytest.raises(SpectrumError, match="constant"):
        minmax_normalise(np.ones(5))


# --------------------------------------------------------------------------
# Compute and plot stay separate (work plan section 9 rule 3)
# --------------------------------------------------------------------------


def test_no_xanes_module_imports_matplotlib():
    import inspect

    for module in (rfactor, screen):
        assert "matplotlib" not in inspect.getsource(module), module.__name__


def test_the_published_run_is_warning_free(experimental, spectra):
    """Nothing in the paper's own case should make the package complain."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rfactor.r_factors(
            experimental, spectra, energy_shift_ev=PUBLISHED_SHIFT_EV
        )


# --------------------------------------------------------------------------
# The auto shift must not buy agreement by comparing fewer points (QA, P3)
# --------------------------------------------------------------------------


def test_auto_shift_does_not_slide_the_spectrum_off_the_window(
    experimental, spectra
):
    """A short calculated range must not be rescued by masking the experiment.

    Left unconstrained, the search has a second way to lower the R-factor:
    slide the calculated spectrum until most of the experimental window falls
    off its end, leaving a few points that happen to agree.  The shift is
    therefore admissible only if it masks no more points than the best shift in
    the bracket does.
    """
    energy = np.asarray(spectra["PdN4C10"]["energy_ev"])
    mu = np.asarray(spectra["PdN4C10"]["mu"])
    window = (energy >= -8.0) & (energy <= 15.0)
    short = {"energy_ev": energy[window], "mu": mu[window]}

    shift = rfactor.auto_energy_shift(experimental, short)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        chosen = rfactor.r_factor(experimental, short, energy_shift_ev=shift)
        # The unconstrained optimum for this truncated spectrum sits far to the
        # right and masks well over half the window; the constrained one must
        # not.
        greedy = rfactor.r_factor(experimental, short, energy_shift_ev=10.1)
    assert chosen.n_masked <= greedy.n_masked
    assert chosen.n_points > len(experimental) // 2


def test_the_masking_constraint_is_inert_for_the_published_case(
    experimental, spectra
):
    """Nothing is ever masked over the whole bracket, so the answer is unmoved."""
    shift = rfactor.auto_energy_shift(experimental, spectra["PdN4C10"])
    assert shift == pytest.approx(7.62, abs=0.05)
    assert rfactor.r_factor(
        experimental, spectra["PdN4C10"], energy_shift_ev=shift
    ).n_masked == 0


def test_an_unsorted_spectrum_object_is_handled_like_a_db_mapping(
    experimental, spectra
):
    """``Spectrum`` is public, so a caller can hand one over out of order.

    It used to reach scipy and either raise a bare ValueError that is not an
    RFactorError, or -- with linear interpolation -- produce a confident
    "the ranges do not overlap" diagnosis blaming the energy shift.
    """
    data = spectra["PdN4C10"]
    x = np.asarray(data["energy_ev"])
    y = np.asarray(data["mu"])
    shuffled = np.argsort(np.sin(np.arange(x.size, dtype=float)))
    jumbled = Spectrum(x=x[shuffled], y=y[shuffled])

    expected = rfactor.r_factor(
        experimental, data, energy_shift_ev=PUBLISHED_SHIFT_EV
    ).r_factor
    for kind in ("cubic", "linear"):
        got = rfactor.r_factor(
            experimental, jumbled,
            energy_shift_ev=PUBLISHED_SHIFT_EV, interpolation=kind,
        )
        reference = rfactor.r_factor(
            experimental, data,
            energy_shift_ev=PUBLISHED_SHIFT_EV, interpolation=kind,
        )
        assert got.r_factor == pytest.approx(reference.r_factor, rel=1e-12), kind
    assert expected > 0.0
