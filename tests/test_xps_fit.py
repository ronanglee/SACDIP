"""Phase 4 -- line shapes, the amplitude solver, the distribution, the sweep.

Every acceptance row of work plan section 6.2 that belongs to Phase 4 is
asserted here, from the shipped ``xps_clusters.db`` and the shipped
``examples/pdnc/`` spectrum, with no number about the sample written into the
package.

Two published rows do **not** reproduce, both written up in
``docs/open_questions.md`` under section 9 rule 2 (the expected value is wrong,
not the code).  Each has a test below that asserts what the baseline actually
computes and says why:

* ``test_metal_free_reference_delta_exp_is_plus_0_3_not_table_4s_plus_0_6``
* ``test_three_site_override_does_not_reproduce_the_published_44_14_42``

Neither moves anything published: the reference peak's *position* (397.9 eV) is
what enters the fit and is unaffected by its printed ``Delta_exp``, and the
three-site case is one the paper itself disregards on thermodynamic grounds.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from sacdip.db import link
from sacdip.io.spectra import read_spectrum
from sacdip.xps import distribution, extrapolate, fit, lineshape

#: The paper's experimental anchors (PDF section 3.1, Table 4) -- input file
#: values, passed in, never defaults in package code.
REFERENCE_PEAKS = {"pyridinic": 398.2, "graphitic": 400.8}
METAL_FREE_REFERENCE = ("N-doped pyridinic", 397.9)
FIT_PEAK = "pyridinic"
SIGMA_EV = 0.58
BE_UNCERTAINTY_EV = 0.1

#: The sites that pass the Phase 3 screen (PDF Table 3 caption).
PASSING = ("PdN4C10", "PdN4C10+1N")

#: PDF Table 4's "% of summed peak", in the row order of the table: PdN4C10,
#: PdN4C10+1N (b), PdN4C10+1N (c), N-doped pyridinic.  The reproduction values
#: are 33.3 / 1.3 / 21.6 / 43.7 (work plan section 6.2, tolerance 0.5 %).
TABLE_4_AMPLITUDES = (33.3, 1.3, 21.6, 43.7)

#: PDF section 3.1: the published distribution.
PUBLISHED_FRACTIONS = {"PdN4C10": 59.3, "PdN4C10+1N": 40.7}

#: PDF Figure 3.
PUBLISHED_R_SQUARED = 0.9830


@pytest.fixture(scope="module")
def experimental(examples_dir):
    """The Shirley-corrected deconvoluted N 1s pyridinic peak of Wang et al.

    Read from ``examples/pdnc/`` rather than a copy under ``tests/data/``: the
    file a user runs against is the file that is tested.
    """
    return read_spectrum(
        examples_dir / "wang_et_al_xps_pyridinic_background_corrected.csv"
    )


@pytest.fixture(scope="module")
def candidates(db_dir):
    found, _ = link.resolve_candidates(
        db_dir / "xps_clusters.db",
        db_dir / "xanes_periodic.db",
        db_dir / "performance.db",
    )
    return found


def _peaks(candidates, site_ids):
    """Build the fitted and reported peaks for ``site_ids``."""
    energies, _ = extrapolate.binding_energies(candidates, site_ids=list(site_ids))
    return distribution.build_peaks(
        energies,
        reference_peaks=REFERENCE_PEAKS,
        fit_peak=FIT_PEAK,
        metal_free_reference=METAL_FREE_REFERENCE,
        round_positions_to_ev=0.1,
    )


@pytest.fixture(scope="module")
def peaks(candidates):
    return _peaks(candidates, PASSING)


@pytest.fixture(scope="module")
def published(experimental, peaks):
    """The published fit: Gaussian, sigma 0.58 eV, exact solver."""
    fitted, reported = peaks
    return distribution.distribution(
        experimental.x, experimental.y, fitted,
        sigma_ev=SIGMA_EV, reported_peaks=reported,
    )


# --------------------------------------------------------------------------
# Line shapes
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "shape",
    [
        lineshape.gaussian(0.58),
        lineshape.lorentzian(0.3),
        lineshape.voigt(0.4, 0.2),
        lineshape.voigt(0.0, 0.128, total_fwhm_ev=1.37),
    ],
)
def test_every_line_shape_has_unit_area(shape):
    """Area normalisation is what makes a fitted amplitude a peak area.

    Break it and the amplitudes still sum to 1 and still look like
    percentages, while meaning something else entirely.

    Integrated over the whole line rather than a window: a Lorentzian tail
    falls off as ``1/dx^2`` and still holds ~0.1 % of the area at +-200 eV, so a
    truncated check would fail a correct profile.
    """
    area, _ = quad(lambda dx: float(shape(np.array(dx))), -np.inf, np.inf)
    assert area == pytest.approx(1.0, abs=1e-8)


def test_sigma_and_fwhm_convert_both_ways():
    """PDF section 3.1: sigma = 0.58 eV is FWHM 1.37 eV."""
    assert lineshape.fwhm_from_sigma(0.58) == pytest.approx(1.366, abs=0.001)
    assert lineshape.sigma_from_fwhm(1.366) == pytest.approx(0.58, abs=0.001)


def test_voigt_at_fixed_total_width_keeps_that_width():
    """The PDF Figure S11 construction: gamma varies, the total FWHM does not."""
    total = 1.37
    for gamma in (0.05, 0.128, 0.3):
        gaussian_fwhm = lineshape.gaussian_fwhm_for_total(total, 2.0 * gamma)
        assert lineshape.voigt_fwhm(gaussian_fwhm, 2.0 * gamma) == pytest.approx(
            total, abs=1e-9
        )


def test_an_unknown_line_shape_is_refused():
    with pytest.raises(lineshape.LineshapeError, match="unknown lineshape"):
        lineshape.make_shape("pseudo_voigt", 0.58)


def test_a_non_positive_width_is_refused():
    with pytest.raises(lineshape.LineshapeError):
        lineshape.gaussian(0.0)
    with pytest.raises(lineshape.LineshapeError):
        lineshape.sigma_from_fwhm(-1.0)


# --------------------------------------------------------------------------
# The solver
# --------------------------------------------------------------------------
def test_synthetic_two_gaussian_weights_are_recovered_exactly():
    """Work plan section 6.2: known weights recovered to 1e-8.

    Two well-separated peaks and a target built from them exactly: any
    disagreement here is the solver, not the data.
    """
    x = np.linspace(394.0, 404.0, 2001)
    positions = [398.0, 400.5]
    shape = lineshape.gaussian(0.58)
    truth = np.array([0.37, 0.63])
    y = sum(w * shape(x - p) for w, p in zip(truth, positions))

    result = fit.fit_weights(x, y, positions, shape)
    assert result.weights == pytest.approx(truth, abs=1e-8)
    assert result.r_squared == pytest.approx(1.0, abs=1e-12)


def test_weights_are_non_negative_and_sum_to_one(published):
    """The two constraints of PDF Eq. 9, on the published fit."""
    assert np.all(published.weights >= 0.0)
    assert float(published.weights.sum()) == pytest.approx(1.0, abs=1e-12)


def test_the_exact_solver_is_deterministic(experimental, peaks):
    """No randomness on the default path: the same call gives the same bits."""
    fitted, _ = peaks
    runs = [
        distribution.distribution(
            experimental.x, experimental.y, fitted, sigma_ev=SIGMA_EV
        ).weights
        for _ in range(3)
    ]
    for weights in runs[1:]:
        assert np.array_equal(weights, runs[0])


def test_slsqp_agrees_with_the_exact_solver(experimental, peaks):
    """The paper's stated optimiser reaches the same amplitudes.

    Work plan section 1.3: the exact active-set solver "reproduces the
    published SLSQP amplitudes to < 1e-10".  It does.
    """
    fitted, _ = peaks
    exact = distribution.distribution(
        experimental.x, experimental.y, fitted, sigma_ev=SIGMA_EV, solver="exact"
    )
    slsqp = distribution.distribution(
        experimental.x, experimental.y, fitted, sigma_ev=SIGMA_EV, solver="slsqp"
    )
    assert slsqp.weights == pytest.approx(exact.weights, abs=1e-10)


def test_a_negative_amplitude_is_never_returned():
    """A target that wants a negative peak gets zero, not a negative area."""
    x = np.linspace(394.0, 404.0, 2001)
    shape = lineshape.gaussian(0.58)
    y = shape(x - 398.0)  # nothing at all at 401 eV
    result = fit.fit_weights(x, y, [398.0, 401.0], shape)
    assert np.all(result.weights >= 0.0)
    assert result.weights[1] == pytest.approx(0.0, abs=1e-9)
    assert result.support == (0,)


def test_fewer_points_than_peaks_is_refused():
    shape = lineshape.gaussian(0.58)
    with pytest.raises(fit.FitError, match="fewer data points"):
        fit.fit_weights(np.array([398.0, 399.0]), np.array([1.0, 1.0]),
                        [398.0, 399.0, 400.0], shape)


def test_an_unknown_solver_is_refused():
    shape = lineshape.gaussian(0.58)
    x = np.linspace(396.0, 400.0, 101)
    with pytest.raises(fit.FitError, match="unknown solver"):
        fit.solve(x, shape(x - 398.0), [398.0], shape, solver="nnls")


# --------------------------------------------------------------------------
# Peak assembly (PDF Table 4)
# --------------------------------------------------------------------------
def test_peak_positions_land_on_the_published_grid(peaks):
    """Positions are ``Delta_exp`` rounded to 0.1 eV, then rebuilt."""
    fitted, _ = peaks
    assert [round(p.position_ev, 4) for p in fitted] == [398.5, 399.1, 399.3, 397.9]


def test_delta_exp_matches_table_4_for_the_candidate_peaks(peaks):
    """Work plan section 6.2: -0.3, -0.9, -1.1 at 0.05 eV."""
    fitted, _ = peaks
    by_key = {(p.label, p.env_label): p for p in fitted}
    assert by_key[("PdN4C10", "n_1s")].delta_exp_ev == pytest.approx(-0.3, abs=0.05)
    assert by_key[("PdN4C10+1N", "1_n_1s")].delta_exp_ev == pytest.approx(-0.9, abs=0.05)
    assert by_key[("PdN4C10+1N", "3_n_1s")].delta_exp_ev == pytest.approx(-1.1, abs=0.05)


def test_graphitic_delta_exp_matches_table_4(peaks):
    """The graphitic row of PDF Table 4: ``Delta_exp,graph`` = -0.8 eV.

    It is referred to the graphitic anchor at 400.8 eV, not the pyridinic one,
    and it is reported rather than fitted.
    """
    _, reported = peaks
    assert len(reported) == 1
    assert reported[0].env_type == "graphitic"
    assert reported[0].reference_peak_ev == 400.8
    assert reported[0].delta_exp_ev == pytest.approx(-0.8, abs=0.05)


def test_metal_free_reference_delta_exp_is_plus_0_3_not_table_4s_plus_0_6():
    """PDF Table 4's last row prints +0.6 eV; the data give +0.3 eV.

    Work plan section 6.2 used to copy Table 4's ``+0.6``.  It does not
    reproduce, section 9 rule 2's exemption applied -- the expected number was
    wrong, not the code -- and Ronan's ruling of 15 Sep 2026 corrected the row to
    ``+0.3`` (open question H).

    ``Delta_exp = E_exp - E_calc`` with the pyridinic anchor at 398.2 eV holds
    for the other three rows of the table (-0.3, -0.9, -1.1 all check out
    above).  The same arithmetic on this row gives 398.2 - 397.9 = +0.3, and
    397.9 eV is what Table 1 lists for N-doped pyridinic N 1s (VBM) *and* what
    the baseline places the peak at
    (``xps_sensitivity.py::E_PYRIDINIC_NDOPED``).  ``+0.6`` is exactly twice
    ``+0.3``.

    Nothing downstream moves: the fit uses the *position*, 397.9 eV, and gets
    the published 43.7 % amplitude either way.  See ``docs/open_questions.md``.
    """
    energies = [
        extrapolate.BindingEnergy(
            site_id="X", env_label="n_1s", env_type="pyridinic",
            excited_element="N", core_level="1s",
            e_b_vbm_ev=398.4953, slope_vbm_ev=1.7, r_squared_vbm=0.1,
            e_b_epsilon_max_ev=None, cluster_sizes=(1, 2, 3),
            natoms=(57, 101, 157), e_b_vbm_per_cluster=(398.8, 398.5, 398.8),
            e_b_epsilon_max_per_cluster=None,
        )
    ]
    fitted, _ = distribution.build_peaks(
        energies, reference_peaks=REFERENCE_PEAKS, fit_peak=FIT_PEAK,
        metal_free_reference=METAL_FREE_REFERENCE, round_positions_to_ev=0.1,
    )
    reference = next(p for p in fitted if p.is_reference)
    assert reference.e_b_ev == 397.9
    assert reference.position_ev == pytest.approx(397.9, abs=1e-9)
    assert reference.delta_exp_ev == pytest.approx(0.3, abs=1e-9)


def test_the_reference_peak_is_last_and_flagged(peaks):
    """It must be distinguishable, because it is removed after the fit."""
    fitted, _ = peaks
    assert [p.is_reference for p in fitted] == [False, False, False, True]
    assert fitted[-1].label == "N-doped pyridinic"


def test_an_environment_type_with_no_anchor_is_refused(candidates):
    """A missing reference peak makes ``Delta_exp`` undefined; refuse, not guess."""
    energies, _ = extrapolate.binding_energies(candidates, site_ids=list(PASSING))
    with pytest.raises(distribution.DistributionError, match="reference_peaks"):
        distribution.build_peaks(
            energies, reference_peaks={"pyridinic": 398.2}, fit_peak=FIT_PEAK,
            metal_free_reference=METAL_FREE_REFERENCE,
        )


# --------------------------------------------------------------------------
# The published fit (PDF Table 4, Figure 3, section 3.1)
# --------------------------------------------------------------------------
def test_fitted_amplitudes_match_table_4(published):
    """Work plan section 6.2: 33.3 / 1.3 / 21.6 / 43.7 % to 0.5 %."""
    assert published.amplitudes_percent == pytest.approx(TABLE_4_AMPLITUDES, abs=0.5)


def test_final_distribution_matches_the_paper(published):
    """PDF section 3.1: PdN4C10 59 %, PdN4C10+1N 41 %; targets 59.3 / 40.7."""
    assert published.fractions == pytest.approx(PUBLISHED_FRACTIONS, abs=0.5)
    assert sum(published.fractions.values()) == pytest.approx(100.0, abs=1e-9)


def test_fit_quality_matches_figure_3(published):
    """PDF Figure 3: R^2 = 0.9830."""
    assert published.r_squared == pytest.approx(PUBLISHED_R_SQUARED, abs=1e-3)


def test_the_two_plus_1n_environments_are_summed(published):
    """PDF section 2.1.3: a site's several N-Pd peaks are summed.

    PdN4C10+1N contributes two pyridinic peaks, 1.3 % and 21.6 % of the whole
    envelope.  Its entry in the distribution is their sum renormalised, and the
    paper's "(22 + 1) %" says the same.
    """
    fitted = [p for p in published.peaks if not p.is_reference]
    assert sum(p.label == "PdN4C10+1N" for p in fitted) == 2
    total = sum(w for w, p in zip(published.weights, published.peaks) if not p.is_reference)
    plus_1n = sum(
        w for w, p in zip(published.weights, published.peaks)
        if p.label == "PdN4C10+1N"
    )
    assert published.fractions["PdN4C10+1N"] == pytest.approx(100.0 * plus_1n / total)


def test_the_reference_peak_is_removed_after_the_fit_not_before(experimental, peaks):
    """Order of operations: fit with it, then drop it and renormalise.

    Dropping it first -- never adding it to the fit at all -- forces its 43.7 %
    of the envelope onto the candidate peaks and gives a materially different
    distribution.  This test is what stops the two being swapped.
    """
    fitted, _ = peaks
    with_reference = distribution.distribution(
        experimental.x, experimental.y, fitted, sigma_ev=SIGMA_EV
    )
    without = distribution.distribution(
        experimental.x, experimental.y,
        [p for p in fitted if not p.is_reference], sigma_ev=SIGMA_EV,
    )
    assert with_reference.fractions == pytest.approx(PUBLISHED_FRACTIONS, abs=0.5)
    assert abs(without.fractions["PdN4C10"] - PUBLISHED_FRACTIONS["PdN4C10"]) > 1.0


def test_the_reference_peak_carries_a_large_share_of_the_envelope(published):
    """44 % of the pyridinic peak is metal-free nitrogen (PDF Table 4).

    Worth asserting on its own: it is the single largest component, and the
    published distribution is what is left after it is taken out.
    """
    reference_weight = next(
        w for w, p in zip(published.weights, published.peaks) if p.is_reference
    )
    assert 100.0 * reference_weight == pytest.approx(43.7, abs=0.5)


def test_the_distribution_with_the_reference_keeps_the_metal_free_share(published):
    """``fractions_with_reference`` is the same fit before the reference is removed.

    The metal-free peak is an entry of its own at its 43.7 % of the envelope,
    everything sums to 100, and renormalising its metal sites gives back the
    published distribution.
    """
    label = next(p.label for p in published.peaks if p.is_reference)
    with_reference = published.fractions_with_reference
    assert with_reference[label] == pytest.approx(43.7, abs=0.5)
    assert sum(with_reference.values()) == pytest.approx(100.0)
    metal_total = 100.0 - with_reference[label]
    for site, percent in published.fractions.items():
        assert 100.0 * with_reference[site] / metal_total == pytest.approx(percent)


def test_the_fit_target_is_area_normalised(experimental, peaks):
    """Rescaling the experimental peak cannot change the distribution.

    The amplitudes are fractional areas, so a spectrum in different arbitrary
    units must give the same answer.  If this ever fails, the target is being
    fitted in raw units and the percentages mean nothing.
    """
    fitted, _ = peaks
    scaled = distribution.distribution(
        experimental.x, 17.3 * experimental.y, fitted, sigma_ev=SIGMA_EV
    )
    assert scaled.fractions == pytest.approx(
        distribution.distribution(
            experimental.x, experimental.y, fitted, sigma_ev=SIGMA_EV
        ).fractions
    )


def test_an_empty_experimental_peak_is_refused(peaks):
    """A spectrum enclosing no area cannot be normalised; say so."""
    fitted, _ = peaks
    x = np.linspace(396.0, 401.0, 50)
    with pytest.raises(distribution.DistributionError, match="no positive area"):
        distribution.distribution(x, np.zeros_like(x), fitted, sigma_ev=SIGMA_EV)


# --------------------------------------------------------------------------
# Line-shape variant (PDF Figure S11)
# --------------------------------------------------------------------------
def test_voigt_at_fixed_total_fwhm_gives_62_38(experimental, peaks):
    """PDF section 3.1 / Figure S11: 62 % and 38 %, at 1 %."""
    fitted, _ = peaks
    result = distribution.distribution(
        experimental.x, experimental.y, fitted,
        sigma_ev=SIGMA_EV, lineshape="voigt",
    )
    assert result.fractions == pytest.approx(
        {"PdN4C10": 62.0, "PdN4C10+1N": 38.0}, abs=1.0
    )
    assert result.gamma_ev is not None and 0.0 < result.gamma_ev < 1.37 / 2.0


def test_the_voigt_fit_keeps_the_gaussian_total_width(experimental, peaks):
    """"Any differences between the two fits arise solely from the line shape"."""
    fitted, _ = peaks
    result = distribution.distribution(
        experimental.x, experimental.y, fitted, sigma_ev=SIGMA_EV, lineshape="voigt"
    )
    assert result.fwhm_ev == pytest.approx(lineshape.fwhm_from_sigma(SIGMA_EV))


# --------------------------------------------------------------------------
# Sensitivity (PDF section 3.1, Table S3, Figure 3 shading)
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sweep(experimental, peaks):
    fitted, reported = peaks
    return distribution.sensitivity(
        experimental.x, experimental.y, fitted,
        sigma_ev=SIGMA_EV, be_uncertainty_ev=BE_UNCERTAINTY_EV,
        reported_peaks=reported,
    )


def test_coherent_shifts_reproduce_table_s3(sweep):
    """Work plan section 6.2: -0.1 eV -> 60.0 %, +0.1 eV -> 51.4 %, at 0.5 %."""
    rows = {row.shift_ev: row for row in sweep.rows_in("coherent")}
    assert rows[-0.1].fractions["PdN4C10"] == pytest.approx(60.0, abs=0.5)
    assert rows[+0.1].fractions["PdN4C10"] == pytest.approx(51.4, abs=0.5)


def test_the_published_envelope_is_51_to_67_percent(sweep):
    """PDF abstract, section 3.1, conclusion: 67 %-51 % and 49 %-33 %, at 1 %.

    The envelope is over the *one-at-a-time* sweeps: the upper bound is the
    +10 % width row and the lower bound is the +0.1 eV coherent row.  Folding
    the combined grid in would widen it past the published range -- see
    ``test_the_worst_combined_case_is_outside_the_published_envelope``.
    """
    low, high = sweep.envelope["PdN4C10"]
    assert low == pytest.approx(51.0, abs=1.0)
    assert high == pytest.approx(67.0, abs=1.0)

    low_1n, high_1n = sweep.envelope["PdN4C10+1N"]
    assert low_1n == pytest.approx(33.0, abs=1.0)
    assert high_1n == pytest.approx(49.0, abs=1.0)


def test_the_largest_single_divergence_is_the_plus_10_percent_width(sweep):
    """PDF section 3.1 says so in as many words; check it is still true."""
    width_rows = sweep.rows_in("width")
    widest = max(width_rows, key=lambda r: abs(r.fractions["PdN4C10"] - 59.3))
    assert widest.sigma_ev > SIGMA_EV
    assert widest.fractions["PdN4C10"] == pytest.approx(66.7, abs=1.0)


def test_the_worst_combined_case_is_47_53(sweep):
    """PDF section 3.1: +0.1 eV with -10 % width gives 47 % / 53 %, at 1 %."""
    row = next(
        r for r in sweep.rows_in("combined")
        if r.shift_ev > 0.0 and r.sigma_ev < SIGMA_EV
    )
    assert row.fractions["PdN4C10"] == pytest.approx(47.0, abs=1.0)
    assert row.fractions["PdN4C10+1N"] == pytest.approx(53.0, abs=1.0)


def test_the_worst_combined_case_is_outside_the_published_envelope(sweep):
    """The two ranges are different quantities and must not be conflated.

    The paper reports 51 %-67 % as the range and 47 % separately as the
    worst combined case.  A report that quotes one as the other is wrong, so
    the two are kept in separate fields and this pins the relationship.
    """
    assert sweep.combined_extremes["PdN4C10"][0] < sweep.envelope["PdN4C10"][0]


def test_independent_shifts_reach_the_published_17_83(sweep):
    """PDF section 3.1: independent +-0.1 eV can redistribute to 17 % / 83 %.

    The extreme of the 2^n corner scan is 16.6 % / 83.4 %, which is the
    published pair at the 1 % tolerance of work plan section 6.2.

    The paper describes the corner as "PdN4C10 by +0.1 eV and PdN4C10+1N by
    -0.1 eV".  That sign pattern is not the one that produces 17 %: depending on
    which way the metal-free reference peak moves it gives 67 %, 56 % or 37 %.
    The 16.6 % corner is PdN4C10 -0.1, both PdN4C10+1N -0.1, reference +0.1.
    The number is reproducible, the prose describing it is not; see
    ``docs/open_questions.md``.  The paper's point stands either way -- the
    decomposition is close to non-identifiable under independent shifts.
    """
    low, high = sweep.independent_extremes["PdN4C10"]
    assert low == pytest.approx(17.0, abs=1.0)
    assert sweep.independent_extremes["PdN4C10+1N"][1] == pytest.approx(83.0, abs=1.0)
    assert high > sweep.envelope["PdN4C10"][1]


def test_the_sweep_covers_every_group(sweep):
    """Four groups, all populated: nothing is quietly skipped."""
    assert len(sweep.rows_in("coherent")) == 2
    assert len(sweep.rows_in("width")) == 2
    assert len(sweep.rows_in("combined")) == 4
    assert len(sweep.rows_in("independent")) == 2 ** len(sweep.reference.peaks)


def test_the_reference_fit_inside_the_sweep_is_the_published_one(sweep):
    """The sweep's own baseline must be the fit the paper reports."""
    assert sweep.reference.fractions == pytest.approx(PUBLISHED_FRACTIONS, abs=0.5)
    assert sweep.reference.r_squared == pytest.approx(PUBLISHED_R_SQUARED, abs=1e-3)


def test_every_sensitivity_row_still_sums_to_100(sweep):
    for row in sweep.rows:
        assert sum(row.fractions.values()) == pytest.approx(100.0, abs=1e-9)


def test_a_negative_uncertainty_is_refused(experimental, peaks):
    fitted, _ = peaks
    with pytest.raises(distribution.DistributionError, match="must not be negative"):
        distribution.sensitivity(
            experimental.x, experimental.y, fitted,
            sigma_ev=SIGMA_EV, be_uncertainty_ev=-0.1,
        )


# --------------------------------------------------------------------------
# The user override (work plan section 6.1, PDF section 3.1)
# --------------------------------------------------------------------------
def test_three_site_override_does_not_reproduce_the_published_44_14_42(
    experimental, candidates
):
    """``sites.include: [PdN4CZ]`` -- the published 44/14/42 is not a fit.

    Work plan section 6.2 used to expect PdN4C10 44 %, PdN4C10+1N 14 %, PdN4CZ
    42 %.  No least-squares solver reaches it, section 9 rule 2's exemption
    applied -- it can be shown from the baseline that the expected number was
    never a fitted result -- and Ronan's ruling of 15 Sep 2026 replaced the row
    with the fitted 0.0 / 37.2 / 62.8 plus the resolution warning this test
    asserts (open question I).

    The published triple comes from notebook **cell 7**, whose amplitudes are
    hand-set: ``amplitudes = [0.70, 0.12, 0.11, 0.68, 1.2]`` over the cell's row
    order (PdN4C10, +1N a, +1N b, PdN4CZ, reference).  Those give
    43.5 / 14.3 / 42.2 %, i.e. the published 44 / 14 / 42.  Work plan section 3
    already marks cell 7 "(drop) -- superseded by cells 9/10", and its R^2
    against the area-normalised experimental peak is 0.932, against the 0.984
    the solver reaches.

    The reason no fit can reproduce it is physical, not numerical: PdN4CZ
    extrapolates to 398.573 eV and PdN4C10 to 398.495 eV, 0.08 eV apart (0.1 eV
    after rounding), inside a 1.37 eV FWHM.  The pair is unresolvable, so the
    data fix their *combined* area and say nothing about the split.  The
    package therefore reports the fitted answer and warns; it does not invent a
    split.  PdN4CZ has Delta G_f = +3.45 eV and the paper disregards this case
    anyway.  See ``docs/open_questions.md``.
    """
    fitted, reported = _peaks(candidates, (*PASSING, "PdN4CZ"))
    result = distribution.distribution(
        experimental.x, experimental.y, fitted,
        sigma_ev=SIGMA_EV, reported_peaks=reported,
    )

    assert set(result.fractions) == {"PdN4C10", "PdN4C10+1N", "PdN4CZ"}
    assert sum(result.fractions.values()) == pytest.approx(100.0, abs=1e-9)
    # The reproducible answer, pinned so that a later change is visible.
    assert result.fractions["PdN4CZ"] == pytest.approx(62.75, abs=0.5)
    assert result.fractions["PdN4C10+1N"] == pytest.approx(37.25, abs=0.5)
    assert result.fractions["PdN4C10"] == pytest.approx(0.0, abs=0.5)
    # It is not the published triple, and the fit is better than cell 7's.
    assert result.fractions["PdN4C10"] != pytest.approx(44.0, abs=1.0)
    assert result.r_squared > 0.98


def test_the_unresolvable_pair_is_warned_about(experimental, candidates):
    """The C10/CZ degeneracy must reach the report, not sit in the numbers.

    PDF section 3.1 puts the resolution limit at 0.44 of the total FWHM; these
    two are 0.1 eV apart against a limit of 0.60 eV, so they get the strong
    "well inside" wording and the instruction to report them together.
    """
    fitted, _ = _peaks(candidates, (*PASSING, "PdN4CZ"))
    result = distribution.distribution(
        experimental.x, experimental.y, fitted, sigma_ev=SIGMA_EV
    )
    assert any(
        "PdN4C10" in w and "PdN4CZ" in w and "well inside" in w
        for w in result.warnings
    )


def test_the_published_pair_is_flagged_as_marginal(published):
    """The published two sites sit almost exactly on the resolution limit.

    PdN4C10 at 398.5 eV and PdN4C10+1N at 399.1 eV are 0.60 eV apart against a
    limit of 0.601 eV.  That is not a defect and it does not make the published
    split wrong -- but it is the paper's own finding (an independent +-0.1 eV on
    these peaks redistributes them to 17/83), so the report says so rather than
    presenting 59/41 as comfortably resolved.

    The threshold is deliberately *not* tuned to let this case through silently.
    """
    marginal = [
        w for w in published.warnings
        if "just below" in w or "only just above" in w
    ]
    assert any("PdN4C10" in w and "PdN4C10+1N" in w for w in marginal)
    assert not any("well inside" in w for w in published.warnings)


def test_the_metal_free_reference_peak_is_in_the_resolution_scan(published):
    """It competes for area during the fit, so it must be scanned too.

    The reference peak carries the largest single amplitude (43.7 %) and sits
    0.6 eV from PdN4C10 -- the same separation as the two candidate sites.  It
    is dropped from the *distribution* afterwards, but excluding it from the
    resolution check would hide the pair that the independent-shift corner
    actually exploits to reach 17 %.
    """
    assert any(
        "N-doped pyridinic" in w and "PdN4C10" in w for w in published.warnings
    )


def test_the_resolution_limit_is_the_papers_own_ratio():
    """0.44 of the total FWHM (PDF section 3.1), a ratio so that it travels.

    Pinned because the temptation is to shave it until the published case stops
    being flagged; 1.0 sigma would do exactly that, and would be tuning the
    diagnostic to the answer.
    """
    assert distribution.RESOLUTION_LIMIT_PER_FWHM == pytest.approx(0.44)
    assert distribution.RESOLUTION_LIMIT_PER_SIGMA == pytest.approx(1.036, abs=0.005)
    # The band is pinned too.  Without this the factors could drift to any value
    # that happens to keep the two existing cases on their current side, which is
    # exactly the tuning-to-the-answer this test exists to prevent.
    assert distribution.UNRESOLVABLE_RESOLUTION_FACTOR == pytest.approx(0.8)
    assert distribution.MARGINAL_RESOLUTION_FACTOR == pytest.approx(1.2)


def test_a_wider_voigt_profile_widens_the_resolution_limit():
    """The limit is a fraction of the profile's real width, not of the input sigma.

    A Voigt given an explicit ``gamma_ev`` without pinning its total width is
    broader than ``sigma_ev`` alone, and resolves *less*.  Computing the limit
    from sigma would understate it and quietly miss unresolvable pairs on that
    branch.
    """
    sigma = 0.58
    gaussian_only = distribution._effective_total_fwhm("gaussian", sigma, None, False)
    pinned = distribution._effective_total_fwhm("voigt", sigma, 0.3, True)
    free = distribution._effective_total_fwhm("voigt", sigma, 0.3, False)

    assert gaussian_only == pytest.approx(lineshape.fwhm_from_sigma(sigma))
    assert pinned == pytest.approx(gaussian_only)  # total width is pinned
    assert free > gaussian_only  # a real Lorentzian wing on top


def test_a_site_with_no_xps_rows_is_warned_about_not_dropped(candidates):
    """An override naming a site with no cluster data must not fail silently."""
    _, warnings = extrapolate.binding_energies(
        candidates, site_ids=[*PASSING, "PdN4C8"]
    )
    assert any("PdN4C8" in w for w in warnings)


# --------------------------------------------------------------------------
# Rounding
# --------------------------------------------------------------------------
def test_turning_off_rounding_moves_the_positions_but_not_the_story(
    experimental, candidates
):
    """``round_positions_to_ev: null`` keeps the raw intercepts.

    The published grid is 0.1 eV (PDF Table 4 tabulates one decimal).  Without
    it the positions move by up to 0.03 eV and the distribution shifts by under
    a percent -- worth knowing, and worth not being a hidden default.
    """
    energies, _ = extrapolate.binding_energies(candidates, site_ids=list(PASSING))
    raw, _ = distribution.build_peaks(
        energies, reference_peaks=REFERENCE_PEAKS, fit_peak=FIT_PEAK,
        metal_free_reference=METAL_FREE_REFERENCE, round_positions_to_ev=None,
    )
    assert [p.position_ev for p in raw][0] == pytest.approx(398.4953, abs=1e-3)
    result = distribution.distribution(
        experimental.x, experimental.y, raw, sigma_ev=SIGMA_EV
    )
    assert result.fractions["PdN4C10"] == pytest.approx(
        PUBLISHED_FRACTIONS["PdN4C10"], abs=1.5
    )
