"""Phase 4 -- extrapolated Delta-SCF binding energies (PDF Eqs. 4-8, Table 4).

The four published ``E_B^VBM`` values reproduce from the shipped
``xps_clusters.db`` to better than 0.001 eV, well inside the 0.01 eV tolerance
of work plan section 6.2.  They are asserted here twice: against PDF Table 4's
one-decimal values and against the unrounded reproduction numbers, so that a
change to the reader, to the run-type mapping or to the fit cannot drift within
the rounding.

Two things this file is deliberately strict about:

* **The formula orientation.**  ``E_B^VBM = E(hole) - E(valence_hole)``.  Swap
  the two and every binding energy comes out around -398 eV -- still a clean
  straight line in ``N^(-1/2)``, still a confident intercept, and completely
  wrong.  ``test_vbm_is_hole_minus_valence_hole`` and
  ``test_extrapolated_energies_are_physical`` pin the sign.
* **The regressor.**  ``N^(-1/2)``, per PDF Eqs. 6-7, not ``N^(-1)``.  The
  baseline notebook has a ``N^(-1)`` variant; it is not what the paper used, and
  ``test_regressor_is_inverse_square_root`` shows the two disagree by enough to
  matter.
"""

from __future__ import annotations

import numpy as np
import pytest

from sacdip.db import link
from sacdip.xps import extrapolate

#: PDF Table 4 / Figure S10, the values the paper prints.
TABLE_4_EV = {
    ("PdN4C10", "n_1s"): 398.5,
    ("PdN4C10+1N", "1_n_1s"): 399.1,
    ("PdN4C10+1N", "3_n_1s"): 399.3,
    ("PdN4C10+1N", "5_n_1s"): 401.6,
}

#: The same four unrounded, from the reviewer-response reproduction.  Work plan
#: section 6.2 lists these as the acceptance targets at 0.01 eV.
UNROUNDED_EV = {
    ("PdN4C10", "n_1s"): 398.495,
    ("PdN4C10+1N", "1_n_1s"): 399.082,
    ("PdN4C10+1N", "3_n_1s"): 399.272,
    ("PdN4C10+1N", "5_n_1s"): 401.575,
}

#: Which experimental peak each of those environments belongs to.  The
#: graphitic one is why the fit cannot simply take every environment of a site.
ENV_TYPES = {
    ("PdN4C10", "n_1s"): "pyridinic",
    ("PdN4C10+1N", "1_n_1s"): "pyridinic",
    ("PdN4C10+1N", "3_n_1s"): "pyridinic",
    ("PdN4C10+1N", "5_n_1s"): "graphitic",
}

#: The sites that pass the Phase 3 screen and are carried into the fit.
PASSING = ("PdN4C10", "PdN4C10+1N")


@pytest.fixture(scope="module")
def candidates(data_dir):
    """The nine Pd candidates joined across the three shipped databases."""
    found, _ = link.resolve_candidates(
        data_dir / "xps_clusters.db",
        data_dir / "xanes_periodic.db",
        data_dir / "performance.db",
    )
    return found


@pytest.fixture(scope="module")
def passing_energies(candidates):
    """``{(site_id, env_label): BindingEnergy}`` for the two passing sites."""
    results, _ = extrapolate.binding_energies(candidates, site_ids=list(PASSING))
    return {result.key: result for result in results}


# --------------------------------------------------------------------------
# The published numbers
# --------------------------------------------------------------------------
@pytest.mark.parametrize("key", sorted(UNROUNDED_EV))
def test_extrapolated_binding_energy_matches_the_reproduction(passing_energies, key):
    """Work plan section 6.2: E_B^VBM to 0.01 eV."""
    assert passing_energies[key].e_b_vbm_ev == pytest.approx(UNROUNDED_EV[key], abs=0.01)


@pytest.mark.parametrize("key", sorted(TABLE_4_EV))
def test_extrapolated_binding_energy_rounds_to_table_4(passing_energies, key):
    """The same values round to the one decimal PDF Table 4 prints."""
    assert round(passing_energies[key].e_b_vbm_ev, 1) == TABLE_4_EV[key]


@pytest.mark.parametrize("key", sorted(ENV_TYPES))
def test_environment_type_decides_the_reference_peak(passing_energies, key):
    """PdN4C10+1N's fourth environment is graphitic, not pyridinic.

    It sits 2.3 eV above the site's other environments and belongs to the
    experimental graphitic peak.  Fitting it into the pyridinic envelope would
    put a large peak 2.5 eV off the data.
    """
    assert passing_energies[key].env_type == ENV_TYPES[key]


def test_both_passing_sites_are_represented(passing_energies):
    """Every environment of the two passing sites is extrapolated, none dropped."""
    assert {key[0] for key in passing_energies} == set(PASSING)
    assert len(passing_energies) == 4


# --------------------------------------------------------------------------
# Sign and formula orientation
# --------------------------------------------------------------------------
def test_vbm_is_hole_minus_valence_hole():
    """PDF Eq. 4, on numbers taken straight from the baseline notebook output."""
    assert extrapolate.binding_energy_vbm(-65.83968962, -464.62315038) == pytest.approx(
        398.78346076, abs=1e-8
    )


def test_gas_scheme_is_hole_minus_neutral():
    """PDF Eq. 8, the small-molecule reference scheme."""
    assert extrapolate.binding_energy_gas(-65.83968962, -469.59814867) == pytest.approx(
        403.75845905, abs=1e-8
    )


def test_epsilon_max_scheme_follows_the_baseline_arithmetic():
    """PDF Eq. 5.

    ADF prints the HOMO eigenvalue negative, so ``- eps_max`` with
    ``eps_max = -mean(HOMO)`` is ``+ mean(HOMO)``, which is what the baseline
    notebook cell 5 evaluates.  Pinning the arithmetic here is what stops the
    double negative being "fixed" into a 7.8 eV error.
    """
    value = extrapolate.binding_energy_epsilon_max(
        -65.83968962, -469.59814867, -3.9207, -3.9207
    )
    assert value == pytest.approx(403.75845905 - 3.9207, abs=1e-8)


def test_extrapolated_energies_are_physical(passing_energies):
    """Every N 1s binding energy lands in the range N 1s actually occupies.

    A swapped ``hole``/``valence_hole`` mapping gives -398 eV and would sail
    through a fit-quality check; this will not let it.
    """
    for result in passing_energies.values():
        assert 390.0 < result.e_b_vbm_ev < 410.0
        assert result.excited_element == "N"
        assert result.core_level == "1s"


def test_epsilon_max_is_computed_but_differs_from_the_vbm_scheme(passing_energies):
    """Eq. 5 is stored alongside Eq. 4 and is not a copy of it.

    The two schemes agree to ~0.1 eV on the small molecules of PDF Table 1 but
    not on these clusters; the paper fits with the VBM scheme exclusively
    (section 2.2), so all this asserts is that the second number is present,
    distinct, and in range.
    """
    for result in passing_energies.values():
        assert result.e_b_epsilon_max_ev is not None
        assert 390.0 < result.e_b_epsilon_max_ev < 410.0
        assert result.e_b_epsilon_max_ev != result.e_b_vbm_ev


# --------------------------------------------------------------------------
# The fit itself
# --------------------------------------------------------------------------
def test_extrapolate_recovers_a_known_line():
    """A series built from ``E + m N^(-1/2)`` is inverted exactly."""
    natoms = np.array([57, 101, 157, 225])
    intercept, slope, r_squared = extrapolate.extrapolate(
        natoms, 398.5 + 1.7 * natoms**-0.5
    )
    assert intercept == pytest.approx(398.5, abs=1e-10)
    assert slope == pytest.approx(1.7, abs=1e-10)
    assert r_squared == pytest.approx(1.0, abs=1e-12)


def test_regressor_is_inverse_square_root(passing_energies):
    """PDF Eqs. 6-7 are in ``N^(-1/2)``; ``N^(-1)`` gives a different answer.

    The baseline notebook has an ``N^(-1)`` variant
    (``plot_extrapolation_e_max_vs_lischner``).  Using it would move PdN4C10 by
    far more than the 0.01 eV tolerance, so the two cannot be confused silently.
    """
    result = passing_energies[("PdN4C10", "n_1s")]
    natoms = np.asarray(result.natoms, float)
    values = np.asarray(result.e_b_vbm_per_cluster, float)

    inverse_n_intercept = np.polyfit(natoms**-1.0, values, 1)[1]
    assert result.e_b_vbm_ev == pytest.approx(
        np.polyfit(natoms**-0.5, values, 1)[1], abs=1e-12
    )
    assert abs(inverse_n_intercept - result.e_b_vbm_ev) > 0.01


def test_per_cluster_values_back_the_intercept(passing_energies):
    """The stored series is the one that was fitted, not a summary of it."""
    for result in passing_energies.values():
        assert len(result.e_b_vbm_per_cluster) == len(result.natoms)
        assert len(result.cluster_sizes) == len(result.natoms)
        intercept, slope, _ = extrapolate.extrapolate(
            result.natoms, result.e_b_vbm_per_cluster
        )
        assert intercept == pytest.approx(result.e_b_vbm_ev, abs=1e-12)
        assert slope == pytest.approx(result.slope_vbm_ev, abs=1e-12)


def test_four_cluster_sizes_were_used(passing_energies):
    """The published series runs over four clusters, the largest 225 atoms."""
    for result in passing_energies.values():
        assert len(result.cluster_sizes) == 4
        assert max(result.natoms) >= 225


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------
def test_two_cluster_sizes_are_refused(candidates):
    """Rule 4.4.3: three complete cluster sizes or no intercept.

    ``PdN4C8`` has two, because one ADF run never started and another finished
    without printing an energy (``docs/open_questions.md``, item E).  A
    two-point fit would report R^2 = 1 and an intercept nobody should use.
    """
    site = next(c for c in candidates if c.site_id == "PdN4C8")
    environment = site.environments["n_1s"]
    assert len(environment.complete_sizes) == 2
    with pytest.raises(extrapolate.ExtrapolationError, match="complete cluster size"):
        extrapolate.environment_binding_energy("PdN4C8", environment)


def test_an_incomplete_site_is_warned_about_not_dropped(candidates):
    """The skipped environment is named in the warnings, not swallowed."""
    results, warnings = extrapolate.binding_energies(
        candidates, site_ids=["PdN4C10", "PdN4C8"]
    )
    assert {r.site_id for r in results} == {"PdN4C10"}
    assert any("PdN4C8" in w for w in warnings)


def test_an_unknown_site_is_warned_about(candidates):
    """Asking for a site the XPS database has never heard of is not silent."""
    _, warnings = extrapolate.binding_energies(
        candidates, site_ids=["PdN4C10", "NoSuchSite"]
    )
    assert any("NoSuchSite" in w for w in warnings)


def test_no_extrapolatable_environment_is_an_error(candidates):
    """Nothing to fit is an error, not an empty distribution."""
    with pytest.raises(extrapolate.ExtrapolationError):
        extrapolate.binding_energies(candidates, site_ids=["PdN4C8"])


def test_a_single_cluster_size_is_refused():
    """One point, or several clusters of identical size, give no intercept."""
    with pytest.raises(extrapolate.ExtrapolationError, match="at least two"):
        extrapolate.extrapolate([57], [398.5])
    with pytest.raises(extrapolate.ExtrapolationError, match="same size"):
        extrapolate.extrapolate([57, 57, 57], [398.5, 398.6, 398.4])


def test_mismatched_series_lengths_are_refused():
    with pytest.raises(extrapolate.ExtrapolationError, match="differ in length"):
        extrapolate.extrapolate([57, 101, 157], [398.5, 398.6])


def test_grouping_by_environment_type_separates_the_graphitic_peak(passing_energies):
    """``by_environment_type`` is what keeps the graphitic peak out of the fit."""
    grouped = extrapolate.by_environment_type(passing_energies.values())
    assert sorted(grouped) == ["graphitic", "pyridinic"]
    assert len(grouped["pyridinic"]) == 3
    assert [b.env_label for b in grouped["graphitic"]] == ["5_n_1s"]


def test_the_regressor_variable_is_the_atom_count_not_the_electron_count(
    passing_energies, data_dir
):
    """PDF Eqs. 6-7: "where N is the number of atoms" -- not the sum of Z.

    This is not a hypothetical mutation.  The baseline runs two different
    regressors: notebook cell 5, which produced PDF Table 4 and is what this
    package ports, fits ``len(read(input.xyz))**(-1/2)``; the validation script
    ``validation/unified.py``, which produced PDF Table 1, fits
    ``read(pristine.xyz).get_atomic_numbers().sum()**(-1/2)`` instead.

    **No acceptance number in work plan section 6.2 can tell the two apart.**
    On the Pd clusters the heavy Pd atom sits in every cluster of the series, so
    the two abscissae are near-proportional and the intercepts agree to
    0.0006-0.003 eV -- inside the 0.01 eV tolerance on all four environments.
    They part company on the Table 1 graphene series, where the hydrogen
    terminators are a large and shrinking fraction of the atom count: there the
    two differ by 0.14 eV.  See ``docs/open_questions.md`` item K.

    So the atom count is pinned here directly, against the ``atoms`` objects in
    the database rather than against an intercept that cannot see the
    difference.
    """
    from ase.db import connect

    with connect(data_dir / "xps_clusters.db") as db:
        electrons: dict[tuple[str, int], int] = {}
        atom_counts: dict[tuple[str, int], int] = {}
        for row in db.select():
            key = (row.site_id, int(row.cluster_index))
            atoms = row.toatoms()
            atom_counts[key] = len(atoms)
            electrons[key] = int(atoms.get_atomic_numbers().sum())

    for result in passing_energies.values():
        expected = [atom_counts[(result.site_id, i)] for i in result.cluster_sizes]
        assert list(result.natoms) == expected

        # The two candidate abscissae must really be different quantities here,
        # or the assertion above would pass by coincidence.
        summed_z = [electrons[(result.site_id, i)] for i in result.cluster_sizes]
        assert all(z > n for z, n in zip(summed_z, result.natoms))
