"""Integration tests against the shipped Pd databases.

``examples/pdnc/{xps_clusters,xanes_periodic,performance}.db`` were built by
``scripts/build_dbs.py`` from the raw ADF, FDMNES and VASP output of
Gleeson et al., ChemSusChem 2026, 19:e71026.  These tests assert what the
databases must contain for the later phases to be able to reproduce the paper,
and -- where a published number depends only on extraction -- that it comes out.

The extrapolation itself is Phase 4's; the fit repeated here is the minimal
one-line version needed to prove the *extracted energies* are right, and is
deliberately not imported from the package.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from sacdip.db import link, query, schema

#: The nine Pd sites of the paper, by canonical site_id.
NINE_SITES = [
    "Pd4N3C10",
    "PdN4C10",
    "PdN4C10+1N",
    "PdN4C12",
    "PdN4C8",
    "PdN4CA",
    "PdN4CA+1N",
    "PdN4CZ",
    "PdN4CZ+1N",
]

#: E_B^VBM per (site, environment) in eV, PDF Table 4 / Figs. S10a-d.
#: The PDF rounds to one decimal; these are the unrounded reproduction values.
TABLE_4_EB_VBM = {
    ("PdN4C10", "n_1s"): 398.495,
    ("PdN4C10+1N", "1_n_1s"): 399.082,
    ("PdN4C10+1N", "3_n_1s"): 399.272,
    ("PdN4C10+1N", "5_n_1s"): 401.575,
}

#: Formation energy per site in eV at 900 C, PDF Table 3.  The two C10 entries
#: are the unrounded reproduction values (the PDF gives -4.23 / -4.20).
TABLE_3_DG_F = {
    "PdN4C10": -4.235,
    "PdN4C10+1N": -4.201,
    "PdN4CA+1N": 2.97,
    "PdN4CZ+1N": 3.03,
    "Pd4N3C10": 3.15,
    "PdN4CA": 3.30,
    "PdN4CZ": 3.45,
    "PdN4C12": 4.20,
    "PdN4C8": 11.38,
}

#: Work plan section 6.2: the N and H chemical potentials at the synthesis
#: conditions of the paper (n = 2.6, 900 C).  Phase 2 derives these from the
#: NIST tables; Phase 1 takes them as given so that this file tests extraction
#: and nothing else.
MU_N_900C = -5.6707
MU_H_900C = -4.3144

#: The reference rows that are gas molecules, and so must carry what
#: ``IdealGasThermo`` needs.  Named explicitly rather than derived as "every
#: reference that is not Pd_ref": the graphene sheet is a condensed-phase
#: reservoir with no rotational or translational partition function, and a
#: negative filter would have quietly demanded a symmetry number of it.
GAS_REFERENCES = ("H2", "N2", "NH3")


def _graphene_row(perf):
    """The single ``_ref``/``graphene`` row of ``performance.db``."""
    rows = [
        r
        for r in query.read_rows(perf, with_atoms=True, with_data=False)
        if r.site_id == schema.REFERENCE_SITE_ID and str(r["adsorbate"]) == "graphene"
    ]
    assert len(rows) == 1, "expected exactly one graphene reference row"
    return rows[0]


@pytest.fixture(scope="module")
def dbs(db_dir):
    """Paths to the three shipped Pd databases."""
    return (
        db_dir / "xps_clusters.db",
        db_dir / "xanes_periodic.db",
        db_dir / "performance.db",
    )


@pytest.fixture(scope="module")
def candidates(dbs):
    """The nine sites, joined across the three databases."""
    return link.resolve_candidates(*dbs, metal="Pd", core_level="1s")


# --------------------------------------------------------------------------
# Coverage -- the databases hold the whole paper
# --------------------------------------------------------------------------


def test_all_nine_sites_are_present_in_every_database(dbs):
    xps, xanes, perf = dbs
    assert query.site_ids(xps) == NINE_SITES
    assert query.site_ids(xanes) == NINE_SITES
    assert query.site_ids(perf) == NINE_SITES


def test_site_ids_are_canonical_not_directory_names(dbs):
    """The build renames PdN4C -> PdN4C10 and Pd4NC_pyridinic -> Pd4N3C10."""
    xps, _, _ = dbs
    found = set(query.site_ids(xps))
    assert "PdN4C10" in found and "Pd4N3C10" in found
    for stale in ("PdN4C", "Pd4NC_pyridinic", "paper_PdN4C", "minus_1_PdN4CZ"):
        assert stale not in found


def test_the_core_level_is_nitrogen_1s_throughout(dbs):
    xps, _, _ = dbs
    assert query.core_levels(xps) == ["1s"]
    assert {str(r["excited_element"]) for r in query.read_rows(xps, with_data=False)} == {"N"}


def test_metal_core_levels_were_not_extracted(dbs):
    """``pd_1s`` directories are skipped unless --include-metal is given."""
    xps, _, _ = dbs
    assert not [
        r for r in query.read_rows(xps, with_data=False) if "pd" in str(r["env_label"])
    ]


def test_the_integrity_check_finds_no_hard_violation(dbs):
    """Work plan section 4.4; ``build_dbs.py check`` must exit 0 on these."""
    report = link.check_databases(*dbs)
    assert report.violations == []
    assert sorted(report.sites) == NINE_SITES


def test_every_source_path_is_relative(dbs):
    """A shipped database must not carry the build machine's directory layout.

    Work plan section 8 question 3 and the Phase 7 packaging gate; recorded as a
    Phase 1 requirement during the Phase 0 QA round.
    """
    for path in dbs:
        for row in query.read_rows(path, with_data=False):
            source = str(row["source_path"])
            assert schema.is_relative_source_path(source), f"{path.name}: {source}"


def test_every_row_validates_against_its_schema(dbs):
    """The shipped databases are themselves a test of the schema."""
    for path, role in zip(dbs, ("xps_clusters", "xanes_periodic", "performance")):
        for row in query.read_rows(path, with_data=False):
            schema.validate_row(role, row.kvp, natoms=row.natoms)


def test_no_shipped_database_exceeds_the_packaging_limit(dbs):
    """Phase 7 gate: no test data over 5 MB in the wheel."""
    for path in dbs:
        assert path.stat().st_size < 5 * 1024 * 1024


# --------------------------------------------------------------------------
# xps_clusters -- the extracted energies reproduce PDF Table 4
# --------------------------------------------------------------------------


def _extrapolate_vbm(env) -> float:
    """Return the N -> infinity intercept of E_B^VBM against N**(-1/2).

    E_B^VBM(N) = E(hole) - E(valence hole) for the cluster of N atoms.  The
    abscissa is N**(-1/2), as in the paper; the baseline notebook plots
    N**(-1) while labelling the axis N**(-1/2), which is the discrepancy the
    work plan flags for Phase 4.
    """
    sizes = env.complete_sizes
    x = [env.natoms(index) ** -0.5 for index in sizes]
    y = [
        env.runs[index]["hole"]["bond_energy_ev"]
        - env.runs[index]["valence_hole"]["bond_energy_ev"]
        for index in sizes
    ]
    return float(np.polyfit(x, y, 1)[1])


@pytest.mark.parametrize("key,expected", sorted(TABLE_4_EB_VBM.items()))
def test_table_4_binding_energies_are_reproduced(candidates, key, expected):
    """PDF Table 4: the published E_B^VBM of the two identified sites.

    This is the end-to-end check on Phase 1: if the ADF parsing, the cluster
    sizes, the run-type assignment or the site renaming were wrong, these four
    numbers would move.
    """
    site_id, env_label = key
    sites, _ = candidates
    candidate = next(c for c in sites if c.site_id == site_id)
    assert _extrapolate_vbm(candidate.environments[env_label]) == pytest.approx(
        expected, abs=0.01
    )


def test_the_abscissa_matters(candidates):
    """N**(-1/2) gives the published number; N**(-1) does not.

    Guards the Phase 4 gate ("1/sqrt(N) not 1/N") from the data side: if someone
    changes the exponent, this test says by how much the answer moves.
    """
    sites, _ = candidates
    env = next(c for c in sites if c.site_id == "PdN4C10").environments["n_1s"]
    sizes = env.complete_sizes
    y = [
        env.runs[i]["hole"]["bond_energy_ev"]
        - env.runs[i]["valence_hole"]["bond_energy_ev"]
        for i in sizes
    ]
    inverse_root = float(np.polyfit([env.natoms(i) ** -0.5 for i in sizes], y, 1)[1])
    inverse = float(np.polyfit([env.natoms(i) ** -1.0 for i in sizes], y, 1)[1])
    assert inverse_root == pytest.approx(398.495, abs=0.01)
    assert abs(inverse - 398.495) > 0.05


def test_binding_energies_are_positive_and_in_the_nitrogen_1s_region(candidates):
    """A flipped subtraction would give about -398 eV for every environment."""
    sites, _ = candidates
    for candidate in sites:
        for env in candidate.extrapolatable_environments().values():
            assert 390.0 < _extrapolate_vbm(env) < 410.0


def test_the_graphitic_environment_is_labelled_and_sits_above_the_pyridinic_ones(candidates):
    """PDF Table 4: the +1N graphitic N 1s is near 401.6 eV, the pyridinic near 399."""
    sites, _ = candidates
    candidate = next(c for c in sites if c.site_id == "PdN4C10+1N")
    assert candidate.environments["5_n_1s"].env_type == "graphitic"
    assert candidate.environments["1_n_1s"].env_type == "pyridinic"
    assert candidate.environments["3_n_1s"].env_type == "pyridinic"
    graphitic = _extrapolate_vbm(candidate.environments["5_n_1s"])
    for label in ("1_n_1s", "3_n_1s"):
        assert graphitic > _extrapolate_vbm(candidate.environments[label]) + 2.0


def test_the_identified_sites_use_four_cluster_sizes(candidates):
    """PDF Figs. S10a-d extrapolate from four cluster sizes."""
    sites, _ = candidates
    for site_id in ("PdN4C10", "PdN4C10+1N"):
        candidate = next(c for c in sites if c.site_id == site_id)
        for env in candidate.environments.values():
            assert len(env.complete_sizes) == 4


def test_pdn4cz_cluster_series_starts_at_two(candidates):
    """PdN4CZ has no cluster 1; the build must not invent one or drop the site."""
    sites, _ = candidates
    env = next(c for c in sites if c.site_id == "PdN4CZ").environments["n_1s"]
    assert env.complete_sizes == [2, 3, 4, 5]


def test_cluster_sizes_increase_with_the_cluster_index(candidates):
    sites, _ = candidates
    for candidate in sites:
        for env in candidate.environments.values():
            sizes = [env.natoms(i) for i in env.complete_sizes]
            assert sizes == sorted(sizes)
            assert len(set(sizes)) == len(sizes)


def test_pdn4c8_is_short_of_complete_triplets_and_says_so(candidates):
    """Two of its ADF runs did not produce an energy.

    The site is kept -- it is screened out on formation energy anyway -- but its
    extrapolation must be skipped rather than fitted through two points.
    """
    sites, _ = candidates
    candidate = next(c for c in sites if c.site_id == "PdN4C8")
    assert candidate.environments["n_1s"].complete_sizes == [3, 4]
    assert candidate.extrapolatable_environments() == {}
    assert any("below the minimum" in w for w in candidate.warnings)


def test_rows_from_outputs_with_error_lines_are_flagged(candidates):
    """Section 5.1 keeps such rows; the consumer must be told they are suspect."""
    sites, _ = candidates
    flagged = [c for c in sites if any("ERROR line" in w for w in c.warnings)]
    assert {c.site_id for c in flagged} == {
        "PdN4C10+1N",
        "PdN4C8",
        "PdN4CA+1N",
        "PdN4CZ+1N",
    }


def test_every_run_terminated_normally(dbs):
    xps, _, _ = dbs
    assert all(
        row["terminated_normally"] for row in query.read_rows(xps, with_data=False)
    )


def test_calculation_settings_are_recorded(dbs):
    """Provenance: the report states what produced each binding energy."""
    xps, _, _ = dbs
    rows = query.read_rows(xps, with_data=False)
    assert {str(r["functional"]) for r in rows} == {"B3LYP"}
    assert {str(r["program"]) for r in rows} == {"ADF"}
    assert all(str(r["program_version"]).startswith("AMS ") for r in rows)
    assert all("ZORA" in str(r["basis"]) for r in rows)


def test_the_core_excited_atom_carries_the_larger_basis(dbs):
    """The delta-SCF core hole needs a larger basis on the excited atom alone.

    Which one varies across the paper's sites -- some use ``ZORA/QZ4P``, others
    ``ET/ET-QZ3P`` -- so the assertion is that the excited type (``N.1``) is
    given a quadruple-zeta set that differs from the cluster's common basis, not
    that any one set was used everywhere.
    """
    xps, _, _ = dbs
    for row in query.read_rows(xps, with_data=False):
        basis = str(row["basis"])
        common, _, extras = basis.partition("; ")
        excited = [part for part in extras.split("; ") if part.startswith("N.1=")]
        assert excited, basis
        assert "QZ" in excited[0], basis
        assert excited[0].split("=", 1)[1] != common, basis


def test_the_ionised_states_sit_one_electron_above_the_reference(dbs):
    """Within an environment, ``hole`` and ``valence_hole`` share a charge that
    is one higher than the ``sp`` reference.

    The absolute value is not the same across the paper's sites: some
    environments were set up as (hole, valence_hole, sp) = (+1, +1, 0) and
    others as (0, 0, -1).  E_B^VBM is the hole/valence-hole difference, so a
    common offset cancels; what must hold is the relative structure, because a
    site whose ``sp`` were not one electron richer would not be the neutral
    reference at all.

    Charge is stored as ``system_charge_e``, not ``charge``: ``ase.db`` owns the
    latter name and reads back the structure's own total charge instead.
    """
    xps, _, _ = dbs
    grouped: dict[tuple, dict[str, float]] = {}
    for row in query.read_rows(xps, with_data=False):
        key = (row.site_id, str(row["env_label"]), int(row["cluster_index"]))
        grouped.setdefault(key, {})[str(row["run_type"])] = float(
            row["system_charge_e"]
        )
    assert grouped
    for key, charges in grouped.items():
        if "sp" not in charges:
            continue
        for ionised in ("hole", "valence_hole"):
            if ionised in charges:
                assert charges[ionised] == pytest.approx(charges["sp"] + 1.0), key


def test_sp_rows_carry_both_homo_values(dbs):
    xps, _, _ = dbs
    for row in query.read_rows(xps, with_data=False):
        if str(row["run_type"]) == "sp":
            assert "homo_alpha_ev" in row.kvp and "homo_beta_ev" in row.kvp
        else:
            assert "homo_alpha_ev" not in row.kvp


# --------------------------------------------------------------------------
# xanes_periodic
# --------------------------------------------------------------------------


def test_every_site_has_one_pd_k_edge_spectrum(dbs):
    _, xanes, _ = dbs
    spectra = query.select_xanes(xanes, metal="Pd", absorber_element="Pd", edge="K")
    assert sorted(spectra) == NINE_SITES


def test_every_spectrum_covers_the_requested_energy_range(dbs):
    """All nine were run over ``-10. 0.1 100`` relative to the edge.

    The stored abscissae are *not* byte-identical: FDMNES returns its own
    convolution grid, and Pd4N3C10 -- which has four inequivalent absorbers --
    comes back with 1102 points ending at 99.907 eV rather than 1101 ending at
    100.0.  That is harmless, because Phase 3 interpolates each calculated
    spectrum onto the experimental grid rather than comparing them to each
    other point by point; but it means a test may only assert coverage and
    monotonicity, never a shared grid.
    """
    _, xanes, _ = dbs
    for site_id, row in query.select_xanes(xanes).items():
        assert str(row["energy_range"]) == "-10. 0.1 100"
        energies = np.asarray(row.data["energy_ev"], dtype=float)
        mu = np.asarray(row.data["mu"], dtype=float)
        assert energies[0] == pytest.approx(-10.0), site_id
        assert energies[-1] > 99.0, site_id
        assert np.all(np.diff(energies) > 0), site_id
        assert len(energies) == len(mu), site_id


def test_spectra_are_stored_raw(dbs):
    """No normalisation and no energy shift at build time (section 5.2)."""
    _, xanes, _ = dbs
    for row in query.select_xanes(xanes).values():
        mu = np.asarray(row.data["mu"], dtype=float)
        assert mu.min() > 0.0
        assert not np.isclose(mu.max(), 1.0)


def test_xanes_method_and_settings_are_recorded(dbs):
    _, xanes, _ = dbs
    for row in query.select_xanes(xanes).values():
        assert str(row["method"]) == "finite-difference"
        assert bool(row["quadrupole"]) is True
        assert bool(row["convolved"]) is True
        assert float(row["radius_ang"]) == pytest.approx(6.0)
        assert int(row["z_absorber"]) == 46  # Pd


def test_the_periodic_structures_contain_palladium(dbs):
    """The XANES rows hold the periodic geometry, not the cluster."""
    _, xanes, _ = dbs
    for row in query.read_rows(xanes, with_atoms=True, with_data=False):
        symbols = row.atoms.get_chemical_symbols()
        assert "Pd" in symbols
        assert row.atoms.pbc.all()


def test_the_multi_absorber_site_still_has_one_convolved_spectrum(dbs):
    """Pd4N3C10 has four inequivalent absorbers and no single ``run.txt``.

    FDMNES writes ``run_63.txt`` ... ``run_66.txt`` for them and one summed
    ``run_conv.txt``; the build must take the latter and not fail on the
    missing ``run.txt``.
    """
    _, xanes, _ = dbs
    row = query.select_xanes(xanes)["Pd4N3C10"]
    assert len(row.data["mu"]) == len(row.data["energy_ev"])
    assert schema.XANES_DATA_RAW_KEY not in row.data


def test_the_stored_raw_spectra_do_not_contain_the_edge_parameter_line(dbs):
    """Added by QA in the Phase 1 review.

    ``read_fdmnes_spectrum`` anchors on the column-title line precisely so that
    the first line of ``run.txt`` -- ``24350.000  46  1  1 ...``, the edge
    parameters -- is not read as a data point.  The parser fixture test
    ``test_run_txt_edge_parameter_line_is_not_read_as_a_data_point`` pins the
    parser; nothing pinned the *database*, and the shipped rows were written by
    a pre-fix build.  This asserts on the artefact itself, which is what later
    phases actually read.
    """
    _, xanes, _ = dbs
    for site_id, row in query.select_xanes(xanes).items():
        if schema.XANES_DATA_RAW_KEY not in row.data:
            continue
        raw_mu = np.asarray(row.data[schema.XANES_DATA_RAW_KEY], dtype=float)
        raw_energy = np.asarray(row.data["energy_ev_raw"], dtype=float)
        assert len(raw_mu) == len(raw_energy), site_id
        assert raw_energy[0] == pytest.approx(-10.0), site_id
        assert np.all(np.diff(raw_energy) > 0), site_id
        assert raw_energy.max() < 1000.0, site_id
        assert raw_mu.max() < 1.0, site_id
        assert len(raw_energy) == len(row.data["energy_ev"]), site_id


# --------------------------------------------------------------------------
# performance
# --------------------------------------------------------------------------


def test_every_site_has_a_vacuum_clean_energy(dbs):
    """Phase 2 computes the vacuum formation energies of PDF Table 3 from these."""
    _, _, perf = dbs
    by_site = query.select_performance_by_solvation(perf)
    for site_id in NINE_SITES:
        assert "clean" in by_site[site_id]["vacuum"]


def test_three_sites_have_no_solvated_clean_calculation(dbs):
    """A real gap in the data, not a build failure; Phase 6 must report it.

    Measured on the ``clean`` slab specifically.  Since the ORR adsorbates
    arrived (Ronan, 2026-09-15) every site has *some* implicit row, because the
    adsorbate runs are all solvated -- so asking "does this site have an
    implicit row at all" no longer finds the gap.  What is missing for these
    three is the solvated bare slab, and that is the half that matters: without
    it no adsorption energy can be formed for them at all.
    """
    _, _, perf = dbs
    by_site = query.select_performance_by_solvation(perf)
    without = sorted(
        site for site in NINE_SITES
        if "clean" not in by_site[site].get("implicit", {})
    )
    assert without == ["Pd4N3C10", "PdN4C12", "PdN4C8"]


def test_every_site_with_adsorbates_can_pair_them_with_a_clean_slab(dbs):
    """dG(ads) = G(ads) - G(clean) is only meaningful at one solvation.

    Work plan section 7's Phase 6 gate calls mixing vacuum and implicit rows a
    defect.  The adsorbate runs are all implicit, so a site whose only clean row
    is vacuum cannot form an adsorption energy without committing exactly that
    -- and the three sites in the test above are precisely those.  Recorded here
    so Phase 6 inherits the list as an assertion rather than as a comment.

    **Both identified sites pair cleanly**, so the paper's own conclusion is not
    touched by this gap.
    """
    _, _, perf = dbs
    by_site = query.select_performance_by_solvation(perf)

    pairable, unpairable = [], []
    for site in NINE_SITES:
        wanted = {sv for sv, ads in by_site[site].items() if "OOH" in ads}
        available = {sv for sv, ads in by_site[site].items() if "clean" in ads}
        (pairable if wanted <= available else unpairable).append(site)

    assert sorted(unpairable) == ["Pd4N3C10", "PdN4C12", "PdN4C8"]
    assert "PdN4C10" in pairable
    assert "PdN4C10+1N" in pairable


def test_a_site_whose_clean_slab_is_vacuum_only_still_reports_its_solvation(
    candidates,
):
    """PdN4C8 has implicit adsorbates and a vacuum-only clean slab.

    Before the ORR rows arrived it had no implicit row at all and the resolver
    fell back to vacuum with a warning.  Now the preferred solvation is
    ``implicit``, because implicit rows exist -- but the *clean* slab it would
    have to be measured against is vacuum.  The fallback warning is therefore
    gone, and the guard that replaces it is
    ``test_every_site_with_adsorbates_can_pair_them_with_a_clean_slab``.
    """
    sites, _ = candidates
    candidate = next(c for c in sites if c.site_id == "PdN4C8")
    assert candidate.solvation == "implicit"
    assert {"OOH", "O", "OH"} <= set(candidate.performance)
    assert not any("falling back to" in w for w in candidate.warnings)


def test_a_site_with_implicit_rows_uses_them(candidates):
    sites, _ = candidates
    candidate = next(c for c in sites if c.site_id == "PdN4C10")
    assert candidate.solvation == "implicit"
    assert not any("falling back to" in w for w in candidate.warnings)


def test_requesting_a_solvation_never_falls_back(dbs):
    """Asked for implicit, a site that has none gets no rows, not vacuum ones."""
    sites, _ = link.resolve_candidates(*dbs, metal="Pd", solvation="vacuum")
    candidate = next(c for c in sites if c.site_id == "PdN4C8")
    # The ORR adsorbates are implicit only, so a vacuum request gets the clean
    # slab and nothing else -- never an implicit row quietly standing in.
    assert set(candidate.performance) == {"clean"}
    assert candidate.solvation == "vacuum"
    assert all(r["solvation"] == "vacuum" for r in candidate.performance.values())


def test_solvated_rows_record_the_vaspsol_screening_parameter(dbs):
    _, _, perf = dbs
    rows = [
        r
        for r in query.read_rows(perf, with_data=False)
        if str(r["solvation"]) == "implicit"
    ]
    assert rows
    assert all(float(r["eb_k"]) == pytest.approx(80.0) for r in rows)


def test_vacuum_rows_have_no_screening_parameter(dbs):
    _, _, perf = dbs
    for row in query.read_rows(perf, with_data=False):
        if str(row["solvation"]) == "vacuum" and row.site_id != schema.REFERENCE_SITE_ID:
            assert "eb_k" not in row.kvp


def test_vasp_settings_are_recorded(dbs):
    """Every site row records the cut-off, taken from the OUTCAR where the
    INCAR is absent (PdN4C8's backup holds only ``OUTCAR.opt``)."""
    _, _, perf = dbs
    for row in query.read_rows(perf, with_data=False):
        if row.site_id == schema.REFERENCE_SITE_ID:
            continue
        assert str(row["functional"]) == "BEEF-vdW"
        assert str(row["program"]) == "VASP"
        assert str(row["program_version"]).startswith("vasp.")
        assert float(row["encut_ev"]) == pytest.approx(600.0)


def test_the_k_point_mesh_is_recorded_where_the_kpoints_file_survives(dbs):
    """PdN4C8's backup has no KPOINTS file, so its mesh is simply not stored.

    An optional column is the right answer here: inventing a mesh, or failing
    the build over a missing provenance file, would both be worse than the row
    saying nothing.
    """
    _, _, perf = dbs
    with_mesh = {
        r.site_id
        for r in query.read_rows(perf, with_data=False)
        if "kpoints" in r.kvp
    }
    without = set(NINE_SITES) - with_mesh
    # Every site now has *some* row with a mesh, because the ORR adsorbate runs
    # all kept their KPOINTS.  The gap is on the clean slab of PdN4C8, whose
    # backup has no KPOINTS file, so that is where it is measured.
    assert without == set()
    clean_without = {
        r.site_id
        for r in query.read_rows(perf, with_data=False)
        if str(r["adsorbate"]) == "clean" and "kpoints" not in r.kvp
    }
    assert clean_without == {"PdN4C8"}
    for row in query.read_rows(perf, with_data=False):
        if "kpoints" not in row.kvp:
            continue
        if row.get("geometry") is not None:
            # An isolated molecule is sampled at Gamma and nowhere else; a
            # 3x3x1 mesh on one would mean it had been treated as periodic.
            assert str(row["kpoints"]).split() == ["1", "1", "1"], row.kvp
        else:
            assert str(row["kpoints"]).split() == ["3", "3", "1"], row.kvp


def test_the_reference_rows_carry_the_chemical_potentials(dbs):
    """Rule 9.1: no reference energy may live in package code."""
    _, _, perf = dbs
    references = {
        str(r["adsorbate"]): r
        for r in query.read_rows(perf)
        if r.site_id == schema.REFERENCE_SITE_ID
    }
    assert sorted(references) == ["H2", "H2O", "N2", "NH3", "Pd_ref", "graphene"]
    assert float(references["Pd_ref"]["energy_ev"]) == pytest.approx(-1.96)
    assert float(references["H2"]["energy_ev"]) == pytest.approx(-7.178)
    assert float(references["N2"]["energy_ev"]) == pytest.approx(-13.935)
    assert float(references["NH3"]["energy_ev"]) == pytest.approx(-18.461)


def test_no_gas_reference_claims_zero_entropy(dbs):
    """A cached ``ts_ev`` of 0.0 is not "unknown", it is a wrong number.

    Found by QA in the Phase 1 review: an earlier manifest wrote ``ts_ev: 0.0``
    for H2, N2 and NH3, which made their ``dg_corr_ev`` wrong by 0.40, 0.59 and
    0.60 eV at 298.15 K -- and silently, because ``corr_temperature_k`` then
    equals the example input's experiment temperature, so the temperature
    mismatch warning of section 4.3 never fires.
    """
    _, _, perf = dbs
    for row in query.read_rows(perf, with_data=False):
        if row.site_id != schema.REFERENCE_SITE_ID:
            continue
        if "ts_ev" in row.kvp:
            assert float(row["ts_ev"]) != 0.0, str(row["adsorbate"])


def test_gas_references_have_no_cached_free_energy_correction(dbs):
    """Their entropy is strongly temperature dependent, so no single cached
    number is right: these references are used at the synthesis temperature
    (900 C) as well as at the experiment temperature.

    Leaving ``dg_corr_ev`` unset is what forces the runtime down the
    ``IdealGasThermo`` path that ``geometry``, ``symmetry_number`` and ``spin``
    are stored for, instead of silently preferring a cached value.
    """
    _, _, perf = dbs
    for row in query.read_rows(perf, with_data=False):
        if row.site_id != schema.REFERENCE_SITE_ID:
            continue
        if str(row["adsorbate"]) not in GAS_REFERENCES:
            continue
        assert "dg_corr_ev" not in row.kvp, str(row["adsorbate"])
        assert schema.dg_corr(row.kvp) is None


def test_reference_rows_do_not_claim_to_contain_the_metal(dbs):
    """A gas molecule is not made of palladium; the top-level manifest default
    must not leak into the reference rows."""
    _, _, perf = dbs
    for row in query.read_rows(perf, with_data=False):
        if row.site_id != schema.REFERENCE_SITE_ID:
            continue
        if str(row["adsorbate"]) == "Pd_ref":
            continue
        assert str(row["metal"]) == "none", str(row["adsorbate"])


def test_gas_references_carry_what_ideal_gas_thermochemistry_needs(dbs):
    """Section 4.3: geometry, symmetry number and spin, so G(T) is evaluable."""
    _, _, perf = dbs
    for row in query.read_rows(perf, with_atoms=True):
        if row.site_id != schema.REFERENCE_SITE_ID:
            continue
        if str(row["adsorbate"]) not in GAS_REFERENCES:
            continue
        assert str(row["geometry"]) in ("linear", "nonlinear")
        assert int(row["symmetry_number"]) >= 1
        assert "spin" in row.kvp
        assert float(row["corr_temperature_k"]) == pytest.approx(298.15)
        assert len(row.atoms) >= 2


@pytest.mark.parametrize(
    "species,geometry,symmetry", [("H2", "linear", 2), ("N2", "linear", 2), ("NH3", "nonlinear", 3)]
)
def test_gas_reference_symmetry_numbers(dbs, species, geometry, symmetry):
    _, _, perf = dbs
    row = next(
        r
        for r in query.read_rows(perf)
        if r.site_id == schema.REFERENCE_SITE_ID and str(r["adsorbate"]) == species
    )
    assert str(row["geometry"]) == geometry
    assert int(row["symmetry_number"]) == symmetry


def test_the_graphene_reference_is_present(dbs):
    """The carbon reservoir every formation energy is measured against.

    PDF Table 3 prices carbon twice over against the pristine sheet: once
    through ``mu_C = E(graphene) / N_C(graphene)``, and once as the
    ``E(graphene)`` subtracted at the end.  Both need the total energy and the
    carbon count, so both are asserted here.

    The row carries no thermal terms on purpose -- the baseline uses the bare
    DFT total energy as the reservoir -- and its ``source_path`` must stay
    relative even though the sheet lives outside the build ``--root``.
    """
    _, _, perf = dbs
    row = _graphene_row(perf)

    assert float(row["energy_ev"]) == pytest.approx(-503.75023643, abs=1e-6)
    assert Counter(row.atoms.get_chemical_symbols())["C"] == 64
    assert str(row["functional"]) == "BEEF-vdW"
    assert float(row["encut_ev"]) == pytest.approx(600.0)

    assert schema.is_relative_source_path(str(row["source_path"]))
    assert str(row["source_path"]) == "carbon_sheet/grephene/OUTCAR.opt"

    for key in ("zpe_ev", "cp_ev", "ts_ev", "dg_corr_ev"):
        assert key not in row.kvp


def test_table_3_formation_energies(dbs):
    """PDF Table 3 reproduces from the shipped database alone.

    This is the Phase 1 claim -- that the *extracted* energies are right -- and
    not Phase 2's ``thermo/formation.py``, so the arithmetic is the minimal
    inline version and mu_N / mu_H enter as the work plan section 6.2 constants
    rather than being derived from the NIST tables.  Phase 2 asserts the same
    numbers again, deriving those two.
    """
    _, _, perf = dbs
    rows = query.read_rows(perf, with_atoms=True, with_data=False)

    graphene = _graphene_row(perf)
    e_graphene = float(graphene["energy_ev"])
    n_c_graphene = Counter(graphene.atoms.get_chemical_symbols())["C"]
    mu_c = e_graphene / n_c_graphene
    mu_pd = float(
        next(
            r
            for r in rows
            if r.site_id == schema.REFERENCE_SITE_ID and str(r["adsorbate"]) == "Pd_ref"
        )["energy_ev"]
    )

    computed = {}
    for row in rows:
        if row.site_id == schema.REFERENCE_SITE_ID or str(row["solvation"]) != "vacuum":
            continue
        count = Counter(row.atoms.get_chemical_symbols())
        energy = float(row["energy_ev"])
        energy -= mu_c * (count["C"] - n_c_graphene)
        energy -= MU_N_900C * count.get("N", 0)
        energy -= mu_pd * count.get("Pd", 0)
        energy -= MU_H_900C * count.get("H", 0)
        computed[row.site_id] = energy - e_graphene

    assert set(computed) == set(NINE_SITES)
    for site_id, expected in TABLE_3_DG_F.items():
        tolerance = 0.005 if site_id in ("PdN4C10", "PdN4C10+1N") else 0.02
        assert computed[site_id] == pytest.approx(expected, abs=tolerance), site_id


def test_only_the_two_published_sites_pass_the_formation_screen(dbs):
    """PDF Table 3 caption: the screen is dG_f <= 0, and two sites survive."""
    _, _, perf = dbs
    assert {s for s, v in TABLE_3_DG_F.items() if v <= 0} == {"PdN4C10", "PdN4C10+1N"}

    # and the ordering of section 3.1: C10 sites < edge/zigzag < C12 < C8
    ordered = [s for s, _ in sorted(TABLE_3_DG_F.items(), key=lambda kv: kv[1])]
    assert ordered[:2] == ["PdN4C10", "PdN4C10+1N"]
    assert ordered.index("PdN4C12") < ordered.index("PdN4C8")
    assert ordered[-1] == "PdN4C8"


def test_every_site_has_the_three_orr_adsorbate_rows(dbs):
    """The OOH*/O*/OH* rows Ronan supplied on 2026-09-15, one set per site.

    The inverse of the test this replaces, which asserted that the database held
    ``clean`` and nothing else.  All nine sites are covered even though only two
    were identified: the screen decides what is reported, not what is stored,
    and a database that held only the identified sites could never be used to
    check the screen.
    """
    _, _, perf = dbs
    by_site: dict[str, set[str]] = {}
    for row in query.read_rows(perf, with_data=False):
        if row.site_id == schema.REFERENCE_SITE_ID:
            continue
        by_site.setdefault(row.site_id, set()).add(str(row["adsorbate"]))
    assert sorted(by_site) == sorted(NINE_SITES)
    for site, adsorbates in by_site.items():
        assert {"clean", "OOH", "O", "OH"} == adsorbates, site


def test_every_orr_adsorbate_row_carries_its_vibrational_modes(dbs):
    """Without the modes the harmonic correction cannot be re-derived at T.

    Work plan section 4.3 has the runtime recompute every correction at the
    input temperature from ``vib_energies_ev``, falling back to the cached
    ``dg_corr_ev`` only when the modes are absent.  A row that arrived without
    them would take that fallback silently and be frozen at build time.
    """
    _, _, perf = dbs
    for row in query.read_rows(perf):
        if row.site_id == schema.REFERENCE_SITE_ID:
            continue
        if str(row["adsorbate"]) == "clean":
            continue
        modes = row.data.get(schema.PERFORMANCE_DATA_VIB_KEY)
        assert modes is not None and len(modes) > 0, row.site_id
        assert all(float(m) > 0.0 for m in modes), row.site_id


def test_the_identified_sites_are_performance_ready_and_the_rest_say_why(
    candidates,
):
    """Both identified sites are ready; the three unsolvated ones say why.

    ``performance_ready`` asks whether a site has the states the reaction needs
    under one solvation treatment.  The three sites with no solvated clean slab
    have the adsorbates but not the slab to measure them against, so they are
    not ready -- and that is the gap, not a build failure.
    """
    sites, _ = candidates
    ready = {c.site_id for c in sites if c.performance_ready("orr")}
    assert {"PdN4C10", "PdN4C10+1N"} <= ready
    assert ready == set(NINE_SITES) - {"Pd4N3C10", "PdN4C12", "PdN4C8"}
    for candidate in sites:
        if candidate.site_id in ready:
            continue
        assert any("no performance data" in w for w in candidate.warnings), (
            candidate.site_id
        )


def test_identification_is_unaffected_by_the_missing_orr_data(candidates):
    """The point of rule 4.4.2: a site with no ORR rows is still identified."""
    sites, _ = candidates
    identified = [c for c in sites if c.extrapolatable_environments()]
    assert len(identified) == len(NINE_SITES) - 1  # all but PdN4C8
    for candidate in identified:
        assert candidate.has_xanes
