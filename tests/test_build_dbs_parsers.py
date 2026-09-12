"""Parser tests for ``scripts/build_dbs.py``.

Every fixture in ``tests/data`` is a short excerpt copied from a real output of
the ChemSusChem 2026, 19:e71026 calculations, so these tests pin the parsers to
the files they will actually meet rather than to invented ones.
"""

from __future__ import annotations

import pytest

from sacdip.db import schema


# --------------------------------------------------------------------------
# ADF output (work plan section 5.1)
# --------------------------------------------------------------------------


def test_hole_output_gives_the_bond_energy_in_ev(build_dbs, data_dir):
    """The eV line is taken, not the a.u. or kcal/mol lines that surround it."""
    parsed = build_dbs.parse_adf_output(
        (data_dir / "adf_hole_output.out.txt").read_text()
    )
    assert parsed["bond_energy_ev"] == pytest.approx(-65.83968962)


def test_valence_hole_output_gives_its_bond_energy(build_dbs, data_dir):
    parsed = build_dbs.parse_adf_output(
        (data_dir / "adf_valence_hole_output.out.txt").read_text()
    )
    assert parsed["bond_energy_ev"] == pytest.approx(-464.62315038)


def test_the_vbm_binding_energy_is_hole_minus_valence_hole(build_dbs, data_dir):
    """E_B^VBM must come out positive and near the N 1s region (~398 eV).

    A flipped subtraction would give -398 eV, which is the orientation error the
    Phase 4 QA gate asks about; pinning it here catches it one phase earlier.
    """
    hole = build_dbs.parse_adf_output(
        (data_dir / "adf_hole_output.out.txt").read_text()
    )["bond_energy_ev"]
    valence = build_dbs.parse_adf_output(
        (data_dir / "adf_valence_hole_output.out.txt").read_text()
    )["bond_energy_ev"]
    assert hole - valence == pytest.approx(398.78346076, abs=1e-6)


def test_unrestricted_output_gives_two_distinct_homo_values(build_dbs, data_dir):
    parsed = build_dbs.parse_adf_output(
        (data_dir / "adf_hole_output.out.txt").read_text()
    )
    assert parsed["homo_alpha_ev"] == pytest.approx(-7.3336)
    assert parsed["homo_beta_ev"] == pytest.approx(-7.1879)


def test_restricted_output_repeats_its_single_homo_in_both_fields(build_dbs, data_dir):
    """A closed-shell sp run prints one number; alpha and beta then coincide."""
    parsed = build_dbs.parse_adf_output(
        (data_dir / "adf_sp_output.out.txt").read_text()
    )
    assert parsed["homo_alpha_ev"] == pytest.approx(-3.9207)
    assert parsed["homo_beta_ev"] == pytest.approx(-3.9207)


def test_output_reports_termination_version_charge_and_core_treatment(build_dbs, data_dir):
    parsed = build_dbs.parse_adf_output(
        (data_dir / "adf_hole_output.out.txt").read_text()
    )
    assert parsed["terminated_normally"] is True
    assert parsed["program_version"] == "AMS 2023.101"
    assert parsed["charge"] == pytest.approx(1.0)
    assert parsed["frozen_core"] == "Frozen Orbital(s)"
    assert parsed["has_error"] is False


def test_the_last_bond_energy_wins(build_dbs):
    """A restarted job prints several; section 5.1 says take the last."""
    text = "\n".join(
        [
            "  Bond Energy         -10.00000000 eV",
            "  Bond Energy         -20.00000000 eV",
            "  Bond Energy         -65.83968962 eV",
        ]
    )
    assert build_dbs.parse_adf_output(text)["bond_energy_ev"] == pytest.approx(
        -65.83968962
    )


def test_an_error_line_is_recorded_and_the_row_is_still_usable(build_dbs, data_dir):
    """Section 5.1: keep the row, set ``has_error``, warn."""
    text = (data_dir / "adf_hole_output.out.txt").read_text() + "\n ERROR: SCF not converged\n"
    parsed = build_dbs.parse_adf_output(text)
    assert parsed["has_error"] is True
    assert parsed["error_lines"] == ["ERROR: SCF not converged"]
    assert parsed["bond_energy_ev"] == pytest.approx(-65.83968962)


def test_an_output_with_no_energy_reports_none_rather_than_raising(build_dbs):
    """A crashed run is a missing row, not a build failure."""
    parsed = build_dbs.parse_adf_output("Parallel Execution: Process Information\n")
    assert parsed["bond_energy_ev"] is None
    assert parsed["terminated_normally"] is False


# --------------------------------------------------------------------------
# ADF job file
# --------------------------------------------------------------------------


def test_job_file_gives_functional_basis_charge_and_excited_atom(build_dbs, data_dir):
    job = build_dbs.parse_adf_job((data_dir / "adf_hole_input.job.txt").read_text())
    assert job["functional"] == "B3LYP"
    assert job["charge"] == pytest.approx(1.0)
    assert job["excited_atom_index"] == 1
    assert job["excited_element"] == "N"


def test_job_file_basis_names_the_common_set_and_the_excited_atom(build_dbs, data_dir):
    """The core-excited atom carries a larger basis; both must be recorded."""
    job = build_dbs.parse_adf_job((data_dir / "adf_hole_input.job.txt").read_text())
    assert job["basis"].startswith("ZORA/TZP")
    assert "N.1=ZORA/QZ4P/N" in job["basis"]


def test_job_file_atom_list_is_the_cross_check_for_rule_444(build_dbs, data_dir):
    job = build_dbs.parse_adf_job((data_dir / "adf_hole_input.job.txt").read_text())
    assert job["symbols"] == ["Pd", "N.1", "N", "C"]


def test_two_excited_atoms_in_one_job_are_rejected(build_dbs):
    """The core-hole is on one atom; two would make the row ambiguous."""
    text = "Atoms\nN.1 0 0 0\nN.1 1 0 0\nEnd\ncharge 1.0\n"
    with pytest.raises(build_dbs.ParseError, match="more than one core-excited"):
        build_dbs.parse_adf_job(text)


def test_a_job_with_no_excited_marker_returns_none(build_dbs):
    """A neutral reference cluster has no ``.1``; the caller falls back."""
    job = build_dbs.parse_adf_job("Atoms\nN 0 0 0\nEnd\ncharge 0.0\n")
    assert job["excited_atom_index"] is None


# --------------------------------------------------------------------------
# Environment metadata
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,expected_index",
    [("n_1s", None), ("1_n_1s", 1), ("3_n_1s", 3), ("4-n_1s", 4), ("0_n_1s", 0)],
)
def test_env_label_leading_index_is_read_when_present(build_dbs, label, expected_index):
    assert build_dbs.env_metadata(label, None)["label_index"] == expected_index


@pytest.mark.parametrize("label", ["n_1s", "1_n_1s", "bulk-n_1s", "edge-n_1s"])
def test_core_level_is_read_from_the_directory_name(build_dbs, label):
    assert build_dbs.env_metadata(label, None)["core_level"] == "1s"


def test_default_environment_type_is_pyridinic(build_dbs):
    """In an M-N-C catalyst the metal-coordinating N is pyridinic (section 5.1)."""
    assert build_dbs.env_metadata("1_n_1s", None)["env_type"] == "pyridinic"


def test_env_map_overrides_the_default(build_dbs):
    meta = build_dbs.env_metadata("5_n_1s", {"5_n_1s": "graphitic"})
    assert meta["env_type"] == "graphitic"


def test_env_map_rejects_an_unknown_environment_type(build_dbs):
    with pytest.raises(build_dbs.ParseError, match="expected one of"):
        build_dbs.env_metadata("5_n_1s", {"5_n_1s": "aromatic"})


def test_a_directory_with_no_core_level_is_rejected(build_dbs):
    with pytest.raises(build_dbs.ParseError, match="cannot read a core level"):
        build_dbs.env_metadata("xps_atoms", None)


# --------------------------------------------------------------------------
# FDMNES (work plan section 5.2)
# --------------------------------------------------------------------------


def test_fdmnes_input_keywords(build_dbs, data_dir):
    keywords = build_dbs.parse_fdmnes_input((data_dir / "fdmnes_inp.txt").read_text())
    assert keywords["energy_range"] == "-10. 0.1 100"
    assert keywords["radius_ang"] == pytest.approx(6.0)
    assert keywords["z_absorber"] == 46
    assert keywords["quadrupole"] is True
    assert keywords["convolved"] is True


def test_absent_green_keyword_means_finite_difference(build_dbs, data_dir):
    keywords = build_dbs.parse_fdmnes_input((data_dir / "fdmnes_inp.txt").read_text())
    assert keywords["method"] == "finite-difference"


def test_green_keyword_selects_multiple_scattering(build_dbs):
    keywords = build_dbs.parse_fdmnes_input("Green\nRadius\n6\nEnd\n")
    assert keywords["method"] == "green"


def test_run_conv_keeps_its_first_data_point(build_dbs, data_dir):
    """``run_conv.txt`` has one header line.

    Skipping the two the work plan suggests would silently drop the -10.0 eV
    point, which is what the baseline notebook does.
    """
    energies, mu = build_dbs.read_fdmnes_spectrum(data_dir / "fdmnes_run_conv.txt")
    assert energies[0] == pytest.approx(-10.0)
    assert mu[0] == pytest.approx(4.5871124e-04)
    assert len(energies) == len(mu) == 40


def test_run_txt_edge_parameter_line_is_not_read_as_a_data_point(build_dbs, data_dir):
    """``run.txt`` opens with ``24350.000  46 ...``, two parsable numbers.

    Treating every numeric line as data would put a spurious point at 24350 eV
    at the head of the raw spectrum.
    """
    energies, mu = build_dbs.read_fdmnes_spectrum(data_dir / "fdmnes_run.txt")
    assert max(energies) < 1000.0
    assert energies[0] == pytest.approx(-10.0)
    assert mu[0] == pytest.approx(7.5980600e-04)


def test_the_two_spectra_share_an_energy_grid(build_dbs, data_dir):
    """Convolved and raw are the same abscissa, so both may be stored as one."""
    conv_e, _ = build_dbs.read_fdmnes_spectrum(data_dir / "fdmnes_run_conv.txt")
    raw_e, _ = build_dbs.read_fdmnes_spectrum(data_dir / "fdmnes_run.txt")
    assert conv_e == pytest.approx(raw_e)


def test_a_spectrum_file_with_no_data_is_rejected(build_dbs, tmp_path):
    path = tmp_path / "run_conv.txt"
    path.write_text("    Energy    <xanes>    \n")
    with pytest.raises(build_dbs.ParseError, match="no numeric spectrum rows"):
        build_dbs.read_fdmnes_spectrum(path)


def test_the_spectrum_is_stored_unnormalised(build_dbs, data_dir):
    """Normalisation and the energy shift are run-time decisions (section 5.2)."""
    _, mu = build_dbs.read_fdmnes_spectrum(data_dir / "fdmnes_run_conv.txt")
    assert min(mu) > 0.0
    assert max(mu) < 1.0


# --------------------------------------------------------------------------
# VASP (work plan section 5.3)
# --------------------------------------------------------------------------


def test_incar_gives_cutoff_and_functional(build_dbs, data_dir):
    incar = build_dbs.parse_incar((data_dir / "vasp_INCAR.opt.txt").read_text())
    assert incar["encut_ev"] == pytest.approx(600.0)
    assert incar["functional"] == "bf"
    assert incar.get("lsol") is None
    assert "eb_k" not in incar


def test_solvated_incar_reports_lsol_and_the_screening_parameter(build_dbs, data_dir):
    incar = build_dbs.parse_incar((data_dir / "vasp_INCAR.opt_sol.txt").read_text())
    assert incar["lsol"] is True
    assert incar["eb_k"] == pytest.approx(80.0)


def test_incar_comments_are_ignored(build_dbs):
    incar = build_dbs.parse_incar("ENCUT = 400 # was 600\n! ENCUT = 900\n")
    assert incar["encut_ev"] == pytest.approx(400.0)


def test_kpoints_mesh_is_read(build_dbs, data_dir, tmp_path):
    path = tmp_path / "KPOINTS"
    path.write_text((data_dir / "vasp_KPOINTS.txt").read_text())
    assert build_dbs.read_kpoints(path).split() == ["3", "3", "1"]


def test_missing_kpoints_is_not_an_error(build_dbs, tmp_path):
    assert build_dbs.read_kpoints(tmp_path / "KPOINTS") is None


def test_incar_name_follows_the_outcar_suffix(build_dbs, tmp_path):
    """``OUTCAR.opt_sol`` is described by ``INCAR.opt_sol``, not by ``INCAR``."""
    assert build_dbs._incar_name(tmp_path / "OUTCAR.opt_sol") == "INCAR.opt_sol"
    assert build_dbs._incar_name(tmp_path / "OUTCAR") == "INCAR"


# --------------------------------------------------------------------------
# Vibrational parsing and harmonic corrections
# --------------------------------------------------------------------------


_VIB_OUTCAR = """
   1 f  =   30.123456 THz   189.2 2PiTHz  1004.812 cm-1   124.581234 meV
   2 f  =   20.000000 THz   125.6 2PiTHz   667.128 cm-1    82.700000 meV
   3 f/i=    1.234567 THz     7.7 2PiTHz    41.181 cm-1     5.105000 meV
"""


def test_real_modes_are_kept_and_imaginary_modes_dropped(build_dbs, tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text(_VIB_OUTCAR)
    energies = build_dbs.read_vibrational_energies(path)
    assert energies == pytest.approx([0.124581234, 0.0827])


def test_an_outcar_with_no_frequencies_is_rejected(build_dbs, tmp_path):
    path = tmp_path / "OUTCAR"
    path.write_text("nothing here\n")
    with pytest.raises(build_dbs.ParseError, match="no vibrational frequencies"):
        build_dbs.read_vibrational_energies(path)


def test_harmonic_corrections_match_ase(build_dbs):
    """The cached values must be exactly what the runtime will recompute."""
    from ase.thermochemistry import HarmonicThermo

    energies = [0.124581234, 0.0827]
    temperature = 298.15
    got = build_dbs.harmonic_corrections(energies, temperature)
    thermo = HarmonicThermo(energies)
    zpe = thermo.get_ZPE_correction()
    assert got["zpe_ev"] == pytest.approx(zpe)
    assert got["cp_ev"] == pytest.approx(
        thermo.get_internal_energy(temperature, verbose=False) - zpe
    )
    assert got["ts_ev"] == pytest.approx(
        temperature * thermo.get_entropy(temperature, verbose=False)
    )


def test_zero_point_energy_is_half_the_sum_of_the_modes(build_dbs):
    energies = [0.124581234, 0.0827]
    got = build_dbs.harmonic_corrections(energies, 298.15)
    assert got["zpe_ev"] == pytest.approx(sum(energies) / 2.0)


def test_harmonic_corrections_are_temperature_dependent(build_dbs):
    """Phase 6 relies on this: TS at 60 degC differs from TS at 25 degC."""
    cold = build_dbs.harmonic_corrections([0.1, 0.08], 298.15)
    warm = build_dbs.harmonic_corrections([0.1, 0.08], 333.15)
    assert cold["zpe_ev"] == pytest.approx(warm["zpe_ev"])
    assert warm["ts_ev"] > cold["ts_ev"]
    assert warm["cp_ev"] > cold["cp_ev"]


# --------------------------------------------------------------------------
# Database role classification
# --------------------------------------------------------------------------


def test_roles_are_classified_by_conventional_file_name(build_dbs, tmp_path):
    paths = [str(tmp_path / name) for name in schema.DB_ROLES.values()]
    assert set(build_dbs._classify(paths)) == set(schema.DB_ROLES)


def test_two_databases_of_the_same_role_are_rejected(build_dbs, tmp_path):
    name = schema.DB_ROLES["performance"]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with pytest.raises(build_dbs.ParseError, match="classified as performance"):
        build_dbs._classify([str(tmp_path / "a" / name), str(tmp_path / "b" / name)])
