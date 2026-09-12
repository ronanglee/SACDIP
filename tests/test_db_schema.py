"""Tests for :mod:`sacdip.db.schema` -- row validation and the section 4.4 rules."""

from __future__ import annotations

import pytest

from conftest import performance_row, xanes_row, xps_row
from sacdip.db import schema


# --------------------------------------------------------------------------
# Column tables
# --------------------------------------------------------------------------


def test_three_roles_are_declared():
    """The schema knows exactly the three databases of work plan section 4."""
    assert set(schema.COLUMNS_BY_ROLE) == {
        "xps_clusters",
        "xanes_periodic",
        "performance",
    }
    assert set(schema.DB_ROLES) == set(schema.COLUMNS_BY_ROLE)


def test_every_column_documents_itself():
    """``sacdip db info`` prints these descriptions, so none may be empty."""
    for role, columns in schema.COLUMNS_BY_ROLE.items():
        for name, column in columns.items():
            assert column.description, f"{role}.{name} has no description"


def test_no_column_name_is_owned_by_ase():
    """No column may collide with a name ``ase.db`` reserves or shadows.

    This is a regression guard.  ``natoms`` was rejected outright on write, and
    ``charge`` was accepted but read back as the structure's own total charge
    (0.0) instead of the ADF system charge, silently corrupting every row.
    """
    schema.assert_no_reserved_names()


def test_reserved_name_guard_actually_fires(monkeypatch):
    """Mutation test: re-introducing a reserved column must fail the guard."""
    broken = dict(schema.COLUMNS_BY_ROLE)
    broken["xps_clusters"] = dict(
        broken["xps_clusters"], charge=schema.Column("charge", float, True, None, "x")
    )
    monkeypatch.setattr(schema, "COLUMNS_BY_ROLE", broken)
    with pytest.raises(schema.SchemaError, match="reserved by ase.db"):
        schema.assert_no_reserved_names()


def test_required_and_optional_keys_partition_the_columns():
    """Every column is either required or optional, never both or neither."""
    for role, columns in schema.COLUMNS_BY_ROLE.items():
        required = set(schema.required_keys(role))
        optional = set(schema.optional_keys(role))
        assert required.isdisjoint(optional)
        assert required | optional == set(columns)


def test_columns_for_rejects_an_unknown_role():
    with pytest.raises(schema.SchemaError, match="unknown database role"):
        schema.columns_for("xrd")


# --------------------------------------------------------------------------
# validate_row
# --------------------------------------------------------------------------


def test_valid_rows_pass():
    schema.validate_row("xps_clusters", xps_row(), natoms=57)
    schema.validate_row("xanes_periodic", xanes_row())
    schema.validate_row("performance", performance_row())


@pytest.mark.parametrize("key", ["site_id", "run_type", "bond_energy_ev", "env_type"])
def test_missing_required_key_is_rejected(key):
    with pytest.raises(schema.SchemaError, match="missing required key"):
        schema.validate_row("xps_clusters", xps_row(**{key: None}), natoms=57)


def test_unknown_key_is_rejected():
    """A typo must not be written silently; the db would then be un-queryable."""
    with pytest.raises(schema.SchemaError, match="unknown key"):
        schema.validate_row("xps_clusters", xps_row(bond_enrgy_ev=1.0), natoms=57)


def test_value_outside_a_closed_set_is_rejected():
    with pytest.raises(schema.SchemaError, match="not one of"):
        schema.validate_row("xps_clusters", xps_row(env_type="pyrimidinic"), natoms=57)
    with pytest.raises(schema.SchemaError, match="not one of"):
        schema.validate_row("xps_clusters", xps_row(run_type="tp"), natoms=57)
    with pytest.raises(schema.SchemaError, match="not one of"):
        schema.validate_row("performance", performance_row(solvation="explicit"))


def test_wrong_type_is_rejected():
    with pytest.raises(schema.SchemaError, match="expected float"):
        schema.validate_row("xps_clusters", xps_row(bond_energy_ev="-65.8"), natoms=57)
    with pytest.raises(schema.SchemaError, match="expected int"):
        schema.validate_row("xps_clusters", xps_row(cluster_index=1.5), natoms=57)


def test_a_bool_does_not_satisfy_a_numeric_column():
    """``True`` is an ``int`` in Python; it must not pass as a cluster index."""
    with pytest.raises(schema.SchemaError, match="expected int"):
        schema.validate_row("xps_clusters", xps_row(cluster_index=True), natoms=57)
    with pytest.raises(schema.SchemaError, match="expected float"):
        schema.validate_row("xps_clusters", xps_row(bond_energy_ev=True), natoms=57)


def test_an_int_satisfies_a_float_column():
    """Whole-number floats survive a database round trip as ints."""
    schema.validate_row("xps_clusters", xps_row(bond_energy_ev=-66), natoms=57)


def test_rule_444_calc_natoms_must_match_len_atoms():
    """The ADF job's atom count and the stored geometry must be one cluster."""
    with pytest.raises(schema.SchemaError, match="rule 4.4.4"):
        schema.validate_row("xps_clusters", xps_row(calc_natoms=56), natoms=57)


def test_sp_rows_must_carry_both_homo_values():
    """The epsilon-max binding energy needs them; a missing one is an error."""
    with pytest.raises(schema.SchemaError, match="requires homo_alpha_ev"):
        schema.validate_row("xps_clusters", xps_row(run_type="sp"), natoms=57)
    schema.validate_row(
        "xps_clusters",
        xps_row(run_type="sp", homo_alpha_ev=-3.9207, homo_beta_ev=-3.9207),
        natoms=57,
    )


def test_thermal_corrections_require_their_temperature():
    """A correction without the temperature it was evaluated at is meaningless."""
    with pytest.raises(schema.SchemaError, match="corr_temperature_k"):
        schema.validate_row("performance", performance_row(zpe_ev=0.43))
    schema.validate_row(
        "performance", performance_row(zpe_ev=0.43, corr_temperature_k=298.15)
    )


def test_site_rows_may_only_carry_orr_adsorbate_states():
    """A gas molecule on a site row would be read as an adsorbate by Phase 6."""
    with pytest.raises(schema.SchemaError, match="is not an ORR state"):
        schema.validate_row("performance", performance_row(adsorbate="H2"))
    # The same species is fine on a reference row.
    schema.validate_row(
        "performance", performance_row(site_id=schema.REFERENCE_SITE_ID, adsorbate="H2")
    )


def test_dg_corr_sums_the_three_terms_or_returns_none():
    assert schema.dg_corr({"zpe_ev": 0.5, "cp_ev": 0.1, "ts_ev": 0.2}) == pytest.approx(0.4)
    assert schema.dg_corr({"zpe_ev": 0.5, "cp_ev": 0.1}) is None


# --------------------------------------------------------------------------
# source_path hygiene (work plan section 8 question 3, Phase 7 gate)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "paper_PdN4C/1/n_1s/hole/hole_output.out",
        "a.out",
        "a/b/c.out",
    ],
)
def test_relative_source_paths_are_accepted(path):
    assert schema.is_relative_source_path(path)


@pytest.mark.parametrize(
    "path",
    [
        "/home/energy/rogle/x/OUTCAR",
        "C:" + chr(92) + "Users" + chr(92) + "x" + chr(92) + "OUTCAR",
        "Z:/asm_orr_rxn/x/OUTCAR",
        "../../elsewhere/OUTCAR",
        chr(92) + chr(92) + "server" + chr(92) + "share" + chr(92) + "OUTCAR",
        "",
    ],
)
def test_absolute_or_escaping_source_paths_are_rejected(path):
    """A shipped database must not carry the build machine's directory layout."""
    assert not schema.is_relative_source_path(path)


def test_relative_source_path_strips_a_known_root():
    assert (
        schema.relative_source_path("Z:/root/site/1/out.txt", "Z:/root")
        == "site/1/out.txt"
    )


def test_relative_source_path_falls_back_to_the_basename():
    """A path outside the root still must not be stored absolute."""
    result = schema.relative_source_path("Z:/elsewhere/out.txt", "Z:/root")
    assert result == "out.txt"
    assert schema.is_relative_source_path(result)


# --------------------------------------------------------------------------
# check_integrity -- work plan section 4.4
# --------------------------------------------------------------------------


def _triplet(site: str, env: str, sizes, **extra):
    """Return complete run-type triplets for ``sizes`` cluster indices."""
    return [
        xps_row(
            site_id=site,
            env_label=env,
            cluster_index=index,
            run_type=run_type,
            **extra,
        )
        for index in sizes
        for run_type in schema.XPS_RUN_TYPES
    ]


def test_a_complete_set_of_databases_has_no_violations():
    report = schema.check_integrity(
        _triplet("SiteA", "n_1s", [1, 2, 3]),
        [xanes_row(site_id="SiteA")],
        [
            performance_row(site_id="SiteA", adsorbate="clean"),
            performance_row(site_id="SiteA", adsorbate="OOH"),
        ],
    )
    assert report.ok
    assert report.warnings == []
    assert report.sites["SiteA"].complete_environments == {"n_1s": 3}
    assert report.sites["SiteA"].has_xanes
    assert report.sites["SiteA"].performance_ready


def test_rule_1_xps_site_without_a_xanes_row_is_a_hard_violation():
    report = schema.check_integrity(
        _triplet("SiteA", "n_1s", [1, 2, 3]), [], []
    )
    assert not report.ok
    assert any("rule 4.4.1" in v for v in report.violations)


def test_rule_2_missing_performance_is_a_warning_not_a_violation():
    """The site is still identified; only its ORR numbers are unavailable."""
    report = schema.check_integrity(
        _triplet("SiteA", "n_1s", [1, 2, 3]), [xanes_row(site_id="SiteA")], []
    )
    assert report.ok
    assert any("rule 4.4.2" in w for w in report.warnings)
    assert not report.sites["SiteA"].performance_ready


def test_rule_2_clean_without_ooh_still_warns():
    report = schema.check_integrity(
        _triplet("SiteA", "n_1s", [1, 2, 3]),
        [xanes_row(site_id="SiteA")],
        [performance_row(site_id="SiteA", adsorbate="clean")],
    )
    assert any("rule 4.4.2" in w and "OOH" in w for w in report.warnings)


def test_rule_3_too_few_complete_cluster_sizes_warns_and_skips():
    rows = _triplet("SiteA", "n_1s", [1, 2])
    report = schema.check_integrity(rows, [xanes_row(site_id="SiteA")], [])
    assert report.ok
    assert any("rule 4.4.3" in w for w in report.warnings)
    assert report.sites["SiteA"].incomplete_environments == {"n_1s": 2}
    assert report.sites["SiteA"].complete_environments == {}


def test_rule_3_counts_only_complete_triplets():
    """Four cluster sizes, one missing its sp run, is three complete sizes."""
    rows = _triplet("SiteA", "n_1s", [1, 2, 3])
    rows += [xps_row(site_id="SiteA", env_label="n_1s", cluster_index=4, run_type="hole")]
    report = schema.check_integrity(rows, [xanes_row(site_id="SiteA")], [])
    assert report.sites["SiteA"].complete_environments == {"n_1s": 3}


def test_rule_4_natoms_mismatch_is_a_hard_violation():
    rows = _triplet("SiteA", "n_1s", [1, 2, 3])
    rows[0]["len_atoms"] = 56
    report = schema.check_integrity(rows, [xanes_row(site_id="SiteA")], [])
    assert not report.ok
    assert any("rule 4.4.4" in v for v in report.violations)


def test_reference_rows_are_not_treated_as_sites():
    report = schema.check_integrity(
        _triplet("SiteA", "n_1s", [1, 2, 3]),
        [xanes_row(site_id="SiteA")],
        [
            performance_row(site_id="SiteA", adsorbate="clean"),
            performance_row(site_id="SiteA", adsorbate="OOH"),
            performance_row(site_id=schema.REFERENCE_SITE_ID, adsorbate="H2"),
        ],
    )
    assert schema.REFERENCE_SITE_ID not in report.sites
    assert report.ok


def test_format_report_names_every_site_and_counts_the_findings():
    report = schema.check_integrity(
        _triplet("SiteA", "n_1s", [1, 2]), [xanes_row(site_id="SiteB")], []
    )
    text = schema.format_report(report)
    assert "SiteA" in text and "SiteB" in text
    assert "VIOLATION" in text
    assert "violation(s)" in text
