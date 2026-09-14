"""Tests for :mod:`sacdip.db.query` and :mod:`sacdip.db.link`.

These run against synthetic databases built in ``tmp_path``, so they pin the
join and the degradation behaviour without depending on the Pd fixtures.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import performance_row, xanes_row, xps_row
from sacdip.db import link, query, schema


# --------------------------------------------------------------------------
# Helpers that build small databases
# --------------------------------------------------------------------------


def _atoms(n: int = 4):
    """Return a small molecule of ``n`` atoms, used as a stand-in geometry."""
    from ase import Atoms

    return Atoms("H" * n, positions=[(i, 0, 0) for i in range(n)])


def _write(path: Path, role: str, rows, data=None, natoms=4):
    """Write ``rows`` to a new ASE database at ``path`` and return it."""
    from ase.db import connect

    db = connect(str(path), use_lock_file=False)
    for index, kvp in enumerate(rows):
        clean = {k: v for k, v in kvp.items() if v is not None}
        atoms = _atoms(natoms)
        schema.validate_row(role, clean, natoms=len(atoms))
        db.write(atoms, data=(data or [{}] * len(rows))[index], **clean)
    return path


def _triplet_rows(site: str, env: str, sizes, **extra):
    """Complete run-type triplets for ``sizes`` cluster indices of one environment."""
    rows = []
    for index in sizes:
        for run_type in schema.XPS_RUN_TYPES:
            row = xps_row(
                site_id=site,
                env_label=env,
                cluster_index=index,
                run_type=run_type,
                calc_natoms=4,
                **extra,
            )
            if run_type == "sp":
                row["homo_alpha_ev"] = -3.92
                row["homo_beta_ev"] = -3.92
            rows.append(row)
    return rows


@pytest.fixture
def three_dbs(tmp_path):
    """Two sites: ``Full`` has everything, ``NoPerf`` has no performance rows."""
    xps = _write(
        tmp_path / "xps_clusters.db",
        "xps_clusters",
        _triplet_rows("Full", "n_1s", [1, 2, 3])
        + _triplet_rows("Full", "5_n_1s", [1, 2, 3], env_type="graphitic")
        + _triplet_rows("NoPerf", "n_1s", [1, 2, 3]),
    )
    spectra = [
        {"energy_ev": [0.0, 1.0, 2.0], "mu": [0.1, 0.5, 0.2]},
        {"energy_ev": [0.0, 1.0, 2.0], "mu": [0.2, 0.4, 0.3]},
    ]
    xanes = _write(
        tmp_path / "xanes_periodic.db",
        "xanes_periodic",
        [xanes_row(site_id="Full"), xanes_row(site_id="NoPerf")],
        data=spectra,
    )
    perf = _write(
        tmp_path / "performance.db",
        "performance",
        [
            performance_row(site_id="Full", adsorbate="clean"),
            performance_row(site_id="Full", adsorbate="OOH"),
            performance_row(
                site_id=schema.REFERENCE_SITE_ID, adsorbate="H2", metal="none"
            ),
        ],
    )
    return xps, xanes, perf


# --------------------------------------------------------------------------
# query
# --------------------------------------------------------------------------


def test_connect_refuses_a_missing_database(tmp_path):
    """ASE would create an empty database silently, hiding a typo."""
    with pytest.raises(query.DatabaseError, match="database not found"):
        query.connect(tmp_path / "nope.db")


def test_site_ids_excludes_the_reference_key(three_dbs):
    _, _, perf = three_dbs
    assert query.site_ids(perf) == ["Full"]


def test_rows_carry_kvps_data_and_natoms(three_dbs):
    _, xanes, _ = three_dbs
    rows = query.read_rows(xanes)
    assert rows[0].site_id == "Full"
    assert rows[0].natoms == 4
    assert list(rows[0].data["energy_ev"]) == [0.0, 1.0, 2.0]


def test_atoms_are_attached_only_on_request(three_dbs):
    _, xanes, _ = three_dbs
    assert query.read_rows(xanes)[0].atoms is None
    assert len(query.read_rows(xanes, with_atoms=True)[0].atoms) == 4


def test_select_xps_candidates_groups_by_site_then_environment(three_dbs):
    xps, _, _ = three_dbs
    grouped = query.select_xps_candidates(xps, metal="Pd", core_level="1s")
    assert sorted(grouped) == ["Full", "NoPerf"]
    assert sorted(grouped["Full"]) == ["5_n_1s", "n_1s"]
    assert len(grouped["Full"]["n_1s"]) == 9


def test_only_and_exclude_narrow_the_candidate_set(three_dbs):
    xps, _, _ = three_dbs
    assert sorted(query.select_xps_candidates(xps, only=["Full"])) == ["Full"]
    assert sorted(query.select_xps_candidates(xps, exclude=["Full"])) == ["NoPerf"]


def test_exclude_wins_over_only(three_dbs):
    """Both given, the site is dropped: exclusion is the safer reading."""
    xps, _, _ = three_dbs
    grouped = query.select_xps_candidates(xps, only=["Full"], exclude=["Full"])
    assert grouped == {}


def test_the_old_include_argument_is_refused_loudly(three_dbs):
    """It was renamed to ``only``; ``**extra`` would otherwise swallow it.

    An unknown keyword becomes a key-value-pair filter that matches nothing and
    is silently ignored, so a caller left on the old name would get every
    candidate back and never know.  The YAML key of the same name means the
    opposite thing (an additive override on the passing set), which is exactly
    why the argument was renamed.
    """
    xps, _, _ = three_dbs
    with pytest.raises(query.DatabaseError, match="renamed to 'only'"):
        query.select_xps_candidates(xps, include=["Full"])


def test_a_core_level_absent_from_the_database_returns_nothing(three_dbs):
    xps, _, _ = three_dbs
    assert query.select_xps_candidates(xps, core_level="2p") == {}


def test_select_xanes_requires_the_spectrum_arrays(tmp_path):
    path = _write(
        tmp_path / "xanes_periodic.db",
        "xanes_periodic",
        [xanes_row(site_id="Bare")],
        data=[{}],
    )
    with pytest.raises(query.DatabaseError, match="has no data"):
        query.select_xanes(path)


def test_duplicate_xanes_rows_are_rejected(tmp_path):
    """Two spectra for one site would make the screening order-dependent."""
    spectrum = {"energy_ev": [0.0, 1.0], "mu": [0.1, 0.2]}
    path = _write(
        tmp_path / "xanes_periodic.db",
        "xanes_periodic",
        [xanes_row(site_id="Dup"), xanes_row(site_id="Dup")],
        data=[spectrum, spectrum],
    )
    with pytest.raises(query.DatabaseError, match="two rows for site_id"):
        query.select_xanes(path)


def test_duplicate_performance_rows_are_rejected(tmp_path):
    path = _write(
        tmp_path / "performance.db",
        "performance",
        [
            performance_row(site_id="Dup", adsorbate="clean"),
            performance_row(site_id="Dup", adsorbate="clean"),
        ],
    )
    with pytest.raises(query.DatabaseError, match="two rows for"):
        query.select_performance(path)


def test_preferred_solvation_prefers_implicit(tmp_path):
    path = _write(
        tmp_path / "performance.db",
        "performance",
        [
            performance_row(adsorbate="clean", solvation="vacuum"),
            performance_row(adsorbate="clean", solvation="implicit"),
        ],
    )
    assert query.preferred_solvation(path) == "implicit"
    assert query.preferred_solvation(path, "vacuum") == "vacuum"


def test_preferred_solvation_rejects_a_treatment_the_database_lacks(tmp_path):
    path = _write(
        tmp_path / "performance.db",
        "performance",
        [performance_row(adsorbate="clean", solvation="vacuum")],
    )
    with pytest.raises(query.DatabaseError, match="is not in the performance"):
        query.preferred_solvation(path, "implicit")


def test_missing_adsorbates_lists_what_orr_still_needs():
    assert query.missing_adsorbates({"clean": None, "OOH": None}, "orr") == ["O", "OH"]


def test_an_unknown_reaction_is_rejected():
    """v1 accepts only ORR (work plan section 6.1)."""
    with pytest.raises(query.DatabaseError, match="unknown reaction"):
        query.missing_adsorbates({}, "her")


@pytest.mark.parametrize(
    "spec,expected", [("N1s", ("N", "1s")), ("Pd3d", ("Pd", "3d")), ("1s", ("", "1s"))]
)
def test_split_core_level(spec, expected):
    assert query.split_core_level(spec) == expected


def test_split_core_level_rejects_a_spec_with_no_level():
    with pytest.raises(ValueError, match="has no level part"):
        query.split_core_level("N")


def test_summarise_reports_every_column_and_flags_unknown_keys(three_dbs):
    xps, _, _ = three_dbs
    text = query.summarise(xps, "xps_clusters")
    assert "site_id" in text and "bond_energy_ev" in text
    assert "NOT IN SCHEMA" not in text
    assert "Full" in text and "NoPerf" in text


# --------------------------------------------------------------------------
# link
# --------------------------------------------------------------------------


def test_resolve_joins_the_three_databases_on_site_id(three_dbs):
    xps, xanes, perf = three_dbs
    candidates, references = link.resolve_candidates(xps, xanes, perf, metal="Pd")
    by_id = {c.site_id: c for c in candidates}
    assert sorted(by_id) == ["Full", "NoPerf"]
    assert by_id["Full"].has_xanes
    assert sorted(by_id["Full"].performance) == ["OOH", "clean"]
    assert by_id["Full"].performance_ready("orr")
    assert "H2" in references


def test_environments_keep_their_type_and_cluster_structure(three_dbs):
    xps, xanes, perf = three_dbs
    candidates, _ = link.resolve_candidates(xps, xanes, perf)
    full = next(c for c in candidates if c.site_id == "Full")
    assert full.environments["5_n_1s"].env_type == "graphitic"
    assert full.environments["n_1s"].env_type == "pyridinic"
    assert full.environments["n_1s"].complete_sizes == [1, 2, 3]
    assert full.environments["n_1s"].natoms(1) == 4


def test_a_site_without_performance_is_warned_not_dropped(three_dbs):
    """Work plan rule 4.4.2: identified, flagged 'no performance data'."""
    xps, xanes, perf = three_dbs
    candidates, _ = link.resolve_candidates(xps, xanes, perf)
    noperf = next(c for c in candidates if c.site_id == "NoPerf")
    assert not noperf.performance_ready("orr")
    assert any("no performance data" in w for w in noperf.warnings)
    assert noperf.environments  # still identifiable


def test_an_absent_performance_database_warns_every_candidate(three_dbs):
    xps, xanes, _ = three_dbs
    candidates, references = link.resolve_candidates(xps, xanes, None)
    assert references.rows == {}
    assert all(
        any("no performance database" in w for w in c.warnings) for c in candidates
    )


def test_an_environment_with_too_few_cluster_sizes_is_warned_and_not_fitted(tmp_path):
    xps = _write(
        tmp_path / "xps_clusters.db",
        "xps_clusters",
        _triplet_rows("Thin", "n_1s", [1, 2]),
    )
    xanes = _write(
        tmp_path / "xanes_periodic.db",
        "xanes_periodic",
        [xanes_row(site_id="Thin")],
        data=[{"energy_ev": [0.0, 1.0], "mu": [0.1, 0.2]}],
    )
    candidates, _ = link.resolve_candidates(xps, xanes, None)
    thin = candidates[0]
    assert thin.extrapolatable_environments() == {}
    assert any("below the minimum" in w for w in thin.warnings)


def test_references_error_names_what_is_available(three_dbs):
    _, _, perf = three_dbs
    _, references = link.resolve_candidates(*three_dbs)
    with pytest.raises(query.DatabaseError, match="available: H2"):
        references["H2O"]
    assert references.missing(["H2", "H2O"]) == ["H2O"]


def test_a_site_carrying_two_metals_is_rejected(tmp_path):
    rows = _triplet_rows("Mixed", "n_1s", [1, 2, 3])
    rows[0]["metal"] = "Pt"
    xps = _write(tmp_path / "xps_clusters.db", "xps_clusters", rows)
    xanes = _write(
        tmp_path / "xanes_periodic.db",
        "xanes_periodic",
        [xanes_row(site_id="Mixed")],
        data=[{"energy_ev": [0.0], "mu": [0.1]}],
    )
    with pytest.raises(query.DatabaseError, match="more than one metal"):
        link.resolve_candidates(xps, xanes, None)


def test_duplicate_run_type_rows_are_rejected(tmp_path):
    """Two 'hole' rows for one cluster would make the binding energy ambiguous."""
    rows = _triplet_rows("Dup", "n_1s", [1, 2, 3])
    rows.append(xps_row(site_id="Dup", env_label="n_1s", cluster_index=1, calc_natoms=4))
    xps = _write(tmp_path / "xps_clusters.db", "xps_clusters", rows)
    xanes = _write(
        tmp_path / "xanes_periodic.db",
        "xanes_periodic",
        [xanes_row(site_id="Dup")],
        data=[{"energy_ev": [0.0], "mu": [0.1]}],
    )
    with pytest.raises(query.DatabaseError, match="duplicate hole rows"):
        link.resolve_candidates(xps, xanes, None)


def test_check_databases_reproduces_the_schema_report(three_dbs):
    report = link.check_databases(*three_dbs)
    assert report.ok
    assert sorted(report.sites) == ["Full", "NoPerf"]
    assert report.sites["Full"].performance_ready
    assert any("rule 4.4.2" in w for w in report.warnings)
