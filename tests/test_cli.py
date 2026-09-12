"""The command-line interface exists and behaves predictably.

Phase 0 covered the parser and the stubs; Phase 1 added ``sacdip db``, which
is exercised at the bottom against the shipped Pd databases.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import sacdip
from sacdip.cli import build_parser, main


def test_version_string_is_pep440():
    import re

    assert re.match(r"^\d+\.\d+\.\d+(\.dev\d+|rc\d+|)$", sacdip.__version__), (
        sacdip.__version__
    )


def test_help_runs_and_lists_every_subcommand(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for command in ("run", "validate", "db"):
        assert command in out


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert sacdip.__version__ in capsys.readouterr().out


def test_no_arguments_prints_help_and_fails(capsys):
    assert main([]) == 1
    assert "usage: sacdip" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "input.yaml"],
        ["validate", "input.yaml"],
    ],
)
def test_stubs_exit_two_with_a_message(argv, capsys):
    """Until the phase that implements them, sub-commands must fail cleanly.

    ``db`` left this list in Phase 1; ``run`` and ``validate`` are wired to the
    pipeline in Phase 5.
    """
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "not implemented" in err
    assert "build phase" in err
    # The message must not point at the work plan, which is not in the wheel.
    assert "workplan" not in err.lower()
    assert "SACDIP_inverted_exploration_workplan" not in err


@pytest.mark.parametrize(
    "argv",
    [
        ["db", "check", "missing.db", "b.db", "c.db"],
        ["db", "info", "missing.db"],
        ["db", "sites", "missing.db"],
    ],
)
def test_db_reports_a_missing_database_rather_than_creating_one(argv, capsys, tmp_path):
    """``ase.db`` would create an empty file, turning a typo into empty output."""
    argv = [argv[0], argv[1]] + [str(tmp_path / name) for name in argv[2:]]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "database not found" in err
    assert "not implemented" not in err


def test_db_check_needs_all_three_databases(capsys, tmp_path):
    from sacdip.db import schema

    path = tmp_path / schema.DB_ROLES["performance"]
    path.touch()
    assert main(["db", "check", str(path)]) == 2
    assert "needs all three databases" in capsys.readouterr().err


def test_db_info_accepts_an_explicit_role():
    """``--role`` is how a database with a non-conventional name is described."""
    parser = build_parser()
    args = parser.parse_args(["db", "info", "x.db", "--role", "performance"])
    assert args.role == "performance"


def test_parser_rejects_unknown_subcommand():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["explore"])


def test_console_script_entry_point_is_importable():
    """The `sacdip` console script target must resolve without side effects."""
    from importlib import import_module

    assert callable(getattr(import_module("sacdip.cli"), "main"))


def test_module_invocation_help():
    """`python -m sacdip.cli --help` works in the installed environment."""
    proc = subprocess.run(
        [sys.executable, "-m", "sacdip.cli", "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "inverted exploration" in proc.stdout.lower()


# --------------------------------------------------------------------------
# `sacdip db` against the shipped Pd databases (Phase 1)
# --------------------------------------------------------------------------


def _pd_dbs():
    """Paths to the three shipped databases, in check order."""
    data = Path(__file__).resolve().parent / "data"
    return [
        str(data / "xps_clusters.db"),
        str(data / "xanes_periodic.db"),
        str(data / "performance.db"),
    ]


def test_db_check_passes_on_the_shipped_databases(capsys):
    """Work plan Phase 1 gate: ``check`` exits 0 on the nine Pd sites."""
    assert main(["db", "check"] + _pd_dbs()) == 0
    out = capsys.readouterr().out
    assert "0 violation(s)" in out
    assert "9 site(s)" in out


def test_db_check_reports_the_known_soft_gaps(capsys):
    """Two real gaps must be visible rather than silently tolerated."""
    main(["db", "check"] + _pd_dbs())
    out = capsys.readouterr().out
    assert "rule 4.4.3" in out and "PdN4C8" in out
    assert "rule 4.4.2" in out


def test_db_sites_lists_the_nine_sites(capsys):
    assert main(["db", "sites", _pd_dbs()[1], "--metal", "Pd"]) == 0
    listed = capsys.readouterr().out.split()
    assert len(listed) == 9
    assert "PdN4C10" in listed and "Pd4N3C10" in listed


def test_db_info_describes_every_column(capsys):
    assert main(["db", "info", _pd_dbs()[2]]) == 0
    out = capsys.readouterr().out
    assert "role performance" in out
    assert "NOT IN SCHEMA" not in out
    assert "energy_ev" in out and "solvation" in out
