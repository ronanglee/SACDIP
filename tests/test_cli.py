"""The command-line interface exists and behaves predictably.

Phase 0 covered the parser and the stubs; Phase 1 added ``sacdip db``, which is
exercised in the middle against the shipped Pd databases; Phase 5 wired ``run``
and ``validate`` to the pipeline, which is exercised at the bottom.

The end-to-end science is asserted in ``test_pipeline_pdnc.py``.  What is
checked here is the *interface*: exit codes, what lands on stdout and stderr,
and that a bad input file is refused before anything is computed.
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


@pytest.mark.parametrize("command", ["run", "validate"])
def test_a_missing_input_file_is_reported_not_traced(command, capsys, tmp_path):
    """A traceback is never the user interface.

    ``run`` and ``validate`` left the "not implemented" list in Phase 5; what
    replaces that test is the promise the stub was keeping -- these exit 2 with
    one readable line rather than raising.
    """
    assert main([command, str(tmp_path / "nowhere.yaml")]) == 2
    err = capsys.readouterr().err
    assert "input file not found" in err
    assert "Traceback" not in err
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


#: The shipped example directory, which since Phase 5 also holds the three
#: databases: ``sacdip run examples/pdnc/input.yaml`` must need nothing outside
#: ``examples/``.
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "pdnc"


def _pd_dbs():
    """Paths to the three shipped databases, in check order."""
    return [
        str(EXAMPLE / "xps_clusters.db"),
        str(EXAMPLE / "xanes_periodic.db"),
        str(EXAMPLE / "performance.db"),
    ]


def test_db_check_passes_on_the_shipped_databases(capsys):
    """Work plan Phase 1 gate: ``check`` exits 0 on the nine Pd sites."""
    assert main(["db", "check"] + _pd_dbs()) == 0
    out = capsys.readouterr().out
    assert "0 violation(s)" in out
    assert "9 site(s)" in out


def test_db_check_reports_the_known_soft_gaps(capsys):
    """The one remaining gap must be visible rather than silently tolerated.

    Rule 4.4.2 -- every XANES site needs at least ``clean`` + ``OOH`` -- used to
    fire for all nine sites and no longer fires at all: the ORR adsorbate rows
    closed it on 2026-09-15.  Asserting its *absence* is the point, so that a
    later database that loses those rows fails here rather than quietly
    reporting less.
    """
    main(["db", "check"] + _pd_dbs())
    out = capsys.readouterr().out
    assert "rule 4.4.3" in out and "PdN4C8" in out
    assert "rule 4.4.2" not in out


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


# --------------------------------------------------------------------------
# `sacdip run` and `sacdip validate` (Phase 5)
# --------------------------------------------------------------------------
def test_validate_accepts_the_shipped_example(capsys):
    assert main(["validate", str(EXAMPLE / "input.yaml")]) == 0
    assert "valid" in capsys.readouterr().out


def test_validate_reports_every_error_at_once(capsys, tmp_path):
    """One run of the validator, not one error per run.

    A user fixing an input file by trial and error, one message at a time, is a
    user who will give up; the report carries every error it found.
    """
    import yaml

    document = yaml.safe_load((EXAMPLE / "input.yaml").read_text())
    document["xps"]["file"] = "no_such_spectrum.csv"
    document["xanes"]["file"] = "no_such_xanes.csv"
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))

    assert main(["validate", str(path)]) == 2
    err = capsys.readouterr().err
    assert "no_such_spectrum.csv" in err
    assert "no_such_xanes.csv" in err


def test_run_refuses_an_input_file_with_errors(capsys, tmp_path):
    """Running anyway would produce a report whose assumptions are fiction."""
    import yaml

    document = yaml.safe_load((EXAMPLE / "input.yaml").read_text())
    document["xps"]["file"] = "no_such_spectrum.csv"
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))

    assert main(["run", str(path), "-o", str(tmp_path / "out")]) == 2
    assert "refusing to run" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_an_unknown_key_is_refused_by_name(capsys, tmp_path):
    """A typo in a key with no default must not read as "absent"."""
    import yaml

    document = yaml.safe_load((EXAMPLE / "input.yaml").read_text())
    document["sample"]["synthesis_temperature"] = document["sample"].pop(
        "synthesis_temperature_c"
    )
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))

    assert main(["validate", str(path)]) == 2
    err = capsys.readouterr().err
    assert "unknown key" in err
    assert "synthesis_temperature" in err


def test_run_writes_the_report_and_prints_the_distribution(capsys, tmp_path):
    out = tmp_path / "results"
    assert main(["run", str(EXAMPLE / "input.yaml"), "-o", str(out), "--no-figures"]) == 0
    printed = capsys.readouterr().out
    assert "PdN4C10" in printed
    assert "fit R^2" in printed
    assert (out / "result.json").exists()
    assert (out / "report.md").exists()
    assert not (out / "figures").exists()


def test_no_sensitivity_is_faster_and_says_so(capsys, tmp_path):
    """Skipping the sweep must leave the report unable to quote a range."""
    import json

    out = tmp_path / "results"
    assert (
        main(
            [
                "run",
                str(EXAMPLE / "input.yaml"),
                "-o",
                str(out),
                "--no-figures",
                "--no-sensitivity",
            ]
        )
        == 0
    )
    document = json.loads((out / "result.json").read_text())
    assert "sensitivity" not in document["distribution"]
    assert "--" in (out / "report.md").read_text()


#: Everything ``examples/pdnc/input.yaml`` names by a relative path.  Paths
#: resolve against the input file, so a test that edits the document has to copy
#: the data beside its copy or the run fails for the wrong reason.
_EXAMPLE_DATA = (
    "wang_et_al_xps_pyridinic_background_corrected.csv",
    "wang_exp_vals.csv",
    "xps_clusters.db",
    "xanes_periodic.db",
    "performance.db",
)


def _example_copy(tmp_path: Path, edit) -> Path:
    """Write ``examples/pdnc/input.yaml`` into ``tmp_path`` with ``edit`` applied."""
    import yaml

    document = yaml.safe_load((EXAMPLE / "input.yaml").read_text())
    edit(document)
    for name in _EXAMPLE_DATA:
        (tmp_path / name).write_bytes((EXAMPLE / name).read_bytes())
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def test_run_exits_two_when_the_overrides_empty_the_passing_set(capsys, tmp_path):
    """A file ``validate`` calls valid must never make ``run`` print a traceback.

    Excluding both passing sites is legal input -- ``input.validate`` has nothing
    to object to, because both names are real candidates -- and it is something
    the user can fix, so the module docstring's contract says exit 2 and one
    ``sacdip: ...`` line.  Phase 5 shipped a traceback and exit 1 instead:
    ``_cmd_run`` caught ``PipelineError`` alone and ``ScreenError`` is not one.
    The catch is now ``SacdipError``, which every deliberate error inherits.
    """
    path = _example_copy(
        tmp_path,
        lambda doc: doc["screening"]["sites"].__setitem__(
            "exclude", ["PdN4C10", "PdN4C10+1N"]
        ),
    )

    assert main(["validate", str(path)]) == 0
    capsys.readouterr()

    assert main(["run", str(path), "-o", str(tmp_path / "out"), "--no-figures"]) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "nothing passes the screen" in err
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# Malformed artefacts reach the user as a message, not a traceback
# ---------------------------------------------------------------------------
def _corrupt_db(tmp_path: Path) -> Path:
    """An input directory whose xps_clusters.db is a truncated copy."""
    path = _example_copy(tmp_path, lambda doc: None)
    good = (tmp_path / "xps_clusters.db").read_bytes()
    (tmp_path / "xps_clusters.db").write_bytes(good[: len(good) // 3])
    return path


def _directory_as_input(tmp_path: Path) -> Path:
    """A directory where the input file should be."""
    (tmp_path / "somewhere").mkdir()
    return tmp_path / "somewhere"


def _not_utf8(tmp_path: Path) -> Path:
    """An input file that is not valid UTF-8."""
    path = tmp_path / "input.yaml"
    path.write_bytes(b"sample:\n  name: caf\xe9\n")
    return path


@pytest.mark.parametrize(
    "make, marker",
    [
        (_corrupt_db, "xps_clusters.db"),
        (_directory_as_input, "directory"),
        (_not_utf8, "UTF-8"),
    ],
    ids=["corrupt-database", "directory-as-input", "not-utf8"],
)
def test_a_malformed_artefact_is_a_message_not_a_traceback(
    capsys, tmp_path, make, marker
):
    """``cli.py`` promises exit 2 and one line for anything a user can fix.

    These three arrive from outside the package -- ``sqlite3.DatabaseError``
    from a corrupt ``.db``, ``IsADirectoryError``, ``UnicodeDecodeError`` -- so
    ``test_hygiene.test_every_error_is_a_sacdip_error`` cannot see them: it
    checks the classes ``sacdip`` defines, and these are not among them.  They
    are wrapped at the two places they enter (``db.query.connect`` /
    ``iter_rows`` and ``input.load``) and checked here from the outside, by exit
    code, which is the only view that proves the promise.

    A corrupt shipped database is the likeliest way a new user meets this
    package -- a partial copy, an interrupted download, an unresolved git-lfs
    pointer -- so it must not answer with a stack trace.
    """
    path = make(tmp_path)

    assert main(["validate", str(path)]) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert marker in err
    assert "sacdip: " in err


def test_run_prints_the_limiting_potentials_and_the_ensemble(capsys, tmp_path):
    """Step [F]'s headline numbers reach the terminal, not only the report.

    A run that computed a limiting potential and mentioned it nowhere but inside
    a file invites the reader to trust the summary and never open the report.
    """
    main(["run", str(EXAMPLE / "input.yaml"), "-o", str(tmp_path), "--no-figures",
          "--no-sensitivity"])
    out = capsys.readouterr().out
    assert "U_L(4e-)" in out and "U_L(2e-)" in out
    assert "2e-selective" in out
    assert "ensemble: dG(OOH*)" in out
