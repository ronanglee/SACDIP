"""Phase 0: the command-line interface exists and behaves predictably."""

from __future__ import annotations

import subprocess
import sys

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
        ["db", "check", "a.db"],
        ["db", "info", "a.db"],
        ["db", "sites", "a.db"],
    ],
)
def test_stubs_exit_two_with_a_message(argv, capsys):
    """Until the phase that implements them, sub-commands must fail cleanly."""
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "not implemented" in err
    assert "build phase" in err
    # The message must not point at the work plan, which is not in the wheel.
    assert "workplan" not in err.lower()
    assert "SACDIP_inverted_exploration_workplan" not in err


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
