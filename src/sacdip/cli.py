"""Command-line interface for :mod:`sacdip`.

Three sub-commands::

    sacdip run      input.yaml     # run the full inverted-exploration pipeline
    sacdip validate input.yaml     # check an input file and its databases
    sacdip db       <action> ...   # inspect the ASE databases

Phase 0 ships the argument parser only; the sub-commands are wired to the
pipeline in later phases and currently exit with code 2 and an explanatory
message.  ``sacdip --help`` and ``sacdip --version`` are fully functional.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__

#: The work plan is not shipped in the wheel, so point users at the project page.
_NOT_YET = (
    "'{cmd}' is not implemented in sacdip {version} (build phase {phase} of the "
    "work plan). See https://github.com/rgleeson/sacdip for the release status."
)


class _Unimplemented(Exception):
    """Raised by a sub-command stub; converted to exit code 2 in :func:`main`."""


def _cmd_run(args: argparse.Namespace) -> int:
    raise _Unimplemented(_NOT_YET.format(cmd="sacdip run", version=__version__, phase=5))


def _cmd_validate(args: argparse.Namespace) -> int:
    raise _Unimplemented(
        _NOT_YET.format(cmd="sacdip validate", version=__version__, phase=5)
    )


def _cmd_db(args: argparse.Namespace) -> int:
    raise _Unimplemented(
        _NOT_YET.format(cmd=f"sacdip db {args.db_action}", version=__version__, phase=1)
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the top-level argument parser.

    Kept separate from :func:`main` so that tests can introspect the interface
    without executing anything.
    """
    parser = argparse.ArgumentParser(
        prog="sacdip",
        description=(
            "Identify single-atom-catalyst active-site distributions from XPS and "
            "XANES spectra and report their ORR performance (inverted exploration)."
        ),
        epilog="Method: Gleeson et al., ChemSusChem 2026, 19:e71026 (DOI 10.1002/cssc.71026).",
    )
    parser.add_argument(
        "--version", action="version", version=f"sacdip {__version__}"
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p_run = sub.add_parser(
        "run", help="run the inverted-exploration pipeline defined by an input file"
    )
    p_run.add_argument("input", help="path to the YAML input file")
    p_run.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="override output.dir from the input file",
    )
    p_run.add_argument(
        "--no-figures", action="store_true", help="override output.figures: false"
    )
    p_run.set_defaults(func=_cmd_run)

    p_val = sub.add_parser(
        "validate", help="validate an input file, its spectra and its databases"
    )
    p_val.add_argument("input", help="path to the YAML input file")
    p_val.set_defaults(func=_cmd_validate)

    p_db = sub.add_parser("db", help="inspect the ASE databases")
    db_sub = p_db.add_subparsers(dest="db_action", metavar="<action>", required=True)

    p_db_check = db_sub.add_parser(
        "check", help="cross-database integrity report (work plan section 4.4)"
    )
    p_db_check.add_argument("databases", nargs="+", help="paths to the ASE .db files")
    p_db_check.set_defaults(func=_cmd_db)

    p_db_info = db_sub.add_parser(
        "info", help="summarise the contents of one ASE database"
    )
    p_db_info.add_argument("database", help="path to an ASE .db file")
    p_db_info.set_defaults(func=_cmd_db)

    p_db_sites = db_sub.add_parser(
        "sites", help="list the site_id values available for a metal / reaction"
    )
    p_db_sites.add_argument("database", help="path to an ASE .db file")
    p_db_sites.add_argument("--metal", default=None, help="filter by metal symbol")
    p_db_sites.set_defaults(func=_cmd_db)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``sacdip`` console script.

    Returns the process exit code: 0 on success, 1 on a usage error the parser
    cannot catch, 2 on a sub-command that is not implemented yet.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "command", None) is None:
        parser.print_help()
        return 1

    try:
        return int(args.func(args) or 0)
    except _Unimplemented as exc:
        print(f"sacdip: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
