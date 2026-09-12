"""Command-line interface for :mod:`sacdip`.

Three sub-commands::

    sacdip run      input.yaml     # run the full inverted-exploration pipeline
    sacdip validate input.yaml     # check an input file and its databases
    sacdip db       <action> ...   # inspect the ASE databases

``sacdip db`` is live as of Phase 1; ``run`` and ``validate`` are wired to the
pipeline in Phase 5 and until then exit with code 2 and an explanatory message.
``sacdip --help`` and ``sacdip --version`` are fully functional.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import __version__

#: The three database roles, repeated here so that building the parser does not
#: import the ASE-dependent db package (``sacdip --help`` must stay fast).
_DB_ROLE_NAMES = ("performance", "xanes_periodic", "xps_clusters")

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
    """Dispatch ``sacdip db check|info|sites`` (work plan Phase 1)."""
    from .db import query, schema

    try:
        if args.db_action == "check":
            return _db_check(args.databases)
        if args.db_action == "info":
            role = args.role or guess_role(args.database)
            print(query.summarise(args.database, role))
            return 0
        if args.db_action == "sites":
            for site in query.site_ids(args.database, metal=args.metal):
                print(site)
            return 0
    except (query.DatabaseError, schema.SchemaError) as exc:
        print(f"sacdip: {exc}", file=sys.stderr)
        return 2
    raise _Unimplemented(
        _NOT_YET.format(cmd=f"sacdip db {args.db_action}", version=__version__, phase=1)
    )


def _db_check(paths: Sequence[str]) -> int:
    """Print the cross-database integrity table; return 1 on a hard violation."""
    from .db import link, query, schema

    roles: dict[str, str] = {}
    for path in paths:
        role = guess_role(path)
        if role in roles:
            print(
                f"sacdip: two databases classified as {role}: {roles[role]} and {path}",
                file=sys.stderr,
            )
            return 2
        roles[role] = path
    missing = sorted(set(schema.DB_ROLES) - set(roles))
    if missing:
        print(
            "sacdip: db check needs all three databases; missing "
            + ", ".join(missing),
            file=sys.stderr,
        )
        return 2
    report = link.check_databases(
        roles["xps_clusters"], roles["xanes_periodic"], roles["performance"]
    )
    print(schema.format_report(report))
    return 0 if report.ok else 1


def guess_role(path: str) -> str:
    """Return a database's role from its file name, falling back to its rows.

    Public because ``scripts/build_dbs.py`` uses it too: the build-time tool and
    the runtime must not drift apart on what counts as which database.

    Raises
    ------
    db.query.DatabaseError
        If the database is empty and unnamed, or its rows match no schema.
    """
    from pathlib import Path

    from .db import query, schema

    name = Path(path).name
    for role, filename in schema.DB_ROLES.items():
        if name == filename:
            return role
    rows = query.read_rows(path, with_data=False)
    if not rows:
        raise query.DatabaseError(
            f"{path} is empty and is not named after one of the three roles "
            f"({', '.join(schema.DB_ROLES.values())}); pass --role"
        )
    keys = set(rows[0].kvp)
    if "run_type" in keys:
        return "xps_clusters"
    if "absorber_element" in keys:
        return "xanes_periodic"
    if "adsorbate" in keys:
        return "performance"
    raise query.DatabaseError(
        f"cannot classify {path}: its rows match none of the three schemas"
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
    p_db_info.add_argument(
        "--role",
        default=None,
        choices=sorted(_DB_ROLE_NAMES),
        help="database role; inferred from the file name or its rows if omitted",
    )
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
