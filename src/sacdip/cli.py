"""Command-line interface for :mod:`sacdip`.

Three sub-commands::

    sacdip run      input.yaml     # run the full inverted-exploration pipeline
    sacdip validate input.yaml     # check an input file and its databases
    sacdip db       <action> ...   # inspect the ASE databases

All three are live: ``db`` since Phase 1, ``run`` and ``validate`` since
Phase 5.

Exit codes are the same for all three: ``0`` on success, ``1`` when the parser
has nothing to do, and ``2`` on anything the user can fix -- a missing file, an
input file that does not match its databases, a database that fails the
integrity rules.  A traceback is never the user interface: every error this
module knows about is printed as one ``sacdip: ...`` line on stderr.

"Every error this module knows about" is :class:`sacdip.errors.SacdipError`,
which every error the package raises deliberately inherits.  Catching the family
rather than a list of classes is deliberate: the list drifted once already, and
``sacdip run`` let the screen's "nothing passes" error out as a traceback on an
input file ``sacdip validate`` had just called valid.  Nothing wider is caught,
so a bug still arrives as a traceback, which is where a bug belongs.

``sacdip run`` refuses to run an input file that :func:`sacdip.input.validate`
reports errors for.  The alternative -- running anyway and hoping -- produces a
report whose assumptions block is a work of fiction.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Sequence

from . import __version__

#: The three database roles, repeated here so that building the parser does not
#: import the ASE-dependent db package (``sacdip --help`` must stay fast).
_DB_ROLE_NAMES = ("performance", "xanes_periodic", "xps_clusters")

#: Message for a sub-command the parser accepts and this release cannot serve.
#: Nothing reaches it on the built phases; it exists so that adding a parser
#: entry ahead of its implementation fails loudly instead of returning 0.
_NOT_YET = (
    "'{cmd}' is not implemented in sacdip {version} (build phase {phase} of the "
    "work plan). See https://github.com/rgleeson/sacdip for the release status."
)


class _Unimplemented(Exception):
    """Raised by a sub-command stub; converted to exit code 2 in :func:`main`."""


def _load_and_validate(path: str) -> tuple[Any, int]:
    """Return ``(input, exit_code)``; a non-zero code means nothing should run.

    Shared by ``run`` and ``validate`` so the two can never disagree about what
    a valid input file is.
    """
    from .errors import SacdipError
    from .input import load, validate

    try:
        parsed = load(path)
    except SacdipError as error:
        print("sacdip: " + str(error), file=sys.stderr)
        return None, 2

    try:
        report = validate(parsed)
    except SacdipError as error:
        print("sacdip: " + str(error), file=sys.stderr)
        return None, 2

    for note in report.notes:
        print("sacdip: note: " + note, file=sys.stderr)
    for error in report.errors:
        print("sacdip: error: " + error, file=sys.stderr)
    return parsed, (0 if report.ok else 2)


def _performance_summary(result) -> list[str]:
    """One line per identified site from step [F], then the ensemble.

    The distribution is the headline, so the ORR numbers go under it rather than
    over it -- but they do go on the terminal: a run that computed a limiting
    potential and mentioned it only inside a file invites the reader to trust
    the summary and never open the report.  Absent when the stage did not run;
    its reason is already in the report and in the warning count.
    """
    stage = result.performance
    if not stage.available or stage.result is None:
        return []
    lines = []
    for site_id, site in sorted(stage.result.sites.items()):
        if site.u_l_2e_v is None:
            continue
        if site.u_l_4e_v is None:
            lines.append(
                site_id + ": U_L(2e-) = " + format(site.u_l_2e_v, ".2f")
                + " V; the 4-electron path is incomplete"
            )
            continue
        lines.append(
            site_id + ": U_L(4e-) = " + format(site.u_l_4e_v, ".2f")
            + " V, U_L(2e-) = " + format(site.u_l_2e_v, ".2f")
            + " V, " + site.selectivity + "-selective"
        )
    ensemble = stage.result.ensemble
    if ensemble is not None and ensemble.descriptor_ev is not None:
        lines.append(
            "ensemble: dG(OOH*) = " + format(ensemble.descriptor_ev, ".2f")
            + " eV, " + ensemble.selectivity + "-selective"
        )
    return lines


def _cmd_run(args: argparse.Namespace) -> int:
    """``sacdip run input.yaml`` -- the whole pipeline, then the report."""
    from .errors import SacdipError
    from .io import report as report_module
    from .pipeline import run

    parsed, code = _load_and_validate(args.input)
    if code:
        if parsed is not None:
            print(
                "sacdip: refusing to run an input file with errors; fix them or "
                "run 'sacdip validate' for the full list",
                file=sys.stderr,
            )
        return code

    output_dir = args.output_dir or parsed.output.dir
    figures = parsed.output.figures and not args.no_figures

    try:
        result = run(parsed, sensitivity=not args.no_sensitivity)
    except SacdipError as error:
        print("sacdip: " + str(error), file=sys.stderr)
        return 2

    paths = report_module.write(result, output_dir, figures=figures)

    for site, percent in result.distribution.fractions.items():
        print(site + ": " + format(percent, ".1f") + " %")
    print(
        "fit R^2 = " + format(result.distribution.result.r_squared, ".4f")
        + " over " + str(len(result.screen.result.passing)) + " passing site(s)"
    )
    for line in _performance_summary(result):
        print(line)
    print("report:  " + str(paths.report_md))
    print("result:  " + str(paths.result_json))
    for path in paths.figures:
        print("figure:  " + str(path))
    if result.warnings:
        print(
            str(len(result.warnings)) + " warning(s) and "
            + str(len(result.disclosures)) + " disclosure(s) are in the report",
            file=sys.stderr,
        )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    """``sacdip validate input.yaml`` -- check the file against its data."""
    parsed, code = _load_and_validate(args.input)
    if code == 0:
        print(str(args.input) + ": valid")
    return code


def _cmd_db(args: argparse.Namespace) -> int:
    """Dispatch ``sacdip db check|info|sites`` (work plan Phase 1)."""
    from .db import query
    from .errors import SacdipError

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
    except SacdipError as exc:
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
    p_run.add_argument(
        "--no-sensitivity",
        action="store_true",
        help=(
            "skip the PDF section 3.1 sensitivity sweep; the report can then "
            "give no range for the distribution"
        ),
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
    cannot catch, 2 on a sub-command that is not implemented yet or on any
    :class:`~sacdip.errors.SacdipError` a sub-command did not handle itself.

    The sub-commands catch that family where they can say something useful about
    it.  The backstop here is what makes the module docstring's promise true
    regardless: a sub-command added in a later phase cannot reintroduce the
    traceback by forgetting to catch, which is how ``run`` broke in Phase 5.
    """
    from .errors import SacdipError

    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "command", None) is None:
        parser.print_help()
        return 1

    try:
        return int(args.func(args) or 0)
    except (_Unimplemented, SacdipError) as exc:
        print(f"sacdip: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
