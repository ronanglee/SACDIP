"""Read access to the three ``sacdip`` ASE databases.

Everything the pipeline knows about a candidate site arrives through this module.
Rows come back as plain dataclasses holding the key-value pairs, the ``data``
dict and, on request, the :class:`ase.Atoms` object, so that no downstream module
has to know that ASE is the storage layer.

Selection is always by key-value pair (metal, core level, adsorbate, ...), never
by geometry; the ``site_id`` string is the only link between the databases
(work plan section 4).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from ..errors import SacdipError
from . import schema

#: Reaction name -> the adsorbate states its free-energy diagram needs.
#: Only ``orr`` is accepted in v1 (work plan section 6.1).
REACTION_ADSORBATES: dict[str, tuple[str, ...]] = {
    "orr": ("clean", "OOH", "O", "OH"),
}

#: Reaction name -> the adsorbate states without which nothing can be reported.
REACTION_REQUIRED: dict[str, tuple[str, ...]] = {
    "orr": ("clean", "OOH"),
}

#: Reaction name -> the gas reference rows its free-energy diagram needs from
#: the ``_ref`` site of ``performance.db``.  The computational hydrogen
#: electrode references every ORR intermediate to H2 and H2O (work plan section
#: 7, Phase 6), so a missing reference row blocks the step just as surely as a
#: missing adsorbate does -- and is easy to overlook, because it is absent once
#: for the whole database rather than once per site.
REACTION_REFERENCES: dict[str, tuple[str, ...]] = {
    "orr": ("H2", "H2O"),
}


class DatabaseError(SacdipError, RuntimeError):
    """A database is missing, unreadable, or does not hold what was asked for."""


@dataclass(frozen=True)
class Row:
    """One database row, decoupled from ASE.

    Attributes
    ----------
    id:
        The ASE row id, for error messages that must point at a specific row.
    kvp:
        The key-value pairs of the row.
    data:
        The ASE ``data`` dict (spectra, vibrational energies).
    natoms:
        ``len(atoms)`` of the stored structure.
    atoms:
        The structure itself, or ``None`` when the row was read without it.
    """

    id: int
    kvp: Mapping[str, Any]
    data: Mapping[str, Any] = field(default_factory=dict)
    natoms: int = 0
    atoms: Any = None

    def __getitem__(self, key: str) -> Any:
        """Return a key-value pair, raising :class:`KeyError` if absent."""
        return self.kvp[key]

    def get(self, key: str, default: Any = None) -> Any:
        """Return a key-value pair, or ``default`` if absent."""
        return self.kvp.get(key, default)

    @property
    def site_id(self) -> str:
        """The canonical site key of this row."""
        return str(self.kvp["site_id"])


#: Exceptions a malformed database file raises from inside ASE or sqlite3.
#: Wrapped as :class:`DatabaseError` because a corrupt or truncated ``.db`` is
#: something the user can fix -- a partial copy, an interrupted download, a
#: git-lfs pointer left unresolved -- and ``cli.py`` promises those arrive as
#: one ``sacdip: ...`` line rather than a traceback.  This class of failure is
#: invisible to ``test_every_error_is_a_sacdip_error``, which can only see the
#: classes the package itself defines.
#:
#: Deliberately only ``sqlite3.DatabaseError`` -- the base of every "this is not
#: a usable database" error, ``OperationalError`` included.  A truncated file
#: gives "database disk image is malformed" and a non-database gives "file is
#: not a database", both from this class.  Widening it to ``ValueError`` or
#: ``KeyError`` would swallow genuine bugs in ASE or in the selection string and
#: report them as a corrupt file, which is the opposite of useful.
_UNREADABLE = sqlite3.DatabaseError


def connect(path: str | Path):
    """Open an ASE database for reading.

    Raises
    ------
    DatabaseError
        If the file does not exist, is a directory, or is not a readable ASE
        database.  ASE would otherwise create an empty database silently, which
        turns a typo into an empty result set.
    """
    from ase.db import connect as ase_connect

    p = Path(path)
    if not p.exists():
        raise DatabaseError("database not found: " + str(p))
    if p.is_dir():
        raise DatabaseError("database path is a directory, not a file: " + str(p))
    try:
        return ase_connect(str(p), use_lock_file=False)
    except _UNREADABLE as error:
        raise DatabaseError(
            str(p) + " is not a readable ASE database (" + str(error) + ")"
        ) from error


def iter_rows(
    path: str | Path,
    *,
    with_atoms: bool = False,
    with_data: bool = True,
    **selection: Any,
) -> Iterator[Row]:
    """Yield :class:`Row` objects from the database at ``path``.

    Parameters
    ----------
    path:
        Path to an ASE ``.db`` file.
    with_atoms:
        Attach the :class:`ase.Atoms` object to each row.  Off by default
        because the pipeline needs geometries only for reporting.
    with_data:
        Attach the ASE ``data`` dict.  On by default because the XANES spectra
        and the vibrational energies live there.
    **selection:
        Key-value pairs the row must match, passed to ``ase.db`` as a selection.
        ``None`` values are dropped so that callers can forward optional filters.
    """
    db = connect(path)
    clauses = {k: v for k, v in selection.items() if v is not None}
    query = ",".join(str(k) + "=" + str(v) for k, v in clauses.items())
    # ASE opens lazily, so a corrupt file raises here rather than in connect().
    try:
        ase_rows = list(db.select(query or None))
    except _UNREADABLE as error:
        raise DatabaseError(
            str(Path(path)) + " could not be read (" + str(error) + ")"
        ) from error
    for ase_row in ase_rows:
        yield _to_row(ase_row, with_atoms=with_atoms, with_data=with_data)


def _to_row(ase_row: Any, *, with_atoms: bool, with_data: bool) -> Row:
    """Convert an ``ase.db`` row into a storage-agnostic :class:`Row`."""
    data: Mapping[str, Any] = {}
    if with_data:
        raw = getattr(ase_row, "data", None)
        # ASE returns an AtomsRow.data proxy; dict() materialises the arrays.
        data = dict(raw) if raw else {}
    return Row(
        id=int(ase_row.id),
        kvp=dict(ase_row.key_value_pairs),
        data=data,
        natoms=int(ase_row.natoms),
        atoms=ase_row.toatoms() if with_atoms else None,
    )


def read_rows(path: str | Path, **kwargs: Any) -> list[Row]:
    """Return :func:`iter_rows` as a list."""
    return list(iter_rows(path, **kwargs))


def site_ids(path: str | Path, **selection: Any) -> list[str]:
    """Return the sorted distinct ``site_id`` values in a database.

    The reference key ``_ref`` is excluded; it labels rows that are not sites.
    """
    found = {
        r.site_id
        for r in iter_rows(path, with_data=False, **selection)
        if r.site_id != schema.REFERENCE_SITE_ID
    }
    return sorted(found)


def core_levels(path: str | Path, **selection: Any) -> list[str]:
    """Return the sorted distinct ``core_level`` values in ``xps_clusters.db``."""
    return sorted(
        {str(r["core_level"]) for r in iter_rows(path, with_data=False, **selection)}
    )


def select_xps_candidates(
    path: str | Path,
    *,
    metal: str | None = None,
    core_level: str | None = None,
    only: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    **extra: Any,
) -> dict[str, dict[str, list[Row]]]:
    """Group ``xps_clusters.db`` rows by ``site_id`` then ``env_label``.

    Parameters
    ----------
    path:
        Path to ``xps_clusters.db``.
    metal:
        Restrict to one metal, e.g. ``Pd``.
    core_level:
        Restrict to one core level, e.g. ``1s``.  The input file names it as
        ``N1s``; :func:`split_core_level` turns that into element + level.
    only:
        If non-empty, read only these ``site_id`` values.
    exclude:
        Drop these ``site_id`` values.  Applied after ``only``.
    **extra:
        Further kvp filters, e.g. from ``databases.candidate_filter``.

    Returns
    -------
    dict
        ``{site_id: {env_label: [Row, ...]}}``, environments sorted by label and
        rows sorted by ``(cluster_index, run_type)``.

    Notes
    -----
    ``only`` and ``exclude`` are row filters on the database: they decide which
    rows are read.  They are **not** the input file's ``screening.sites``
    keys -- ``include`` there is an *additive* override on the passing set,
    handled by :func:`sacdip.xanes.screen.screen` under the name ``force_pass``.
    Wiring the YAML key into ``only`` would turn the published three-site
    sensitivity case into a one-site run (work plan section 6.2).
    """
    if "include" in extra:
        raise DatabaseError(
            "select_xps_candidates has no 'include' argument; it was renamed to"
            " 'only' so that it cannot be confused with the input file's"
            " screening.sites.include, which is an additive override on the"
            " passing set (sacdip.xanes.screen.screen's force_pass). Passing it"
            " here would otherwise be read as a key-value-pair filter and match"
            " nothing."
        )

    keep = set(only) if only else None
    drop = set(exclude) if exclude else set()

    grouped: dict[str, dict[str, list[Row]]] = {}
    for row in iter_rows(
        path, with_data=False, metal=metal, core_level=core_level, **extra
    ):
        site = row.site_id
        if keep is not None and site not in keep:
            continue
        if site in drop:
            continue
        grouped.setdefault(site, {}).setdefault(str(row["env_label"]), []).append(row)

    for envs in grouped.values():
        for rows in envs.values():
            rows.sort(key=lambda r: (int(r["cluster_index"]), str(r["run_type"])))
    return {site: dict(sorted(envs.items())) for site, envs in sorted(grouped.items())}


def select_xanes(
    path: str | Path,
    *,
    metal: str | None = None,
    absorber_element: str | None = None,
    edge: str | None = None,
    **extra: Any,
) -> dict[str, Row]:
    """Return ``{site_id: Row}`` from ``xanes_periodic.db``, spectra attached.

    Raises
    ------
    DatabaseError
        If a ``site_id`` appears more than once for the same absorber and edge,
        which would make the screening result depend on row order.
    """
    out: dict[str, Row] = {}
    for row in iter_rows(
        path,
        with_data=True,
        metal=metal,
        absorber_element=absorber_element,
        edge=edge,
        **extra,
    ):
        site = row.site_id
        if site in out:
            raise DatabaseError(
                "xanes_periodic.db holds two rows for site_id " + repr(site)
                + " with the same absorber and edge (ids "
                + str(out[site].id) + " and " + str(row.id) + ")"
            )
        for key in schema.XANES_DATA_KEYS:
            if key not in row.data:
                raise DatabaseError(
                    "xanes_periodic.db row " + str(row.id) + " (" + site
                    + ") has no data[" + repr(key) + "]"
                )
        out[site] = row
    return out


def select_performance(
    path: str | Path,
    *,
    site_id: str | None = None,
    solvation: str | None = None,
    **extra: Any,
) -> dict[str, dict[str, Row]]:
    """Return ``{site_id: {adsorbate: Row}}`` from ``performance.db``.

    Reference rows keep their ``_ref`` key, so ``result["_ref"]["H2"]`` is the
    hydrogen reference.

    Raises
    ------
    DatabaseError
        If the same (``site_id``, ``adsorbate``, ``solvation``) occurs twice.
    """
    out: dict[str, dict[str, Row]] = {}
    for row in iter_rows(
        path, with_data=True, site_id=site_id, solvation=solvation, **extra
    ):
        site = row.site_id
        adsorbate = str(row["adsorbate"])
        bucket = out.setdefault(site, {})
        if adsorbate in bucket:
            raise DatabaseError(
                "performance.db holds two rows for (" + site + ", " + adsorbate
                + "): row " + str(bucket[adsorbate].id) + " with solvation "
                + repr(str(bucket[adsorbate]["solvation"])) + " and row "
                + str(row.id) + " with solvation " + repr(str(row["solvation"]))
                + ". Pass solvation= to disambiguate, or use "
                "select_performance_by_solvation()."
            )
        bucket[adsorbate] = row
    return out


def select_performance_by_solvation(
    path: str | Path, *, with_atoms: bool = False, **extra: Any
) -> dict[str, dict[str, dict[str, Row]]]:
    """Return ``{site_id: {solvation: {adsorbate: Row}}}`` from ``performance.db``.

    Most sites carry the same adsorbate state under more than one solvation
    treatment, so ``adsorbate`` alone is not a key.  This is the shape
    :func:`~sacdip.db.link.resolve_candidates` needs in order to prefer one
    treatment and fall back per site where it is missing.

    ``with_atoms`` attaches the structures.  The performance stage needs them:
    ideal-gas thermochemistry of a gas reference is built on the molecule's
    moments of inertia and mass, which exist nowhere but in the stored geometry.

    Raises
    ------
    DatabaseError
        If the same (``site_id``, ``solvation``, ``adsorbate``) occurs twice.
    """
    out: dict[str, dict[str, dict[str, Row]]] = {}
    for row in iter_rows(path, with_data=True, with_atoms=with_atoms, **extra):
        site = row.site_id
        solvation = str(row["solvation"])
        adsorbate = str(row["adsorbate"])
        bucket = out.setdefault(site, {}).setdefault(solvation, {})
        if adsorbate in bucket:
            raise DatabaseError(
                "performance.db holds two rows for (" + site + ", " + solvation
                + ", " + adsorbate + "); rows "
                + str(bucket[adsorbate].id) + " and " + str(row.id)
            )
        bucket[adsorbate] = row
    return out


def preferred_solvation(path: str | Path, requested: str | None = None) -> str:
    """Return the solvation treatment to use.

    ``requested`` wins if present in the database.  Otherwise ``implicit`` is
    preferred over ``vacuum`` (work plan Phase 6), and the choice is reported.

    Raises
    ------
    DatabaseError
        If ``requested`` is absent from the database, or the database has no
        solvation values at all.
    """
    available = {
        str(r["solvation"]) for r in iter_rows(path, with_data=False)
    }
    if not available:
        raise DatabaseError("performance database has no rows")
    if requested is not None:
        if requested not in available:
            raise DatabaseError(
                "solvation " + repr(requested) + " is not in the performance "
                "database; available: " + ", ".join(sorted(available))
            )
        return requested
    return "implicit" if "implicit" in available else sorted(available)[0]


def missing_adsorbates(
    performance: Mapping[str, Row], reaction: str
) -> list[str]:
    """Return the adsorbate states ``reaction`` wants that a site does not have."""
    try:
        wanted = REACTION_ADSORBATES[reaction]
    except KeyError:
        raise DatabaseError(
            "unknown reaction " + repr(reaction) + "; v1 accepts "
            + ", ".join(sorted(REACTION_ADSORBATES))
        ) from None
    return [a for a in wanted if a not in performance]


def split_core_level(spec: str) -> tuple[str, str]:
    """Split an input-file core-level spec such as ``N1s`` into ``("N", "1s")``.

    The element is the leading alphabetic run, the level the rest.  A bare level
    such as ``1s`` returns an empty element.

    Raises
    ------
    ValueError
        If ``spec`` has no level part.
    """
    text = spec.strip()
    cut = 0
    while cut < len(text) and text[cut].isalpha() and not text[cut].isdigit():
        cut += 1
    element, level = text[:cut], text[cut:]
    if not level:
        raise ValueError(
            "core level " + repr(spec) + " has no level part; expected e.g. 'N1s'"
        )
    return element, level


def summarise(path: str | Path, role: str) -> str:
    """Return the human-readable summary printed by ``sacdip db info``."""
    rows = read_rows(path, with_data=False)
    columns = schema.columns_for(role)
    present: dict[str, int] = {}
    for row in rows:
        for key in row.kvp:
            present[key] = present.get(key, 0) + 1

    lines = [
        str(Path(path).name) + ": " + str(len(rows)) + " row(s), role " + role,
        "",
        "key                     rows  description",
        "-" * 72,
    ]
    for name, col in columns.items():
        count = present.get(name, 0)
        flag = "" if col.required else " (optional)"
        lines.append(
            name.ljust(23) + str(count).ljust(6) + col.description + flag
        )
    unknown = sorted(set(present) - set(columns))
    for name in unknown:
        lines.append(name.ljust(23) + str(present[name]).ljust(6) + "NOT IN SCHEMA")

    sites = sorted({r.site_id for r in rows})
    lines.append("")
    lines.append("site_id values (" + str(len(sites)) + "): " + ", ".join(sites))
    return "\n".join(lines)


__all__ = [
    "DatabaseError",
    "REACTION_ADSORBATES",
    "REACTION_REQUIRED",
    "Row",
    "connect",
    "core_levels",
    "iter_rows",
    "missing_adsorbates",
    "preferred_solvation",
    "read_rows",
    "select_performance",
    "select_performance_by_solvation",
    "select_xanes",
    "select_xps_candidates",
    "site_ids",
    "split_core_level",
    "summarise",
]
