"""Key-value-pair schema and integrity rules for the three ``sacdip`` ASE databases.

The package reads three SQLite ASE databases, all keyed by the same ``site_id``
string -- whatever the extraction script was told to call the site, such as
``MN4C10`` or ``MN4C10+1N``.  The link between a
cluster XPS structure and its periodic XANES / performance counterpart is *only*
that key; geometry is never matched.

Work plan section 4 defines the columns; this module is the single machine-readable
copy of that definition.  ``scripts/build_dbs.py`` writes rows through
:func:`validate_row`, and :func:`check_integrity` implements the cross-database
rules of section 4.4.

Method reference: Gleeson et al., ChemSusChem 2026, 19:e71026.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ..errors import SacdipError

#: The three database roles.  Values are the conventional file names.
DB_ROLES: dict[str, str] = {
    "xps_clusters": "xps_clusters.db",
    "xanes_periodic": "xanes_periodic.db",
    "performance": "performance.db",
}

#: ``site_id`` used for rows that are references rather than catalyst sites
#: (gas molecules, the graphene sheet, the bulk-metal chemical potential).
REFERENCE_SITE_ID: str = "_ref"

#: The three ADF run types that together give one core-level binding energy.
#: ``hole`` = core-ionised, ``valence_hole`` = valence-ionised (the VBM reference),
#: ``sp`` = neutral single point (supplies the HOMO for the epsilon-max variant).
XPS_RUN_TYPES: tuple[str, ...] = ("hole", "valence_hole", "sp")

#: The run types a cluster size needs before it counts towards an extrapolation.
#: The fitted VBM scheme (PDF Eq. 4) uses only ``hole`` and ``valence_hole``;
#: ``sp`` feeds the epsilon-max diagnostic alone, so a series run without it
#: (``xps_sp: False``) is still extrapolated and the diagnostic is left out.
XPS_REQUIRED_RUN_TYPES: tuple[str, ...] = ("hole", "valence_hole")

#: Nitrogen environments recognised by the screening step.  ``env_type`` decides
#: which experimental reference peak from the input file applies to an environment.
ENV_TYPES: tuple[str, ...] = ("pyridinic", "graphitic", "pyrrolic")

#: Solvation treatments recognised in ``performance.db``.
SOLVATIONS: tuple[str, ...] = ("vacuum", "implicit")

#: Adsorbate states of the oxygen reduction reaction, in mechanistic order.
ORR_ADSORBATES: tuple[str, ...] = ("clean", "O2", "OOH", "O", "OH")

#: ``natoms`` is not a key-value pair: ``ase.db`` reserves the name for the
#: intrinsic column it computes from the stored structure, and refuses to write
#: a kvp of that name.  Work plan section 4.1 lists ``natoms`` as a column and
#: rule 4.4.4 requires ``natoms == len(atoms)``; both are honoured by reading it
#: from ASE (``query.Row.natoms``) and by recording the ADF job file's own atom
#: count as :data:`CALC_NATOMS_KEY`, which is an independent source.  Rule 4.4.4
#: compares the two, so it can genuinely fail when a job was run on a cluster
#: other than the one whose geometry was stored.
CALC_NATOMS_KEY: str = "calc_natoms"

#: ``charge`` is likewise unusable as a kvp name: ``ase.db`` treats it as one of
#: its numeric columns and a row reads back the structure's own total charge (0)
#: rather than the value written.  The ADF total system charge is therefore
#: stored as ``system_charge_e``.  :func:`assert_no_reserved_names` keeps any
#: future column from repeating either collision.

#: Minimum number of cluster sizes with a complete run-type triplet before the
#: 1/sqrt(N) extrapolation of an environment is attempted (work plan rule 4.4.3).
MIN_CLUSTER_SIZES: int = 3


class SchemaError(SacdipError, ValueError):
    """A row does not satisfy the schema of the database it is being written to."""


class IntegrityError(SacdipError, ValueError):
    """The set of databases violates a cross-database rule of work plan section 4.4."""


@dataclass(frozen=True)
class Column:
    """One key-value pair of an ASE database row.

    Attributes
    ----------
    name:
        The kvp key as stored in the database.
    kind:
        Expected Python type after ASE round-trips the value.
    required:
        ``True`` if every row of the database must carry the key.
    choices:
        Optional closed set of admissible values.
    description:
        One line, reproduced by ``sacdip db info``.
    """

    name: str
    kind: type | tuple[type, ...]
    required: bool = True
    choices: tuple[Any, ...] | None = None
    description: str = ""


def _cols(*columns: Column) -> dict[str, Column]:
    """Index a column sequence by name, rejecting duplicate definitions."""
    out: dict[str, Column] = {}
    for col in columns:
        if col.name in out:
            raise SchemaError("duplicate column definition " + repr(col.name))
        out[col.name] = col
    return out


# --------------------------------------------------------------------------
# xps_clusters.db  (work plan section 4.1)
# --------------------------------------------------------------------------
# One row per (site, cluster size, excited atom, core level, run type).

XPS_COLUMNS: dict[str, Column] = _cols(
    Column("site_id", str, True, None, "canonical site key, e.g. MN4C10+1N"),
    Column("metal", str, True, None, "chemical symbol of the single-atom metal"),
    Column("cluster_index", int, True, None, "cluster size index, 1..4"),
    Column("calc_natoms", int, True, None,
           "atoms in the ADF job file; must equal len(atoms) (rule 4.4.4)"),
    Column("excited_atom_index", int, True, None, "0-based index of the core-excited atom"),
    Column("excited_element", str, True, None, "element of the core-excited atom"),
    Column("core_level", str, True, None, "core level, e.g. 1s"),
    Column("env_label", str, True, None, "unique environment label within the site"),
    Column("env_type", str, True, ENV_TYPES, "decides which experimental reference peak applies"),
    Column("run_type", str, True, XPS_RUN_TYPES, "hole | valence_hole | sp"),
    Column("bond_energy_ev", float, True, None, "ADF bond energy in eV"),
    Column("homo_alpha_ev", float, False, None, "alpha-spin HOMO in eV (sp rows)"),
    Column("homo_beta_ev", float, False, None, "beta-spin HOMO in eV (sp rows)"),
    Column("system_charge_e", float, True, None,
           "total charge of the ADF system in units of e"),
    Column("functional", str, True, None, "exchange-correlation functional"),
    Column("basis", str, True, None, "basis-set label"),
    Column("frozen_core", str, True, None, "frozen-core setting"),
    Column("program", str, True, None, "code name, e.g. ADF"),
    Column("program_version", str, True, None, "code version string"),
    Column("terminated_normally", bool, True, None, "NORMAL TERMINATION found in the output"),
    Column("has_error", bool, False, None, "an ERROR line was present in the output"),
    Column("cluster_formula", str, False, None, "Hill formula of the cluster"),
    Column("eb_vbm_ev", float, False, None, "cached hole - valence_hole; recomputed at run time"),
    Column("source_path", str, True, None, "path of the parsed output, relative to the build root"),
)

# --------------------------------------------------------------------------
# xanes_periodic.db  (work plan section 4.2)
# --------------------------------------------------------------------------
# One row per (site, absorber, edge).

XANES_COLUMNS: dict[str, Column] = _cols(
    Column("site_id", str, True, None, "canonical site key"),
    Column("metal", str, True, None, "chemical symbol of the single-atom metal"),
    Column("absorber_element", str, True, None, "element of the X-ray absorber"),
    Column("edge", str, True, None, "absorption edge, e.g. K"),
    Column("program", str, True, None, "code name, e.g. FDMNES"),
    Column("program_version", str, True, None, "code version string"),
    Column("method", str, True, None, "finite-difference | green"),
    Column("radius_ang", float, True, None, "cluster radius of the FDMNES calculation"),
    Column("energy_range", str, True, None, "the FDMNES Range line, verbatim"),
    Column("quadrupole", bool, True, None, "quadrupole transitions included"),
    Column("convolved", bool, True, None, "a Convolution block was present"),
    Column("z_absorber", int, False, None, "atomic number of the absorber"),
    Column("source_path", str, True, None, "path of the FDMNES run directory, relative to the build root"),
)

#: Required keys of the ``data`` dict of an ``xanes_periodic.db`` row.
XANES_DATA_KEYS: tuple[str, ...] = ("energy_ev", "mu")

#: Optional keys of the ``data`` dict: the raw unconvolved spectrum and its own
#: abscissa.  FDMNES writes the raw and convolved spectra on the same grid in
#: practice, but they are stored separately rather than assumed equal.
XANES_DATA_RAW_KEY: str = "mu_raw"
XANES_DATA_RAW_ENERGY_KEY: str = "energy_ev_raw"

# --------------------------------------------------------------------------
# performance.db  (work plan section 4.3)
# --------------------------------------------------------------------------
# One row per (site, adsorbate state, solvation).

PERFORMANCE_COLUMNS: dict[str, Column] = _cols(
    Column("site_id", str, True, None, "canonical site key, or _ref for reference rows"),
    Column("metal", str, True, None, "chemical symbol of the metal, or none for references"),
    Column("adsorbate", str, True, None, "clean | OOH | O | OH | O2, or a reference species name"),
    Column("solvation", str, True, SOLVATIONS, "vacuum | implicit"),
    Column("energy_ev", float, True, None, "DFT total energy in eV"),
    Column("zpe_ev", float, False, None, "vibrational zero-point energy in eV"),
    Column("cp_ev", float, False, None, "integral of Cp dT from 0 K to corr_temperature_k, in eV"),
    Column("ts_ev", float, False, None, "T * S at corr_temperature_k, in eV"),
    Column("corr_temperature_k", float, False, None, "temperature at which cp_ev and ts_ev were evaluated"),
    Column("dg_corr_ev", float, False, None, "zpe + cp - ts at corr_temperature_k"),
    Column("geometry", str, False, ("linear", "nonlinear", "monatomic"), "ideal-gas geometry of a gas reference"),
    Column("symmetry_number", int, False, None, "rotational symmetry number of a gas reference"),
    Column("spin", float, False, None, "total spin of a gas reference"),
    Column("functional", str, True, None, "exchange-correlation functional"),
    Column("program", str, True, None, "code name, e.g. VASP"),
    Column("program_version", str, False, None, "code version string"),
    Column("encut_ev", float, False, None, "plane-wave cut-off in eV"),
    Column("kpoints", str, False, None, "k-point mesh as written in KPOINTS"),
    Column("eb_k", float, False, None, "VASPsol Debye screening parameter of implicit rows"),
    Column("source_path", str, True, None, "path of the parsed OUTCAR, relative to the build root"),
)

#: Optional key of the ``data`` dict of a ``performance.db`` row: the real
#: harmonic vibrational energies in eV.  When present the runtime recomputes the
#: thermal corrections at the input temperature instead of using ``dg_corr_ev``.
PERFORMANCE_DATA_VIB_KEY: str = "vib_energies_ev"

#: Columns by database role, for generic code.
COLUMNS_BY_ROLE: dict[str, dict[str, Column]] = {
    "xps_clusters": XPS_COLUMNS,
    "xanes_periodic": XANES_COLUMNS,
    "performance": PERFORMANCE_COLUMNS,
}


def assert_no_reserved_names() -> None:
    """Raise if any declared column collides with a name ``ase.db`` owns.

    ``ase.db`` refuses to write a kvp whose name is in its ``reserved_keys`` and
    -- worse, because it is silent -- lets one of its intrinsic numeric columns
    (``natoms``, ``charge``, ``energy``, ``magmom``, ``id``) shadow a kvp of the
    same name on read, so the value written is not the value returned.  Both
    collisions have bitten this schema once; a test calls this function so that
    neither can recur.
    """
    from ase.db.core import numeric_keys, reserved_keys

    owned = set(reserved_keys) | set(numeric_keys)
    clashes = sorted(
        role + "." + name
        for role, columns in COLUMNS_BY_ROLE.items()
        for name in columns
        if name in owned
    )
    if clashes:
        raise SchemaError(
            "column name(s) reserved by ase.db: " + ", ".join(clashes)
            + ". ase.db would refuse the write or silently shadow the value on "
            "read; rename the column."
        )


def columns_for(role: str) -> dict[str, Column]:
    """Return the column table of ``role``.

    Raises
    ------
    SchemaError
        If ``role`` is not one of the three database roles.
    """
    try:
        return COLUMNS_BY_ROLE[role]
    except KeyError:
        raise SchemaError(
            "unknown database role " + repr(role) + "; expected one of "
            + ", ".join(sorted(COLUMNS_BY_ROLE))
        ) from None


def required_keys(role: str) -> tuple[str, ...]:
    """Return the kvp keys that every row of ``role`` must carry."""
    return tuple(c.name for c in columns_for(role).values() if c.required)


def optional_keys(role: str) -> tuple[str, ...]:
    """Return the kvp keys that rows of ``role`` may carry."""
    return tuple(c.name for c in columns_for(role).values() if not c.required)


# --------------------------------------------------------------------------
# Row validation
# --------------------------------------------------------------------------

#: ASE stores booleans and integers interchangeably in some back ends, and
#: numpy scalars survive a round trip as their Python counterparts only after
#: an explicit cast.  These are the accepted stand-ins per declared type.
_COMPATIBLE: dict[type, tuple[type, ...]] = {
    float: (float, int),
    int: (int,),
    bool: (bool,),
    str: (str,),
}


def _type_ok(value: Any, kind: type | tuple[type, ...]) -> bool:
    """Return ``True`` if ``value`` is acceptable for the declared ``kind``."""
    kinds = kind if isinstance(kind, tuple) else (kind,)
    for one in kinds:
        # bool is a subclass of int in Python; keep them distinct so that a
        # boolean never silently satisfies an int or float column.
        if one is not bool and isinstance(value, bool):
            continue
        if isinstance(value, _COMPATIBLE.get(one, (one,))):
            return True
    return False


def validate_row(role: str, kvp: Mapping[str, Any], *, natoms: int | None = None) -> None:
    """Validate one key-value-pair mapping against the schema of ``role``.

    Parameters
    ----------
    role:
        One of ``xps_clusters``, ``xanes_periodic``, ``performance``.
    kvp:
        The key-value pairs about to be written (or just read).
    natoms:
        ``len(atoms)`` of the row, when available.  Only used by
        ``xps_clusters``, where rule 4.4.4 requires ``natoms == len(atoms)``.

    Raises
    ------
    SchemaError
        On a missing required key, an unknown key, a wrong type, a value outside
        a closed set of choices, or a ``natoms`` mismatch.
    """
    columns = columns_for(role)

    missing = [name for name in required_keys(role) if name not in kvp]
    if missing:
        raise SchemaError(
            role + ": missing required key(s) " + ", ".join(sorted(missing))
        )

    unknown = [name for name in kvp if name not in columns]
    if unknown:
        raise SchemaError(role + ": unknown key(s) " + ", ".join(sorted(unknown)))

    for name, value in kvp.items():
        col = columns[name]
        if not _type_ok(value, col.kind):
            raise SchemaError(
                role + "." + name + ": expected " + _kind_name(col.kind)
                + ", got " + type(value).__name__ + " (" + repr(value) + ")"
            )
        if col.choices is not None and value not in col.choices:
            raise SchemaError(
                role + "." + name + ": " + repr(value) + " is not one of "
                + ", ".join(repr(c) for c in col.choices)
            )

    if role == "xps_clusters":
        _validate_xps_row(kvp, natoms)
    elif role == "performance":
        _validate_performance_row(kvp)


def _kind_name(kind: type | tuple[type, ...]) -> str:
    """Return a human-readable name for a declared column type."""
    kinds = kind if isinstance(kind, tuple) else (kind,)
    return " or ".join(k.__name__ for k in kinds)


def _validate_xps_row(kvp: Mapping[str, Any], natoms: int | None) -> None:
    """Apply the ``xps_clusters`` rules that span several keys."""
    if natoms is not None and int(kvp[CALC_NATOMS_KEY]) != int(natoms):
        raise SchemaError(
            "xps_clusters: " + CALC_NATOMS_KEY + "=" + str(kvp[CALC_NATOMS_KEY])
            + " (from the ADF job file) but len(atoms)=" + str(natoms)
            + " (work plan rule 4.4.4): the calculation and the stored geometry "
            "are not the same cluster"
        )
    if kvp["run_type"] == "sp":
        for key in ("homo_alpha_ev", "homo_beta_ev"):
            if key not in kvp:
                raise SchemaError(
                    "xps_clusters: run_type 'sp' requires " + key
                    + " (it supplies the epsilon-max reference)"
                )


def _validate_performance_row(kvp: Mapping[str, Any]) -> None:
    """Apply the ``performance`` rules that span several keys."""
    given = [k for k in ("zpe_ev", "cp_ev", "ts_ev") if k in kvp]
    if given and "corr_temperature_k" not in kvp:
        raise SchemaError(
            "performance: thermal corrections (" + ", ".join(sorted(given))
            + ") given without corr_temperature_k; the temperature at which they "
            "were evaluated is required (work plan section 4.3)"
        )
    if kvp["site_id"] == REFERENCE_SITE_ID:
        return
    if kvp["adsorbate"] not in ORR_ADSORBATES:
        raise SchemaError(
            "performance: site row adsorbate " + repr(kvp["adsorbate"])
            + " is not an ORR state " + repr(ORR_ADSORBATES)
            + "; reference species belong to site_id " + repr(REFERENCE_SITE_ID)
        )


def dg_corr(kvp: Mapping[str, Any]) -> float | None:
    """Return ``zpe + cp - ts`` from a performance row, or ``None`` if incomplete.

    This is the cached convenience value; the runtime recomputes it at the input
    temperature whenever ``data["vib_energies_ev"]`` is present (section 4.3).
    """
    if not all(k in kvp for k in ("zpe_ev", "cp_ev", "ts_ev")):
        return None
    return float(kvp["zpe_ev"]) + float(kvp["cp_ev"]) - float(kvp["ts_ev"])


# --------------------------------------------------------------------------
# Cross-database integrity (work plan section 4.4)
# --------------------------------------------------------------------------


@dataclass
class SiteReport:
    """Per-``site_id`` summary produced by :func:`check_integrity`.

    Attributes
    ----------
    site_id:
        The canonical site key.
    complete_environments:
        ``env_label`` -> number of cluster sizes that have all three run types.
    incomplete_environments:
        ``env_label`` -> number of complete cluster sizes, where that number is
        below :data:`MIN_CLUSTER_SIZES`.  These environments are skipped by the
        extrapolation with a warning (rule 4.4.3).
    has_xanes:
        A row exists in ``xanes_periodic.db``.
    adsorbates:
        Adsorbate states present in ``performance.db`` for this site.
    solvations:
        Solvation treatments present in ``performance.db`` for this site.
    performance_ready:
        ``clean`` and ``OOH`` rows are both present (rule 4.4.2).
    """

    site_id: str
    complete_environments: dict[str, int] = field(default_factory=dict)
    incomplete_environments: dict[str, int] = field(default_factory=dict)
    has_xanes: bool = False
    adsorbates: set[str] = field(default_factory=set)
    solvations: set[str] = field(default_factory=set)
    performance_ready: bool = False


@dataclass
class IntegrityReport:
    """Outcome of :func:`check_integrity`.

    ``violations`` are hard failures of rules 4.4.1 and 4.4.4 and make
    ``sacdip db check`` exit non-zero.  ``warnings`` are the soft outcomes of
    rules 4.4.2 and 4.4.3: the affected site is still usable, with less of the
    pipeline available.
    """

    sites: dict[str, SiteReport] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """``True`` if no hard rule was violated."""
        return not self.violations


def check_integrity(
    xps_rows: Iterable[Mapping[str, Any]],
    xanes_rows: Iterable[Mapping[str, Any]],
    performance_rows: Iterable[Mapping[str, Any]],
    *,
    min_cluster_sizes: int = MIN_CLUSTER_SIZES,
) -> IntegrityReport:
    """Apply the cross-database rules of work plan section 4.4.

    Each argument is an iterable of mappings with at least the kvp keys of its
    database; ``xps_rows`` entries may additionally carry ``len_atoms`` so that
    rule 4.4.4 can be checked without holding the geometries in memory.

    Rules
    -----
    1. Every ``site_id`` in ``xps_clusters`` exists in ``xanes_periodic`` (hard).
    2. Every ``site_id`` in ``xanes_periodic`` has ``clean`` and ``OOH`` rows in
       ``performance``, else the site is flagged "no performance data" (soft).
    3. Every (``site_id``, ``env_label``) has all three run types for at least
       ``min_cluster_sizes`` cluster sizes, else the extrapolation of that
       environment is skipped (soft).
    4. ``natoms == len(atoms)`` (hard).
    """
    report = IntegrityReport()

    triplets: dict[tuple[str, str], dict[int, set[str]]] = {}
    for row in xps_rows:
        site = str(row["site_id"])
        site_report = report.sites.setdefault(site, SiteReport(site_id=site))
        key = (site, str(row["env_label"]))
        by_size = triplets.setdefault(key, {})
        by_size.setdefault(int(row["cluster_index"]), set()).add(str(row["run_type"]))

        len_atoms = row.get("len_atoms")
        calc_natoms = row.get(CALC_NATOMS_KEY)
        if (
            len_atoms is not None
            and calc_natoms is not None
            and int(calc_natoms) != int(len_atoms)
        ):
            report.violations.append(
                "rule 4.4.4: " + site + " " + str(row["env_label"])
                + " cluster " + str(row["cluster_index"]) + ": "
                + CALC_NATOMS_KEY + "=" + str(calc_natoms)
                + " but len(atoms)=" + str(len_atoms)
            )
        # site_report is referenced again below; keep the loop free of other work.
        del site_report

    for (site, env), by_size in sorted(triplets.items()):
        complete = sum(
            1 for runs in by_size.values() if set(XPS_REQUIRED_RUN_TYPES).issubset(runs)
        )
        site_report = report.sites[site]
        if complete >= min_cluster_sizes:
            site_report.complete_environments[env] = complete
        else:
            site_report.incomplete_environments[env] = complete
            report.warnings.append(
                "rule 4.4.3: " + site + " " + env + " has complete run-type triplets "
                "for only " + str(complete) + " cluster size(s) (need "
                + str(min_cluster_sizes) + "); its extrapolation will be skipped"
            )

    xanes_sites: set[str] = set()
    for row in xanes_rows:
        site = str(row["site_id"])
        xanes_sites.add(site)
        report.sites.setdefault(site, SiteReport(site_id=site)).has_xanes = True

    for site in sorted(report.sites):
        if report.sites[site].complete_environments or report.sites[site].incomplete_environments:
            if site not in xanes_sites:
                report.violations.append(
                    "rule 4.4.1: site_id " + repr(site) + " has XPS cluster rows but "
                    "no row in xanes_periodic.db; the cluster/periodic link is broken"
                )

    for row in performance_rows:
        site = str(row["site_id"])
        if site == REFERENCE_SITE_ID:
            continue
        site_report = report.sites.setdefault(site, SiteReport(site_id=site))
        site_report.adsorbates.add(str(row["adsorbate"]))
        site_report.solvations.add(str(row["solvation"]))

    for site in sorted(xanes_sites):
        site_report = report.sites[site]
        ready = {"clean", "OOH"}.issubset(site_report.adsorbates)
        site_report.performance_ready = ready
        if not ready:
            missing = sorted({"clean", "OOH"} - site_report.adsorbates)
            report.warnings.append(
                "rule 4.4.2: " + site + " has no performance data ("
                + ", ".join(missing) + " missing); it can be identified but its "
                "ORR performance will not be reported"
            )

    return report


def format_report(report: IntegrityReport) -> str:
    """Render an :class:`IntegrityReport` as the table printed by ``sacdip db check``."""
    header = (
        "site_id                 sizes  envs(skipped)  xanes  adsorbates            solvation"
    )
    lines = [header, "-" * len(header)]
    for site in sorted(report.sites):
        rep = report.sites[site]
        sizes = sorted(rep.complete_environments.values())
        sizes_txt = ",".join(str(s) for s in sizes) if sizes else "-"
        envs_txt = str(len(rep.complete_environments))
        if rep.incomplete_environments:
            envs_txt += "(" + str(len(rep.incomplete_environments)) + ")"
        ads = ",".join(sorted(rep.adsorbates)) if rep.adsorbates else "-"
        sol = ",".join(sorted(rep.solvations)) if rep.solvations else "-"
        lines.append(
            site.ljust(23)
            + sizes_txt.ljust(7)
            + envs_txt.ljust(15)
            + ("yes" if rep.has_xanes else "NO").ljust(7)
            + ads.ljust(22)
            + sol
        )
    for warning in report.warnings:
        lines.append("warning: " + warning)
    for violation in report.violations:
        lines.append("VIOLATION: " + violation)
    lines.append("")
    lines.append(
        str(len(report.sites)) + " site(s), "
        + str(len(report.violations)) + " violation(s), "
        + str(len(report.warnings)) + " warning(s)"
    )
    return "\n".join(lines)


def is_relative_source_path(path: str) -> bool:
    """Return ``True`` if ``path`` is a relative path with no drive or escape.

    Shipped databases must not leak the build machine's directory layout
    (work plan section 8, question 3, and the Phase 7 packaging gate).  A path is
    acceptable when it has no POSIX root, no Windows drive letter or UNC prefix,
    and no ``..`` component.
    """
    if not path or path.startswith("/") or path.startswith("\\"):
        return False
    if len(path) >= 2 and path[1] == ":" and path[0].isalpha():
        return False
    parts = path.replace("\\", "/").split("/")
    return ".." not in parts


def relative_source_path(path: str, root: str) -> str:
    """Return ``path`` expressed relative to ``root``, as a POSIX-style string.

    Falls back to the basename when ``path`` is not under ``root``, so that a
    written database never carries an absolute path.
    """
    from pathlib import PurePath

    p = PurePath(str(path).replace("\\", "/"))
    r = PurePath(str(root).replace("\\", "/"))
    try:
        return p.relative_to(r).as_posix()
    except ValueError:
        return p.name


__all__ = [
    "CALC_NATOMS_KEY",
    "assert_no_reserved_names",
    "Column",
    "DB_ROLES",
    "ENV_TYPES",
    "IntegrityError",
    "IntegrityReport",
    "MIN_CLUSTER_SIZES",
    "ORR_ADSORBATES",
    "PERFORMANCE_COLUMNS",
    "PERFORMANCE_DATA_VIB_KEY",
    "REFERENCE_SITE_ID",
    "SOLVATIONS",
    "SchemaError",
    "SiteReport",
    "XANES_COLUMNS",
    "XANES_DATA_KEYS",
    "XANES_DATA_RAW_ENERGY_KEY",
    "XANES_DATA_RAW_KEY",
    "XPS_COLUMNS",
    "XPS_REQUIRED_RUN_TYPES",
    "XPS_RUN_TYPES",
    "check_integrity",
    "columns_for",
    "dg_corr",
    "format_report",
    "is_relative_source_path",
    "optional_keys",
    "relative_source_path",
    "required_keys",
    "validate_row",
]
