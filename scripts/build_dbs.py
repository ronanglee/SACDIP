#!/usr/bin/env python3
"""Extract ADF, FDMNES and VASP output into the three ``sacdip`` ASE databases.

This is a *build-time* tool for people with access to the raw calculations.  It
is shipped in ``scripts/`` and is never imported by the runtime package: the
package only ever sees the databases this script writes.

Sub-commands (work plan section 5)::

    build_dbs.py xps   --root DIR --site-id ID --metal M --out xps_clusters.db
    build_dbs.py xanes --root DIR --site-id ID --metal M --out xanes_periodic.db
    build_dbs.py perf  --root DIR --manifest perf_manifest.yaml --out performance.db
    build_dbs.py check xps_clusters.db xanes_periodic.db performance.db
    build_dbs.py sites --sites sites.yaml --root DIR --out-dir .

``sites`` drives the other three from one YAML description of a whole paper's
worth of sites, so that the nine Pd sites of Gleeson et al., ChemSusChem 2026,
19:e71026 can be rebuilt with a single command.

Every ``source_path`` written to a database is made relative to ``--root``, so a
shipped database never carries the build machine's directory layout.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

# The script lives next to the package it fills; allow running it from a source
# checkout without installing, which is what a build machine usually has.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from sacdip import cli  # noqa: E402
from sacdip.db import link, query, schema  # noqa: E402


# ==========================================================================
# ADF output parsing (work plan section 5.1)
# ==========================================================================

#: ``Bond Energy`` is printed in a.u., eV and kcal/mol; we want the eV line.
_BOND_ENERGY = re.compile(r"Bond Energy\s+(-?\d+\.?\d*(?:[eEdD][-+]?\d+)?)\s+eV")

#: ``HOMO (eV):`` is followed by one number (restricted) or two (unrestricted).
_HOMO = re.compile(r"HOMO \(eV\):\s*(.*)")

#: The AMS banner, e.g. ``Amsterdam Modeling Suite (AMS)   2023.101``.
_AMS_VERSION = re.compile(r"Amsterdam Modeling Suite \(AMS\)\s+(\S+)")

#: ADF echoes the total charge it actually used.
_TOTAL_CHARGE = re.compile(r"Total System Charge\s+(-?\d+\.?\d*)")

#: ``Core Treatment:    Frozen Orbital(s)``
_CORE_TREATMENT = re.compile(r"Core Treatment:\s+(.*?)\s*$")

#: A basis assignment in the job file, e.g.
#: ``PerAtomType Symbol=N.1 File=$AMSRESOURCES/ADF/ZORA/QZ4P/N``
_PER_ATOM_TYPE = re.compile(
    r"PerAtomType\s+Symbol=(\S+)\s+File=\S*?/ADF/(\S+)", re.IGNORECASE
)

#: ADF marks the core-excited atom by suffixing its symbol with ``.1``.
_EXCITED_SUFFIX = ".1"

#: A leading integer in an environment directory name, e.g. ``3_n_1s``, ``4-n_1s``.
_ENV_LEADING_INDEX = re.compile(r"^(\d+)[_-]")

#: The core level named at the end of an environment directory, e.g. ``n_1s``.
_ENV_CORE_LEVEL = re.compile(r"(\d[spdf])$")


class ParseError(RuntimeError):
    """A raw output file did not contain something this script requires."""


def parse_adf_output(text: str) -> dict[str, Any]:
    """Parse the parts of an ADF output file that ``xps_clusters.db`` needs.

    The rules are those of work plan section 5.1, verified against
    ``paper_PdN4C/1/new_vasp_opt_atoms/n_1s/hole/hole_output.out``:

    * bond energy = the **last** line holding both ``Bond Energy`` and ``eV``;
    * HOMO = the last ``HOMO (eV):`` line, one number (restricted) or two
      (alpha, beta);
    * ``terminated_normally`` = ``NORMAL TERMINATION`` is present;
    * any line containing ``ERROR`` is collected, and the row is still kept.

    Returns
    -------
    dict
        ``bond_energy_ev``, ``homo_alpha_ev``, ``homo_beta_ev``,
        ``terminated_normally``, ``has_error``, ``error_lines``,
        ``program_version``, ``frozen_core`` and ``charge``.
        ``bond_energy_ev`` is ``None`` when the run produced no energy, which the
        caller treats as a missing run rather than an error.
    """
    out: dict[str, Any] = {
        "bond_energy_ev": None,
        "homo_alpha_ev": None,
        "homo_beta_ev": None,
        "terminated_normally": False,
        "has_error": False,
        "error_lines": [],
        "program_version": "unknown",
        "frozen_core": "unknown",
        "charge": None,
    }
    for line in text.splitlines():
        stripped = line.strip()
        if "ERROR" in stripped:
            out["has_error"] = True
            out["error_lines"].append(stripped)
        if "NORMAL TERMINATION" in stripped:
            out["terminated_normally"] = True

        match = _BOND_ENERGY.search(stripped)
        if match:
            out["bond_energy_ev"] = float(match.group(1).replace("D", "E"))
            continue

        match = _HOMO.search(stripped)
        if match:
            numbers = [float(v) for v in match.group(1).split()]
            if numbers:
                out["homo_alpha_ev"] = numbers[0]
                out["homo_beta_ev"] = numbers[-1]
            continue

        match = _AMS_VERSION.search(stripped)
        if match:
            out["program_version"] = "AMS " + match.group(1)
            continue

        match = _TOTAL_CHARGE.search(stripped)
        if match:
            out["charge"] = float(match.group(1))
            continue

        match = _CORE_TREATMENT.search(stripped)
        if match:
            out["frozen_core"] = match.group(1)
    return out


def parse_adf_job(text: str) -> dict[str, Any]:
    """Parse an ADF job file for the settings that the output does not print cleanly.

    ADF echoes the basis file paths into the output wrapped across lines, so the
    job file is the reliable source for the basis assignment.  The functional,
    the charge and the index of the core-excited atom also come from here.

    Returns
    -------
    dict
        ``functional``, ``basis``, ``charge``, ``excited_atom_index``,
        ``excited_element``, ``symbols``.
    """
    lines = text.splitlines()

    charge: float | None = None
    functional = "unknown"
    bases: list[tuple[str, str]] = []
    symbols: list[str] = []

    in_atoms = False
    in_xc = False
    for raw in lines:
        stripped = raw.strip()
        low = stripped.lower()

        if low.startswith("atoms"):
            in_atoms = True
            symbols = []
            continue
        if in_atoms:
            if low.startswith("end"):
                in_atoms = False
            elif stripped:
                symbols.append(stripped.split()[0])
            continue

        if low.startswith("charge "):
            charge = float(stripped.split()[1])
            continue

        if low == "xc":
            in_xc = True
            continue
        if in_xc:
            if low.startswith("end"):
                in_xc = False
            elif stripped:
                # e.g. "HYBRID B3LYP", "GGA PBE", "LDA VWN"
                parts = stripped.split()
                functional = parts[-1] if len(parts) > 1 else parts[0]
            continue

        match = _PER_ATOM_TYPE.search(stripped)
        if match:
            bases.append((match.group(1), match.group(2)))

    excited_index: int | None = None
    excited_element: str | None = None
    for index, symbol in enumerate(symbols):
        if symbol.endswith(_EXCITED_SUFFIX):
            if excited_index is not None:
                raise ParseError(
                    "job file marks more than one core-excited atom ("
                    + str(excited_index) + " and " + str(index) + ")"
                )
            excited_index = index
            excited_element = symbol[: -len(_EXCITED_SUFFIX)]

    return {
        "functional": functional,
        "basis": _format_basis(bases),
        "charge": charge,
        "excited_atom_index": excited_index,
        "excited_element": excited_element,
        "symbols": symbols,
    }


def _format_basis(bases: Sequence[tuple[str, str]]) -> str:
    """Summarise per-atom-type basis assignments as one string.

    The common basis is given first, then each atom type that deviates, so that
    ``ZORA/TZP; N.1=ZORA/QZ4P`` records both the bulk of the cluster and the
    larger basis on the core-excited atom.
    """
    if not bases:
        return "unknown"
    counts: dict[str, int] = {}
    for _, path in bases:
        counts[path] = counts.get(path, 0) + 1
    common = max(counts, key=lambda k: (counts[k], k))
    extras = sorted(
        symbol + "=" + path for symbol, path in bases if path != common
    )
    return "; ".join([common] + extras)


def env_metadata(env_label: str, env_map: Mapping[str, str] | None) -> dict[str, Any]:
    """Derive environment metadata from a directory name.

    ``env_type`` comes from ``--env-map`` when the label is listed there.  The
    default is ``pyridinic``: in an M-N-C single-atom catalyst the nitrogen that
    coordinates the metal is pyridinic, and the graphitic dopants are the
    exception the map names explicitly (work plan section 5.1).

    ``core_level`` is the trailing ``1s``-like token of the label.
    """
    mapping = dict(env_map or {})
    env_type = mapping.get(env_label, "pyridinic")
    if env_type not in schema.ENV_TYPES:
        raise ParseError(
            "env-map gives env_type " + repr(env_type) + " for " + repr(env_label)
            + "; expected one of " + ", ".join(schema.ENV_TYPES)
        )
    match = _ENV_CORE_LEVEL.search(env_label.replace("_", "").replace("-", ""))
    if match is None:
        raise ParseError(
            "cannot read a core level from environment directory " + repr(env_label)
            + "; expected the name to end in e.g. '1s'"
        )
    leading = _ENV_LEADING_INDEX.match(env_label)
    return {
        "env_type": env_type,
        "core_level": match.group(1),
        "label_index": int(leading.group(1)) if leading else None,
    }


# ==========================================================================
# FDMNES parsing (work plan section 5.2)
# ==========================================================================


def parse_fdmnes_input(text: str) -> dict[str, Any]:
    """Parse an ``fdmnes_inp.txt`` keyword file.

    FDMNES input is a sequence of keyword lines, each followed by its value
    lines until the next keyword.  Flags such as ``quadrupole`` and
    ``Convolution`` carry no value.  ``Green`` selects the multiple-scattering
    solver; its absence means the finite-difference method.
    """
    keywords: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("!"):
            continue
        if stripped.lower() == "end":
            break
        if _is_fdmnes_keyword(stripped):
            current = stripped.lower()
            keywords.setdefault(current, [])
        elif current is not None:
            keywords[current].append(stripped)

    energy_range = " ".join(keywords.get("range", [])) or "unknown"
    radius = keywords.get("radius", [])
    z_absorber = keywords.get("z_absorber", [])

    return {
        "energy_range": energy_range,
        "radius_ang": float(radius[0].split()[0]) if radius else None,
        "z_absorber": int(z_absorber[0].split()[0]) if z_absorber else None,
        "quadrupole": "quadrupole" in keywords,
        "convolved": "convolution" in keywords,
        "method": "green" if "green" in keywords else "finite-difference",
        "keywords": sorted(keywords),
    }


def _is_fdmnes_keyword(line: str) -> bool:
    """Return ``True`` if ``line`` is a keyword rather than a value line.

    A keyword is a single alphabetic token (``Range``, ``quadrupole``,
    ``Cif_file``); value lines are numbers, paths, or several tokens.
    """
    tokens = line.split()
    if len(tokens) != 1:
        return False
    token = tokens[0]
    if token.startswith((".", "/", "-")):
        return False
    return token.replace("_", "").isalpha()


def read_fdmnes_spectrum(path: Path) -> tuple[list[float], list[float]]:
    """Read an FDMNES ``run.txt`` / ``run_conv.txt`` spectrum.

    The two files do not have the same number of header lines: ``run_conv.txt``
    carries only the column-title line, while ``run.txt`` is preceded by a line
    of edge parameters (``E_edge, Z, n_edge, ...``).  Skipping a fixed count --
    the two that work plan section 4.2 suggests -- therefore either drops the
    first data point of ``run_conv.txt`` or, for ``run.txt``, is right only by
    coincidence.  Counting numeric lines instead does not work either: the edge
    parameter line of ``run.txt`` begins with two numbers and would be read as a
    data point at 24350 eV.

    So the data block is anchored on the column-title line (the one naming
    ``Energy``) and every numeric line after it is data.  Files with no title
    line fall back to every numeric line.

    Nothing is normalised or shifted here; that is a run-time decision.
    """
    lines = path.read_text(errors="replace").splitlines()
    start = 0
    for index, raw in enumerate(lines):
        if "energy" in raw.lower() and not _is_numeric_row(raw):
            start = index + 1
            break

    energies: list[float] = []
    mu: list[float] = []
    for raw in lines[start:]:
        tokens = raw.split()
        if len(tokens) < 2:
            continue
        try:
            energy, value = float(tokens[0]), float(tokens[1])
        except ValueError:
            continue
        energies.append(energy)
        mu.append(value)
    if not energies:
        raise ParseError("no numeric spectrum rows in " + str(path))
    return energies, mu


def _is_numeric_row(line: str) -> bool:
    """Return ``True`` if the first two tokens of ``line`` are both numbers."""
    tokens = line.split()
    if len(tokens) < 2:
        return False
    try:
        float(tokens[0])
        float(tokens[1])
    except ValueError:
        return False
    return True


# ==========================================================================
# VASP parsing (work plan section 5.3)
# ==========================================================================

#: INCAR keys this script lifts into kvps, mapped to their column names.
_INCAR_KEYS = {
    "ENCUT": "encut_ev",
    "EB_K": "eb_k",
}


def parse_incar(text: str) -> dict[str, Any]:
    """Parse the INCAR keys that ``performance.db`` records.

    Returns ``encut_ev``, ``eb_k``, ``functional`` (from ``GGA`` / ``METAGGA``)
    and ``lsol`` (``True`` when VASPsol was switched on), omitting any key that
    the INCAR does not set.
    """
    out: dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.split("#")[0].split("!")[0].strip()
        if "=" not in line:
            continue
        for item in line.split(";"):
            if "=" not in item:
                continue
            key, value = (part.strip() for part in item.split("=", 1))
            upper = key.upper()
            if upper in _INCAR_KEYS:
                try:
                    out[_INCAR_KEYS[upper]] = float(value.split()[0])
                except (ValueError, IndexError):
                    pass
            elif upper in ("GGA", "METAGGA"):
                out["functional"] = value.split()[0]
            elif upper == "LSOL":
                out["lsol"] = value.split()[0].upper().lstrip(".").startswith("T")
    return out


#: VASP echoes the plane-wave cut-off it actually used, e.g.
#: ``   ENCUT  =  600.0 eV  44.10 Ry ...``
_OUTCAR_ENCUT = re.compile(r"ENCUT\s*=\s*(\d+\.?\d*)\s*eV")

#: ``   GGA     =    BF    GGA type``
_OUTCAR_GGA = re.compile(r"GGA\s*=\s*(\S+)")

#: ``   EB_K   =   80.00`` (VASPsol)
_OUTCAR_EB_K = re.compile(r"EB_K\s*=\s*(\d+\.?\d*)")


def parse_outcar_settings(outcar: Path) -> dict[str, Any]:
    """Read the calculation settings VASP echoes into the head of an OUTCAR.

    Used as a fallback where the INCAR is not next to the OUTCAR -- which does
    happen in the formation-energy backups -- and as the more authoritative
    source in general, since this is what VASP actually ran with rather than
    what it was asked for.

    Only the header is scanned; an OUTCAR is tens of megabytes and the settings
    are all printed before the first ionic step.
    """
    out: dict[str, Any] = {}
    with outcar.open(errors="replace") as handle:
        for index, line in enumerate(handle):
            if index > 1000:
                break
            if "encut_ev" not in out:
                match = _OUTCAR_ENCUT.search(line)
                if match:
                    out["encut_ev"] = float(match.group(1))
            if "functional" not in out and "GGA type" in line:
                match = _OUTCAR_GGA.search(line)
                if match:
                    out["functional"] = match.group(1)
            if "eb_k" not in out:
                match = _OUTCAR_EB_K.search(line)
                if match:
                    out["eb_k"] = float(match.group(1))
    return out


def read_kpoints(path: Path) -> str | None:
    """Return the k-point mesh line of a KPOINTS file, or ``None``."""
    if not path.is_file():
        return None
    lines = [l.strip() for l in path.read_text(errors="replace").splitlines()]
    # Line 0 comment, line 1 number of points (0 = automatic), line 2 scheme,
    # line 3 the mesh.  An explicit list has no single mesh line.
    if len(lines) >= 4 and lines[1].split()[:1] == ["0"]:
        return lines[3]
    return lines[3] if len(lines) >= 4 else None


def vasp_program_version(outcar: Path) -> str:
    """Return the VASP version from the first line of an OUTCAR."""
    with outcar.open(errors="replace") as handle:
        first = handle.readline().strip()
    return first.split()[0] if first else "VASP"


def harmonic_corrections(
    vib_energies_ev: Sequence[float], temperature_k: float
) -> dict[str, float]:
    """Return ZPE, the integrated heat capacity and TS of a harmonic adsorbate.

    Uses :class:`ase.thermochemistry.HarmonicThermo`, which is also what the
    runtime uses, so the cached values in the database and the recomputed ones
    agree when the temperatures agree.  These values are a convenience only: the
    runtime recomputes them at the input file's experiment temperature from
    ``data["vib_energies_ev"]``.
    """
    from ase.thermochemistry import HarmonicThermo

    thermo = HarmonicThermo(list(vib_energies_ev))
    zpe = thermo.get_ZPE_correction()
    # HarmonicThermo.get_internal_energy returns ZPE + the thermal term.
    internal = thermo.get_internal_energy(temperature_k, verbose=False)
    entropy = thermo.get_entropy(temperature_k, verbose=False)
    return {
        "zpe_ev": float(zpe),
        "cp_ev": float(internal - zpe),
        "ts_ev": float(temperature_k * entropy),
    }


def read_vibrational_energies(outcar: Path) -> list[float]:
    """Return the real harmonic vibrational energies in eV from a VASP OUTCAR.

    Imaginary modes (which VASP prints as ``f/i=``) are dropped and reported by
    the caller.  Energies come from the ``meV`` column, converted to eV.
    """
    real: list[float] = []
    imaginary = 0
    for raw in outcar.read_text(errors="replace").splitlines():
        if "THz" not in raw or "meV" not in raw:
            continue
        if "f/i=" in raw:
            imaginary += 1
            continue
        tokens = raw.split()
        try:
            mev = float(tokens[tokens.index("meV") - 1])
        except (ValueError, IndexError):
            continue
        real.append(mev / 1000.0)
    if not real:
        raise ParseError("no vibrational frequencies found in " + str(outcar))
    if imaginary:
        _warn(
            str(imaginary) + " imaginary mode(s) dropped from " + str(outcar)
            + "; the harmonic corrections use the real modes only"
        )
    return real


def read_vibration_summary(path: Path) -> list[float]:
    """Return the real harmonic vibrational energies in eV from an ASE summary.

    This is the ``vibration.txt`` / ``vib.txt`` written by
    :meth:`ase.vibrations.Vibrations.summary` -- a fixed-width table whose
    second column is meV and whose imaginary modes carry a trailing ``i``::

          #    meV     cm^-1
        ---------------------
          0    6.6i     53.1i
          1    6.3      50.5

    A separate reader from :func:`read_vibrational_energies` because the ORR
    adsorbate runs have no VASP frequency table at all: their modes were
    computed by ASE finite differences, so ``OUTCAR.vib`` holds none and the
    numbers exist only here and in the ``vib.*.traj`` files.

    Imaginary modes are **dropped** with a warning, per work plan section 5.3
    and Ronan's ruling of 2026-09-15.  The baseline's own per-directory
    ``thermo.py`` instead strips the ``i`` and treats the magnitude as a real
    mode, so the two will not agree to the last meV; that is intended, and the
    report says so.  Near-zero real modes are kept: they are frustrated
    translations and rotations of the adsorbate, and ``HarmonicThermo`` expects
    them.

    **Only the first table is read.**  A rerun appends a second summary to the
    same file rather than replacing it -- ``PdN4C12/oh_on_pd/vibration.txt``
    holds two -- and concatenating them silently doubles the mode count and the
    zero-point energy (0.356 eV would become 0.712 eV there).  A repeated table
    that differs from the first is refused outright, because then the file does
    not say which run is current and no choice here can be defended.

    Raises
    ------
    ParseError
        If no table is found, or if the file holds two tables that disagree.
    """
    tables: list[list[tuple[str, int]]] = []
    current: list[tuple[str, int]] = []
    for raw in path.read_text(errors="replace").splitlines():
        tokens = raw.split()
        if len(tokens) < 2 or not tokens[0].isdigit():
            continue
        index = int(tokens[0])
        if current and index <= current[-1][1]:
            tables.append(current)
            current = []
        current.append((tokens[1], index))
    if current:
        tables.append(current)
    if not tables:
        raise ParseError("no vibrational frequencies found in " + str(path))

    first = [value for value, _ in tables[0]]
    for extra in tables[1:]:
        if [value for value, _ in extra] != first:
            raise ParseError(
                str(path) + " holds " + str(len(tables)) + " vibration tables that "
                "do not agree; the file does not say which run is current, so it "
                "must be corrected by hand before this row can be built"
            )
    if len(tables) > 1:
        _warn(
            str(path) + " holds " + str(len(tables)) + " identical vibration "
            "tables (a rerun appended rather than replaced); reading the first"
        )

    real: list[float] = []
    imaginary = 0
    for value in first:
        if value.endswith("i"):
            imaginary += 1
            continue
        try:
            real.append(float(value) / 1000.0)
        except ValueError:
            continue
    if not real:
        raise ParseError("no real vibrational frequencies in " + str(path))
    if imaginary:
        _warn(
            str(imaginary) + " imaginary mode(s) dropped from " + str(path)
            + "; only the real modes are stored and used"
        )
    return real


# ==========================================================================
# Database writing
# ==========================================================================


def _warn(message: str) -> None:
    """Print a warning to stderr, prefixed so it is greppable in build logs."""
    print("build_dbs: warning: " + message, file=sys.stderr)


def _open_out(path: Path, append: bool):
    """Open the output database, truncating it unless ``append`` is set."""
    from ase.db import connect

    if path.exists() and not append:
        path.unlink()
    return connect(str(path), use_lock_file=False)


def _write(db, atoms, role: str, kvp: dict[str, Any], data: dict[str, Any] | None = None) -> int:
    """Validate and write one row, returning its id.

    Keys whose value is ``None`` are dropped rather than stored: ASE would
    otherwise refuse them, and an absent optional key is exactly what ``None``
    means here.
    """
    clean = {k: v for k, v in kvp.items() if v is not None}
    schema.validate_row(role, clean, natoms=len(atoms) if atoms is not None else None)
    if not schema.is_relative_source_path(str(clean["source_path"])):
        raise ParseError(
            "refusing to write an absolute source_path: " + str(clean["source_path"])
        )
    return db.write(atoms, data=data or {}, **clean)


# ==========================================================================
# xps sub-command
# ==========================================================================


def build_xps(
    root: Path,
    site_id: str,
    metal: str,
    out: Path,
    *,
    calc_dir: str = "new_vasp_opt_atoms",
    env_map: Mapping[str, str] | None = None,
    cluster_indices: Sequence[int] | None = None,
    env_include: Sequence[str] | None = None,
    include_metal: bool = False,
    append: bool = False,
    path_root: Path | None = None,
) -> int:
    """Walk ``<root>/<cluster>/<calc_dir>/<env>/<run_type>/`` and write XPS rows.

    Parameters
    ----------
    root:
        The site directory, e.g. ``.../paper_PdN4C``.
    site_id:
        The canonical key to write, e.g. ``PdN4C10``.  Directory names are not
        used as keys: the renaming is the caller's decision.
    metal:
        Chemical symbol of the single-atom metal.
    out:
        Path of ``xps_clusters.db``.
    calc_dir:
        The per-cluster calculation directory.  Edge sites use ``minus_1``.
    env_map:
        ``{env_label: env_type}`` overriding the default ``pyridinic``.
    cluster_indices:
        Which cluster directories to read.  Defaults to every numeric directory.
    env_include:
        If given, only these environment labels are read.
    include_metal:
        Also read environments whose excited element is the metal (``pd_1s``).
    append:
        Add to an existing database instead of replacing it.
    path_root:
        The directory ``source_path`` is made relative to; defaults to ``root``.

    Returns
    -------
    int
        The number of rows written.
    """
    from ase.io import read

    base = Path(root)
    rel_to = Path(path_root) if path_root is not None else base
    if not base.is_dir():
        raise ParseError("site root not found: " + str(base))

    indices = (
        list(cluster_indices)
        if cluster_indices is not None
        else sorted(int(p.name) for p in base.iterdir() if p.is_dir() and p.name.isdigit())
    )
    if not indices:
        raise ParseError("no numeric cluster directories under " + str(base))

    db = _open_out(Path(out), append)
    written = 0

    for cluster_index in indices:
        cluster_dir = base / str(cluster_index)
        calc = cluster_dir / calc_dir
        if not calc.is_dir():
            _warn(site_id + ": no " + calc_dir + " under cluster " + str(cluster_index))
            continue

        geometry_file = cluster_dir / "input.xyz"
        if not geometry_file.is_file():
            raise ParseError("cluster geometry not found: " + str(geometry_file))
        atoms = read(str(geometry_file))
        natoms = len(atoms)

        for env_dir in sorted(p for p in calc.iterdir() if p.is_dir()):
            env_label = env_dir.name
            if env_include is not None and env_label not in env_include:
                continue
            if not include_metal and env_label.lower().startswith(metal.lower()):
                continue
            try:
                meta = env_metadata(env_label, env_map)
            except ParseError as exc:
                _warn(site_id + " " + env_label + ": skipped (" + str(exc) + ")")
                continue

            for run_type in schema.XPS_RUN_TYPES:
                run_dir = env_dir / run_type
                if not (run_dir / "ams.results" / "CreateAtoms.out").is_file():
                    continue
                outputs = sorted(run_dir.glob("*_output.out")) or sorted(
                    run_dir.glob("*.out")
                )
                if not outputs:
                    _warn(
                        site_id + " " + env_label + "/" + run_type
                        + ": ran but has no output file"
                    )
                    continue
                parsed = parse_adf_output(outputs[0].read_text(errors="replace"))
                if parsed["bond_energy_ev"] is None:
                    _warn(
                        site_id + " " + env_label + "/" + run_type + " cluster "
                        + str(cluster_index) + ": no bond energy in "
                        + outputs[0].name + "; row skipped"
                    )
                    continue
                if parsed["has_error"]:
                    _warn(
                        site_id + " " + env_label + "/" + run_type + " cluster "
                        + str(cluster_index) + ": " + str(len(parsed["error_lines"]))
                        + " ERROR line(s); row kept with has_error=True"
                    )

                jobs = sorted(run_dir.glob("*.job"))
                job = parse_adf_job(jobs[0].read_text(errors="replace")) if jobs else {}
                if jobs and not job["symbols"]:
                    job = _restart_job(job, jobs[0], env_dir, run_type, site_id, cluster_index)

                kvp = _xps_kvp(
                    site_id=site_id,
                    metal=metal,
                    cluster_index=cluster_index,
                    env_label=env_label,
                    meta=meta,
                    run_type=run_type,
                    parsed=parsed,
                    job=job,
                    atoms=atoms,
                    source=schema.relative_source_path(str(outputs[0]), str(rel_to)),
                )
                _write(db, atoms, "xps_clusters", kvp)
                written += 1

    print(
        "xps: wrote " + str(written) + " row(s) for " + site_id + " to " + str(out)
    )
    return written


def _restart_job(
    job: dict[str, Any],
    job_file: Path,
    env_dir: Path,
    run_type: str,
    site_id: str,
    cluster_index: int,
) -> dict[str, Any]:
    """Fill in the atom list of a restarted ADF run from a sibling run.

    A run restarted with ``LoadSystem`` / ``EngineRestart`` reads its geometry from
    the previous ``ams.rkf`` and so has no ``Atoms`` block to read the cluster size
    and the ``.1``-marked core-excited atom from.  Every run type of one
    environment and cluster is set up on the same geometry with the same excited
    atom, so those are taken from the first sibling run whose job file has them.
    The functional, basis and charge stay this run's own.
    """
    if "loadsystem" not in job_file.read_text(errors="replace").lower():
        return job
    for sibling in schema.XPS_RUN_TYPES:
        if sibling == run_type:
            continue
        for path in sorted((env_dir / sibling).glob("*.job")):
            donor = parse_adf_job(path.read_text(errors="replace"))
            if donor["symbols"]:
                _warn(
                    site_id + " " + env_dir.name + "/" + run_type + " cluster "
                    + str(cluster_index) + ": restarted run (LoadSystem) has no "
                    "Atoms block; atom list and excited atom taken from "
                    + sibling + "/" + path.name
                )
                merged = dict(job)
                for key in ("symbols", "excited_atom_index", "excited_element"):
                    merged[key] = donor[key]
                return merged
    return job


def _xps_kvp(
    *,
    site_id: str,
    metal: str,
    cluster_index: int,
    env_label: str,
    meta: Mapping[str, Any],
    run_type: str,
    parsed: Mapping[str, Any],
    job: Mapping[str, Any],
    atoms: Any,
    source: str,
) -> dict[str, Any]:
    """Assemble the key-value pairs of one ``xps_clusters.db`` row."""
    excited_index = job.get("excited_atom_index")
    if excited_index is None:
        excited_index = meta.get("label_index")
    if excited_index is None:
        raise ParseError(
            site_id + " " + env_label + "/" + run_type + ": cannot determine the "
            "core-excited atom; the job file marks none and the directory name "
            "carries no leading index"
        )
    if (
        meta.get("label_index") is not None
        and job.get("excited_atom_index") is not None
        and meta["label_index"] != job["excited_atom_index"]
    ):
        _warn(
            site_id + " " + env_label + ": directory name says atom "
            + str(meta["label_index"]) + " but the job file marks atom "
            + str(job["excited_atom_index"]) + "; using the job file"
        )
        excited_index = job["excited_atom_index"]

    excited_element = job.get("excited_element")
    if excited_element is None:
        excited_element = atoms.get_chemical_symbols()[int(excited_index)]

    charge = job.get("charge")
    if charge is None:
        charge = parsed.get("charge")
    if charge is None:
        raise ParseError(
            site_id + " " + env_label + "/" + run_type + ": no charge in the job "
            "file or the output"
        )

    symbols = job.get("symbols") or []
    if not symbols:
        raise ParseError(
            site_id + " " + env_label + "/" + run_type + ": the job file has no "
            "Atoms block, so the calculated cluster size cannot be cross-checked "
            "against the stored geometry (work plan rule 4.4.4)"
        )

    kvp: dict[str, Any] = {
        "site_id": site_id,
        "metal": metal,
        "cluster_index": int(cluster_index),
        schema.CALC_NATOMS_KEY: len(symbols),
        "excited_atom_index": int(excited_index),
        "excited_element": str(excited_element),
        "core_level": str(meta["core_level"]),
        "env_label": env_label,
        "env_type": str(meta["env_type"]),
        "run_type": run_type,
        "bond_energy_ev": float(parsed["bond_energy_ev"]),
        "system_charge_e": float(charge),
        "functional": str(job.get("functional", "unknown")),
        "basis": str(job.get("basis", "unknown")),
        "frozen_core": str(parsed.get("frozen_core", "unknown")),
        "program": "ADF",
        "program_version": str(parsed.get("program_version", "unknown")),
        "terminated_normally": bool(parsed["terminated_normally"]),
        "has_error": bool(parsed["has_error"]),
        "cluster_formula": atoms.get_chemical_formula(),
        "source_path": source,
    }
    if run_type == "sp":
        if parsed["homo_alpha_ev"] is None:
            raise ParseError(
                site_id + " " + env_label + ": the sp run has no 'HOMO (eV):' line; "
                "it is needed for the epsilon-max binding energy"
            )
        kvp["homo_alpha_ev"] = float(parsed["homo_alpha_ev"])
        kvp["homo_beta_ev"] = float(parsed["homo_beta_ev"])
    return kvp


# ==========================================================================
# xanes sub-command
# ==========================================================================


def build_xanes(
    root: Path,
    site_id: str,
    metal: str,
    out: Path,
    *,
    absorber: str | None = None,
    edge: str = "K",
    run_dir: str | None = None,
    append: bool = False,
    path_root: Path | None = None,
) -> int:
    """Read one FDMNES run and write its spectrum to ``xanes_periodic.db``.

    The conventional layout is
    ``<root>/fdmnes_converged/fdmnes/<run_dir>/`` holding ``run_conv.txt``,
    ``run.txt``, ``fdmnes_inp.txt`` and ``input.cif``, with the periodic
    geometry at ``<root>/fdmnes_converged/fdmnes/vasp_opt/CONTCAR``.  When
    ``run_dir`` is not given, the single sub-directory holding ``run_conv.txt``
    is used, and an ambiguity is an error rather than a guess.
    """
    from ase.io import read

    base = Path(root)
    rel_to = Path(path_root) if path_root is not None else base
    fdmnes_root = base / "fdmnes_converged" / "fdmnes"
    if not fdmnes_root.is_dir():
        raise ParseError("FDMNES root not found: " + str(fdmnes_root))

    if run_dir is not None:
        run = fdmnes_root / run_dir
    else:
        options = sorted(p.parent for p in fdmnes_root.glob("*/run_conv.txt"))
        if len(options) != 1:
            raise ParseError(
                str(len(options)) + " candidate FDMNES run directories under "
                + str(fdmnes_root) + "; pass --run-dir. Found: "
                + ", ".join(p.name for p in options)
            )
        run = options[0]

    inp = run / "fdmnes_inp.txt"
    if not inp.is_file():
        raise ParseError("fdmnes_inp.txt not found in " + str(run))
    keywords = parse_fdmnes_input(inp.read_text(errors="replace"))

    energies, mu = read_fdmnes_spectrum(run / "run_conv.txt")
    data: dict[str, Any] = {"energy_ev": energies, "mu": mu}
    raw = run / "run.txt"
    if raw.is_file():
        raw_energies, raw_mu = read_fdmnes_spectrum(raw)
        data[schema.XANES_DATA_RAW_KEY] = raw_mu
        data["energy_ev_raw"] = raw_energies

    contcar = fdmnes_root / "vasp_opt" / "CONTCAR"
    cif = run / "input.cif"
    if contcar.is_file():
        atoms = read(str(contcar))
        structure_source = contcar
    elif cif.is_file():
        atoms = read(str(cif))
        structure_source = cif
    else:
        raise ParseError(
            "no periodic structure for " + site_id + ": neither "
            + str(contcar) + " nor " + str(cif) + " exists"
        )

    z_absorber = keywords.get("z_absorber")
    absorber_element = absorber or _element_from_z(z_absorber) or metal

    kvp = {
        "site_id": site_id,
        "metal": metal,
        "absorber_element": absorber_element,
        "edge": edge,
        "program": "FDMNES",
        "program_version": _fdmnes_version(run),
        "method": str(keywords["method"]),
        "radius_ang": float(keywords["radius_ang"]) if keywords["radius_ang"] is not None else None,
        "energy_range": str(keywords["energy_range"]),
        "quadrupole": bool(keywords["quadrupole"]),
        "convolved": bool(keywords["convolved"]),
        "z_absorber": int(z_absorber) if z_absorber is not None else None,
        "source_path": schema.relative_source_path(str(run), str(rel_to)),
    }
    db = _open_out(Path(out), append)
    _write(db, atoms, "xanes_periodic", kvp, data)
    print(
        "xanes: wrote " + site_id + " (" + str(len(energies)) + " points, geometry from "
        + structure_source.name + ") to " + str(out)
    )
    return 1


def _element_from_z(z: int | None) -> str | None:
    """Return the chemical symbol of atomic number ``z``, or ``None``."""
    if z is None:
        return None
    from ase.data import chemical_symbols

    if 0 < int(z) < len(chemical_symbols):
        return chemical_symbols[int(z)]
    return None


def _fdmnes_version(run: Path) -> str:
    """Return the FDMNES version from ``run_bav.txt`` if it records one."""
    bav = run / "run_bav.txt"
    if bav.is_file():
        for raw in bav.read_text(errors="replace").splitlines()[:40]:
            if "FDMNES" in raw.upper() and "version" in raw.lower():
                return raw.strip()
    return "FDMNES (version not recorded in the output)"


# ==========================================================================
# perf sub-command
# ==========================================================================


def build_performance(
    manifest_path: Path,
    out: Path,
    *,
    root: Path | None = None,
    corr_temperature_k: float | None = None,
    append: bool = False,
    path_root: Path | None = None,
    reference_root: Path | None = None,
    adsorbate_root: Path | None = None,
) -> int:
    """Write ``performance.db`` rows from a manifest (work plan section 5.3).

    VASP directory layouts vary too much to walk, so this sub-command is driven
    by a YAML manifest listing every OUTCAR and, where no vibrational
    calculation exists, the thermal corrections and the temperature at which
    they were evaluated.
    """
    import yaml
    from ase.io import read

    manifest = yaml.safe_load(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ParseError("manifest " + str(manifest_path) + " is not a YAML mapping")

    base = Path(root) if root is not None else Path(manifest_path).parent
    rel_to = Path(path_root) if path_root is not None else base
    # Shared references need not live under --root: the sites come from one
    # group's backups and the graphene sheet from another's project tree.  When
    # --reference-root is given, reference paths resolve against it and their
    # source_path is recorded relative to it, so the manifest itself never has
    # to name a machine (work plan section 2).
    ref_base = Path(reference_root) if reference_root is not None else base
    ref_rel_to = Path(reference_root) if reference_root is not None else rel_to
    # The ORR adsorbate runs are site rows but live in a third tree again
    # (paper1_pt_pd/calcs/normal_algo_Pd), so an entry says which root it means
    # rather than the code guessing from the adsorbate name.
    ads_base = Path(adsorbate_root) if adsorbate_root is not None else base
    ads_rel_to = Path(adsorbate_root) if adsorbate_root is not None else rel_to
    roots = {
        "site": (base, rel_to),
        "reference": (ref_base, ref_rel_to),
        "adsorbate": (ads_base, ads_rel_to),
    }
    default_temp = (
        corr_temperature_k
        if corr_temperature_k is not None
        else manifest.get("corr_temperature_k")
    )

    db = _open_out(Path(out), append)
    written = 0

    for entry in _manifest_entries(manifest):
        is_reference = entry.pop(_REFERENCE_FLAG, False)
        which = str(entry.pop(_ROOT_KEY, "reference" if is_reference else "site"))
        if which not in roots:
            raise ParseError(
                str(entry.get("site_id")) + "/" + str(entry.get("adsorbate"))
                + ": unknown root " + repr(which) + "; expected one of "
                + ", ".join(sorted(roots))
            )
        entry_base, entry_rel_to = roots[which]
        kvp, atoms, data = _performance_row(
            entry, entry_base, entry_rel_to, default_temp, read
        )
        _write(db, atoms, "performance", kvp, data)
        written += 1

    print("perf: wrote " + str(written) + " row(s) to " + str(out))
    return written


#: Private marker set on flattened reference entries so that ``build_performance``
#: can resolve their paths against --reference-root.  Stripped before the entry
#: reaches ``_performance_row``, so it never becomes a database column.
_REFERENCE_FLAG = "_is_reference"

#: Optional manifest key naming which root an entry's paths resolve against:
#: ``site`` (--root), ``reference`` (--reference-root) or ``adsorbate``
#: (--adsorbate-root).  Defaults to ``reference`` for a ``references:`` entry
#: and ``site`` otherwise.  Stripped before the entry reaches
#: ``_performance_row``, so it never becomes a database column.
_ROOT_KEY = "root"


def _manifest_entries(manifest: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield flattened manifest entries, merging the top-level defaults in.

    ``entries`` describe the catalyst site; ``references`` describe gas
    molecules and bulk references and are forced to ``site_id = "_ref"``.
    """
    defaults = {
        key: manifest[key]
        for key in ("site_id", "metal", "functional", "program", "program_version")
        if key in manifest
    }
    for entry in manifest.get("entries") or []:
        merged = dict(defaults)
        merged.update(entry)
        yield merged
    for entry in manifest.get("references") or []:
        merged = dict(defaults)
        merged.update(entry)
        merged["site_id"] = schema.REFERENCE_SITE_ID
        merged.setdefault("solvation", "vacuum")
        merged[_REFERENCE_FLAG] = True
        yield merged


def _performance_row(
    entry: Mapping[str, Any],
    base: Path,
    rel_to: Path,
    default_temp: float | None,
    read: Any,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Turn one manifest entry into ``(kvp, atoms, data)``."""
    adsorbate = str(entry.get("adsorbate", "clean"))
    site_id = str(entry.get("site_id", schema.REFERENCE_SITE_ID))
    solvation = str(entry.get("solvation", "vacuum"))

    incar_extra: dict[str, Any] = {}
    data: dict[str, Any] = {}
    atoms = None
    source: str

    outcar_spec = entry.get("outcar")
    if outcar_spec is not None:
        outcar = _resolve(base, outcar_spec)
        if not outcar.is_file():
            raise ParseError("OUTCAR not found for " + site_id + "/" + adsorbate + ": " + str(outcar))
        atoms = read(str(outcar))
        energy_ev = float(atoms.get_potential_energy())
        incar_extra = parse_outcar_settings(outcar)
        incar = outcar.parent / _incar_name(outcar)
        if incar.is_file():
            # The INCAR wins where both speak: it names LSOL, which the OUTCAR
            # header does not always echo.
            incar_extra.update(parse_incar(incar.read_text(errors="replace")))
        else:
            _warn(
                site_id + "/" + adsorbate + ": no " + _incar_name(outcar)
                + " next to " + outcar.name + "; settings taken from the OUTCAR "
                "header instead"
            )
        kpoints = read_kpoints(outcar.parent / "KPOINTS")
        if kpoints is not None:
            incar_extra["kpoints"] = kpoints
        incar_extra["program_version"] = vasp_program_version(outcar)
        source = schema.relative_source_path(str(outcar), str(rel_to))
    elif "energy_ev" in entry:
        energy_ev = float(entry["energy_ev"])
        atoms = _reference_atoms(entry, adsorbate)
        source = str(entry.get("source_path", "manifest:" + adsorbate))
    else:
        raise ParseError(
            site_id + "/" + adsorbate + ": manifest entry has neither 'outcar' nor "
            "'energy_ev'"
        )

    if not schema.is_relative_source_path(source):
        raise ParseError(
            site_id + "/" + adsorbate + ": source_path " + repr(source) + " is not "
            "relative; a shipped database must not carry the build machine's "
            "directory layout (work plan section 8, question 3)"
        )

    lsol = incar_extra.pop("lsol", None)
    if lsol is not None and bool(lsol) != (solvation == "implicit"):
        _warn(
            site_id + "/" + adsorbate + ": manifest says solvation=" + solvation
            + " but the INCAR sets LSOL=" + str(lsol)
        )

    thermal, vib = _thermal_corrections(entry, base, default_temp, site_id, adsorbate)
    if vib:
        data[schema.PERFORMANCE_DATA_VIB_KEY] = vib

    kvp: dict[str, Any] = {
        "site_id": site_id,
        "metal": str(entry.get("metal", "none")),
        "adsorbate": adsorbate,
        "solvation": solvation,
        "energy_ev": energy_ev,
        "functional": str(entry.get("functional", incar_extra.pop("functional", "unknown"))),
        "program": str(entry.get("program", "VASP")),
        "source_path": source,
    }
    incar_extra.pop("functional", None)
    kvp.update(incar_extra)
    for key in ("program_version", "encut_ev", "kpoints", "eb_k"):
        if key in entry:
            kvp[key] = entry[key]
    kvp.update(thermal)

    for key in ("geometry", "symmetry_number", "spin"):
        if key in entry:
            kvp[key] = entry[key]

    if kvp.get("encut_ev") is not None:
        kvp["encut_ev"] = float(kvp["encut_ev"])
    if kvp.get("symmetry_number") is not None:
        kvp["symmetry_number"] = int(kvp["symmetry_number"])
    if kvp.get("spin") is not None:
        kvp["spin"] = float(kvp["spin"])
    return kvp, atoms, data


def _incar_name(outcar: Path) -> str:
    """Return the INCAR name matching an OUTCAR suffix, e.g. ``INCAR.opt_sol``."""
    suffix = outcar.name[len("OUTCAR"):]
    return "INCAR" + suffix


def _resolve(base: Path, spec: Any) -> Path:
    """Resolve a manifest path against ``base`` unless it is already absolute."""
    path = Path(str(spec))
    return path if path.is_absolute() else base / path


def _reference_atoms(entry: Mapping[str, Any], adsorbate: str) -> Any:
    """Build the structure of a reference given by energy alone.

    Gas references name a molecule ASE knows (``H2``, ``N2``, ``NH3``, ``H2O``);
    a bulk chemical potential such as ``Pd_ref`` becomes a single atom of that
    element.  The structure is stored so that the runtime can evaluate ideal-gas
    thermochemistry without a second source of geometry.
    """
    from ase import Atoms
    from ase.build import molecule

    formula = str(entry.get("formula", adsorbate))
    try:
        return molecule(formula)
    except (KeyError, ValueError, NotImplementedError):
        pass
    element = formula.split("_")[0]
    try:
        return Atoms(element)
    except (KeyError, ValueError):
        raise ParseError(
            "reference " + repr(adsorbate) + " is given by energy_ev but its "
            "structure cannot be built; add 'formula:' or 'outcar:' to the manifest"
        ) from None


def _thermal_corrections(
    entry: Mapping[str, Any],
    base: Path,
    default_temp: float | None,
    site_id: str,
    adsorbate: str,
) -> tuple[dict[str, Any], list[float]]:
    """Return the cached thermal kvps and the vibrational energies of an entry.

    A ``vib_outcar`` (VASP frequency table) or ``vib_summary`` (the
    ``vibration.txt`` an ASE :class:`~ase.vibrations.Vibrations` run writes) is
    parsed and the corrections computed with
    :class:`~ase.thermochemistry.HarmonicThermo`; otherwise the manifest must
    supply them together with ``corr_temperature_k``.  Nothing is defaulted
    silently: an entry that gives corrections without a temperature is an error,
    because the runtime has no way to know what the numbers mean.

    **A gas reference caches no ``ts_ev`` and no ``dg_corr_ev``**, even when its
    modes are read from a file.  A row that declares ``geometry`` is one the
    runtime must evaluate with :class:`~ase.thermochemistry.IdealGasThermo` at
    the temperature and pressure actually asked for -- the translational and
    rotational entropy of a free molecule is not a constant that survives being
    cached, and these references are used at the synthesis temperature (900 C)
    as well as at the experiment temperature.  Writing a harmonic ``ts_ev``
    here would hand the runtime a plausible wrong number to prefer.  The real
    modes are still stored, because ``IdealGasThermo`` needs them.

    ``vib_modes_only`` is the third spelling and the narrowest: it stores the
    modes of a vibration summary and computes **nothing** from them, leaving
    whatever ``zpe_ev``/``h0_ev`` the entry gives untouched.  It exists for the
    three baseline gas references -- H2, N2, NH3 -- whose cached corrections are
    the rounded values the published formation energies were built from and
    cannot be recomputed without moving them (recomputing H2's ZPE from 0.27 to
    0.282 eV moves every Delta G_f by about 0.19 eV through mu_N), while Phase 6
    still needs the real modes to evaluate an ideal-gas free energy at an
    arbitrary temperature and pressure.  The row then deliberately carries a
    cached ZPE and a set of modes that do not quite agree; the difference is the
    baseline's rounding, it is 8 meV in G(H2), and the report says which half of
    the package used which.
    """
    vib: list[float] = []
    thermal: dict[str, Any] = {}
    is_gas_reference = entry.get("geometry") is not None

    if "vib_modes_only" in entry:
        if "vib_outcar" in entry or "vib_summary" in entry:
            raise ParseError(
                site_id + "/" + adsorbate + ": vib_modes_only cannot be combined "
                "with vib_summary or vib_outcar; they disagree about whether the "
                "corrections are read from the modes or given in the manifest"
            )
        vib = read_vibration_summary(_resolve(base, entry["vib_modes_only"]))

    if "vib_outcar" in entry or "vib_summary" in entry:
        temperature = float(
            entry.get("corr_temperature_k", default_temp)
            if entry.get("corr_temperature_k", default_temp) is not None
            else _require_temperature(site_id, adsorbate)
        )
        if "vib_summary" in entry:
            vib = read_vibration_summary(_resolve(base, entry["vib_summary"]))
        else:
            vib = read_vibrational_energies(_resolve(base, entry["vib_outcar"]))
        computed = harmonic_corrections(vib, temperature)
        if is_gas_reference:
            computed = {k: v for k, v in computed.items() if k != "ts_ev"}
        thermal.update(computed)
        thermal["corr_temperature_k"] = temperature
    else:
        given = {k: entry[k] for k in ("zpe_ev", "cp_ev", "ts_ev") if k in entry}
        if "h0_ev" in entry and "cp_ev" not in given:
            # Gas references in the baseline record the standard enthalpy
            # H(298) - H(0) rather than a heat-capacity integral; it plays the
            # same role in G = E + ZPE + Cp - TS.
            given["cp_ev"] = float(entry["h0_ev"])
        if given:
            temperature = entry.get("corr_temperature_k", default_temp)
            if temperature is None:
                raise ParseError(
                    site_id + "/" + adsorbate + ": thermal corrections are given "
                    "without corr_temperature_k; the temperature at which they were "
                    "evaluated is required (work plan section 4.3)"
                )
            thermal.update({k: float(v) for k, v in given.items()})
            thermal["corr_temperature_k"] = float(temperature)

    if is_gas_reference:
        thermal.pop("ts_ev", None)
    if {"zpe_ev", "cp_ev", "ts_ev"}.issubset(thermal):
        thermal["dg_corr_ev"] = (
            float(thermal["zpe_ev"]) + float(thermal["cp_ev"]) - float(thermal["ts_ev"])
        )
    return thermal, vib


def _require_temperature(site_id: str, adsorbate: str) -> float:
    """Raise: a vibrational entry reached this point without a temperature."""
    raise ParseError(
        site_id + "/" + adsorbate + ": a vib_outcar needs --corr-temperature-k or "
        "corr_temperature_k in the manifest"
    )


# ==========================================================================
# sites sub-command — rebuild a whole paper from one YAML description
# ==========================================================================


def build_sites(sites_path: Path, root: Path, out_dir: Path) -> int:
    """Build all three databases from a sites YAML file.

    The YAML names, per site, the source directory relative to ``root``, the
    canonical ``site_id``, the ADF calculation directory, the cluster indices
    and the environment type map.  Nothing about a particular paper is hard-coded
    in this script; ``scripts/pd_paper_sites.yaml`` is the description of the
    nine Pd sites of ChemSusChem 2026, 19:e71026.
    """
    import yaml

    spec = yaml.safe_load(Path(sites_path).read_text(encoding="utf-8"))
    if not isinstance(spec, Mapping):
        raise ParseError("sites file " + str(sites_path) + " is not a YAML mapping")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xps_out = out_dir / schema.DB_ROLES["xps_clusters"]
    xanes_out = out_dir / schema.DB_ROLES["xanes_periodic"]

    metal = str(spec.get("metal", ""))
    edge = str(spec.get("edge", "K"))
    absorber = spec.get("absorber", metal)
    total = 0

    # Truncate both outputs once, up front, and append from then on.  Deciding
    # per site from the loop index looks equivalent but is not: if the first
    # site in the YAML has no ``xps:`` block, nothing ever truncates
    # xps_clusters.db and a stale database is silently appended to.
    for path in (xps_out, xanes_out):
        if path.exists():
            path.unlink()

    for site in spec.get("sites") or []:
        site_id = str(site["site_id"])
        site_root = Path(root) / str(site["path"])
        xps_spec = site.get("xps")
        if xps_spec:
            total += build_xps(
                site_root,
                site_id,
                metal,
                xps_out,
                calc_dir=str(xps_spec.get("calc_dir", "new_vasp_opt_atoms")),
                env_map=xps_spec.get("env_map"),
                cluster_indices=xps_spec.get("cluster_indices"),
                env_include=xps_spec.get("env_include"),
                append=True,
                path_root=Path(root),
            )
        if site.get("xanes", True):
            xanes_spec = site.get("xanes") if isinstance(site.get("xanes"), Mapping) else {}
            total += build_xanes(
                site_root,
                site_id,
                metal,
                xanes_out,
                absorber=str(xanes_spec.get("absorber", absorber)),
                edge=str(xanes_spec.get("edge", edge)),
                run_dir=xanes_spec.get("run_dir"),
                append=True,
                path_root=Path(root),
            )

    print("sites: wrote " + str(total) + " row(s) across 2 database(s) in " + str(out_dir))
    return total


# ==========================================================================
# check sub-command (work plan section 5.4)
# ==========================================================================


def run_check(paths: Sequence[str]) -> int:
    """Apply the section 4.4 integrity rules and print the per-site table.

    Returns the process exit code: 1 on any hard violation, 0 otherwise.
    """
    roles = _classify(paths)
    missing = [role for role in schema.DB_ROLES if role not in roles]
    if missing:
        raise ParseError(
            "check needs all three databases; missing: " + ", ".join(sorted(missing))
            + ". Name them " + ", ".join(schema.DB_ROLES.values())
            + " or pass --role."
        )
    report = link.check_databases(
        roles["xps_clusters"], roles["xanes_periodic"], roles["performance"]
    )
    print(schema.format_report(report))
    return 0 if report.ok else 1


def _classify(paths: Sequence[str]) -> dict[str, str]:
    """Map each given database path to its role by file name, then by content.

    Delegates to the package so that this script and ``sacdip db`` cannot drift
    apart on what counts as which database; the script already imports the
    package for the schema and the integrity rules.
    """
    roles: dict[str, str] = {}
    for path in paths:
        try:
            role = cli.guess_role(path)
        except query.DatabaseError as exc:
            raise ParseError(str(exc)) from None
        if role in roles:
            raise ParseError(
                "two databases classified as " + role + ": " + roles[role] + " and " + path
            )
        roles[role] = path
    return roles


# ==========================================================================
# Command line
# ==========================================================================


def _load_yaml(path: str | None) -> dict[str, Any] | None:
    """Load a YAML mapping, or return ``None`` when ``path`` is ``None``."""
    if path is None:
        return None
    import yaml

    loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if loaded is not None and not isinstance(loaded, Mapping):
        raise ParseError(str(path) + " is not a YAML mapping")
    return dict(loaded or {})


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for this script."""
    parser = argparse.ArgumentParser(
        prog="build_dbs.py",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", metavar="<sub-command>", required=True)

    p_xps = sub.add_parser("xps", help="extract ADF delta-SCF cluster runs")
    p_xps.add_argument("--root", required=True, help="the site directory")
    p_xps.add_argument("--site-id", required=True, help="canonical site key to write")
    p_xps.add_argument("--metal", required=True, help="single-atom metal symbol")
    p_xps.add_argument("--out", required=True, help="output xps_clusters.db")
    p_xps.add_argument("--calc-dir", default="new_vasp_opt_atoms")
    p_xps.add_argument("--env-map", default=None, help="YAML {env_label: env_type}")
    p_xps.add_argument(
        "--cluster-indices", default=None, help="comma-separated cluster indices"
    )
    p_xps.add_argument(
        "--env-include", default=None, help="comma-separated environment labels"
    )
    p_xps.add_argument("--include-metal", action="store_true")
    p_xps.add_argument("--append", action="store_true")
    p_xps.add_argument("--path-root", default=None, help="base for relative source_path")

    p_xanes = sub.add_parser("xanes", help="extract an FDMNES periodic spectrum")
    p_xanes.add_argument("--root", required=True)
    p_xanes.add_argument("--site-id", required=True)
    p_xanes.add_argument("--metal", required=True)
    p_xanes.add_argument("--out", required=True)
    p_xanes.add_argument("--absorber", default=None)
    p_xanes.add_argument("--edge", default="K")
    p_xanes.add_argument("--run-dir", default=None)
    p_xanes.add_argument("--append", action="store_true")
    p_xanes.add_argument("--path-root", default=None)

    p_perf = sub.add_parser("perf", help="extract VASP energies via a manifest")
    p_perf.add_argument("--manifest", required=True)
    p_perf.add_argument("--out", required=True)
    p_perf.add_argument("--root", default=None, help="base for relative manifest paths")
    p_perf.add_argument("--corr-temperature-k", type=float, default=None)
    p_perf.add_argument("--append", action="store_true")
    p_perf.add_argument("--path-root", default=None)
    p_perf.add_argument(
        "--reference-root",
        default=None,
        help="base for the paths of shared reference calculations, when they "
        "live outside --root (e.g. the graphene sheet)",
    )
    p_perf.add_argument(
        "--adsorbate-root",
        default=None,
        help="base for the paths of entries marked 'root: adsorbate' -- the ORR "
        "intermediate runs, which live outside --root again",
    )

    p_sites = sub.add_parser("sites", help="build xps and xanes for a whole paper")
    p_sites.add_argument("--sites", required=True, help="YAML site description")
    p_sites.add_argument("--root", required=True, help="base of the site paths")
    p_sites.add_argument("--out-dir", default=".")

    p_check = sub.add_parser("check", help="cross-database integrity (section 4.4)")
    p_check.add_argument("databases", nargs="+")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point.  Returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "xps":
            indices = (
                [int(v) for v in args.cluster_indices.split(",")]
                if args.cluster_indices
                else None
            )
            envs = args.env_include.split(",") if args.env_include else None
            build_xps(
                Path(args.root),
                args.site_id,
                args.metal,
                Path(args.out),
                calc_dir=args.calc_dir,
                env_map=_load_yaml(args.env_map),
                cluster_indices=indices,
                env_include=envs,
                include_metal=args.include_metal,
                append=args.append,
                path_root=Path(args.path_root) if args.path_root else None,
            )
        elif args.command == "xanes":
            build_xanes(
                Path(args.root),
                args.site_id,
                args.metal,
                Path(args.out),
                absorber=args.absorber,
                edge=args.edge,
                run_dir=args.run_dir,
                append=args.append,
                path_root=Path(args.path_root) if args.path_root else None,
            )
        elif args.command == "perf":
            build_performance(
                Path(args.manifest),
                Path(args.out),
                root=Path(args.root) if args.root else None,
                corr_temperature_k=args.corr_temperature_k,
                append=args.append,
                path_root=Path(args.path_root) if args.path_root else None,
                reference_root=(
                    Path(args.reference_root) if args.reference_root else None
                ),
                adsorbate_root=(
                    Path(args.adsorbate_root) if args.adsorbate_root else None
                ),
            )
        elif args.command == "sites":
            build_sites(Path(args.sites), Path(args.root), Path(args.out_dir))
        elif args.command == "check":
            return run_check(args.databases)
    except (ParseError, schema.SchemaError, query.DatabaseError) as exc:
        print("build_dbs: error: " + str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
