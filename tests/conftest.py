"""Shared fixtures and helpers for the ``sacdip`` test suite."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Directory holding the small fixture files copied from real output."""
    return DATA


@pytest.fixture(scope="session")
def examples_dir() -> Path:
    """The shipped ``examples/pdnc/`` directory.

    The experimental spectra *and the three databases* are read from here
    rather than copied into ``tests/data/``: they are the files a user actually
    runs against, and a second copy could drift from the shipped one without
    any test noticing.  ``tests/data/`` keeps only the small parser fixtures --
    excerpts of raw ADF and FDMNES output that no user ever sees.
    """
    return REPO_ROOT / "examples" / "pdnc"


@pytest.fixture(scope="session")
def db_dir(examples_dir: Path) -> Path:
    """Where the three shipped ASE databases live.

    Separate from :func:`examples_dir` only so that a test which needs the
    databases says so; they moved once already (Phase 5, out of ``tests/data/``
    so that ``sacdip run examples/pdnc/input.yaml`` needs nothing outside
    ``examples/``) and naming the dependency keeps the next move to one line.
    """
    return examples_dir


@pytest.fixture(scope="session")
def build_dbs():
    """Import ``scripts/build_dbs.py`` as a module.

    The extraction script is deliberately not part of the installed package
    (work plan section 5: it is a build-time tool), so it is loaded by path.  It
    is registered in :data:`sys.modules` before execution because module-level
    ``dataclass`` and ``typing`` machinery looks itself up there.
    """
    path = REPO_ROOT / "scripts" / "build_dbs.py"
    spec = importlib.util.spec_from_file_location("sacdip_build_dbs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def xps_row(**overrides: Any) -> dict[str, Any]:
    """Return a valid ``xps_clusters`` kvp mapping, with overrides applied.

    Keys set to ``None`` in ``overrides`` are deleted, so a test can express
    "this row is missing ``env_type``" without rebuilding the whole mapping.
    """
    row: dict[str, Any] = {
        "site_id": "SiteA",
        "metal": "Pd",
        "cluster_index": 1,
        "calc_natoms": 57,
        "excited_atom_index": 1,
        "excited_element": "N",
        "core_level": "1s",
        "env_label": "n_1s",
        "env_type": "pyridinic",
        "run_type": "hole",
        "bond_energy_ev": -65.83968962,
        "system_charge_e": 1.0,
        "functional": "B3LYP",
        "basis": "ZORA/TZP",
        "frozen_core": "Frozen Orbital(s)",
        "program": "ADF",
        "program_version": "AMS 2023.101",
        "terminated_normally": True,
        "source_path": "site/1/n_1s/hole/hole_output.out",
    }
    return _apply(row, overrides)


def xanes_row(**overrides: Any) -> dict[str, Any]:
    """Return a valid ``xanes_periodic`` kvp mapping, with overrides applied."""
    row: dict[str, Any] = {
        "site_id": "SiteA",
        "metal": "Pd",
        "absorber_element": "Pd",
        "edge": "K",
        "program": "FDMNES",
        "program_version": "FDMNES 2023",
        "method": "finite-difference",
        "radius_ang": 6.0,
        "energy_range": "-10. 0.1 100",
        "quadrupole": True,
        "convolved": True,
        "source_path": "site/fdmnes/run",
    }
    return _apply(row, overrides)


def performance_row(**overrides: Any) -> dict[str, Any]:
    """Return a valid ``performance`` kvp mapping, with overrides applied."""
    row: dict[str, Any] = {
        "site_id": "SiteA",
        "metal": "Pd",
        "adsorbate": "clean",
        "solvation": "vacuum",
        "energy_ev": -123.456,
        "functional": "BEEF-vdW",
        "program": "VASP",
        "source_path": "site/OUTCAR.opt",
    }
    return _apply(row, overrides)


def _apply(row: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply overrides to a row template; ``None`` deletes the key."""
    for key, value in overrides.items():
        if value is None:
            row.pop(key, None)
        else:
            row[key] = value
    return row
