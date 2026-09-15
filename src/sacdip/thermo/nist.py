"""Gas-phase Gibbs free energies from experimental NIST heat-capacity tables.

The synthesis thermodynamics of the identification procedure (PDF section 2.1.1)
needs G(H2, T), G(N2, T) and G(NH3, T) at the synthesis temperature, which for
the Pd case is 900 degC.  The published analysis does not compute those from a
vibrational partition function; it takes the temperature dependence from the
experimental gas-phase tables of NIST (paper reference 29) and adds it to the
DFT total energy:

    G(gas, T) = E_DFT + ZPE + [H(T) - H(0)] - T * S(T)         (PDF section 2.1.1)

This module holds those tables verbatim from the baseline ``thermo_data.py`` and
evaluates that expression.  ``E_DFT``, ``ZPE`` and the enthalpy offset are *not*
here: they are properties of a particular calculation and come from the
``_ref`` rows of ``performance.db`` (work plan section 4.3).  Only the tables,
which are properties of the molecules, live in this module.

Interpolation is linear in temperature, as in the baseline.  Evaluating outside
a table's range extrapolates linearly and warns; the baseline extrapolated
silently.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Mapping, Sequence

from ..constants import (
    CELSIUS_TO_KELVIN,
    J_PER_MOL_K_TO_EV_PER_K,
    KJ_PER_MOL_TO_EV,
)
from ..errors import SacdipError


class ThermochemistryError(SacdipError, ValueError):
    """A gas species has no NIST table, or a table is malformed."""


@dataclass(frozen=True)
class NistPoint:
    """One row of a NIST gas-phase thermochemistry table.

    Attributes
    ----------
    temperature_k:
        Temperature in K.
    cp_j_per_mol_k:
        Heat capacity at constant pressure, J/(mol K).  Carried for
        completeness and for the report; the free energy uses ``S`` and
        ``h_minus_h_ref_kj_per_mol`` directly, since NIST tabulates the
        integral rather than leaving it to be integrated.
    s_j_per_mol_k:
        Standard entropy, J/(mol K).
    h_minus_h_ref_kj_per_mol:
        H(T) - H(T_ref), kJ/mol, where T_ref is the thermochemical standard
        temperature (:data:`sacdip.constants.STANDARD_TEMPERATURE_K`).  The
        offset from that reference onto the DFT zero is supplied per
        molecule by the caller, not tabulated here.
    """

    temperature_k: float
    cp_j_per_mol_k: float
    s_j_per_mol_k: float
    h_minus_h_ref_kj_per_mol: float


def _table(rows: Sequence[tuple[float, float, float, float]]) -> tuple[NistPoint, ...]:
    """Build a temperature-sorted table from ``(T, Cp, S, H-H_ref)`` tuples."""
    points = tuple(
        NistPoint(
            temperature_k=float(t),
            cp_j_per_mol_k=float(cp),
            s_j_per_mol_k=float(s),
            h_minus_h_ref_kj_per_mol=float(h),
        )
        for t, cp, s, h in rows
    )
    return tuple(sorted(points, key=lambda p: p.temperature_k))


#: NIST-JANAF gas-phase thermochemistry, verbatim from the baseline
#: ``thermo_data.py`` (paper reference 29).  Columns: T/K, Cp/(J/mol/K),
#: S/(J/mol/K), [H(T)-H(T_ref)]/(kJ/mol).
#:
#: The first row of H2 and NH3 carries the standard temperature rounded to a
#: whole kelvin, as the baseline wrote it.  Kept verbatim rather than
#: "corrected" to the exact value in :mod:`sacdip.constants`: at the synthesis
#: temperature that row is hundreds of kelvin away and the interpolation is
#: linear, so the fraction changes nothing, while editing a tabulated value
#: would break the guarantee that these are the numbers the published analysis
#: used.
NIST_TABLES: Mapping[str, tuple[NistPoint, ...]] = {
    "H2": _table(
        [
            (298, 28.84, 130.7, -0.00),
            (300, 28.85, 130.9, 0.05),
            (400, 29.18, 139.2, 2.96),
            (500, 29.26, 145.7, 5.88),
            (600, 29.32, 151.1, 8.81),
            (700, 29.44, 155.6, 11.75),
            (800, 29.62, 159.5, 14.70),
            (900, 29.88, 163.1, 17.68),
            (1000, 30.21, 166.2, 20.68),
            (1100, 30.58, 169.1, 23.72),
            (1200, 30.99, 171.8, 26.80),
            (1300, 31.42, 174.3, 29.92),
        ]
    ),
    "N2": _table(
        [
            (100, 29.10, 159.8, -5.77),
            (200, 29.11, 180.0, -2.86),
            (300, 29.12, 191.8, 0.05),
            (400, 29.25, 200.2, 2.97),
            (500, 29.58, 206.7, 5.91),
            (600, 30.10, 212.2, 8.89),
            (700, 30.76, 216.9, 11.94),
            (800, 31.44, 221.0, 15.05),
            (900, 32.09, 224.8, 18.22),
            (1000, 32.69, 228.2, 21.46),
            (1100, 33.24, 231.3, 24.76),
            (1200, 33.72, 234.2, 28.11),
            (1300, 34.15, 236.9, 31.50),
        ]
    ),
    "NH3": _table(
        [
            (298, 35.84, 192.8, -0.01),
            (300, 35.70, 193.0, 0.06),
            (400, 38.75, 203.7, 3.78),
            (500, 42.03, 212.7, 7.82),
            (600, 45.26, 220.6, 12.19),
            (700, 48.35, 227.8, 16.87),
            (800, 51.25, 234.5, 21.85),
            (900, 53.97, 240.7, 27.11),
            (1000, 56.50, 246.5, 32.64),
            (1100, 58.85, 252.0, 38.41),
            (1200, 61.03, 257.2, 44.40),
            (1300, 63.05, 262.2, 50.61),
            (1400, 64.91, 266.9, 57.01),
        ]
    ),
}

#: The gas species this module can evaluate.  A fourth species (H2O) needs both
#: a table here and a convention for its reference pressure; see
#: ``docs/open_questions.md`` item C.
SPECIES: tuple[str, ...] = tuple(sorted(NIST_TABLES))


def table_for(species: str) -> tuple[NistPoint, ...]:
    """Return the NIST table for ``species``.

    Raises
    ------
    ThermochemistryError
        If no table is shipped for that species.
    """
    try:
        return NIST_TABLES[species]
    except KeyError:
        raise ThermochemistryError(
            "no NIST table for " + repr(species) + "; sacdip ships tables for "
            + ", ".join(SPECIES)
        ) from None


def temperature_range_k(species: str) -> tuple[float, float]:
    """Return the ``(lowest, highest)`` tabulated temperature in K."""
    points = table_for(species)
    return points[0].temperature_k, points[-1].temperature_k


def _interpolate(
    xs: Sequence[float], ys: Sequence[float], x: float
) -> float:
    """Piecewise-linear interpolation of ``ys`` over ``xs`` at ``x``.

    Extrapolates linearly from the end segment when ``x`` is outside ``xs``,
    matching the baseline's ``interp1d(..., fill_value="extrapolate")``.
    ``xs`` must be sorted ascending and hold at least two points.
    """
    if len(xs) < 2:
        raise ThermochemistryError("a NIST table needs at least two temperatures")
    if x <= xs[0]:
        lo, hi = 0, 1
    elif x >= xs[-1]:
        lo, hi = len(xs) - 2, len(xs) - 1
    else:
        hi = next(i for i, xi in enumerate(xs) if xi > x)
        lo = hi - 1
    span = xs[hi] - xs[lo]
    return ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / span


def entropy_ev_per_k(species: str, temperature_k: float) -> float:
    """Return S(T) of ``species`` in eV/K, interpolated from the NIST table."""
    points = table_for(species)
    return _interpolate(
        [p.temperature_k for p in points],
        [p.s_j_per_mol_k * J_PER_MOL_K_TO_EV_PER_K for p in points],
        temperature_k,
    )


def enthalpy_change_ev(species: str, temperature_k: float) -> float:
    """Return [H(T) - H(T_ref)] of ``species`` in eV, from the NIST table.

    ``T_ref`` is the thermochemical standard temperature the NIST tables are
    referenced to; see :data:`sacdip.constants.STANDARD_TEMPERATURE_K`.
    """
    points = table_for(species)
    return _interpolate(
        [p.temperature_k for p in points],
        [p.h_minus_h_ref_kj_per_mol * KJ_PER_MOL_TO_EV for p in points],
        temperature_k,
    )


def heat_capacity_ev_per_k(species: str, temperature_k: float) -> float:
    """Return Cp(T) of ``species`` in eV/K, from the NIST table.

    Not used by the free energy -- NIST tabulates the enthalpy integral
    directly -- but reported alongside it so the report can state the tables
    it stood on.
    """
    points = table_for(species)
    return _interpolate(
        [p.temperature_k for p in points],
        [p.cp_j_per_mol_k * J_PER_MOL_K_TO_EV_PER_K for p in points],
        temperature_k,
    )


def _warn_if_extrapolating(species: str, temperature_k: float) -> None:
    """Warn when ``temperature_k`` lies outside the tabulated range."""
    low, high = temperature_range_k(species)
    if temperature_k < low or temperature_k > high:
        warnings.warn(
            "NIST table for " + species + " covers "
            + format(low, ".1f") + "-" + format(high, ".1f") + " K; "
            + format(temperature_k, ".2f")
            + " K is outside it and S(T) and H(T) are linearly extrapolated",
            RuntimeWarning,
            stacklevel=3,
        )


def gas_free_energy_ev(
    species: str,
    *,
    energy_ev: float,
    zpe_ev: float,
    enthalpy_offset_ev: float,
    temperature_c: float,
) -> float:
    """Return G(``species``, T) in eV.

    Implements PDF section 2.1.1:

        G(gas, T) = E_DFT + ZPE + [H(T) - H(0)] - T * S(T)

    with the temperature dependence taken from the experimental NIST tables.

    Parameters
    ----------
    species:
        ``H2``, ``N2`` or ``NH3``.
    energy_ev:
        DFT total energy of the molecule, from the ``_ref`` row's ``energy_ev``.
    zpe_ev:
        Zero-point vibrational energy, from the ``_ref`` row's ``zpe_ev``.
    enthalpy_offset_ev:
        The constant that carries the NIST enthalpy column, which is
        referenced to the thermochemical standard temperature, onto the DFT
        zero -- i.e. H(T_ref) - H(0) for this molecule.  It is the ``cp_ev``
        kvp of the ``_ref`` row, and is added to every tabulated enthalpy
        change.  Passing it in rather than tabulating it here keeps the
        number attached to the calculation that produced the ``E_DFT`` it
        corrects.
    temperature_c:
        Temperature in degrees Celsius.  For the synthesis thermodynamics this
        is always the input file's ``sample.synthesis_temperature_c``; this
        module never supplies a default.

    Notes
    -----
    NIST tabulates the enthalpy integral itself, so no numerical integration of
    Cp is performed; :func:`heat_capacity_ev_per_k` exists only for the report.
    """
    temperature_k = temperature_c + CELSIUS_TO_KELVIN
    _warn_if_extrapolating(species, temperature_k)
    enthalpy = enthalpy_change_ev(species, temperature_k) + enthalpy_offset_ev
    entropy = entropy_ev_per_k(species, temperature_k)
    return energy_ev + zpe_ev + enthalpy - temperature_k * entropy


__all__ = [
    "NIST_TABLES",
    "NistPoint",
    "SPECIES",
    "ThermochemistryError",
    "enthalpy_change_ev",
    "entropy_ev_per_k",
    "gas_free_energy_ev",
    "heat_capacity_ev_per_k",
    "table_for",
    "temperature_range_k",
]
