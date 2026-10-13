"""Gibbs free energies of ``performance.db`` rows at the experiment temperature.

One function, :func:`free_energy`, turns any row of ``performance.db`` into

    G(T) = E_DFT + ZPE + [H(T) - H(0)] - T S(T)

and says which of four routes it took, because the four are not interchangeable
and a number that does not say how it was made cannot be checked:

``ideal_gas``
    A gas reference -- a row that carries ``geometry``.  Evaluated with
    :class:`ase.thermochemistry.IdealGasThermo` from the stored vibrational
    energies, geometry, symmetry number and spin, at the temperature *and
    pressure* asked for.  **A gas row is never assembled from its cached
    ``zpe_ev``/``cp_ev``**, and there is no fallback: those rows deliberately
    carry no ``ts_ev``, because translational and rotational entropy are
    functions of T and p that no cached constant survives.  Dropping the
    entropy term silently costs +0.404 eV for H2 and +0.596 eV for H2O at the
    standard temperature, which is about three times the whole spread of the
    volcano, so this module raises instead (work plan section 7, Phase 6
    gate).

``harmonic``
    An adsorbed state with ``data["vib_energies_ev"]``.  Evaluated with
    :class:`ase.thermochemistry.HarmonicThermo`: every mode is treated as a
    vibration, which is the standard approximation for a species bound to a
    surface and is what the group's own ORR baseline does.

``cached``
    A row with no modes but a stored ``dg_corr_ev``.  The constant is added as
    it stands, with a warning whenever the input temperature differs from the
    ``corr_temperature_k`` it was evaluated at by more than
    :data:`TEMPERATURE_MISMATCH_TOLERANCE_K` (work plan section 4.3).

``electronic``
    A row with no thermal data at all: G = E.  This is the bare slab, and it is
    correct rather than approximate -- the baseline's CHE takes ``gibbs['*']``
    as the clean-slab total energy, and the modes of the slab cancel between
    G(ads) and G(clean) to the accuracy of the harmonic approximation.  No
    warning is raised here; the caller knows which of its rows ought to have had
    modes and :mod:`sacdip.performance.orr` warns for those.

Nothing in this module defaults the temperature.  ``temperature_k`` is always
supplied by the caller from ``sample.experiment_temperature_c``; work plan
section 6.1 forbids the standard temperature appearing as a default anywhere
but :mod:`sacdip.constants`, which is why no literal for it occurs below.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..constants import (
    PA_PER_BAR,
    STANDARD_PRESSURE_PA,
    WATER_CRITICAL_PRESSURE_PA,
    WATER_CRITICAL_TEMPERATURE_K,
    WATER_SATURATION_WAGNER_TERMS,
)
from ..errors import SacdipError
from ..db.query import Row

#: How far the input temperature may sit from a cached correction's own
#: ``corr_temperature_k`` before :func:`free_energy` warns (work plan 4.3).
TEMPERATURE_MISMATCH_TOLERANCE_K: float = 1.0

#: Standard pressure in bar, the default for every gas reference but water.
#: Exactly 1.0, since :data:`~sacdip.constants.STANDARD_PRESSURE_PA` is 1 bar --
#: derived rather than written as a literal so that the two cannot drift apart,
#: which is how it came to be 1.01325 in the first place.
STANDARD_PRESSURE_BAR: float = STANDARD_PRESSURE_PA / PA_PER_BAR


class ThermalError(SacdipError, ValueError):
    """A row cannot be turned into a free energy by any admissible route."""


@dataclass(frozen=True)
class FreeEnergy:
    """G(T) of one database row, with everything needed to check it.

    Attributes
    ----------
    site_id, adsorbate, solvation:
        Which row this is.
    value_ev:
        G(T) in eV.
    energy_ev:
        The DFT total energy the correction was added to.
    correction_ev:
        ``value_ev - energy_ev``: ZPE + [H(T) - H(0)] - T S(T).
    zpe_ev, enthalpy_ev, entropy_term_ev:
        The three parts of the correction, where the route produced them
        separately, else ``None``.  ``entropy_term_ev`` is T*S, i.e. the term
        that is *subtracted*.
    method:
        ``ideal_gas``, ``harmonic``, ``cached`` or ``electronic``.
    temperature_k:
        The temperature it was evaluated at.
    pressure_bar:
        The pressure, for ``ideal_gas``; ``None`` for every other route.
    warnings:
        Reasons the caller should pass on to the report.
    """

    site_id: str
    adsorbate: str
    solvation: str
    value_ev: float
    energy_ev: float
    correction_ev: float
    zpe_ev: float | None
    enthalpy_ev: float | None
    entropy_term_ev: float | None
    method: str
    temperature_k: float
    pressure_bar: float | None
    warnings: tuple[str, ...]


def water_saturation_pressure_bar(temperature_k: float) -> float:
    """Return the saturation vapour pressure of water in bar at ``temperature_k``.

    The IAPWS-95 saturation line (Wagner & Pruss 2002, Eq. 2.5):

        ln(p_sat / p_c) = (T_c / T) * sum_i a_i * tau**e_i,   tau = 1 - T/T_c

    with the coefficients in :mod:`sacdip.constants`.  This is the pressure at
    which liquid water and its vapour are in equilibrium, so an ideal-gas free
    energy evaluated here *is* the free energy of the liquid -- which is what
    the computational hydrogen electrode references (Ronan's ruling on open
    question C, 2026-09-15).

    At the standard temperature it gives **0.0317 bar**.  The 0.035 bar quoted
    throughout the ORR literature is the saturation pressure at 300 K, which is
    not the same temperature; the two differ by kT ln(0.035/0.0317) = 2.8 meV
    per H2O, which is why this function evaluates the correlation rather than
    hard-coding either number.
    ``performance.water_pressure_bar`` in the input file overrides it for
    anyone who wants the literature value exactly.

    Raises
    ------
    ThermalError
        Outside 273.16-647.096 K, where the correlation does not apply: below
        the triple point the stable condensed phase is ice, and above the
        critical point there is no saturation line at all.
    """
    if not 273.16 <= temperature_k <= WATER_CRITICAL_TEMPERATURE_K:
        raise ThermalError(
            "the water saturation pressure is defined between the triple point "
            "(273.16 K) and the critical point ("
            + format(WATER_CRITICAL_TEMPERATURE_K, ".3f") + " K); asked for "
            + format(float(temperature_k), ".2f") + " K. Set "
            "performance.water_pressure_bar explicitly to reference water at "
            "some other pressure."
        )
    tau = 1.0 - temperature_k / WATER_CRITICAL_TEMPERATURE_K
    series = sum(a * tau**exponent for a, exponent in WATER_SATURATION_WAGNER_TERMS)
    pressure_pa = WATER_CRITICAL_PRESSURE_PA * math.exp(
        WATER_CRITICAL_TEMPERATURE_K / temperature_k * series
    )
    return pressure_pa / PA_PER_BAR


def free_energy(
    row: Row,
    temperature_k: float,
    *,
    pressure_bar: float | None = None,
) -> FreeEnergy:
    """Return G(``temperature_k``) of one ``performance.db`` row.

    Parameters
    ----------
    row:
        Any row, read with ``with_data=True`` so that ``vib_energies_ev`` is
        present when the calculation produced it.
    temperature_k:
        The temperature to evaluate at.  Always the caller's; this module has
        no default.
    pressure_bar:
        For gas references only.  Defaults to 1 bar, the standard state.  The
        water reference is passed :func:`water_saturation_pressure_bar` by
        :mod:`sacdip.performance.orr`; passing a pressure for a row that is not
        a gas reference is an error rather than a silent no-op, because it
        means the caller believed it was pricing a gas.

    Raises
    ------
    ThermalError
        If a gas reference has no vibrational energies, if a pressure is given
        for a row that is not a gas reference, or if the temperature is not
        positive.
    """
    if temperature_k <= 0.0:
        raise ThermalError(
            "temperature must be positive; got "
            + format(float(temperature_k), ".4g") + " K"
        )

    identity = (
        str(row.get("site_id", "?")),
        str(row.get("adsorbate", "?")),
        str(row.get("solvation", "?")),
    )
    energy_ev = _energy(row, identity)
    is_gas = row.get("geometry") is not None

    if pressure_bar is not None and not is_gas:
        raise ThermalError(
            _name(identity) + " is not a gas reference (it carries no "
            "'geometry'), so a pressure of "
            + format(float(pressure_bar), ".4g") + " bar cannot apply to it"
        )

    if is_gas:
        return _ideal_gas(row, identity, energy_ev, temperature_k, pressure_bar)

    vib = _vibrational_energies(row)
    if vib:
        return _harmonic(identity, energy_ev, vib, temperature_k)
    if row.get("dg_corr_ev") is not None:
        return _cached(row, identity, energy_ev, temperature_k)
    return FreeEnergy(
        *identity,
        value_ev=energy_ev,
        energy_ev=energy_ev,
        correction_ev=0.0,
        zpe_ev=None,
        enthalpy_ev=None,
        entropy_term_ev=None,
        method="electronic",
        temperature_k=float(temperature_k),
        pressure_bar=None,
        warnings=(),
    )


# --------------------------------------------------------------------------
# The four routes
# --------------------------------------------------------------------------
def _ideal_gas(
    row: Row,
    identity: tuple[str, str, str],
    energy_ev: float,
    temperature_k: float,
    pressure_bar: float | None,
) -> FreeEnergy:
    """G(T, p) of a gas reference, from ``IdealGasThermo``.

    Raises rather than falling back when the modes are absent.  The fallback
    that suggests itself -- ``zpe_ev + cp_ev`` from the row -- is exactly the
    mistake the Phase 6 gate names: those two are *all* a gas row carries,
    there is no ``ts_ev`` to go with them, and the answer would be too high by
    T*S: 0.404 eV for H2, 0.592 for N2 and 0.596 for NH3 at the standard
    temperature.
    """
    from ase.thermochemistry import IdealGasThermo

    vib = _vibrational_energies(row)
    if not vib:
        raise ThermalError(
            _name(identity) + " is a gas reference (geometry "
            + repr(str(row["geometry"])) + ") but its row carries no "
            "data['vib_energies_ev'], and a gas free energy cannot be assembled "
            "from the stored zpe_ev/cp_ev: those rows carry no ts_ev, and "
            "dropping T*S costs about 0.4-0.6 eV per molecule. Rebuild the row "
            "with build_dbs.py giving the run's vib_summary (or vib_outcar)."
        )
    if row.atoms is None:
        raise ThermalError(
            _name(identity) + " is a gas reference but its row has no stored "
            "structure, so the moments of inertia and the mass behind the "
            "rotational and translational entropy cannot be formed"
        )

    symmetry = row.get("symmetry_number")
    spin = row.get("spin")
    if symmetry is None or spin is None:
        raise ThermalError(
            _name(identity) + " is a gas reference but carries "
            + ("no symmetry_number" if symmetry is None else "no spin")
            + "; ideal-gas thermochemistry needs both"
        )

    pressure = STANDARD_PRESSURE_BAR if pressure_bar is None else float(pressure_bar)
    if pressure <= 0.0:
        raise ThermalError(
            _name(identity) + ": pressure must be positive; got "
            + format(pressure, ".4g") + " bar"
        )

    thermo = IdealGasThermo(
        vib_energies=vib,
        geometry=str(row["geometry"]),
        potentialenergy=energy_ev,
        atoms=_isolated(row.atoms),
        symmetrynumber=int(symmetry),
        spin=float(spin),
    )
    value = float(thermo.get_gibbs_energy(temperature_k, pressure * PA_PER_BAR, verbose=False))
    zpe = float(thermo.get_ZPE_correction())
    entropy = float(thermo.get_entropy(temperature_k, pressure * PA_PER_BAR, verbose=False))
    enthalpy = float(thermo.get_enthalpy(temperature_k, verbose=False)) - energy_ev - zpe
    return FreeEnergy(
        *identity,
        value_ev=value,
        energy_ev=energy_ev,
        correction_ev=value - energy_ev,
        zpe_ev=zpe,
        enthalpy_ev=enthalpy,
        entropy_term_ev=temperature_k * entropy,
        method="ideal_gas",
        temperature_k=float(temperature_k),
        pressure_bar=pressure,
        warnings=(),
    )


def _harmonic(
    identity: tuple[str, str, str],
    energy_ev: float,
    vib: list[float],
    temperature_k: float,
) -> FreeEnergy:
    """G(T) of an adsorbed state, from ``HarmonicThermo``.

    The Helmholtz energy, not the Gibbs one: a species bound to a surface has
    no pV term worth the name, which is why ASE offers only ``F`` here and why
    the baseline's ``zpe + u - Ts`` is the same quantity.
    """
    from ase.thermochemistry import HarmonicThermo

    thermo = HarmonicThermo(vib_energies=vib, potentialenergy=energy_ev)
    value = float(thermo.get_helmholtz_energy(temperature_k, verbose=False))
    zpe = float(thermo.get_ZPE_correction())
    entropy = float(thermo.get_entropy(temperature_k, verbose=False))
    internal = float(thermo.get_internal_energy(temperature_k, verbose=False))
    return FreeEnergy(
        *identity,
        value_ev=value,
        energy_ev=energy_ev,
        correction_ev=value - energy_ev,
        zpe_ev=zpe,
        enthalpy_ev=internal - energy_ev - zpe,
        entropy_term_ev=temperature_k * entropy,
        method="harmonic",
        temperature_k=float(temperature_k),
        pressure_bar=None,
        warnings=(),
    )


def _cached(
    row: Row,
    identity: tuple[str, str, str],
    energy_ev: float,
    temperature_k: float,
) -> FreeEnergy:
    """G(T) from the stored ``dg_corr_ev``, warning if it was made elsewhere."""
    correction = float(row["dg_corr_ev"])
    stored_t = row.get("corr_temperature_k")
    messages: list[str] = []
    if stored_t is None:
        messages.append(
            _name(identity) + " has a cached dg_corr_ev but no "
            "corr_temperature_k, so there is no way to tell what temperature it "
            "means; it is being used at "
            + format(float(temperature_k), ".2f") + " K"
        )
    elif abs(float(stored_t) - temperature_k) > TEMPERATURE_MISMATCH_TOLERANCE_K:
        messages.append(
            _name(identity) + " has no vibrational energies, so its cached "
            "dg_corr_ev of " + format(correction, ".3f") + " eV is used as it "
            "stands -- but it was evaluated at "
            + format(float(stored_t), ".2f") + " K and this run is at "
            + format(float(temperature_k), ".2f") + " K. The correction is not "
            "re-derived at the run temperature."
        )
    return FreeEnergy(
        *identity,
        value_ev=energy_ev + correction,
        energy_ev=energy_ev,
        correction_ev=correction,
        zpe_ev=_optional(row, "zpe_ev"),
        enthalpy_ev=_optional(row, "cp_ev"),
        entropy_term_ev=_optional(row, "ts_ev"),
        method="cached",
        temperature_k=float(temperature_k),
        pressure_bar=None,
        warnings=tuple(messages),
    )


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _name(identity: tuple[str, str, str]) -> str:
    """Return ``site/adsorbate (solvation)`` for an error message."""
    site, adsorbate, solvation = identity
    return site + "/" + adsorbate + " (" + solvation + ")"


def _energy(row: Row, identity: tuple[str, str, str]) -> float:
    """Return ``energy_ev``, or say which row is missing it."""
    value = row.get("energy_ev")
    if value is None:
        raise ThermalError(
            _name(identity) + " has no energy_ev, so no free energy can be "
            "formed from it"
        )
    return float(value)


def _isolated(atoms: Any) -> Any:
    """Return a copy of ``atoms`` with the periodic box removed.

    A molecule that was relaxed in VASP comes back in a box with
    ``pbc = True``, and ASE's thermochemistry refuses such a structure outright
    -- rightly, because a periodic image has no moment of inertia to speak of.
    The cell is an artefact of how the reference was calculated, not a property
    of the molecule, so it is dropped here rather than demanded of the database:
    the positions, masses and therefore the inertia tensor are unchanged by it.
    """
    isolated = atoms.copy()
    isolated.set_pbc(False)
    isolated.set_cell(None)
    return isolated


def _optional(row: Row, key: str) -> float | None:
    """Return a float kvp, or ``None`` when the row does not carry it."""
    value = row.get(key)
    return None if value is None else float(value)


def _vibrational_energies(row: Row) -> list[float]:
    """Return the real vibrational energies of a row in eV, ascending.

    Sorted here rather than trusted from the database, because
    :class:`~ase.thermochemistry.IdealGasThermo` keeps the *last* 3N-6 (or
    3N-5) entries of the list it is given, which is the right set only if the
    list is in ascending order.  ``build_dbs.py`` writes them in the order the
    vibration summary printed them, which is ascending -- but a database built
    by someone else need not, and a silently wrong subset of modes is the kind
    of error that shows up as a plausible number.
    """
    data: Mapping[str, Any] = row.data or {}
    raw: Sequence[Any] | None = data.get("vib_energies_ev")
    if raw is None:
        return []
    return sorted(float(v) for v in raw)


__all__ = [
    "FreeEnergy",
    "STANDARD_PRESSURE_BAR",
    "TEMPERATURE_MISMATCH_TOLERANCE_K",
    "ThermalError",
    "free_energy",
    "water_saturation_pressure_bar",
]
