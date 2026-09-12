"""Physical constants and reaction reference values used across ``sacdip``.

Every literal number that is a property of nature (or a universally agreed
reference value for the oxygen reduction reaction) lives here.  No other module
in :mod:`sacdip` may define one.  Sample-specific numbers (binding energies,
chemical potentials, peak positions, temperatures) are never constants: they
come from the input file or from the ASE databases.

Units are stated in every name or docstring.  Energies are in eV unless the
name says otherwise; temperatures in Kelvin unless the name ends in ``_C``.
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# Fundamental constants
# --------------------------------------------------------------------------

#: Boltzmann constant in eV/K (CODATA 2018, exact by SI definition).
KB_EV_PER_K: float = 8.617333262145e-5

#: Absolute zero offset: T[K] = T[degC] + CELSIUS_TO_KELVIN.
CELSIUS_TO_KELVIN: float = 273.15

# --------------------------------------------------------------------------
# Unit conversions (used by the NIST gas-phase thermochemistry tables)
# --------------------------------------------------------------------------

#: kJ/mol -> eV.  1 eV = 96.485 kJ/mol (the value used by the baseline
#: analysis of Gleeson et al., ChemSusChem 2026, 19:e71026).
KJ_PER_MOL_TO_EV: float = 1.0 / 96.485

#: J/(mol K) -> eV/K, for NIST Shomate entropies.
J_PER_MOL_K_TO_EV_PER_K: float = 1.036427e-5

# --------------------------------------------------------------------------
# Standard state
# --------------------------------------------------------------------------

#: Thermochemical standard temperature in K.  This is *only* the label of the
#: standard state and the default at which cached ``dg_corr_ev`` values in
#: ``performance.db`` were evaluated.  It is never a default for a calculation:
#: all performance free energies are evaluated at the input file's
#: ``sample.experiment_temperature_c`` and all synthesis thermodynamics at
#: ``sample.synthesis_temperature_c``.
STANDARD_TEMPERATURE_K: float = 298.15

#: Standard pressure in Pa, for ideal-gas thermochemistry of the gas references.
STANDARD_PRESSURE_PA: float = 101325.0

# --------------------------------------------------------------------------
# Oxygen reduction reaction reference values (Noerskov CHE convention)
# --------------------------------------------------------------------------
# These are the 25 degC values.  They are not re-derived at other temperatures;
# the report says so explicitly whenever the experiment temperature differs.

#: Equilibrium potential of the 4-electron ORR, O2 + 4(H+ + e-) -> 2 H2O, in V.
U0_ORR_4E_V: float = 1.23

#: Equilibrium potential of the 2-electron ORR, O2 + 2(H+ + e-) -> H2O2, in V.
U0_ORR_2E_V: float = 0.70

#: Total free-energy change of the 4-electron ORR at 0 V vs RHE, in eV
#: (= 4 * U0_ORR_4E_V, the standard CHE value used for the volcano).
DG_ORR_4E_TOTAL_EV: float = 4.92

#: Free-energy change of O2 + (H+ + e-) -> OOH* at the top of the 2-electron
#: volcano leg, in eV (= DG_ORR_4E_TOTAL_EV - 2 * U0_ORR_2E_V).
DG_OOH_2E_LEG_EV: float = 3.52

#: OOH*/OH* scaling-relation offset in eV, used only as a documented fallback
#: when a site has no OOH* row in ``performance.db``.
DG_OOH_OH_SCALING_EV: float = 3.2
