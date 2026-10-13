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
#: **Exactly 1 bar**, which is the thermochemical standard state (IUPAC, 1982).
#: It is *not* the standard atmosphere, 101325 Pa: that value stood here until
#: the Phase 6 QA round caught it, and it made every gas reference 0.34 meV low
#: -- G(H2) -7.21391 eV instead of -7.21424 -- while the docstrings, the work
#: plan and the report all said "1 bar". It reached U_L as 5.1e-4 V, which is
#: 500x the tolerance work plan section 6.2 asserts the limiting potentials to.
STANDARD_PRESSURE_PA: float = 1.0e5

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

# --------------------------------------------------------------------------
# Liquid water as a gas-phase reference (the CHE water convention)
# --------------------------------------------------------------------------
# The computational hydrogen electrode references H2O as *liquid* water, and
# the standard way to evaluate it from a gas-phase calculation is to take the
# gas at the pressure where the two phases are in equilibrium -- the saturation
# pressure.  Below that pressure the molecule is a gas and G is the ideal-gas
# value; at it, G(gas) = G(liquid) by definition of the equilibrium.
#
# The coefficients are the saturation line of the IAPWS-95 equation of state
# (Wagner & Pruss, J. Phys. Chem. Ref. Data 31 (2002) 387, Eq. 2.5), which is
# the reference correlation for water and is better than 0.1 % from the triple
# point to the critical point.  They are properties of water, so rule 9.1 puts
# them here rather than in the module that evaluates them
# (:func:`sacdip.performance.thermal.water_saturation_pressure_bar`).

#: Critical temperature of water in K (IAPWS-95).
WATER_CRITICAL_TEMPERATURE_K: float = 647.096

#: Critical pressure of water in Pa (IAPWS-95).
WATER_CRITICAL_PRESSURE_PA: float = 22.064e6

#: Coefficients a1..a6 of the IAPWS-95 saturation-pressure equation, paired
#: with the exponents of tau = 1 - T/T_c they multiply.
WATER_SATURATION_WAGNER_TERMS: tuple[tuple[float, float], ...] = (
    (-7.85951783, 1.0),
    (1.84408259, 1.5),
    (-11.7866497, 3.0),
    (22.6807411, 3.5),
    (-15.9618719, 4.0),
    (1.80122502, 7.5),
)

#: Pa per bar.
PA_PER_BAR: float = 1.0e5
