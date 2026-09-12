"""Phase 0: the single home for physical constants holds the right values."""

from __future__ import annotations

import math

from sacdip import constants as C


def test_boltzmann_constant():
    assert C.KB_EV_PER_K == 8.617333262145e-5


def test_celsius_to_kelvin():
    assert 900 + C.CELSIUS_TO_KELVIN == 1173.15
    assert 25 + C.CELSIUS_TO_KELVIN == 298.15


def test_energy_unit_conversions():
    # 96.485 kJ/mol is exactly 1 eV in the convention used by the paper.
    assert math.isclose(96.485 * C.KJ_PER_MOL_TO_EV, 1.0, rel_tol=1e-12)
    # The work plan prescribes this exact literal (it is the value the
    # baseline analysis used); it agrees with 1 / 96485 J/(mol K) to 4e-6
    # relative, which is far below any tolerance in the acceptance test.
    assert C.J_PER_MOL_K_TO_EV_PER_K == 1.036427e-5
    assert math.isclose(
        C.J_PER_MOL_K_TO_EV_PER_K, 1.0 / 96485.0, rel_tol=1e-5
    ), C.J_PER_MOL_K_TO_EV_PER_K


def test_orr_reference_values_are_self_consistent():
    assert math.isclose(C.DG_ORR_4E_TOTAL_EV, 4 * C.U0_ORR_4E_V, rel_tol=1e-12)
    assert math.isclose(
        C.DG_OOH_2E_LEG_EV, C.DG_ORR_4E_TOTAL_EV - 2 * C.U0_ORR_2E_V, rel_tol=1e-12
    )
