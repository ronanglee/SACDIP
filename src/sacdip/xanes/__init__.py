"""The XANES sanity check: step [B] of the identification pipeline.

``rfactor`` implements paper Eq. 1 and the energy-shift calibration; ``screen``
joins it to the formation energies of :mod:`sacdip.thermo` and produces the
table of PDF Fig. 1 / Table 3.

The screening criterion is Delta G_f <= 0 (PDF section 2.1.1).  The R-factor is
reported for every candidate and never removes one; the only thing it does on
its own is raise a warning about a passing site that agrees unusually poorly.
"""

from . import rfactor, screen

__all__ = ["rfactor", "screen"]
