"""Synthesis thermodynamics: the screening step of the identification procedure.

``nist`` evaluates G(T) of the gas references from the experimental NIST tables
(PDF section 2.1.1); ``formation`` turns those into mu_N (Eq. 3) and mu_H, then
into the formation free energy of every candidate site with respect to graphene
(Eq. 2) and the Boltzmann populations of Eq. 10.

Delta G_f <= 0 is the only screening criterion in v1 (PDF section 2.1.1).

Every temperature in this subpackage is the *synthesis* temperature.  The
experiment temperature belongs to :mod:`sacdip.performance`.
"""

from . import formation, nist

__all__ = ["formation", "nist"]
