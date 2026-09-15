"""Step [F]: what an identified site does in the cell.

``thermal`` turns any ``performance.db`` row into G(T) at the experiment
temperature; ``orr`` builds the computational-hydrogen-electrode free energies
and the two limiting potentials from those; ``volcano`` reduces the result to
the one figure the work plan asks for; ``stability`` repeats the formation
energy of Eq. 2 in implicit solvent and beside the published vacuum value.

Every temperature in this subpackage is the **experiment** temperature, from
``sample.experiment_temperature_c``, with one deliberate exception: the
formation energy in ``stability`` is a synthesis quantity and keeps the
synthesis temperature, exactly as in :mod:`sacdip.thermo`.  The two are never
interchanged, and no module here defaults either of them.
"""

from . import orr, stability, thermal, volcano

__all__ = ["orr", "stability", "thermal", "volcano"]
