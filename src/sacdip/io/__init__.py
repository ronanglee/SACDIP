"""File input and output: experimental spectra in, report out.

``spectra`` reads the two-column experimental files the input file names.
``report`` writes ``result.json``, ``report.md`` and the figures.  ``report`` is
not imported here: it pulls in :mod:`sacdip.plotting` and therefore matplotlib,
and a run with ``output.figures: false`` should never pay for that.
"""

from . import spectra

__all__ = ["spectra"]
