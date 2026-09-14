"""Reading two-column experimental spectra.

The input file names two experimental files: the XANES spectrum the R-factor is
measured against (work plan section 6.1, ``xanes.file``) and the XPS spectrum the
site distribution is fitted into (``xps.file``).  Both are two columns, ``x``
then ``y``, in whatever the instrument or the digitiser produced -- comma,
tab or whitespace separated, with or without a header line.

This module turns either of those into a :class:`Spectrum` of two numpy arrays
and nothing else.  It applies no normalisation, no background and no shift: the
XANES normalisation belongs to :mod:`sacdip.xanes.rfactor` and the XPS
background to :mod:`sacdip.xps`, because both are physics decisions the report
has to state, not file-format details.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class SpectrumError(ValueError):
    """A spectrum file is unreadable, malformed, or physically unusable."""


#: Column separators tried in order.  Whitespace last, since it also splits
#: comma-separated rows that reached here with stray spaces.
_DELIMITERS = (",", "\t", None)


@dataclass(frozen=True)
class Spectrum:
    """A two-column spectrum, sorted by ``x``.

    Attributes
    ----------
    x:
        Abscissa.  Energy in eV for both the XANES and the XPS case; the XANES
        file's energies are relative to the edge, not absolute.
    y:
        Ordinate, in arbitrary units.
    source:
        The file it was read from, for error messages and the report.
    was_reordered:
        True when the file's rows were not already ascending in ``x``.  Sorting
        is silent -- row order in a digitised spectrum carries no meaning -- but
        ``sacdip validate`` reports this so a scrambled file is still visible.
    """

    x: np.ndarray
    y: np.ndarray
    source: str = ""
    was_reordered: bool = False

    def __len__(self) -> int:
        return int(self.x.size)

    @property
    def x_range(self) -> tuple[float, float]:
        """The ``(lowest, highest)`` abscissa value."""
        return float(self.x[0]), float(self.x[-1])


def _parse_row(line: str) -> tuple[float, float] | None:
    """Return the two floats on ``line``, or ``None`` if it holds none.

    A line that parses as two numbers is data; anything else -- a header, a
    comment, a blank -- is not.  That is what makes the reader header-tolerant
    without having to guess at column titles.
    """
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    for delimiter in _DELIMITERS:
        parts = text.split(delimiter) if delimiter else text.split()
        if len(parts) < 2:
            continue
        try:
            return float(parts[0]), float(parts[1])
        except ValueError:
            continue
    return None


def read_spectrum(path: str | Path) -> Spectrum:
    """Read a two-column spectrum file.

    Header lines, blank lines and ``#`` comments are skipped: a line counts as
    data only if its first two fields both parse as floats.  Rows are returned
    sorted by ``x``.

    Raises
    ------
    SpectrumError
        If the file does not exist, holds fewer than two data rows, holds a
        non-finite value, or repeats an ``x`` value.  A repeated ``x`` is
        refused rather than deduplicated: the two rows disagree about ``y`` at
        that point and only the person who produced the file knows which is
        meant.  ``sacdip validate`` surfaces this before a run starts
        (work plan section 6.1).
    """
    p = Path(path)
    if not p.exists():
        raise SpectrumError("spectrum file not found: " + str(p))

    rows: list[tuple[float, float]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        parsed = _parse_row(line)
        if parsed is not None:
            rows.append(parsed)

    if len(rows) < 2:
        raise SpectrumError(
            str(p) + " holds " + str(len(rows)) + " data row(s); a spectrum "
            "needs at least two. Expected two numeric columns, x then y, "
            "separated by a comma, a tab or spaces."
        )

    x = np.array([r[0] for r in rows], dtype=float)
    y = np.array([r[1] for r in rows], dtype=float)

    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise SpectrumError(str(p) + " holds a non-finite value")

    was_reordered = bool(np.any(np.diff(x) < 0))
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]

    duplicates = x[:-1][np.diff(x) == 0.0]
    if duplicates.size:
        shown = ", ".join(format(v, ".6g") for v in np.unique(duplicates)[:5])
        raise SpectrumError(
            str(p) + " repeats " + str(np.unique(duplicates).size)
            + " x value(s) (" + shown + "), so y is ambiguous there. "
            "Remove or average the duplicate rows before running."
        )

    return Spectrum(x=x, y=y, source=str(p), was_reordered=was_reordered)


def minmax_normalise(y: np.ndarray) -> np.ndarray:
    """Scale ``y`` onto ``[0, 1]`` by its own minimum and maximum.

    This is the normalisation paper Eq. 1 applies to both spectra before the
    R-factor is formed.

    Raises
    ------
    SpectrumError
        If ``y`` is constant, which has no scale to normalise by.
    """
    y = np.asarray(y, dtype=float)
    low, high = float(y.min()), float(y.max())
    span = high - low
    if span == 0.0:
        raise SpectrumError(
            "cannot min-max normalise a constant spectrum (every y is "
            + format(low, ".6g") + ")"
        )
    return (y - low) / span


__all__ = ["Spectrum", "SpectrumError", "minmax_normalise", "read_spectrum"]
