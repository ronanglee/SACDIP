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

from ..errors import SacdipError


class SpectrumError(SacdipError, ValueError):
    """A spectrum file is unreadable, malformed, or physically unusable."""


#: Two abscissae closer than this are treated as the same point.  Far below
#: any real spectrometer resolution and far above float64 noise, so it catches
#: a duplicate that survived a round-trip through text without ever merging two
#: genuinely distinct points.
DUPLICATE_TOLERANCE_EV: float = 1e-9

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
        True when the file was written in descending ``x`` and has been
        reversed.  That is the normal XPS binding-energy convention, so it is
        not a problem and not a warning; it is recorded only so that a report
        can say the file was reversed.  A file that is neither ascending nor
        descending is refused outright, not flagged (see :func:`read_spectrum`).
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
    ascending in ``x``.

    Monotonicity is checked, not repaired.  A file written in descending ``x``
    -- the usual XPS binding-energy convention -- is reversed silently and
    flagged in ``was_reordered``; the direction a spectrum was swept in carries
    no physics.  A file that is neither ascending nor descending is **refused**:
    it is most often two scans concatenated, and sorting those together
    interleaves them into a plausible-looking comb that no later stage can
    detect.  That is what work plan section 6.1 means by rejecting
    non-monotonic x.

    Raises
    ------
    SpectrumError
        If the file does not exist, holds fewer than two data rows, holds a
        non-finite value, is not monotonic in ``x``, or repeats an ``x`` value.
        A repeated ``x`` is refused rather than deduplicated: the two rows
        disagree about ``y`` there and only the person who produced the file
        knows which is meant.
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

    steps = np.diff(x)
    ascending = bool(np.all(steps >= 0.0))
    descending = bool(np.all(steps <= 0.0))
    if not ascending and not descending:
        rises = int(np.sum(steps > 0.0))
        falls = int(np.sum(steps < 0.0))
        first_turn = int(np.argmax(np.sign(steps) != np.sign(steps[0]))) + 1
        raise SpectrumError(
            str(p) + " is not monotonic in x: it rises " + str(rises)
            + " time(s) and falls " + str(falls) + " time(s), first reversing at"
            " row " + str(first_turn) + " (x = " + format(float(x[first_turn]), ".6g")
            + "). This is usually two scans in one file. Sorting them together"
            " would interleave them into a spectrum that looks plausible and is"
            " not, so the file is refused; split it or keep one scan."
        )

    was_reordered = descending and not ascending
    if was_reordered:
        x, y = x[::-1], y[::-1]

    # A gap at or below this is float noise, not resolution: no spectrometer
    # resolves a picoelectronvolt, so two points this close are the same point.
    near = np.abs(np.diff(x)) <= DUPLICATE_TOLERANCE_EV
    if near.any():
        repeated = np.unique(x[:-1][near])
        shown = ", ".join(format(v, ".9g") for v in repeated[:5])
        raise SpectrumError(
            str(p) + " repeats " + str(repeated.size)
            + " x value(s) (" + shown + "), so y is ambiguous there. "
            "Remove or average the duplicate rows before running."
        )

    return Spectrum(x=x, y=y, source=str(p), was_reordered=was_reordered)


def minmax_normalise(y: np.ndarray) -> np.ndarray:
    """Scale ``y`` onto ``[0, 1]`` by its own minimum and maximum.

    This is the normalisation the baseline applies to both spectra before
    forming Eq. 1 (work plan section 1.2).  The PDF's Eq. 1 states the ratio of
    sums itself; that both spectra are min-max normalised first comes from
    notebook cell 0, which the work plan codifies.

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


__all__ = [
    "DUPLICATE_TOLERANCE_EV",
    "Spectrum",
    "SpectrumError",
    "minmax_normalise",
    "read_spectrum",
]
