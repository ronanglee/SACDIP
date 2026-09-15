"""The one base class for every error :mod:`sacdip` raises on purpose.

The command line promises (see :mod:`sacdip.cli`) that anything a user can fix
leaves as one ``sacdip: ...`` line and exit code 2, and that a traceback is
never the user interface.  Keeping that promise means the CLI has to be able to
name the errors the package raises deliberately, and to tell them apart from the
``ValueError`` that a genuine bug throws.

Listing them at each ``except`` was tried first and drifted: ``sacdip run``
caught :class:`~sacdip.pipeline.PipelineError` alone, so the screen's "nothing
passes" error -- a plain :class:`ValueError` -- escaped as a traceback on an
input file ``sacdip validate`` had just called valid.  A list that has to be
maintained in step with thirteen modules is the defect, not that one omission.

So every deliberate error in the package inherits :class:`SacdipError` *as well
as* the built-in that describes its kind.  The built-in base is kept because it
is what callers already catch -- ``except ValueError`` around a spectrum read
still works, and so does every ``pytest.raises(ValueError)`` in the suite.
:func:`sacdip.cli.main` catches :class:`SacdipError` and nothing wider, so a
``KeyError`` from a real bug still reaches the user as a traceback, which is
where a bug belongs.

``tests/test_hygiene.py`` asserts that every ``*Error`` class defined under
``src/sacdip/`` inherits this one, so a module added in a later phase cannot
reintroduce the escape.
"""

from __future__ import annotations

__all__ = ["SacdipError"]


class SacdipError(Exception):
    """Base of every error :mod:`sacdip` raises deliberately.

    Never raised directly.  Subclasses pair it with the built-in that describes
    the kind of failure -- ``class FitError(SacdipError, ValueError)`` -- so the
    CLI can catch the family while existing ``except ValueError`` callers keep
    working.
    """
