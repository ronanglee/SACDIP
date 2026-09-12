"""SACDIP - Single Atom Catalyst DIscovery Platform, inverted exploration mode.

Inverted exploration takes measured spectra (an XPS core-level peak and a XANES
spectrum) plus a small number of synthesis and experiment parameters, searches a
pre-computed database of candidate single-atom-catalyst structures, and returns
the best-fit active-site distribution together with the oxygen-reduction
performance (activity, selectivity, stability) of that ensemble.  No
electronic-structure program and no HPC access are needed at run time.

The scientific procedure implemented here is that of

    R. Gleeson, A. Fortunelli, M. M. Hommelgaard, M. Stener, Y. Hu,
    H. A. Hansen, *An Integrated Spectroscopy-Microkinetic Approach to
    Identifying Active-Site Distributions in Palladium Single-Atom Catalysts*,
    ChemSusChem 2026, 19:e71026.  DOI 10.1002/cssc.71026 (CC-BY).

Equation, table and figure numbers in docstrings throughout the package refer to
that published article.
"""

from __future__ import annotations

__version__ = "0.1.0.dev0"

__all__ = ["__version__"]
