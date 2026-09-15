"""XPS extrapolation and the site distribution: steps [C] and [D] of the pipeline.

``extrapolate`` turns the ADF Delta-SCF cluster series of ``xps_clusters.db`` into
the extended-system binding energies of PDF Eqs. 4-8, by the ``N^(-1/2)`` fit of
Eqs. 6-7.  ``lineshape`` and ``fit`` supply the area-normalised profiles and the
non-negative, sum-to-one amplitude solver of Eq. 9.  ``distribution`` assembles
the peaks, fits them into one experimental peak, removes the metal-free
reference peak and renormalises, and runs the published sensitivity sweep.

The VBM scheme (Eq. 4) is the only one fitted with; the eps_max scheme (Eq. 5) is
computed and reported (PDF section 2.2).
"""

from . import distribution, extrapolate, fit, lineshape

__all__ = ["distribution", "extrapolate", "fit", "lineshape"]
