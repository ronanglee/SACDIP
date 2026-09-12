# Reference paper

The single authoritative description of the procedure implemented by `sacdip` is

> R. Gleeson, A. Fortunelli, M. M. Hommelgaard, M. Stener, Y. Hu, H. A. Hansen,
> *An Integrated Spectroscopy–Microkinetic Approach to Identifying Active-Site
> Distributions in Palladium Single-Atom Catalysts*, ChemSusChem 2026, 19:e71026.
> DOI [10.1002/cssc.71026](https://doi.org/10.1002/cssc.71026) — open access, CC-BY.

The local copy is `Gleeson_2026_ChemSusChem_e71026.pdf`, tracked in git so that a fresh
clone has the authoritative document; the article is CC-BY, so redistribution is
permitted. The original filename from the publisher contains a non-ASCII hyphen (U+2010)
that breaks some PDF tools, which is why the copy is renamed. It is excluded from the
built wheel and sdist.

All equation, table and figure numbers in the source, the tests and the generated report
refer to this published version. Pre-revision LaTeX drafts of the manuscript differ from
it (for example in the form of Eq. 3 and in the screening order) and must not be used.

Input spectra and optimised geometries for the worked Pd–N–C example are published at
DTU Data, DOI [10.11583/DTU.30416629](https://doi.org/10.11583/DTU.30416629).
