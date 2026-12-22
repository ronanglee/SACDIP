# SACDIP — inverted exploration

**SACDIP** (Single Atom Catalyst DIscovery Platform) turns measured spectra into an
active-site distribution. In *inverted exploration* mode you hand the program an XPS
core-level spectrum, a XANES spectrum and a handful of synthesis and experiment
parameters; it searches a pre-computed database of candidate single-atom-catalyst
structures, screens them on their free energy of formation, fits the experimental XPS
peak with the extrapolated ΔSCF binding energies of the surviving sites, and reports the
resulting site distribution together with its oxygen-reduction performance (activity,
selectivity from a combined 2e⁻/4e⁻ volcano, stability from the solvated formation
energy). No electronic-structure code and no HPC access are needed at run time.

The procedure is the one published in

> R. Gleeson, A. Fortunelli, M. M. Hommelgaard, M. Stener, Y. Hu, H. A. Hansen,
> *An Integrated Spectroscopy–Microkinetic Approach to Identifying Active-Site
> Distributions in Palladium Single-Atom Catalysts*, **ChemSusChem** 2026, 19:e71026.
> DOI [10.1002/cssc.71026](https://doi.org/10.1002/cssc.71026) (open access, CC-BY).

Equation, table and figure numbers in the code and in the generated report refer to that
article. Reference data for the worked Pd–N–C example: DTU Data,
DOI [10.11583/DTU.30416629](https://doi.org/10.11583/DTU.30416629).
Running the shipped example reproduces the paper: **PdN₄C₁₀ 59.3 %, PdN₄C₁₀+1N 40.7 %**
with R² = 0.9830, and a one-at-a-time uncertainty envelope of 51–67 %. 
An additional volcano plot is also produced outlining the activity and selectivity of each site.

## Install

```bash
python -m pip install -e ".[dev]"   # from a clone
sacdip --help
```

Python ≥ 3.10. Dependencies: numpy, scipy, ase, pyyaml, pandas, matplotlib.

New here? [`docs/tutorial.md`](docs/tutorial.md) walks through the shipped example, how to
read the report it produces, and how to set up a run on your own sample. What follows is the
condensed reference.

## Usage

```bash
sacdip db check xps_clusters.db xanes_periodic.db performance.db   # integrity report
sacdip db info  xps_clusters.db                                    # columns and coverage
sacdip db sites xanes_periodic.db --metal Pd                       # the site_id values

sacdip validate input.yaml     # check the input file, the spectra and the databases
sacdip run input.yaml          # run the pipeline, write results/ (JSON, markdown, figures)
sacdip run input.yaml -o out --no-figures       # somewhere else, without matplotlib
sacdip run input.yaml --no-sensitivity          # skip the sweep; no range in the report
```

## License

MIT (see [`LICENSE`](LICENSE))
