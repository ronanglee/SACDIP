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

## Status

Version `0.1.0.dev0` — **phases 0 to 6 complete**: identification and performance both
work end to end.

- `sacdip run input.yaml` runs steps [A]–[F] of the paper's Scheme 1 — the thermodynamic
  screen, the XANES sanity check, the ΔSCF extrapolation, the distribution fit with its
  sensitivity sweep, the Boltzmann check and the ORR volcano — and writes `result.json`,
  `report.md` and five figures.
- `sacdip validate input.yaml` checks an input file against its spectra and its databases
  and prints every problem it finds at once.
- `sacdip db check|info|sites` inspects the databases. The three for the nine Pd sites of
  the paper are shipped in `examples/pdnc/`, beside the input file that uses them.
- **Step [F], ORR performance, reports ΔG(OOH\*), ΔG(O\*) and ΔG(OH\*) at the experiment
  temperature, both limiting potentials, the selectivity, one volcano figure carrying the
  4- and 2-electron envelopes together, and ΔG_f in both solvation treatments.** A site
  whose database rows are incomplete degrades rather than fails: without `O`/`OH` only the
  2-electron leg is reported, without `OOH` the descriptor comes from the OH\* scaling
  relation and is flagged, and a site whose clean slab is at a different solvation than its
  adsorbates is reported as unavailable rather than answered by mixing the two.

Running the shipped example reproduces the paper: **PdN₄C₁₀ 59.3 %, PdN₄C₁₀+1N 40.7 %**
with R² = 0.9830, and a one-at-a-time uncertainty envelope of 51–67 %. Every published
number in work plan section 6.2 is asserted in `tests/test_pipeline_pdnc.py`.

Step [F] then puts both identified sites on the weak-binding leg of the volcano —
ΔG(OOH\*) = 4.65 eV against the 4-electron peak at 4.06 eV — so the first reduction,
O₂ + (H⁺ + e⁻) → OOH\*, limits **both** reaction paths and U_L(2e⁻) equals U_L(4e⁻) at
0.27 V by construction. The limiting-potential comparison therefore decides nothing there,
and the selectivity comes from the overpotential against each path's own equilibrium
potential: η(2e⁻) = 0.43 V against η(4e⁻) = 0.96 V. **PdN₄C₁₀ is 2-electron selective**,
which is the paper's qualitative finding, and the report always says which of the two
comparisons produced the verdict.

```bash
sacdip run examples/pdnc/input.yaml
```

The report also states four things the package does **not** reproduce from the paper, each
recorded in [`docs/open_questions.md`](docs/open_questions.md) — most importantly that the
shipped R-factors are recomputed and differ from PDF Table 3 on seven of nine sites. None
of them changes a published conclusion; screening is on ΔG_f ≤ 0 and the R-factor is
reported, never a filter.

The build plan is in
[`claude/SACDIP_inverted_exploration_workplan.md`](claude/SACDIP_inverted_exploration_workplan.md);
what is still waiting on the author is in [`docs/open_questions.md`](docs/open_questions.md).

Scope of v1: the oxygen reduction reaction only; ASE (SQLite) databases only; thermodynamic
volcano rather than a microkinetic model.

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

`run` and `validate` exit 0 on success and 2 on anything a user can fix. `run` refuses an
input file that `validate` reports errors for: running anyway would produce a report whose
assumptions block is fiction.

`db check` exits 1 on a hard violation of the cross-database rules and 0 otherwise; soft
gaps (a site with no ORR data, an environment with too few cluster sizes) are printed as
warnings, because such a site can still be identified — only its performance is unavailable.
For the shipped Pd databases the remaining soft gap is `PdN4C8`, whose backup holds too few
cluster sizes to extrapolate.

Everything the program does is fixed by one input file — the shipped one is
[`examples/pdnc/input.yaml`](examples/pdnc/input.yaml), and every path in it is resolved
relative to the file itself, so the directory can be copied anywhere and still run:

```yaml
sacdip_version: 1
sample:
  name: Wang2022_PdNC
  metal: Pd
  reaction: orr                    # only "orr" in v1
  synthesis_temperature_c: 900     # sets mu_N (Eq. 3), the gas free energies and Eq. 10
  experiment_temperature_c: 25     # sets every performance free energy; no default
  nh3_richness_n: 2.6              # NH3-richness of the synthesis; dDeltaG_f/dn ~ -0.95 eV

xps:
  file: wang_et_al_xps_pyridinic_background_corrected.csv
  core_level: N1s
  background: shirley_applied
  reference_peaks:                 # experimental anchors, keyed by env_type
    pyridinic: 398.2
    graphitic: 400.8
  fit_peak: pyridinic
  metal_free_reference:
    label: N-doped pyridinic
    binding_energy_ev: 397.9
  sigma_ev: 0.58
  lineshape: gaussian              # gaussian | voigt
  solver: exact                    # exact | slsqp
  be_uncertainty_ev: 0.1
  round_positions_to_ev: 0.1

xanes:
  file: wang_exp_vals.csv
  edge: Pd-K
  energy_shift_ev: 7.8             # or "auto"
  normalisation: minmax
  rfactor_warn_ratio: 2.0

screening:
  criterion: dgf_le_zero           # DeltaG_f <= 0 is the only criterion in v1
  sites:
    include: []
    exclude: []

databases:
  xps_clusters: xps_clusters.db
  xanes_periodic: xanes_periodic.db
  performance: performance.db
  candidate_filter: {metal: Pd}

performance:
  solvation: implicit              # omit to let the database choose
  water_reference: saturation      # liquid water, as the vapour it is in equilibrium with

output:
  dir: results/
  figures: true
```

## The databases

Three ASE SQLite databases, linked only by the `site_id` string:

| database | one row per | holds |
|---|---|---|
| `xps_clusters.db` | (site, cluster size, excited atom, core level, run type) | ΔSCF cluster energies for the 1/√N extrapolation |
| `xanes_periodic.db` | (site, absorber, edge) | simulated XANES spectra of the periodic structure |
| `performance.db` | (site, adsorbate, solvation) | DFT energies plus vibrational/entropic corrections |

They are shipped in `examples/pdnc/` rather than under `tests/`, so that
`sacdip run examples/pdnc/input.yaml` needs nothing outside `examples/` and the files a
user runs against are the files the test suite runs against.

`scripts/build_dbs.py` builds them from raw ADF, FDMNES and VASP output. It is a build-time
tool for people with HPC access and is not imported by the runtime package:

```bash
# one site at a time
python scripts/build_dbs.py xps   --root <site dir> --site-id MN4C10 --metal Pd --out xps_clusters.db
python scripts/build_dbs.py xanes --root <site dir> --site-id MN4C10 --metal Pd --out xanes_periodic.db
python scripts/build_dbs.py perf  --manifest <manifest>.yaml --root <base> \
       --reference-root <shared refs> --adsorbate-root <ORR runs> --out performance.db

# or a whole paper from one YAML description of its sites
python scripts/build_dbs.py sites --sites scripts/pd_paper_sites.yaml --root <base> --out-dir .
```

`scripts/pd_paper_sites.yaml` and `scripts/pd_paper_perf_manifest.yaml` describe the nine Pd
sites of the paper: which directory each came from, its canonical `site_id`, which cluster
indices and nitrogen environments to read, and which of those are graphitic rather than
pyridinic. Nothing about a particular paper lives in the script itself.

Every `source_path` written is relative to the build root, so a shipped database never
carries the build machine's directory layout.

Two names are unavailable as key-value pairs because `ase.db` owns them: `natoms` (ASE
computes it from the stored structure and refuses the kvp) and `charge` (ASE accepts the
write but reads back the structure's own total charge). The ADF job file's atom count is
therefore stored as `calc_natoms` — giving rule 4.4.4 two independent sources to compare —
and the ADF total system charge as `system_charge_e`.

## What a run produces

`output.dir` is filled with the files below. Like every path in the input file, it
resolves **against the input file, not the working directory** — so
`sacdip run examples/pdnc/input.yaml` writes to `examples/pdnc/results/`, wherever
you started it. That is what makes an input directory a movable unit; pass `-o` to
send the output somewhere else.

| file | what it is |
|---|---|
| `result.json` | every stage's numbers, machine-readable; the shape is pinned by `examples/pdnc/expected_output.json` |
| `report.md` | the same content for a person: the result, the assumptions, each stage, the three uncertainty ranges, the disclosures and the warnings |
| `figures/screen.png` | ΔG_f and the R-factor per candidate (PDF Fig. 1) |
| `figures/xanes.png` | measured and calculated XANES for the passing sites |
| `figures/extrapolation.png` | E_B against N^(−1/2), one panel per environment (PDF Fig. S10) |
| `figures/distribution.png` | the fit, its components and their ±δ bands (PDF Fig. 3) |
| `figures/volcano.png` | both limiting-potential envelopes against ΔG(OOH\*), each identified site, and the ensemble as one weighted point |

The report always lists every assumption the answer depends on — both temperatures, *n*,
σ and where it came from, the line shape, the solver, the XANES shift and whether it was
calibrated, the rounding grid, and whether a metal-free reference peak was fitted and
removed. A distribution without those is not reproducible.

It also gives **three** uncertainty ranges separately and labelled, because they are not
interchangeable: the one-at-a-time envelope the paper quotes, the wider combined grid, and
the independent per-peak corners, which are wide enough to show how close the
decomposition comes to being non-identifiable at this binding-energy accuracy.

## License

MIT (see [`LICENSE`](LICENSE)) — provisional default pending confirmation by the author.
