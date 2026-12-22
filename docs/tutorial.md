# Tutorial: identifying an active-site distribution with SACDIP

This is a walkthrough for someone who has never run `sacdip`. It starts from an empty
shell, reproduces the published Pd–N–C result, takes the report apart section by
section, then sets up a run on your own sample. You do not need DFT, a supercomputer or
any electronic-structure code to follow it — everything expensive was done in advance
and lives in the three databases.

Everything below refers to the method paper:

> R. Gleeson *et al.*, *An Integrated Spectroscopy–Microkinetic Approach to Identifying
> Active-Site Distributions in Palladium Single-Atom Catalysts*, **ChemSusChem** 2026,
> 19:e71026, DOI [10.1002/cssc.71026](https://doi.org/10.1002/cssc.71026).

A copy is in [`docs/paper/`](paper/), and every equation, table and figure number the
program prints points into it.

---

## 0. What the program actually does

You give it:

* a measured **XPS core-level peak** (for the Pd–N–C case, the N 1s region),
* a measured **XANES spectrum** (Pd K-edge),
* a handful of numbers about the sample: the pyrolysis temperature, the cell
  temperature, the NH₃-richness of the synthesis, and where the experimental reference
  peaks sit,
* three **databases** of pre-computed candidate structures.

It gives back **how much of each candidate site your sample contains**, and what that
mixture should do in the oxygen reduction reaction.

Between the two it runs steps [A]–[F] of the paper's Scheme 1:

| step | what happens | where it shows up |
|---|---|---|
| [A] | free energy of formation ΔG_f of every candidate, at your synthesis temperature and NH₃ richness | `## [A]` table, `figures/screen.png` |
| [B] | R-factor of each candidate's simulated XANES against your measurement — a **sanity check**, never a filter | same table, `figures/xanes.png` |
| [C] | ΔSCF cluster binding energies extrapolated to the infinite solid through 1/√N | `## [C]` table, `figures/extrapolation.png` |
| [D] | least-squares fit of your XPS peak as a sum of those sites → **the distribution** | `## [D]`, `figures/distribution.png` |
| [E] | Boltzmann populations at the synthesis temperature, as an independent cross-check | `## [E]` |
| [F] | ORR activity, selectivity and stability of the identified sites | `## [F]`, `figures/volcano.png` |

Only sites with ΔG_f ≤ 0 are carried from [A] into [C]; the R-factor is reported beside
them and never removes anything.

---

## 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev]"      # from a clone of the repository
sacdip --help
```

Python ≥ 3.10; numpy, scipy, ase, pyyaml, pandas and matplotlib come with it. Confirm
the install with the test suite, which includes an end-to-end run of the shipped
example and asserts the published numbers:

```bash
pytest
```

If `sacdip` is not on your `PATH` after the install (a common situation on a cluster
where the environment is not activated), `python -m sacdip.cli` does the same thing and
takes the same arguments.

---

## 2. Run the shipped example

Everything the published case needs is in [`examples/pdnc/`](../examples/pdnc/): the two
spectra, the three databases and the input file that ties them together. Check it
first:

```bash
sacdip validate examples/pdnc/input.yaml
```

```
sacdip: note: environment n_1s uses ADF output(s) that contained an ERROR line: ...
sacdip: note: environment n_1s has complete run-type triplets for 2 cluster size(s), ...
examples/pdnc/input.yaml: valid
```

`validate` opens the input file, both spectra and all three databases and reports
**every** problem it finds at once rather than the first. Lines beginning
`sacdip: error:` are fatal and stop a run; `sacdip: note:` lines are things you should
know about the data but that do not stop anything — here, that some ADF outputs behind
the cluster energies contain an ERROR line, and that one environment has too few
cluster sizes to extrapolate. Exit code is 0 when valid, 2 when not.

Now run it:

```bash
sacdip run examples/pdnc/input.yaml
```

```
PdN4C10: 59.3 %
PdN4C10+1N: 40.7 %
fit R^2 = 0.9830 over 2 passing site(s)
PdN4C10: U_L(4e-) = 0.27 V, U_L(2e-) = 0.27 V, 2e-selective
PdN4C10+1N: U_L(4e-) = 0.26 V, U_L(2e-) = 0.26 V, 2e-selective
ensemble: dG(OOH*) = 4.65 eV, 2e-selective
report:  examples/pdnc/results/report.md
result:  examples/pdnc/results/result.json
figure:  examples/pdnc/results/figures/screen.png
... (five figures)
12 warning(s) and 6 disclosure(s) are in the report
```

That is the paper's result: **PdN₄C₁₀ 59.3 %, PdN₄C₁₀+1N 40.7 %**, R² = 0.9830.

Two things to notice before moving on.

**The output went next to the input file, not to your working directory.** Every path
inside an input file — the spectra, the databases, `output.dir` — resolves relative to
the input file itself, so an input directory is a self-contained unit you can copy
anywhere and still run. The `-o` flag is the exception: it is an ordinary path,
relative to wherever you are standing.

```bash
sacdip run examples/pdnc/input.yaml -o /scratch/run1   # somewhere else
sacdip run examples/pdnc/input.yaml --no-figures       # skip matplotlib entirely
sacdip run examples/pdnc/input.yaml --no-sensitivity   # skip the sweep (faster, no ranges)
```

**The run ended with 12 warnings and 6 disclosures.** That is normal and it is not
noise. `run` refuses an input file that `validate` calls invalid, precisely so that
whatever *does* come out is accompanied by an honest list of what it rests on. Section 4
below is about reading that list.

---

## 3. Reading the report

`report.md` is the same content as `result.json` written for a person. Open it in any
Markdown viewer.

### Result

```
| site       | abundance | one-at-a-time range |
| PdN4C10    | 59.3 %    | 51.4--66.7 %        |
| PdN4C10+1N | 40.7 %    | 33.3--48.6 %        |
```

The headline, with the uncertainty envelope the paper quotes: the effect of a coherent
0.10 eV binding-energy shift and of a ±10 % width variation, **each applied alone**.

### Assumptions

A table of every choice the answer depends on — both temperatures, *n*, σ and where it
came from, the line shape, the solver, the XANES shift and whether it was calibrated or
given, the rounding grid, the water reference. A distribution quoted without these is
not reproducible, which is why the block is not optional and not abbreviated.

### [A] and [B] — screen and sanity check

```
| site       | dG_f / eV | dG_f <= 0 | in passing set | R-factor |
| PdN4C10    | -4.235    | yes       | yes            | 0.002324 |
| PdN4C10+1N | -4.201    | yes       | yes            | 0.002205 |
| PdN4CA+1N  |  2.972    | no        | no             | 0.004857 |
| ...        |           |           |                |          |
```

Nine candidates; two have ΔG_f ≤ 0 at 900 °C with n = 2.6 and go forward. The chemical
potentials used are printed above the table, and `figures/screen.png` is the same
information as PDF Fig. 1.

The R-factor column is diagnostic only. A passing site whose R-factor exceeds
`xanes.rfactor_warn_ratio` times the best passing R-factor gets flagged in the report —
it is still never removed.

### [C] — extrapolated binding energies

One row per **environment**, not per site: PdN₄C₁₀+1N has three inequivalent nitrogens,
so it contributes three peaks. `E_B^VBM` is the extrapolated ΔSCF binding energy, the
slope and R² describe the 1/√N fit itself, and the cluster sizes tell you how many
points that fit had. A poor extrapolation R² here (the example has several) is a reason
to look at `figures/extrapolation.png` before trusting the corresponding peak.

### [D] — the fit

The peaks that entered the fit, with position, Δ_exp against your experimental anchor,
and the fitted amplitude. Environments whose `env_type` is not `xps.fit_peak` are listed
separately as extrapolated-but-not-fitted — the graphitic environment is not mixed into
a pyridinic fit.

The metal-free reference peak is fitted with the rest, then removed, and the metal sites
renormalised. In the example it carries 43.7 % of the peak area, which is why the
reported 59.3 / 40.7 split is a split of what remains.

Then the sensitivity block, which gives **three ranges that are not interchangeable**:

| site | one-at-a-time | combined grid | independent corners |
|---|---|---|---|
| PdN4C10 | 51.4–66.7 | 47.0–66.3 | 16.6–74.7 |

The first is the published envelope. The second varies binding energy and width
together. The third moves each peak independently, and its width is the honest statement
of how close this decomposition comes to being non-identifiable at 0.1 eV binding-energy
accuracy. Quote the one that matches the claim you are making, and say which it is.

### [E] — Boltzmann check

Eq. 10 at the synthesis temperature (58.1 / 41.9 % here, against 59.3 / 40.7 % from the
spectra) with the effect of a ±5 % change in μ_N beside it — which swings the population
to 95.8 / 4.2 %. The agreement is supporting evidence; the sensitivity is the reason it
cannot replace the spectroscopic answer.

### [F] — ORR performance

ΔG(OOH\*), ΔG(O\*), ΔG(OH\*) at the **experiment** temperature, both limiting
potentials, both overpotentials, the selectivity verdict, the four elementary steps with
the limiting one named, the ensemble as one weighted point, and ΔG_f in both solvation
treatments under `### Stability`.

Read the verdict carefully, because the report tells you which comparison produced it.
In the example both identified sites sit on the weak-binding leg — ΔG(OOH\*) = 4.65 eV
against a 4-electron volcano peak at 4.06 eV — so the first reduction limits *both*
paths and U_L(2e⁻) = U_L(4e⁻) = 0.27 V by construction. The limiting-potential
comparison decides nothing there. The 2-electron verdict comes from the overpotential
against each path's own equilibrium potential: η(2e⁻) = 0.43 V against η(4e⁻) = 0.96 V.

A site with incomplete database rows degrades rather than fails: without `O`/`OH` only
the 2-electron leg is reported; without `OOH` the descriptor comes from the OH\* scaling
relation and is flagged; a site whose clean slab and adsorbates are at different
solvations is reported as unavailable rather than answered by mixing the two.

### Disclosures and warnings

**Read these.** Disclosures are standing statements about where this implementation
knowingly differs from the printed paper — the recomputed R-factors, the extrapolation
variable, the water reference — each cross-referenced to
[`docs/open_questions.md`](open_questions.md). None of them moves a published
conclusion, and the point of printing them every time is that you find out before a
referee does.

Warnings are about *this* run. In the example they include the ADF ERROR lines, the site
with too few cluster sizes, the two peak pairs sitting at the 0.60 eV resolution limit,
and the mixed-solvation caveat on ΔG_f.

### `result.json`

The same numbers, machine-readable, top-level keys `sample`, `assumptions`, `screen`,
`binding_energies`, `distribution`, `boltzmann`, `performance`, `disclosures`,
`warnings`. The shape is pinned by `examples/pdnc/expected_output.json`, so it is safe
to write scripts against.

---

## 4. Change one thing and see what moves

The fastest way to learn what the knobs do is to copy the example directory and turn
them one at a time.

```bash
cp -r examples/pdnc /tmp/mytest
```

**Let the XANES shift be fitted instead of given.** Replace `energy_shift_ev: 7.8` with
`energy_shift_ev: auto` and the program calibrates it on the most stable candidate. It
comes back at 7.62 eV, and the report says `(calibrated on the most stable candidate)`
instead of `(taken from the input file)`.

**Force a third site into the fit.** `screening.sites.include` is *additive* — it adds a
site to the passing set without removing those that passed on their own:

```yaml
screening:
  sites:
    include: [PdN4CZ]
```

This is the paper's three-site case. The fit returns PdN₄CZ 62.8 %, PdN₄C₁₀+1N 37.2 %,
PdN₄C₁₀ 0.0 % at R² = 0.9842 — a marginally better R² that has pushed one site to zero,
with a resolution warning on the pair the data cannot separate. It is the clearest
demonstration in the package of why a better R² is not a better answer, and why the
independent-corners range in section [D] is reported at all.

**Move the NH₃ richness.** `nh3_richness_n` enters Eq. 3 with d(ΔG_f)/dn ≈ −0.95 eV per
unit, so it decides which sites pass the screen at all. It is the single most
consequential number in the file. Set it from your synthesis, not by what makes the
answer come out well.

---

## 5. Your own sample

### 5.1 Lay out a directory

```
my_sample/
├── input.yaml
├── my_xps.csv
├── my_xanes.csv
├── xps_clusters.db
├── xanes_periodic.db
└── performance.db
```

Copy the three databases from `examples/pdnc/` if your metal and site family are already
covered by them; build your own if not (section 6).

### 5.2 Prepare the spectra

Both files are two columns, *x* then *y*, comma-, tab- or whitespace-separated, with or
without a header. Header and comment lines are skipped, and a file written in the
descending binding-energy convention is reversed silently.

* **XPS** — energies in eV, absolute binding energy. Give the program the background-
  corrected component you intend to fit and set `background: shirley_applied`; set
  `background: raw` to have a Shirley background subtracted here instead.
* **XANES** — energies in eV **relative to the edge**, not absolute. Normalisation is
  min-max and is done internally; do not pre-normalise.

### 5.3 Write `input.yaml`

Start from [`examples/pdnc/input.yaml`](../examples/pdnc/input.yaml), which is commented
line by line, and change every number to one that is a property of your sample. The
schema refuses unknown keys, so a typo in a key name is an error and never a silently
ignored default.

```yaml
sacdip_version: 1                  # required; 1 is the only version

sample:
  name: my_sample
  metal: Pd                        # must match the databases
  reaction: orr                    # the only reaction in v1
  synthesis_temperature_c: 900     # pyrolysis T — sets mu_N (Eq. 3) and Eq. 10
  experiment_temperature_c: 25     # cell T — sets every performance free energy
  nh3_richness_n: 2.6              # Eq. 3; n > 2 is NH3-rich

xps:
  file: my_xps.csv
  core_level: N1s
  background: shirley_applied      # shirley_applied | raw
  reference_peaks:                 # one per env_type among the candidates
    pyridinic: 398.2
    graphitic: 400.8
  fit_peak: pyridinic              # which of those peaks this file is
  metal_free_reference:            # optional; fitted, reported with and without it
    label: N-doped pyridinic
    binding_energy_ev: 397.9
  sigma_ev: 0.58                   # or fwhm_ev: 1.37 — give exactly one
  lineshape: gaussian              # gaussian | voigt (voigt also takes gamma_ev)
  solver: exact                    # exact | slsqp
  be_uncertainty_ev: 0.1           # drives the sensitivity sweep
  round_positions_to_ev: 0.1       # or null to fit unrounded intercepts

xanes:
  file: my_xanes.csv
  edge: Pd-K
  energy_shift_ev: 7.8             # a number, or "auto" to calibrate it
  normalisation: minmax
  rfactor_warn_ratio: 2.0          # flags, never removes

screening:
  criterion: dgf_le_zero           # the only criterion in v1
  dgf_base_only: false             # true: dG_f on bare sites only; X_O2 etc. pass (or are forced) iff X is
  # variants: [X_O2]               # keep only these adsorbate sites (need dgf_base_only); [] = bare sites only; omit for all
  sites:
    include: []                    # additive
    exclude: []

databases:
  xps_clusters: xps_clusters.db
  xanes_periodic: xanes_periodic.db
  performance: performance.db
  candidate_filter: {metal: Pd}

performance:
  solvation: implicit              # implicit | vacuum; omit to let the database choose
  water_reference: saturation      # saturation | explicit (+ water_pressure_bar)

output:
  dir: results
  figures: true
```

Three fields deserve a second look.

**`sigma_ev` / `fwhm_ev`.** Give exactly one — the instrumental-plus-natural width of
your measured peak, from the FWHM of the corrected experimental peak. It fixes the
resolution limit the report warns against, so it is not a fitting knob.

**`reference_peaks` and `fit_peak`.** Every `env_type` present among your candidates
needs an experimental anchor, or Δ_exp has no meaning; `validate` names any that are
missing. `fit_peak` says which of those anchors the file in `xps.file` corresponds to.

**`performance.solvation`.** Naming a treatment is never answered with the other one. A
site that lacks `implicit` rows is reported as having no performance data rather than
quietly answered in vacuum.

### 5.4 The validate loop

```bash
sacdip validate my_sample/input.yaml
```

Fix everything it prints, re-run, repeat. It checks the file against the real data — that
your core level exists in the database for your metal, that the candidates' environments
are all anchored, that an included or excluded site is a site that exists. Typical
messages:

```
sacdip: sample has unknown key(s): synthesis_temp_c. Accepted keys are
  experiment_temperature_c, metal, name, nh3_richness_n, reaction, synthesis_temperature_c

sacdip: xps.reference_peaks has no entry for env_type graphitic; the candidates use
  graphitic, pyridinic and Delta_exp is undefined without an experimental anchor for each

sacdip: screening.sites.include names PdN4C11, which is not a candidate;
  candidates are Pd4N3C10, PdN4C10, PdN4C10+1N, ...
```

Then run it.

---

## 6. The databases

Three ASE (SQLite) databases, linked only by the `site_id` string:

| database | one row per | holds |
|---|---|---|
| `xps_clusters.db` | (site, cluster size, excited atom, core level, run type) | ΔSCF cluster energies for the 1/√N extrapolation |
| `xanes_periodic.db` | (site, absorber, edge) | simulated XANES of the periodic structure |
| `performance.db` | (site, adsorbate, solvation) | DFT energies plus vibrational and entropic corrections |

Inspect them before writing an input file against them:

```bash
sacdip db sites xanes_periodic.db --metal Pd     # which site_id values exist
sacdip db info  xps_clusters.db                  # every column, and how many rows have it
sacdip db check xps_clusters.db xanes_periodic.db performance.db
```

`db check` is the one to run on a database you did not build. It prints a row per site —
cluster sizes, environments, whether XANES exists, which adsorbates and solvations are
present — and then the rule violations:

```
site_id      sizes  envs(skipped)  xanes  adsorbates       solvation
PdN4C10      4      1              yes    O,OH,OOH,clean   implicit,vacuum
PdN4C8       -      0(1)           yes    O,OH,OOH,clean   implicit,vacuum
warning: rule 4.4.3: PdN4C8 n_1s has complete run-type triplets for only 2 cluster
  size(s) (need 3); its extrapolation will be skipped

9 site(s), 0 violation(s), 1 warning(s)
```

It exits 1 on a hard violation and 0 otherwise. Soft gaps like the one above are printed
as warnings because such a site can still be identified — only that part of the analysis
is unavailable.

### Building your own

`scripts/build_dbs.py` builds all three from raw ADF, FDMNES and VASP output. It is a
build-time tool for people with HPC access and is not imported by the runtime package:

```bash
python scripts/build_dbs.py xps   --root <site dir> --site-id MN4C10 --metal Pd --out xps_clusters.db
python scripts/build_dbs.py xanes --root <site dir> --site-id MN4C10 --metal Pd --out xanes_periodic.db
python scripts/build_dbs.py perf  --manifest <manifest>.yaml --root <base> \
       --reference-root <shared refs> --adsorbate-root <ORR runs> --out performance.db

# or a whole paper from one YAML description of its sites
python scripts/build_dbs.py sites --sites scripts/pd_paper_sites.yaml --root <base> --out-dir .
```

`scripts/pd_paper_sites.yaml` and `scripts/pd_paper_perf_manifest.yaml` describe the nine
Pd sites of the paper and are the templates to copy: which directory each site came from,
its canonical `site_id`, which cluster indices and nitrogen environments to read, and
which of those are graphitic rather than pyridinic. Nothing about a particular paper
lives in the script itself. Every `source_path` written is relative to the build root, so
a shipped database never carries your directory layout.

Run `sacdip db check` on what you built before running anything against it.

---

## 7. Driving it from Python

The CLI is a thin wrapper. Each stage is importable and returns its own dataclass:

```python
from sacdip.input import load, validate
from sacdip.pipeline import run
from sacdip.io import report

inp = load("examples/pdnc/input.yaml")

check = validate(inp)
if not check.ok:
    raise SystemExit(str(check))

result = run(inp, sensitivity=True)

print(result.distribution.fractions)     # {'PdN4C10': 59.26, 'PdN4C10+1N': 40.74}
print(result.screen.passing)             # ('PdN4C10', 'PdN4C10+1N')
print(result.distribution.result.r_squared)
print(result.performance.result.ensemble.selectivity)

report.write(result, "out/", figures=True)   # result.json, report.md, figures/
as_dict = report.to_dict(result)             # the same JSON structure, in memory
```

`sacdip.pipeline` also exposes the stages individually — `screen`, `extrapolate`,
`fit_distribution`, `boltzmann_check`, `performance` — if you want to stop partway or
substitute your own step.

Two invariants make this safe to build on. **Nothing is hidden in a plot**: every number
a figure could show is on one of these dataclasses, and `sacdip.plotting` computes
nothing. **No number about your sample lives in the code**: temperatures, reference
peaks, widths, the NH₃ richness and the site names all arrive through the input file or
the databases.

Errors the package raises deliberately all inherit from `sacdip.errors.SacdipError`, so
catching that one family is enough. A traceback from anything else is a bug.

---

## 8. Before you quote a number

* Did `validate` pass without notes you have not read?
* Did you read the **warnings** section of the report, not just the result table?
* Are any of your fitted peaks closer than the resolution limit at your σ? The report
  says so explicitly when they are.
* Which of the three sensitivity ranges are you quoting, and have you said which?
* Does the Boltzmann check in [E] agree with the spectroscopic answer? If it does not,
  say so — it is evidence about the sample, not a failure of the fit.
* Is the [F] selectivity verdict from the limiting potentials or from the overpotentials?
  The report names which, and the distinction matters.
* Do the **disclosures** touch the claim you are about to make? Check
  [`docs/open_questions.md`](open_questions.md) for the one that does.

---

## 9. Troubleshooting

| what you see | what it means |
|---|---|
| `... has unknown key(s): X. Accepted keys are ...` | a typo, or a key at the wrong nesting level. Unknown keys are refused so a misspelled temperature cannot read as "absent". |
| `xps.reference_peaks has no entry for env_type X` | your candidates contain an environment type you gave no experimental anchor for. Add it, or narrow `databases.candidate_filter`. |
| `xps.core_level is 'N1s' but ... holds core level(s) ... for metal 'Pd'` | the database was built for a different core level, or for a different metal than `sample.metal`. |
| `no candidate site matches metal ... and core level ...` | the join across the three databases produced nothing. Run `sacdip db sites` and `sacdip db check` to see what is actually there. |
| `refusing to run an input file with errors` | `run` will not produce a report whose assumptions block would be fiction. Run `validate` for the full list. |
| `environment X has complete run-type triplets for 2 cluster size(s), below the minimum of 3` | that environment cannot be extrapolated and drops out of the fit. It is a gap in the database, not in your input. |
| `... uses ADF output(s) that contained an ERROR line` | the underlying calculation reported an error. The energies were kept but check them before relying on that environment. |
| `peaks A and B are 0.60 eV apart, just below the 0.60 eV resolution limit` | the split between those two is determined only weakly, and is the first thing a systematic binding-energy error will move. |
| `no performance data (clean missing from performance.db)` | the site can still be identified; only its ORR numbers are unavailable. |
| exit code 2 | something you can fix. Exit 1 from `db check` means a hard integrity violation in the database. |

---

## Where to go next

* [`README.md`](../README.md) — the condensed reference for the input file and the CLI.
* [`docs/open_questions.md`](open_questions.md) — every disclosure, in full, with what is
  still waiting on the author.
* [`claude/SACDIP_inverted_exploration_workplan.md`](../claude/SACDIP_inverted_exploration_workplan.md)
  — the build plan, and the section numbers the warnings cite.
* Reference data for the worked Pd–N–C example: DTU Data, DOI
  [10.11583/DTU.30416629](https://doi.org/10.11583/DTU.30416629).

Scope of v1: the oxygen reduction reaction only; ASE (SQLite) databases only; a
thermodynamic volcano rather than a microkinetic model.
