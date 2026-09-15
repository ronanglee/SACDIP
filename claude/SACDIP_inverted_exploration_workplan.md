# SACDIP — Inverted Exploration Mode: Work Plan for the Opus Coding Agent

**Prepared by:** manager agent (Claude), 12 Sep 2026
**For:** the Opus coding agent that will build the `sacdip` Python package
**Owner / reviewer:** Ronan Gleeson (rogle@dtu.dk), DTU Energy
**Status:** v1 — planning document, no code written

---

## 0. Read this first

You are building the **inverted exploration** mode of the Single Atom Catalyst DIscovery Platform (SACDIP) as a pip-installable Python package hosted on PyPI. Nothing else. Do not build the "exploration" (DFT/ML forward) mode, the Streamlit front end, the LLM agent layer, or anything for reactions other than the oxygen reduction reaction (ORR).

Inverted exploration means: a user hands the program **experimental spectra** (an XPS peak and a XANES spectrum) plus a few mission-critical numbers, and the program searches a pre-computed database of candidate single-atom-catalyst (SAC) structures, returns the best-fit **active-site distribution**, and then reports the **ORR performance** (activity, selectivity, stability) of that ensemble. No electronic-structure program and no HPC access are needed at run time.

The scientific procedure is fully specified in **one document, and only this one**:

> R. Gleeson, A. Fortunelli, M. M. Hommelgaard, M. Stener, Y. Hu, H. A. Hansen, *An Integrated Spectroscopy–Microkinetic Approach to Identifying Active-Site Distributions in Palladium Single-Atom Catalysts*, ChemSusChem 2026, 19:e71026. DOI 10.1002/cssc.71026 (open access, CC-BY).
> Local copy: `literature/ChemSusChem - 2026 - Gleeson - An Integrated Spectroscopy Microkinetic Approach to Identifying Active‐Site Distributions in.pdf`

**Authoritative-source rule.** The published PDF above is the sole reference for the procedure, equations, table values and figure numbering. Do **not** read or cite `PdNC-Workflow-paper/main.tex`, `si_render.tex` or `SI.pdf` inside the `claude_revision` folder; they are pre-revision drafts and differ from the published paper (e.g. the draft's Eq. 3 lacks the N₂ term and the draft screens on the R-factor first). If the reviewer-response README or a notebook comment contradicts the PDF, the PDF wins. The filename contains a non-ASCII hyphen (U+2010) that breaks some PDF tools; copy it once into the repo as `docs/paper/Gleeson_2026_ChemSusChem_e71026.pdf` and read that copy. Equation, table and figure numbers used below (Eq. 1–10, Tables 1–4, Figs. 1–3, Schemes 1–2, SI Figs. S6/S10/S11, SI Table S3) refer to the published PDF.

Published data for the example: DTU Data, DOI 10.11583/DTU.30416629 (XANES/XPS input files and optimised XYZ geometries; the Data Availability statement in the PDF).

The **baseline logic** is the working (but notebook-bound) code in the `claude_revision` folder (Windows shortcut in this folder; resolves to `Z:\asm_orr_rxn\xps_xas\Pd_paper_mkm\claude_revision`, Linux path `/home/energy/rogle/asm_orr_rxn/xps_xas/Pd_paper_mkm/claude_revision`). Section 3 maps each notebook cell to a package module. Port that logic; do not re-invent it.

The **ultimate test** is the Pd-N-C example from the paper (Wang et al. sample). Section 6 defines the acceptance numbers. The package is done when it reproduces them from the input file alone.

A QA agent (`sacdip-qa`, defined in `.claude/agents/sacdip-qa.md` with its checklist in `.claude/skills/sacdip-qa/SKILL.md`) reviews every phase. Do not move to the next phase until it signs off.

---

## 1. Scientific overview (what the code must do)

### 1.1 The identification pipeline (paper, Scheme 1)

```
 candidate structures (ase db)
        │
        ▼
 [A] Thermodynamic screen ── ΔG_f(synthesis T, NH3-richness n) ≤ 0 is THE pass criterion
        │                     (PDF §2.1.1, Fig. 1 caption, Table 3 caption)
        ▼
 [B] XANES sanity check ── R-factor (Eq. 1) vs experimental XANES for every candidate;
        │                    reported alongside ΔG_f (Fig. 1 / Table 3); NOT a hard filter.
        │                    Flag a ΔG_f ≤ 0 site whose R-factor is an outlier vs the other passing sites.
        │
        ▼
 [C] XPS binding energies ── extrapolated ΔSCF, E_B^VBM = E(core hole) − E(valence hole),
        │                     linear fit vs N^(−1/2) → intercept at N→∞
        ▼
 [D] Distribution fit ── sum of Gaussians (one per unique N 1s environment) centred at
        │                 E_B^VBM, amplitudes fitted to the experimental pyridinic peak,
        │                 metal-free pyridinic reference peak included then removed,
        │                 remaining weights renormalised → site distribution
        ▼
 [E] Boltzmann check ── P(i) ∝ exp(−ΔG_f(i)/k_B T), compared to [D] (report only)
        │
        ▼
 [F] Performance ── ensemble-weighted ORR volcano (2e⁻ and 4e⁻ on one plot),
                    selectivity from the same descriptor, stability from ΔG_f (implicit solvent)
```

Steps [A]–[E] are the "identification" part. The paper takes it "up to the computation part", i.e. it assumes all DFT numbers already exist. In inverted exploration mode those numbers live in ASE databases (Section 4). The program never runs VASP, ADF or FDMNES.

### 1.2 Key equations (verbatim from the published PDF; implement exactly)

| PDF ref. | Symbol | Definition | Notes |
|---|---|---|---|
| Eq. 1 | R-factor | R = Σ_i [μ_exp(E_i) − μ_calc(E_i)]² / Σ_i [μ_exp(E_i)]² | both spectra min-max normalised to [0,1]; calc interpolated (cubic) onto experimental energy grid |
| Eq. 2 | ΔG_f | E(M_aN_bC_cH_d) − E(C_e) + (e−c)μ_C − aμ_M − bμ_N − dμ_H | graphene reference; μ_C = E(graphene)/N_C; μ_M from DFT (Pd: −1.96 eV in the db) |
| Eq. 3 | μ_N(n) | n[G(NH₃) − 3/2 G(H₂)] + ½[(1−n) G(N₂)] | n > 2 = NH₃-rich synthesis; n is an adjustable parameter. Paper value: n = 2.6, T = 900 °C → μ_N = −5.67 eV (PDF §3.1, Fig. 1 caption). Identical to `thermo_sensitivity.py::chemical_potentials`. |
| §2.1.1 | μ_H | G(H₂)/2 | |
| §2.1.1 | G(gas, T) | E_DFT + ZPE + [H(T)−H(0)] − T·S(T) | vibrational entropy and ZPE from experimental gas-phase heat-capacity data (NIST, ref. 29); tables in `thermo_data.py`; linear interpolation; T in K |
| Eq. 4 | E_B^VBM | E_{N−1}^{ch} − E_{N−1}^{gs} | "hole" bond energy − "valence_hole" bond energy, per cluster. **Primary scheme** (PDF §2.2: used exclusively, MAE 0.10 eV) |
| Eq. 5 | E_B^εmax | E_{N−1}^{ch} − E_N^{gs} − ε_max | secondary scheme (MAE 0.16 eV); ε_max = mean of spin-α/β HOMO from the "sp" run; compute and store, do not fit with it |
| Eq. 6–7 | Extrapolation | E_cluster(N) = E_XPS + m/√N; E_XPS = lim_{N→∞} | `np.polyfit(N**-0.5, E_B, 1)`; intercept is E_XPS. **N is the number of atoms** (§2.2's own words), not Σ Z — the baseline's `validation/unified.py` uses Σ Z and that is how Table 1 was produced; see §6.2's Table 1 note (ruling K) |
| Eq. 8 | E_B^gas | E_{N−1}^{ch} − E_N^{gs} | reference only (small-molecule validation); not used in the pipeline |
| Eq. 9 | Distribution | G_calc(x) = Σ_i A_i exp[−(x−μ_i)²/(2σ_i²)] ≈ G_exp(x) | μ_i = extrapolated E_B; σ "can be treated as a fitted parameter, or taken directly from the experimental spectrum" — Pd case: σ = 0.58 eV from the FWHM of the Shirley-corrected experimental Pd–N peak; amplitudes ≥ 0, Σ = 1; experimental peak area-normalised; peak areas taken as ratios → distribution |
| Eq. 10 | Boltzmann | P(i) = exp(−ΔG_f(i)/k_BT) / Σ_j exp(−ΔG_f(j)/k_BT) | T = synthesis temperature; a "thermodynamic check" supporting the XPS distribution, not a replacement for it |
| §2.1.1 | Screening criterion | keep site ⇔ ΔG_f ≤ 0 eV | R-factor is "a complementary sanity check on the thermodynamic analysis"; it is reported, not used as a filter |
| §2.1.3 | Multiple peaks per structure | sum their fitted areas | "if a structure contains more than one unique N–Pd peak (i.e. PdN₄C₁₀+1N), their respective distributions are summed" |
| §3.1 | Metal-free reference peak | N-doped pyridinic at 397.9 eV included in the fit, then removed and the Pd sites renormalised | "metal free N-doped pyridinic sites are inactive in acidic media" |

### 1.3 Decisions already made (do not re-open)

- **ORR only.** Reaction-specific code lives behind a single `reaction="orr"` switch so it can be extended later, but only ORR is implemented.
- **Screening = ΔG_f ≤ 0, nothing else.** The R-factor is computed for every candidate and reported next to ΔG_f (the PDF's Fig. 1 / Table 3), but it never removes a site. An optional user override (`sites.include` / `sites.exclude` in the input file) exists so the PDF's PdN₄C_Z sensitivity case (44/14/42 %) can be reproduced.
- **N 1s is the identification core level** for M-N-C. Metal 2p ΔSCF is not accurate enough (paper, Framework Limitations). The input file therefore asks for the XPS *core level* and the *reference peak energy*; for the Pd case that is N 1s and the experimental pyridinic peak at 398.2 eV.
- **VBM scheme is primary.** ε_max scheme is computed and stored but not used for the fit.
- **Gaussian line shape is the default.** Voigt (fixed total FWHM) is an option; both exist in `xps_sensitivity.py`.
- **Weight solver:** use the exact active-set enumeration from `reviewer_response_sensitivity/xps_sensitivity.py::fit_weights` as the default. It is deterministic and reproduces the published SLSQP amplitudes to < 1e-10. Keep multi-start SLSQP available behind a flag for parity with the paper text.
- **ASE db** (SQLite `.db`) is the storage backend for now. No other database.
- **Performance = volcano, not microkinetics.** The microkinetic model in the paper is out of scope. Activity and selectivity come from the 2e⁻/4e⁻ thermodynamic volcano; stability from ΔG_f computed with implicit-solvation DFT energies.
- **Package name:** `sacdip`. Python ≥ 3.10. Dependencies: numpy, scipy, ase, pyyaml, pandas, matplotlib. Nothing heavier.

---

## 2. Package layout to build

```
sacdip/
├── pyproject.toml            # build-system: hatchling or setuptools; console script `sacdip`
├── README.md
├── LICENSE                   # ask Ronan; default MIT
├── src/sacdip/
│   ├── __init__.py
│   ├── cli.py                # `sacdip run input.yaml`, `sacdip validate input.yaml`, `sacdip db ...`
│   ├── input.py              # YAML schema, validation, dataclass `SacdipInput`
│   ├── io/
│   │   ├── spectra.py        # read x,y files (csv/tsv/whitespace, header-tolerant), sort, dedupe
│   │   └── report.py         # JSON + markdown + figures
│   ├── db/
│   │   ├── schema.py         # key-value-pair (kvp) names, required keys, validators
│   │   ├── query.py          # select candidates by metal / core level / reaction
│   │   └── link.py           # resolve cluster (XPS) ↔ periodic (XANES/performance) via `site_id`
│   ├── thermo/
│   │   ├── nist.py           # thermo_data.py tables + G(T) interpolation
│   │   └── formation.py      # μ_N(n,T), μ_H, μ_C, ΔG_f, Boltzmann
│   ├── xanes/
│   │   ├── rfactor.py        # normalisation, energy shift, R-factor
│   │   └── screen.py         # ΔG_f ≤ 0 pass list + R-factor sanity report (PDF §2.1.1, Fig. 1)
│   ├── xps/
│   │   ├── extrapolate.py    # E_B^VBM / E_B^εmax per cluster, 1/√N fit, intercept, fit diagnostics
│   │   ├── lineshape.py      # gaussian, voigt (fixed total FWHM), lorentzian
│   │   ├── fit.py            # active-set exact fit (default); SLSQP multi-start (option)
│   │   └── distribution.py   # assemble peaks, include/remove reference peak, renormalise, sum duplicates per structure
│   ├── performance/
│   │   ├── orr.py            # ΔG(OOH*), ΔG(OH*), ΔG(O*) from db; scaling; U_L(2e), U_L(4e)
│   │   ├── volcano.py        # single figure: 2e⁻ and 4e⁻ limiting-potential lines + candidate + ensemble points
│   │   └── stability.py      # ΔG_f with implicit-solvent energies
│   ├── pipeline.py           # orchestrates A→F; every stage returns a dataclass; nothing hidden in plots
│   └── plotting.py           # all figures; never called from compute code
├── tests/
│   ├── data/                 # small fixtures: PdNC experimental csvs, mini ase dbs (built by the extraction script)
│   ├── test_thermo.py
│   ├── test_xanes.py
│   ├── test_xps_extrapolate.py
│   ├── test_xps_fit.py
│   ├── test_pipeline_pdnc.py # THE acceptance test (Section 6)
│   └── test_cli.py
├── scripts/
│   └── build_dbs.py          # the extraction script (Section 5) — separate from the package runtime
└── examples/
    └── pdnc/
        ├── input.yaml
        ├── wang_et_al_xps_pyridinic_background_corrected.csv
        ├── wang_exp_vals.csv   # experimental Pd K-edge XANES
        └── expected_output.json
```

Rules:
- `src/` layout; `pip install -e .` must work on Linux, macOS and Windows.
- Pure functions with numpy arrays in/out. No global state, no `plt.rcParams` in compute modules, no LaTeX text rendering anywhere by default.
- Every physical constant in one place (`sacdip/constants.py`): k_B = 8.617333262145e-5 eV/K, kJ/mol → eV = 1/96.485, J/(mol K) → eV/K = 1.036427e-5.
- No absolute paths. Everything comes from the input file or the db.

---

## 3. Baseline logic → module mapping

Everything below lives in `<claude_revision>/claude_involved_analysis.ipynb` (12 cells) or in `<claude_revision>/reviewer_response_sensitivity/`. Read all of it before writing a line. Port the *logic*, strip the plotting and hard-coded paths.

| Baseline location | What it does | Target module | Porting notes |
|---|---|---|---|
| `thermo_data.py` | NIST Cp/S/H tables for H₂, N₂, NH₃ | `thermo/nist.py` | keep values verbatim; add unit tests on G(H₂, 900 °C) |
| nb cell 2 `get_full_thermo` | G(T) of a gas | `thermo/nist.py` | already clean; the `IdealGasThermo` import is unused |
| nb cell 2 `get_synthesis_energy` | ΔG_f w.r.t. graphene for every SAC | `thermo/formation.py` | **replace file reads with db reads**; μ_Pd = −1.96 eV must come from the db/input, not be hard-coded; the label-mangling string replaces go away (labels come from the db) |
| nb cell 2 `calculate_boltzmann_populations` | Boltzmann P(i) | `thermo/formation.py` | subtract min energy before exp (the notebook comment says so but the code does not) |
| nb cell 0 | XANES R-factor per structure + energy shift (+7.8 eV calibration) | `xanes/rfactor.py` | the +7.8 eV shift is a *calibration to align the most stable structure*; expose it as `energy_shift` in the input with an option `auto` that maximises agreement of the lowest-ΔG_f structure; store the shift used in the report |
| nb cell 3 | ΔG_f vs R-factor dual axis (PDF Fig. 1) | `xanes/screen.py` + `plotting.py` | screening rule per the PDF: keep structures with ΔG_f ≤ 0 (PDF Table 3 caption). R-factor is reported only; emit a warning if a passing site's R-factor exceeds 2× the smallest passing R-factor. (The notebook's commented-out `0.002565` line was a draft-era R cut-off — do not port it.) |
| nb cell 5 `plot_extrapolation` | parse ADF outputs, E_B^VBM & E_B^εmax, 1/√N fit | `xps/extrapolate.py` | the parsing moves to `scripts/build_dbs.py`; the package only sees (natoms, E_hole, E_valence, E_sp, homo_a, homo_b) rows from the db. Note `plot_extrapolation_e_max_vs_lischner` uses N⁻¹ — wrong; use N^(−1/2) as in the paper |
| nb cell 7 | manual-amplitude Gaussian sum, R² | (drop) | superseded by cells 9/10 |
| nb cell 9/10 | SLSQP weight fit, σ fixed 0.58, ±0.1 eV shift | `xps/fit.py`, `xps/distribution.py` | **known bug**: the "add the Pd–N component" loop never fires (no common abscissa). Do not port that. Fit target = the Shirley-corrected pyridinic component alone. |
| `xps_sensitivity.py::fit_weights` | exact active-set weight solver | `xps/fit.py` | port verbatim as the default solver |
| `xps_sensitivity.py::make_shape` | gaussian/voigt/lorentzian | `xps/lineshape.py` | port verbatim |
| `xps_sensitivity.py::two_site_fractions` | remove reference peak, renormalise, sum per structure | `xps/distribution.py` | generalise from hard-coded names to "group by `site_id`" |
| `xps_sensitivity.py::run` (BE ±0.1 sweep, σ sweep, combined grid, MC) | sensitivity | `xps/distribution.py::sensitivity()` | v1 implements exactly what the PDF reports (§3.1, SI Table S3, Fig. 3 shading): (i) coherent ±0.1 eV on all peaks, (ii) ±10 % on σ, (iii) the combined grid of (i)×(ii) whose envelope is the published 67–51 % / 49–33 %, (iv) the independent worst case (PdN₄C₁₀ +0.1 eV, PdN₄C₁₀+1N −0.1 eV → 17/83 %). Monte-Carlo is out of scope. |
| `thermo_sensitivity.py::chemical_potentials` | μ_N(n,T), paper Eq. 3 | `thermo/formation.py` | port verbatim; ignore its docstring comment claiming the paper omits the N₂ term (that referred to an old draft) |
| nb cell 6 / 8 `best_systems` list | which structures are fitted | (input file) | never hard-code structure names |

Things in the baseline you must **not** carry over: `text.usetex`, absolute `/home/energy/...` paths, string-replace label cosmetics, `print` debugging, the `pd` in `'pd' in xps_atom` filter (filter by core level from the db instead), and the unused `place_image`.

---

## 4. Data model — ASE databases

Three SQLite ASE databases, all keyed by the same `site_id` string (e.g. `PdN4C10`, `PdN4C10+1N`, `PdN4CZ`). The link between cluster XPS structures and periodic XANES/performance structures is **only** this key. Do not try to match by geometry.

### 4.1 `xps_clusters.db` — one row per (site, cluster size, excited atom, core level, run type)

| kvp | type | example | required |
|---|---|---|---|
| `site_id` | str | `PdN4C10+1N` | yes |
| `metal` | str | `Pd` | yes |
| `cluster_index` | int | 1..4 | yes |
| `natoms` | int | 57 | yes (also = len(atoms)) |
| `excited_atom_index` | int | 1 | yes |
| `excited_element` | str | `N` | yes |
| `core_level` | str | `1s` | yes |
| `env_label` | str | `1_n_1s` | yes — unique N environment label within the site |
| `env_type` | str | `pyridinic` / `graphitic` | yes — decides which experimental reference peak applies |
| `run_type` | str | `hole` / `valence_hole` / `sp` | yes |
| `bond_energy_ev` | float | −65.83968962 | yes |
| `homo_alpha_ev`, `homo_beta_ev` | float | | `sp` rows only |
| `charge` | float | 1.0 / 0.0 | yes |
| `functional`, `basis`, `frozen_core`, `program`, `program_version` | str | `B3LYP`, `ET-QZ3P`/`ZORA-QZ4P`, ..., `ADF 2025` | yes |
| `terminated_normally` | bool | | yes |
| `source_path` | str | original output path | yes |

`atoms` = the cluster geometry (from `input.xyz` / the job file). The package computes E_B^VBM itself from the three `run_type` rows; it never stores a pre-computed binding energy as the primary value (it may cache one under `eb_vbm_ev` for convenience, but the test recomputes it).

### 4.2 `xanes_periodic.db` — one row per (site, absorber, edge)

| kvp | type | example |
|---|---|---|
| `site_id` | str | `PdN4C10` |
| `metal`, `absorber_element`, `edge` | str | `Pd`, `Pd`, `K` |
| `program`, `program_version`, `method` | str | `FDMNES`, ..., `finite-difference` |
| `radius_ang`, `energy_range` | float / str | 6.0, `-10. 0.1 100` |
| `quadrupole`, `convolved` | bool | |
| `source_path` | str | |

`data` (ASE row `data` dict): `{"energy_ev": [...], "mu": [...]}` from `run_conv.txt` (skip 2 header lines; columns Energy, <xanes>). Also store the raw unconvolved `run.txt` under `data["mu_raw"]` if present.
`atoms` = periodic optimised structure (CONTCAR / `periodic_opt.cif`).

### 4.3 `performance.db` — one row per (site, adsorbate state, solvation)

| kvp | type | example |
|---|---|---|
| `site_id` | str | `PdN4C10` |
| `metal` | str | `Pd` |
| `adsorbate` | str | `clean` / `OOH` / `O` / `OH` / `O2` (ORR set); also `graphene`, `Pd_ref`, `H2`, `N2`, `NH3`, `H2O` reference rows |
| `solvation` | str | `vacuum` / `implicit` |
| `energy_ev` | float | DFT total energy (from OUTCAR / `atoms.get_potential_energy()`) |
| `zpe_ev` | float | vibrational zero-point energy (temperature independent) |
| `cp_ev` | float | ∫Cp dT (0→T_corr) |
| `ts_ev` | float | T_corr·S |
| `corr_temperature_k` | float | the temperature T_corr at which `cp_ev` and `ts_ev` were evaluated (e.g. 298.15) |
| `dg_corr_ev` | float | zpe + cp − ts at T_corr, the single number added to E to get G at T_corr |

`data` (ASE row `data` dict): `{"vib_energies_ev": [...]}` — the real harmonic vibrational energies when a vibrational calculation exists. **At run time the package recomputes `cp_ev`, `ts_ev` and `dg_corr_ev` at the input `experiment_temperature_c` from `vib_energies_ev`** (harmonic approximation for adsorbates; ideal-gas thermochemistry with the stored geometry/symmetry for gas references). Only if `vib_energies_ev` is absent does it fall back to the stored `dg_corr_ev`, and then it must warn whenever `corr_temperature_k` differs from the input temperature by more than 1 K.
| `functional`, `program`, `program_version`, `encut_ev`, `kpoints` | str/float | `BEEF-vdW`, `VASP 6.3.2`, ... |
| `eb_k` | float | 80.0 for implicit rows (VASPsol) |
| `source_path` | str | |

Ronan's instruction: performance rows carry only the identifier, the DFT energy, and the vibrational/entropic corrections as an extra entry. That is exactly this table; ORR free energies are derived at run time.

### 4.4 Cross-db integrity rules (enforce in `db/schema.py`, tested)

1. Every `site_id` in `xps_clusters.db` must exist in `xanes_periodic.db` (cluster ↔ periodic link).
2. Every `site_id` in `xanes_periodic.db` must have at least a `clean` + `OOH` row in `performance.db` for ORR performance to be reported; otherwise the site is identified but flagged "no performance data".
3. Every (site_id, env_label) in `xps_clusters.db` needs all three run types for ≥ 3 cluster sizes, otherwise the extrapolation is skipped for that environment with a warning.
4. `natoms` == `len(atoms)`.

---

## 5. Secondary task — extraction script specification (`scripts/build_dbs.py`)

Ronan asked for "a script to extract data from VASP and ADF calculations into ase dbs". As the manager I am not writing code; this is the specification Opus implements. Deliver as one script with sub-commands. It is a *build-time* tool for people with HPC access; it is shipped in `scripts/`, not imported by the runtime package.

```
python scripts/build_dbs.py xps    --root <dir> --site-id PdN4C10 --metal Pd --out xps_clusters.db [--calc-dir new_vasp_opt_atoms] [--env-map env_map.yaml]
python scripts/build_dbs.py xanes  --root <dir> --site-id PdN4C10 --metal Pd --absorber Pd --edge K --out xanes_periodic.db
python scripts/build_dbs.py perf   --root <dir> --site-id PdN4C10 --metal Pd --out performance.db --manifest perf_manifest.yaml
python scripts/build_dbs.py check  xps_clusters.db xanes_periodic.db performance.db     # integrity rules 4.4
```

### 5.1 `xps` sub-command — ADF ΔSCF clusters

Directory convention (as found in `claude_revision/paper_PdN4C`):
```
<root>/<cluster_index>/input.xyz                        # cluster geometry (natoms)
<root>/<cluster_index>/<calc_dir>/<env_label>/{hole,valence_hole,sp}/*_output.out
<root>/<cluster_index>/<calc_dir>/<env_label>/{hole,valence_hole,sp}/ams.results/CreateAtoms.out   # existence = run happened
```
Parsing rules (from notebook cell 5 and verified on `paper_PdN4C/1/.../n_1s/hole/hole_output.out`):
- Bond energy: the line containing `Bond Energy` **and** `eV`; value is `line.split()[-2]`. Take the last occurrence.
- HOMO: line starting `HOMO (eV):`; in spin-polarised runs two numbers (α, β) → `homo_alpha_ev`, `homo_beta_ev`; in restricted runs one number → both fields equal.
- `terminated_normally` = `NORMAL TERMINATION` present.
- Any line containing `ERROR` → keep the row but set `has_error=True` and print a warning.
- `charge` from the job file `charge` line; frozen-core / basis / functional from the `ENGINE ADF` block (`XC`, `Basis Type`, `Core`).
- `env_label` = directory name (e.g. `n_1s`, `1_n_1s`, `5_n_1s`). `excited_atom_index` = leading integer if present else from `IrrepOccupations`/job comment. `env_type` from `--env-map` YAML (`{"5_n_1s": "graphitic"}`, default `pyridinic` for N in M-N-C). Skip directories whose element is the metal (`pd_1s`) unless `--include-metal`.
- Also record `cluster_formula` and, if a `slab.POSCAR`/`*.cif` exists at root, nothing (that belongs to the xanes db).

### 5.2 `xanes` sub-command — FDMNES periodic

Directory convention: `<root>/fdmnes_converged/fdmnes/<run_dir>/` with `run_conv.txt`, `run.txt`, `fdmnes_inp.txt`, `input.cif`; `<root>/fdmnes_converged/fdmnes/vasp_opt/CONTCAR` (periodic geometry).
- Parse `fdmnes_inp.txt` keywords: `Range`, `Radius`, `Z_absorber`, `quadrupole`, `Green` (absent ⇒ finite-difference), `Convolution`.
- Read `run_conv.txt` (2 header lines; cols energy, mu). Store arrays in `data`. Do **not** normalise or shift here — that is runtime.
- `atoms` from CONTCAR if present else from `input.cif`.

### 5.3 `perf` sub-command — VASP ORR intermediates and references

VASP folders vary, so this sub-command is manifest-driven. `perf_manifest.yaml`:
```yaml
site_id: PdN4C10
metal: Pd
functional: BEEF-vdW
program: VASP
entries:
  - adsorbate: clean
    solvation: vacuum
    outcar: /path/PdN4C/OUTCAR.opt
  - adsorbate: clean
    solvation: implicit
    outcar: /path/PdN4C/OUTCAR.opt_sol
  - adsorbate: OOH
    solvation: vacuum
    outcar: /path/PdN4C_OOH/OUTCAR
    vib_outcar: /path/PdN4C_OOH/vib/OUTCAR      # optional; else give corrections directly
    zpe_ev: 0.43
    cp_ev: 0.05
    ts_ev: 0.18
    corr_temperature_k: 298.15                 # required whenever corrections are given directly
references:
  - {adsorbate: graphene, outcar: /home/energy/projects/heih/tipapa/M_N4_X/carbon_sheet/grephene/OUTCAR.opt}
  - {adsorbate: Pd_ref, energy_ev: -1.96}          # μ_Pd used in the paper
  - {adsorbate: H2,  energy_ev: -7.178,  zpe_ev: 0.27, h0_ev: 0.09}
  - {adsorbate: N2,  energy_ev: -13.935, zpe_ev: 0.14, h0_ev: 0.09}
  - {adsorbate: NH3, energy_ev: -18.461, zpe_ev: 0.89, h0_ev: 0.11}
  - {adsorbate: H2O, ...}
```
- `energy_ev` = `ase.io.read(outcar).get_potential_energy()`; `atoms` = that structure.
- If `vib_outcar` is given, parse the vibrational frequencies (`ase.io.read` of the vibrational OUTCAR or `ase.vibrations` output), drop imaginary modes with a warning, store the real modes in `data["vib_energies_ev"]`, and compute ZPE, ∫Cp and TS with `ase.thermochemistry.HarmonicThermo` at `--corr-temperature-k` (default 298.15) purely as a cached convenience, recording that value in `corr_temperature_k`. Otherwise take the numbers from the manifest, which must then also give `corr_temperature_k`. Always store `dg_corr_ev = zpe + cp − ts`. Gas references (`H2`, `H2O`, `N2`, `NH3`) additionally store `geometry` (`linear`/`nonlinear`), `symmetry_number` and `spin` in kvps so the runtime can evaluate `IdealGasThermo` at any experiment temperature; the manifest supplies these.
- Read `LSOL`, `EB_K`, `ENCUT`, `GGA`/`METAGGA` from the INCAR next to the OUTCAR when present.
- Reference rows get `site_id = "_ref"`.

### 5.4 `check` sub-command

Implements Section 4.4 and prints a table per `site_id`: number of cluster sizes with complete triplets, XANES present, performance adsorbates present, solvation coverage. Exit code 1 on any hard violation.

### 5.5 First use

Build the three dbs for the nine Pd sites in the paper (`PdN4C`, `PdN4C+1N`, `PdN4C8`, `PdN4C12`, `PdN4CA`, `PdN4CA+1N`, `PdN4CZ`, `PdN4CZ+1N`, `Pd4N3C10`) from `claude_revision/paper_*` (XPS + XANES) and `Z:/asm_orr_rxn/local_structure/nanocluster_formation/data/e_mnxc/Pd/backups/*` (formation energies; `*_sol` files give implicit solvation). Rename to the canonical `site_id`s (`PdN4C` → `PdN4C10`, `Pd4NC_pyridinic` → `Pd4N3C10`, drop the `paper_`/`minus_1_` prefixes). Note the edge sites (`A`/`Z`) use `calc_dir=minus_1` and `PdN4CZ` clusters start at index 2. ORR adsorbate OUTCARs: **`asm_orr_rxn/paper1_pt_pd/calcs/normal_algo_Pd`** (Ronan, 2026-09-15), one directory per site holding `ooh_on_pd`, `o_on_pd`, `oh_on_pd` and `h2o2_on_pd`. The energy is **`OUTCAR.RDip`**, which is what the baseline's own per-directory `thermo.py` reads; the modes are in `vibration.txt`. The runs are **solvated** (`LSOL`, `EB_K = 80`) and their settings match the `clean` implicit rows already in the db (BEEF-vdW, ENCUT 600, 3x3x1). Rename as above: `PdN4C` -> `PdN4C10`, `PdN4C+1N` -> `PdN4C10+1N`, `Pd4N3C` -> `Pd4N3C10`, `PdN4CA+1N-2` -> `PdN4CA+1N`. Three caveats -- the bare `OUTCAR` disagrees with `OUTCAR.RDip` by up to 0.124 eV on two runs, `vibration.txt` carries imaginary modes the baseline keeps and section 5.3 drops, and the baseline evaluates at 298.0 K -- are written up in `docs/open_questions.md` item C. No `H2O` reference run is in this tree; that row is still outstanding. Until it exists the acceptance test covers identification + stability only.

Copy the resulting small dbs into `tests/data/` (they are a few MB at most).

---

## 6. Input file and acceptance test

### 6.1 `input.yaml` (the only thing a user writes)

```yaml
sacdip_version: 1
sample:
  name: Wang2022_PdNC
  metal: Pd
  reaction: orr                      # only "orr" accepted in v1
  synthesis_temperature_c: 900       # T in Eq. 3 (μ_N), gas-phase G(T), and Eq. 10 (Boltzmann)
  experiment_temperature_c: 25       # T of the electrochemical experiment; used for every performance
                                     # free energy (ZPE + ∫Cp − TS of adsorbates and gas references,
                                     # CHE, volcano, solvated ΔG_f). Never hard-code 298.15 K.
  nh3_richness_n: 2.6                # adjustable; document that ΔΔG_f/Δn ≈ −0.95 eV

xps:
  file: wang_et_al_xps_pyridinic_background_corrected.csv   # two columns x (eV), y (a.u.); header optional
  core_level: N1s
  background: shirley_applied        # or "raw" → apply Shirley in-package
  reference_peaks:                   # experimental anchors; keys = env_type
    pyridinic: 398.2
    graphitic: 400.8
  fit_peak: pyridinic                # which experimental peak the candidate peaks are fitted into
  metal_free_reference:              # peak included in the fit then removed
    label: N-doped pyridinic
    binding_energy_ev: 397.9
  sigma_ev: 0.58                     # or "from_fwhm" with fwhm_ev
  lineshape: gaussian                # gaussian | voigt
  solver: exact                      # exact | slsqp
  be_uncertainty_ev: 0.1             # for the ± sensitivity rows
  round_positions_to_ev: 0.1         # reproduces the paper (round then rebuild absolute energy)

xanes:
  file: wang_exp_vals.csv            # two columns energy (eV, relative), mu
  edge: Pd-K
  energy_shift_ev: 7.8               # or "auto"
  normalisation: minmax
  rfactor_warn_ratio: 2.0            # warn if a passing site's R > ratio × min R among passing sites (never filters)

screening:
  criterion: dgf_le_zero             # the only criterion in v1 (PDF §2.1.1)
  sites:
    include: []                      # ADDITIVE override: force these sites into the passing set even though
                                     # their ΔG_f > 0. e.g. [PdN4CZ] reproduces the PDF's 44/14/42 % case,
                                     # in which the two sites that pass on their own are still present.
                                     # It does NOT mean "consider only these" — that reading would turn the
                                     # published three-site case into a one-site run. Maps to
                                     # sacdip.xanes.screen.screen(force_pass=...).
    exclude: []                      # drop these from the passing set even though they pass; applied after
                                     # include, so a site named in both is excluded

databases:
  xps_clusters: xps_clusters.db
  xanes_periodic: xanes_periodic.db
  performance: performance.db
  candidate_filter: {metal: Pd}      # optional extra kvp filter

output:
  dir: results/
  figures: true
```

`sacdip validate input.yaml` must reject: missing files, non-monotonic/duplicate x, unknown `reaction`, a `core_level` absent from the db, reference peaks not covering every `env_type` present in the candidates, and a missing `experiment_temperature_c` or `synthesis_temperature_c` (no defaults for either; both are mission-critical).

### 6.2 Acceptance numbers (published PDF values; unrounded targets from the reviewer-response reproduction where the PDF rounds)

`tests/test_pipeline_pdnc.py` runs `sacdip run examples/pdnc/input.yaml` and asserts:

| Quantity | Expected | Tolerance | PDF location |
|---|---|---|---|
| μ_N(n=2.6, 900 °C) | −5.6707 eV (PDF: −5.67) | 1e-3 | §3.1, Fig. 1 caption |
| μ_H(900 °C) | −4.3144 eV | 1e-3 | (reproduction) |
| ΔG_f PdN4C10 / PdN4C10+1N | −4.235 / −4.201 eV (PDF: −4.23 / −4.20) | 0.005 | Table 3 |
| ΔG_f PdN4CZ, PdN4CZ+1N, PdN4CA, PdN4CA+1N, PdN4C12, PdN4C8, Pd4N3C10 | 3.45, 3.03, 3.30, 2.97, 4.20, 11.38, 3.15 eV | 0.02 | Table 3 |
| ΔG_f ordering | C10 < edge/zigzag < C12 < C8 | exact | §3.1 |
| R-factor, all nine sites | 0.002345, 0.002224, 0.002420, 0.003284, 0.004688, 0.004859, 0.008488, 0.012743, 0.024042 | 5 % relative | baseline notebook cell 0, **not** Table 3 — see open question B |
| R-factor ordering | C10+1N < C10 < CZ < CZ+1N < CA < CA+1N < C12 < C8 < Pd4N3C10 | exact | baseline notebook cell 0; the first two are transposed in Table 3 |
| Sites passing screen (ΔG_f ≤ 0) | {PdN4C10, PdN4C10+1N} | exact | Table 3 caption |
| E_B^VBM PdN4C10 (N 1s) | 398.495 eV (PDF: 398.5) | 0.01 | Table 4, Fig. S10a |
| E_B^VBM PdN4C10+1N (two pyridinic env.) | 399.082, 399.272 eV (PDF: 399.1, 399.3) | 0.01 | Table 4, Fig. S10b,c |
| E_B^VBM PdN4C10+1N (graphitic env.) | 401.575 eV (PDF: 401.6; Δ_graph = −0.8 vs 400.8) | 0.01 | Table 4, Fig. S10d |
| Δ_exp^pyrid (C10, +1N a, +1N b, ref) | −0.3, −0.9, −1.1, **+0.3** eV | 0.05 | Table 4, ref. cell corrected (ruling H) |
| Fitted amplitudes (C10, +1N a, +1N b, ref) | 33.3 / 1.3 / 21.6 / 43.7 % (PDF: 33 / 1 / 22 / 44) | 0.5 % | Table 4 |
| Final distribution | PdN4C10 59.3 %, PdN4C10+1N 40.7 % (PDF: 59 / 41) | 0.5 % | §3.1 |
| Fit R² | 0.9830 | 1e-3 | Fig. 3 |
| σ | 0.58 eV (FWHM 1.37 eV) | exact input | §3.1 |
| Coherent −0.1 / +0.1 eV shift → PdN4C10 | 60.0 % / 51.4 % | 0.5 % | Table S3 (reproduction) |
| **One-at-a-time** envelope (coherent ±0.1 eV **or** ±10 % σ, each alone) → PdN4C10 | 51–67 % (PdN4C10+1N 33–49 %) | 1 % on each bound | Abstract, §3.1, Conclusion |
| Worst combined case (+0.1 eV, −10 % σ) | PdN4C10 47 %, PdN4C10+1N 53 % | 1 % | §3.1 |
| Independent shift (C10 +0.1 eV, +1N −0.1 eV) | PdN4C10 17 %, PdN4C10+1N 83 % | 1 % | §3.1 |
| Voigt, total FWHM fixed 1.37 eV → distribution | 62 / 38 % | 1 % | §3.1, Fig. S11 |
| Boltzmann (900 °C, two sites) | 58.1 / 41.9 % (PDF: 58 / 42) | 0.5 % | §3.1 |
| Boltzmann with μ_N perturbed by 5 % | PdN4C10 → ≈100 % | report only | §3.1 |
| Override `sites.include: [PdN4CZ]` → three-site distribution | PdN4C10 **0.0 %**, PdN4C10+1N **37.2 %**, PdN4CZ **62.8 %**, plus a resolution warning on the PdN4C10/PdN4CZ pair | 1 % | fitted; **not** §3.1's 44/14/42 (ruling I) |

**R-factor targets are the baseline notebook's, not the PDF's** (Ronan's ruling on
open question B, 2026-09-14). Seven of the nine PDF Table 3 R-factors do not
reproduce from the raw FDMNES output by any normalisation/shift/interpolation
combination tried, and Table 3's first two rows are transposed relative to the
data (PDF Fig. 1's x-axis agrees with the data). Reproducing notebook cell 0 is
the acceptance criterion; the paper's table is not. Nothing published moves:
screening is on ΔG_f ≤ 0 and the R-factor is reported, never a filter (§2.1.1).

The values above are notebook cell 0 run on the raw `run_conv.txt` files. The
package's own FDMNES reader keeps the first data point that the notebook's
`lines[2:]` slice drops, which shifts each R-factor by at most 0.9 % — inside the
5 % tolerance, and it leaves the ordering unchanged. Computed from the shipped
`xanes_periodic.db` the nine values are 0.002324, 0.002205, 0.002407, 0.003280,
0.004685, 0.004857, 0.008486, 0.012762, 0.024062. Note that the gap between the
top two sites is only 5.4 %, so the ordering row, not the value row, is what
pins them.

**Four Phase 4 rows were corrected on Ronan's ruling, 2026-09-15** (open
questions H, I, J, K in `docs/open_questions.md`; the package was already right
in every case and no tolerance was loosened):

- **H — the Δ_exp row.** Table 4's `Δexp.pyrid.` column is `E_exp − E_calc`
  against the 398.2 eV anchor, and holds for its first three rows. Its fourth
  prints **+0.6** for the metal-free reference at 397.9 eV, where the data give
  398.2 − 397.9 = **+0.3** — exactly twice, a transcription slip. The fit uses
  the peak's position, never its printed Δ_exp, so nothing downstream moves.
- **I — the three-site override.** §3.1's 44/14/42 comes from notebook cell 7,
  which §3 already marks "(drop) — superseded by cells 9/10": it uses σ = **0.7**
  eV rather than the published 0.58, types its amplitudes in by hand
  (`[0.70, 0.12, 0.11, 0.68, 1.2]`) and scales each Gaussian by ½, so its weights
  are not peak-area fractions. No least-squares fit reaches it. PdN4CZ
  extrapolates to 398.573 eV against PdN4C10's 398.495 — 0.1 eV apart after
  rounding, against a 0.60 eV resolution limit at σ = 0.58 — so the data fix the
  pair's *combined* area (62.8 %) and not its split. v1 reports the fit and warns
  on the unresolvable pair rather than inventing a split. Nothing published
  moves: PdN4CZ has ΔG_f = +3.45 eV, fails the screen, and §3.1 itself says the
  three-site distribution "can be disregarded".
- **J — the 17/83 corner.** The value reproduces; §3.1's description of *which*
  peaks moved does not. The text says "PdN4C10 by +0.1 eV and PdN4C10+1N by
  −0.1 eV", which gives 67/33, 56/44 or 37/63 depending on the reference peak.
  The corner that gives 16.574/83.426 is PdN4C10 −0.1, both PdN4C10+1N −0.1,
  reference +0.1 — which is also what the baseline's own
  `xps_sensitivity_results.json` records as its lower corner. v1 runs the full
  2^n corner scan and asserts that extreme, inside the 1 % tolerance on 17/83.
  Only the sentence in §3.1 would need rewording.
- **K — the abscissa and the withdrawn Table 1 set.** See the note below the
  table.

**The 51–67 % row is a one-at-a-time envelope**, as relabelled above. It cannot
be the combined grid: that spans 46.96–66.35 %, which would swallow the next
row's 47 % worst case. §3.1 applies the Table S3 perturbations singly, reports
"spans from 67% to 51% and 49%–33%", and only then introduces the combined case
separately; the 67 % bound is the +10 % width row and the 51 % bound the +0.1 eV
coherent row, exactly as the paper says. No number changes.

**The optional PDF Table 1 validation set is withdrawn** (Ronan's ruling on open
question K, 2026-09-15). Its condition — "if the validation ΔSCF outputs under
the `validation` symlink are complete" — is not met, and the table was not
produced by the procedure §2.2 describes. Do not implement it, and do not
re-open it without new data.

*Why the data is not there.* There are no ΔSCF outputs under the `validation`
symlink at all: `dtu_data/xps_validation/` holds 47 `hole_input.job`, 24
`sp_input.job` and 20 `input.xyz`, and zero `.out`. In the original run trees
(`xps_xas/different_coordination_*`, `edge_pyrrole_stone_wales`) three of the
twenty core-hole runs cannot be read — graphene cluster 5 is truncated, the
N-doped-pyridinic cluster-4 B3LYP core hole has been deleted and only a **PBE**
rerun survives, and Stone-Wales cluster 3 failed.

*Why the numbers would not have matched anyway.* Table 1 was fitted on **Σ Z**
(`validation/unified.py`: `read(pristine.xyz).get_atomic_numbers().sum()**(-1/2)`),
while §2.2 defines Eqs. 6–7 as "where N is the **number of atoms**" and notebook
cell 5 — the Pd path that produced Table 4 and that this package ports — uses the
atom count. Σ Z reproduces all five Table 1 rows inside 0.05 eV (MAE vs
experiment 0.107, the published 0.10); the atom count misses graphene by 0.166 eV
and pyridinic by 0.094 eV (MAE 0.154). **The package follows §2.2**: the text is
right and one script drifted. If Table 1 is ever regenerated it should be
refitted on the atom count.

*The trap this leaves.* On the Pd clusters the two abscissae agree to
0.0006–0.003 eV — inside the 0.01 eV tolerance on all four E_B^VBM rows — so **no
number in this section can tell them apart**, and neither can a test that pins
only the exponent. `test_the_regressor_variable_is_the_atom_count_not_the_electron_count`
pins the variable itself, against the `atoms` objects in the db.

If a published value cannot be reproduced to tolerance from the baseline data, stop and write it up for Ronan (Section 9, rule 2). Do not loosen the tolerance.

Performance assertions (added once ORR OUTCARs are in the db): U_L(2e⁻) and U_L(4e⁻) per site match hand-computed values from the db to 1e-6; ensemble descriptor = Σ w_i ΔG_i; PdN4C10 reported as 2e⁻-selective (ΔG(OOH*) side of the volcano), consistent with the paper's qualitative finding.

---

## 7. Phased build plan (Opus follows in order; QA gate after every phase)

Each phase: implement → write tests → run `pytest -q` → request QA (`sacdip-qa` agent, checklist in the skill) → fix findings → commit. Commit messages start with the phase tag (`P1:`).

### Phase 0 — Scaffold (½ day)
- `pyproject.toml`, `src/sacdip/__init__.py` with `__version__`, `cli.py` skeleton, `constants.py`, empty test suite that passes, `README.md` with the one-paragraph purpose and the input-file example.
- Copy `.claude/` (agent + skill) from this planning folder into the repo root.
- **QA gate:** editable install works in a clean venv; `sacdip --help` runs; no absolute paths anywhere.

### Phase 1 — Extraction script and databases (1–2 days)
- Implement `scripts/build_dbs.py` per Section 5 and `db/schema.py` + `db/query.py` + `db/link.py`.
- Build the three dbs from the Pd data; run `check`.
- Tests: schema validation on a synthetic db; parser unit tests against **copied snippets** of real ADF/FDMNES output (put 50-line excerpts in `tests/data/`), not the full files.
- **QA gate:** every kvp in Section 4 present; `check` passes; `natoms` matches; site_ids canonical.

### Phase 2 — Thermodynamics (½ day)
- `thermo/nist.py`, `thermo/formation.py`. Reads references and site energies from `performance.db`.
- Tests: the μ_N, μ_H, ΔG_f and Boltzmann rows of Section 6.2.
- **QA gate:** numbers match to tolerance; μ_Pd not hard-coded; μ_N docstring quotes paper Eq. 3 including the N₂ term.

### Phase 3 — XANES screen (½ day)
- `xanes/rfactor.py`, `xanes/screen.py`. Reads `xanes_periodic.db`.
- Tests: R-factor rows and ordering for all nine sites; ΔG_f ≤ 0 yields exactly {PdN4C10, PdN4C10+1N} and the R-factor never changes that set; `energy_shift: auto` reproduces 7.8 ± 0.2 eV; the outlier warning fires on a synthetic case.
- **QA gate:** normalisation identical to notebook cell 0 (min-max on both); cubic interpolation onto experimental grid; no extrapolation outside calc range (mask, don't extrapolate — document the deviation from the notebook, which extrapolates).

### Phase 4 — XPS extrapolation and distribution (1–2 days)
- `xps/extrapolate.py`, `lineshape.py`, `fit.py`, `distribution.py`.
- Tests: E_B rows; Δ_exp rows; amplitude rows; final distribution; all sensitivity rows of Section 6.2 (coherent, combined envelope, worst combined, independent); Voigt row; the `sites.include: [PdN4CZ]` three-site row; a synthetic two-Gaussian test with known weights recovered to 1e-8.
- **QA gate:** VBM formula orientation correct (hole − valence_hole, positive ~398 eV); 1/√N not 1/N; fit target area-normalised; weights non-negative and sum to 1; reference peak removed *after* the fit; per-structure summing by `site_id`; no SLSQP randomness in the default path.

### Phase 5 — Pipeline, CLI, report (1 day)
- `pipeline.py` returns a single `SacdipResult` dataclass (all intermediate tables included). `io/report.py` writes `results/result.json`, `results/report.md`, figures (XANES overlays, ΔG_f vs R-factor, extrapolation plots, distribution fit with ±δ bands).
- `tests/test_pipeline_pdnc.py` = Section 6.2 in full.
- **QA gate:** the acceptance test passes from the input file alone in a clean venv; report lists every assumption (n, T, σ, shift, solver); figures render without LaTeX.

### Phase 6 — ORR performance (1 day, needs ORR OUTCARs from Ronan)
- `performance/thermal.py`: one function `free_energy(row, T_k)` returning E + ZPE + ∫Cp(T) − T·S(T) for any `performance.db` row: `HarmonicThermo` from `data["vib_energies_ev"]` for adsorbed states, `IdealGasThermo` (with the stored geometry/symmetry/spin and 1 bar) for gas references, fallback to the stored `dg_corr_ev` with the temperature-mismatch warning of Section 4.3. `T_k` is always `sample.experiment_temperature_c + 273.15` from the input file; no module may default it. **The H₂O reference is liquid water**, realised as gas-phase H₂O at the water/vapour equilibrium pressure (0.035 bar at 298.15 K; the saturation pressure at `T_k` in general) — Ronan's ruling on open question C, 2026-09-15. Expose it as an explicit input key, never a hidden constant. The reason is this section's own arithmetic: `U_L(2e⁻)`'s 4.92 and 3.52 eV and the 1.23 V / 0.70 V equilibrium potentials are liquid-water quantities, and referencing to gas-phase H₂O at 1 bar instead shifts every adsorbate free energy by **+0.0861 eV per H₂O** (ΔG(OOH*) by +0.172 eV) and drags the 4e⁻ equilibrium potential from 1.23 V to 1.187 V. **Note this departs from the baseline**, whose `mkm_analysis/ORR_MKM/base_model/grep_values.py` hard-codes `dg_h2o = -12.759`, a 1 bar value; see open question C.
- `performance/orr.py`: for each site with `clean`, `OOH`, `O`, `OH` rows compute ΔG(OOH*), ΔG(O*), ΔG(OH*) at the experiment temperature with the computational hydrogen electrode (references H₂, H₂O from `_ref` rows via `thermal.free_energy`; solvation selectable, default `implicit` if present else `vacuum`). The equilibrium potentials 1.23 V (4e⁻) and 0.70 V (2e⁻) are the 25 °C values; expose them as constants and note in the report that they are not re-derived at other temperatures. Descriptor = ΔG(OOH*) (or ΔG(OH*) with the OOH/OH scaling ΔG(OOH*) = ΔG(OH*) + 3.2 eV as fallback when OOH is missing — flag it).
- U_L(2e⁻) = min(4.92 − ΔG(OOH*), ΔG(OOH*) − 3.52) V; U_L(4e⁻) = min over the four steps. Equilibrium potentials 0.70 V (2e⁻) and 1.23 V (4e⁻).
- `performance/volcano.py`: **one figure** with both limiting-potential envelopes vs the descriptor, each identified site as a point, the ensemble as a weighted point (w from Phase 4), and a selectivity annotation: 2e⁻-favoured where U_L(2e⁻) > U_L(4e⁻).
- `performance/stability.py`: ΔG_f exactly as Phase 2 but with `solvation: implicit` energies; report both vacuum and implicit.
- Tests: hand-computed U_L values at 25 °C; running the same input at 60 °C changes ΔG(OOH*) by the hand-computed harmonic/ideal-gas difference and nothing else; a row without `vib_energies_ev` triggers the temperature-mismatch warning when the input temperature ≠ `corr_temperature_k`; a site with missing O/OH rows degrades gracefully to 2e⁻-only with a warning.
- **QA gate:** CHE sign conventions; U_L formulas; ensemble weights sum to 1; every performance free energy is evaluated at `experiment_temperature_c` (grep for `298` in `src/` must hit only `constants.py`); synthesis and experiment temperatures are never swapped (synthesis T → Eq. 3, gas G(T) for μ_N/μ_H, Eq. 10; experiment T → all Phase 6 free energies); stability uses solvated energies for *all* terms of ΔG_f including graphene reference (or documents why not); `thermal.free_energy` must never assemble G for a `_ref` gas row from `zpe_ev` / `cp_ev` directly — a row with `geometry` set goes through `IdealGasThermo` or raises, because the gas rows deliberately carry no `ts_ev` and forgetting the entropy term costs +0.404 eV for H₂, +0.592 for N₂ and +0.596 for NH₃ at 298.15 K; the H₂O reference is evaluated at the **saturation pressure**, not 1 bar (a switch to 1 bar moves ΔG(OOH*) by +0.172 eV and U_eq to 1.187 V — assert the pressure, not just the presence of a pressure); and **no gas free energy is imported as a literal** from the baseline — `dg_h2 = -7.124` there cannot be rebuilt from the db's H₂ row (which gives −7.2218 at 1 bar), so the two sets of DFT settings must never be mixed.

### Phase 7 — Packaging and release candidate (½ day)
- `python -m build`, `twine check`, test install of the wheel in a fresh venv, run the acceptance test from the installed package (dbs via `examples/`). Tag `v0.1.0rc1`. Do **not** upload to PyPI — Ronan does that.
- **QA gate:** wheel contains no test data > 5 MB, no dbs with private paths in `source_path` (strip to relative), LICENSE present, README example runs; a CI matrix job installs at the declared dependency floor (`numpy==1.24.*`, `scipy==1.10.*`) and runs the suite — the static `NUMPY_2_ONLY` grep in `tests/test_hygiene.py` is a stopgap for it, and only catches the names someone thought to list.

Estimated total: 6–8 working days of agent time, excluding waits on Ronan for ORR OUTCARs and the licence choice.

---

## 8. Open questions for Ronan (do not block; proceed under the stated default)

| # | Question | Default assumed |
|---|---|---|
| 1 | Licence for PyPI? | MIT |
| 2 | Paths of the ORR adsorbate OUTCARs (OOH*, O*, OH*, vacuum + implicit) for the nine Pd sites? | **Answered 2026-09-15: `asm_orr_rxn/paper1_pt_pd/calcs/normal_algo_Pd`** (implicit only; see §5.5 and open question C). The `H2O` reference row is still outstanding. |
| 3 | Should `source_path` in the shipped example dbs be stripped to relative paths? | Yes |
| 4 | Keep the notebook's +7.8 eV XANES shift as a fixed number in the example, or ship `auto`? | Ship 7.8 in `examples/pdnc/input.yaml`, implement `auto` too |
| 5 | Sensitivity in v1: coherent ±δ only, or also independent corners and Monte-Carlo? | Coherent ±δ and σ ±10 % only |

---

## 9. Non-negotiables for Opus

1. Never hard-code a structure name, energy, path or reference peak in package code. It comes from the input file or the db.
2. Every number in Section 6.2 is a test. If a test fails, the code is wrong, not the test — unless you can show from the baseline code that the expected number was itself wrong, in which case stop and write it up for Ronan.
3. Compute and plot are separate. Any function that both computes and plots is a defect.
4. Keep the reviewer-response README's list of assumptions in mind: those are the places where the analysis is fragile (0.6 eV separation inside a 1.37 eV FWHM). Surface them in the report, do not hide them.
5. Ask the QA agent after every phase and act on its findings before continuing.
6. The published ChemSusChem PDF is the only paper document you consult (Section 0). Never open the LaTeX drafts or draft SI in `claude_revision/PdNC-Workflow-paper/`. Cite equations, tables and figures by their published numbers in docstrings and the report.
