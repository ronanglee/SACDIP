# Open questions for Ronan

Work plan section 8 lists five; this file tracks their live status plus what the
Phase 1 build and its QA review turned up. Items marked **blocking** stop a named
phase from reproducing a published number.

**C is closed and Phase 6 is built.** The convention was ruled on 15 Sep 2026
(the CHE references liquid water, at the vapour saturation pressure); the data
half was answered the same day when you pointed at
`asm_orr_rxn/paper1_pt_pd/calcs/normal_algo_Pd`, and you ruled on `OUTCAR.RDip`,
the imaginary modes and the H2O run. All of it is now in `performance.db` and in
the package. **Two things Phase 6 decided for itself are in L below and are the
only items in this file that are still waiting on you.** Phases 2-5 do not touch
either half and none of their numbers moved.

**Phase 4's four items, H, I, J and K, are closed by your ruling of
15 Sep 2026** ("go with your recommendations"). Each is kept below with what was
changed; work plan section 6.2 and the QA skill's trap table now carry the
corrected rows, as do the two work-plan changes Phase 4 QA asked for. Nothing in
`src/` moved — the package was already on the right side of each.

**A is closed.** The graphene reference is in `performance.db` and all nine
Table 3 formation energies reproduce; see "Resolved" below.

**B is closed by your ruling of 2026-09-14:** reproducing the baseline notebook's
R-factor is the acceptance criterion, and PDF Table 3 is not. Details below.

---

## Blocking

### C. ORR adsorbate OUTCARs and the CHE water reference — **closed, 15 Sep 2026**

Your ruling of 15 Sep 2026 closed the **convention** half. Later the same day
you closed the **data** half by naming the directory:
`asm_orr_rxn/paper1_pt_pd/calcs/normal_algo_Pd`. It was surveyed at the end of
Phase 5 and the findings are under "What Phase 6 inherits" below.

#### The convention: reference H2O as **liquid**, at the vapour-equilibrium pressure

Phase 6 will evaluate the water reference as gas-phase H2O at the water/vapour
equilibrium pressure — 0.035 bar at 298.15 K, the saturation pressure at the
input temperature in general — which is the standard stand-in for liquid water.

**The argument is the work plan's own constants, not a preference.** Section 7's
Phase 6 gate fixes `U_L(2e-) = min(4.92 - dG_OOH, dG_OOH - 3.52)` and the
equilibrium potentials 1.23 V and 0.70 V. Those are *liquid*-water quantities.
Referencing to gas-phase H2O at 1 bar instead shifts every adsorbate free energy
by +0.0861 eV per H2O in the reference — `dG(OOH*)` by +0.172 eV, `dG(O*)` and
`dG(OH*)` by +0.086 eV — and drags the 4-electron equilibrium potential from
1.23 V to **1.187 V**. The 4.92 and 3.52 in the formula would then be wrong by
0.17 eV and every `U_L` skewed by it. Liquid water is the only choice that makes
the volcano self-consistent with the potentials the work plan already fixes.

#### Two findings that made this necessary, and one of them contradicts the baseline

The group's own ORR baseline was found this session at
`mkm_analysis/ORR_MKM/base_model/grep_values.py`. Its CHE stoichiometry is
exactly what the QA skill's trap table already requires:

```python
rxns['OOH'] = gibbs['OOH'] + o2_christensen + 3/2*dg_h2 - gibbs['*'] - 2*dg_h2o
rxns['O']   = gibbs['O']                    +     dg_h2 - gibbs['*'] -   dg_h2o
rxns['OH']  = gibbs['OH']                   + 1/2*dg_h2 - gibbs['*'] -   dg_h2o
```

and its adsorbate correction is `zpe + u - Ts` from the harmonic frequencies at
298.15 K (`kt = 0.02568`), i.e. ASE `HarmonicThermo`. Both confirmed. But:

1. **The baseline referenced water at 1 bar, not as liquid.** Its
   `dg_h2o = -12.759` rebuilds from the located `molecule/H2O/OUTCAR`
   (E = -12.839671 eV) with ZPE 0.56 and Cp 0.10 at **1 bar** to **4 meV**
   (-12.7632), and misses the 0.035 bar liquid value (-12.8493) by **90 meV**.
   So the recommendation above **departs from the baseline**. It is very likely
   that the baseline's `o2_christensen = 0.2` empirical O2 correction is partly
   absorbing this, since the two enter the O2-referenced pathway with opposite
   sign — but that is a guess, and the package should not inherit a compensating
   pair of errors. **If you would rather Phase 6 reproduce the baseline exactly,
   overrule this**: it is the one recommendation in this file that puts internal
   consistency ahead of baseline fidelity.
2. **The baseline's gas constants are not the database's.** `dg_h2 = -7.124`
   cannot be rebuilt from the db's H2 row (E = -7.178, ZPE 0.27, Cp 0.09) under
   any standard convention — at 1 bar that row gives **-7.2218**, 98 meV away.
   The baseline's H2 came from a different calculation. Phase 6 must therefore
   **recompute every gas reference from the db rows via `thermal.free_energy`**
   and must not import `dg_h2` / `dg_h2o` as numbers, or it will mix two
   incompatible sets of DFT settings.

#### What this means for the build

- The convention is an **explicit input key**, not a hidden constant, and it is
  temperature-aware: section 6.1 forbids hard-coding 298.15 K, and the
  saturation pressure is temperature dependent.
- **The H2O row is still not written.** It must come from the same calculation
  settings as the OOH/O/OH runs, which do not exist yet; writing it alone would
  repeat the mistake this item was opened to avoid.
- The Phase 6 QA gate carries the convention and the +0.0861 eV/H2O figure, so a
  silent switch to 1 bar is a gate failure rather than a 0.17 eV drift nobody
  notices.

Phases 1-5 are unaffected: identification and stability need none of this.

#### What Phase 6 inherits from `calcs/normal_algo_Pd` (surveyed 15 Sep 2026)

**The data is there and it is consistent with what is already in the database.**
Eighteen site directories, each holding `ooh_on_pd`, `o_on_pd`, `oh_on_pd` and
`h2o2_on_pd`. Every OUTCAR that Phase 6 needs for the two identified sites reads
with `ase.io.read`, with the expected formulas and atom counts (the 63-atom slab
plus the adsorbate). The site names map onto the canonical `site_id`s the same
way the XPS and XANES trees did: `PdN4C` -> `PdN4C10`, `PdN4C+1N` ->
`PdN4C10+1N`, `Pd4N3C` -> `Pd4N3C10`, `PdN4CA+1N-2` -> `PdN4CA+1N`.

**The settings match**, which is the thing that could have sunk this. The
adsorbate INCARs are `GGA = bf` with `LUSE_VDW`, `ENCUT = 600`, a 3x3x1
Monkhorst-Pack mesh, `LSOL = .TRUE.` and `EB_K = 80` -- identical to the
`solvation: implicit` `clean` rows already in `performance.db` (`OUTCAR.opt_sol`,
same functional, cut-off, mesh and `eb_k`). So an adsorption energy can be formed
without mixing two calculation setups, which is what made the `dg_h2 = -7.124`
finding worth writing up in the first place. **The ORR runs are solvated**, so
Phase 6's default `solvation` for this sample is `implicit`, and both identified
sites have an implicit `clean` row.

**Three things to look at before Phase 6 writes a row.** None blocks it; all
three change a number.

1. **Which OUTCAR is the energy.** Each directory holds `OUTCAR`,
   `OUTCAR.preSP`, `OUTCAR.preRDip`, `OUTCAR.RDip` and `OUTCAR.vib`. The
   baseline's own `thermo.py`, sitting in each directory, reads **`OUTCAR.RDip`**
   -- so that is the defensible default. But the bare `OUTCAR` disagrees with it
   by up to **0.124 eV** (`PdN4C+1N/ooh_on_pd`: -493.619 vs -493.743;
   `PdN4C/o_on_pd`: -486.719 vs -486.820), and on the other six it agrees to
   under a meV. A 0.124 eV difference in `ooh_on_pd` moves `U_L(2e-)` by the
   same amount, so this is not a detail. `PdN4C+1N/oh_on_pd/OUTCAR` is also
   truncated and unreadable, while its `OUTCAR.RDip` reads -- another point for
   `OUTCAR.RDip`, but the disagreement should be understood rather than routed
   around.
2. **`vibration.txt` keeps its imaginary modes.** `PdN4C/ooh_on_pd` has a
   `6.6i` meV mode, and the baseline `thermo.py` strips the `i` and treats it as
   a real 6.6 meV mode. Work plan section 5.3 says to **drop imaginary modes with
   a warning**, which is what Phase 6 will do; the two therefore will not agree
   to the last meV, and the report will say so.
3. **The baseline evaluates at 298.0 K, not 298.15 K.** `thermo.py` hard-codes
   `kT = 0.02568` eV, which is 298.0 K; 298.15 K gives 0.0256926. Phase 6
   evaluates at `sample.experiment_temperature_c` and will not reproduce the
   baseline's last decimal for that reason alone.

**What is still missing is only the H2O reference row**, and it was always going
to be: it must share these calculation settings, and no `H2O` run was found in
this tree. Phase 6 needs either such a run or your instruction to take the water
reference from elsewhere and to state that in the report. A `h2o2_on_pd` run
exists for every site, which the work plan did not anticipate and which the 2e-
leg can use directly rather than through the CHE.

#### A candidate H2O run, found 15 Sep 2026 -- **needs your ruling**

Not in `normal_algo_Pd`, but one directory up the ORR tree.
`kinetics/orr/pt_mnc/H2O/`, `fe_mnc/H2O/` and `ni_mnc/H2O/` are three **copies of
a single calculation**: identical INCARs, identical energies to the last digit,
identical `vib.txt`.

| | value |
|---|---|
| settings | `GGA = bf`, `ENCUT = 600`, `LUSE_VDW`, `PREC = Accurate`, `ISPIN = 2`, `ISMEAR = -1`, `SIGMA = 0.1` |
| k-points | 1x1x1 Gamma -- correct for an isolated molecule |
| solvation | none (`LSOL` absent) -- correct for a **gas-phase** reference |
| `OUTCAR` | -12.839671 eV |
| `OUTCAR.R` | -12.840720 eV |
| vibrations | `vib.txt`, three real modes (201.0, 465.9, 480.4 meV), ZPE 0.574 eV |

Two things make this the right run rather than merely an available one.

1. **It is the run the baseline used.** -12.839671 eV is exactly the
   `molecule/H2O/OUTCAR` energy this item already records as the source of
   `grep_values.py`'s `dg_h2o = -12.759`. So adopting it does not import a
   second, unrelated set of DFT settings -- it adopts the one the group's own
   ORR numbers were built on, while still *recomputing* G through
   `thermal.free_energy` at the saturation pressure rather than importing the
   1 bar literal, exactly as the ruling above requires.
2. **The database's gas references already come from this tree.** The sibling
   `kinetics/orr/pt_mnc/H2/OUTCAR.R` is **-7.178226 eV**, and `performance.db`'s
   H2 `_ref` row carries `energy_ev = -7.178` -- agreement to 0.2 meV, which is
   not a coincidence at this precision. That also explains the `dg_h2 = -7.124`
   puzzle recorded above: the **database** took H2 from this tree, and the
   **baseline** did not. Taking H2O from the same place puts the two references
   on one footing.

The functional and cut-off match the `normal_algo_Pd` adsorbates; what differs
is `LSOL` and the mesh, and both differences are what a gas-phase reference
should have. Following the H2 row's convention, the energy to use is
**`OUTCAR.R` = -12.840720 eV**.

**Closed by your ruling of 15 Sep 2026**: the row is written from
`molecule/H2O/OUTCAR.R` under `--reference-root`, which is the same calculation
as the three `kinetics/orr/*_mnc/H2O` copies. E = -12.840720 eV, modes from
`vib.txt`, `geometry: nonlinear`, `symmetry_number: 2`. `performance.db` now
holds 48 rows: the 27 ORR adsorbate rows for all nine sites, the H2O reference,
and the 20 that were there before -- unchanged in every kvp.

Phases 1-5 are unaffected: identification and stability need none of this.

---

## Closed by your ruling — but Phase 3 is built on it

### B. PDF Table 3 R-factors are not reproducible from the raw data

**Ronan's ruling, 2026-09-14: reproduce the notebook, ignore the paper's table.**
Phase 3's acceptance rows are the baseline notebook's R-factors; PDF Table 3 is
no longer a target. Work plan section 6.2 has been updated accordingly (both
copies), which is the section 9 rule 2 exemption being exercised, not a
tolerance being loosened.

#### What reproduces

Notebook cell 0's formula — min-max normalise both spectra, shift the calculated
one by +7.8 eV, cubic interpolation onto the 74-point
`experiments/wang_exp_vals.csv` grid, Sigma(mu_exp - mu_calc)^2 / Sigma mu_exp^2 —
run two ways: on the raw `run_conv.txt` files exactly as the notebook slices them,
and on the arrays as shipped in `xanes_periodic.db`.

| site | notebook cell 0 | from `xanes_periodic.db` | deviation | PDF Table 3 |
|---|---|---|---|---|
| PdN4C10 | 0.002345 | 0.002324 | -0.87 % | 0.00231 |
| PdN4C10+1N | 0.002224 | 0.002205 | -0.83 % | 0.00257 |
| PdN4CZ | 0.002420 | 0.002407 | -0.53 % | 0.00260 |
| PdN4CZ+1N | 0.003284 | 0.003280 | -0.11 % | 0.00404 |
| PdN4CA | 0.004688 | 0.004685 | -0.06 % | 0.00585 |
| PdN4CA+1N | 0.004859 | 0.004857 | -0.05 % | 0.00587 |
| PdN4C12 | 0.008488 | 0.008486 | -0.02 % | 0.00959 |
| PdN4C8 | 0.012743 | 0.012762 | +0.15 % | 0.01264 |
| Pd4N3C10 | 0.024042 | 0.024062 | +0.08 % | 0.02681 |

The database reproduces the notebook everywhere, worst case 0.9 %, against a 5 %
tolerance. The residual is one data point: the notebook's `lines[2:]` slice drops
the first point of `run_conv.txt`, which has a single header line; the package's
reader anchors on the column-title line and keeps it (Phase 1 decision 2). The
ordering is identical either way.

#### Two things that carry into Phase 3 and the report

1. **The ordering of the top two sites is `PdN4C10+1N < PdN4C10`**, the opposite
   of Table 3's row order, in both the notebook and the database. PDF **Figure 1's
   x-axis lists `PdN4C10+1N` first**, which agrees with the data — so Table 3's
   first two rows look transposed. The work plan's ordering row now reads
   `C10+1N < C10 < CZ < ...`. The gap between them is only 5.4 %, so the *ordering*
   row is what pins them; the 5 % value tolerance on its own would not.
2. **Seven of nine PDF values remain unexplained**, by -7 % to -20 %. This is not
   an extraction bug: QA got the same numbers from the shipped database, from the
   notebook cell on the raw files, and from the *second, independent* run set at
   `claude_revision/paper_xanes_redo/<site>/fdmnes/...`; a scan over shifts
   5.0-11.0 eV crossed with cubic and linear interpolation never got the worst
   relative error below 14 %. The two that do reproduce are the first and last of
   the series, the pattern expected if the middle rows came from a different run
   or normalisation window. **The report must say that the shipped R-factors are
   recomputed and differ from Table 3**, and if the paper's table is ever
   regenerated these are the numbers.

Nothing about the paper's conclusion moves: screening is on Delta-G_f <= 0 and the
R-factor is reported, never a filter (PDF section 2.1.1). The set that passes is
{PdN4C10, PdN4C10+1N} either way.

**Closed in Phase 3 (2026-09-14):** `wang_exp_vals.csv` is now shipped at
`examples/pdnc/wang_exp_vals.csv` (74 points, 0.238-39.931 eV relative to the
edge), and all nine R-factors reproduce from it and the shipped
`xanes_periodic.db`. The tests read the shipped copy rather than a second one
under `tests/data/`, so the file a user runs against is the file that is tested.

Phase 3 carries the ruling into the package: `xanes/screen.py`'s module
docstring records that the shipped R-factors are recomputed and differ from
Table 3, and `tests/test_xanes.py` asserts the notebook values at the 5 %
tolerance of section 6.2 *and* the exact db-side values at 1e-6, so neither the
reader nor the interpolation can drift unnoticed. The report writer of Phase 5
must surface the discrepancy; that is still to do.

---

## Published values that do not reproduce — found in Phase 4, **ruled 15 Sep 2026**

**Status: all four closed.** You ruled "go with your recommendations", so each
item's recommendation is now the project's position and work plan section 6.2 has
been edited to match — `ruling H`, `ruling I` and the withdrawn Table 1 note are
marked in the acceptance table itself. J needed no work-plan change: the value
was always asserted correctly and only the PDF's prose is wrong. The "What I need
from you" paragraphs are left as the record of what was asked and answered.

H and J are transcription errors in the paper; I is a published number that was
never produced by a fit; K is a published table fitted on a different abscissa
from the one the paper defines. All four are section 9 rule 2 cases: it can be shown *from the baseline code* that
the expected number was not produced the way the work plan assumes, so the code
is not wrong and the tolerance has not been touched. Neither moves the paper's
conclusion. They need a decision from you only if PDF Table 1, Table 4 or
section 3.1 is ever regenerated.

Everything else in Phase 4 reproduces exactly: all four `E_B^VBM` (398.495,
399.082, 399.272, 401.575 eV), the amplitudes 33.3 / 1.3 / 21.6 / 43.7 %, the
distribution 59.3 / 40.7 %, R² = 0.9830, the coherent ±0.1 eV rows (60.0 % and
51.4 %), the 51–67 % envelope, the 47/53 worst combined case, the 17/83
independent extreme and the Voigt 62/38.

### H. PDF Table 4's Δ_exp for the metal-free reference peak reads +0.6 eV; the data give +0.3 eV

Table 4's `Δexp.pyrid.` column is `E_exp − E_calc` against the experimental
pyridinic anchor at 398.2 eV. That holds for its first three rows:

| row | E_B^VBM | Table 4 Δ_exp | 398.2 − E_B |
|---|---|---|---|
| PdN4C10 | 398.5 | −0.3 | −0.3 ✓ |
| PdN4C10+1N (b) | 399.1 | −0.9 | −0.9 ✓ |
| PdN4C10+1N (c) | 399.3 | −1.1 | −1.1 ✓ |
| N-doped pyridinic | 397.9 | **+0.6** | **+0.3** ✗ |

397.9 eV is what Table 1 lists for N-doped pyridinic N 1s (VBM), what section
2.1.1 takes as the pyridinic reference ("Ibrahim et al. … 397.9 eV"), and where
`xps_sensitivity.py::E_PYRIDINIC_NDOPED` places the peak. 398.2 − 397.9 = +0.3.
The printed +0.6 is exactly twice that; it looks like a transcription slip.

Two further pieces of evidence, from the Phase 4 QA review:

1. PDF **Table 1** lists N-doped pyridinic N 1s with `E_B^VBM = 397.9` *and*
   `E_B^exp = 397.9 [40]`, so 397.9 is pinned twice over. It is the Δ cell that
   is wrong, not the E_B cell.
2. The alternative reading — that the peak really sits at 398.2 − 0.6 = 397.6 eV
   — was tested and refuted: the fit then gives amplitudes 53.1 / 0.0 / 15.9 /
   30.9 % and a distribution of 76.9 / 23.1 %, contradicting Table 4's own
   33/1/22/44 and section 3.1's 59/41. Only 397.9 reproduces the paper's other
   numbers.

**Nothing downstream moves.** The fit uses the peak's *position* (397.9 eV),
not its printed Δ_exp, and it still comes out at the published 43.7 % of the
envelope. Only the one table cell is affected.

Phase 4 computes +0.3 and `test_metal_free_reference_delta_exp_is_plus_0_3_not_table_4s_plus_0_6`
asserts it. Work plan section 6.2's Δ_exp row still says `+0.6`; that is the
row to correct if you agree.

### I. The three-site `sites.include: [PdN4CZ]` distribution (44/14/42 %) was never a fit

Work plan section 6.2 expects PdN4C10 44 %, PdN4C10+1N 14 %, PdN4CZ 42 % at 1 %
tolerance, from PDF section 3.1. **No least-squares solver reaches it**, and the
reason is in the notebook.

**The published triple comes from cell 7, which is off the published path in
three separate ways.** Its own stored output prints the answer:

    Final distribution of active sites:
    {PdN4C10: 0.4347825877, PdN4C10+1N: 0.1428571545, PdN4CZ: 0.4223602577}

i.e. 43.5 / 14.3 / 42.2 %, rounded in the paper to 44 / 14 / 42. That cell:

1. **uses `sigma = 0.7` eV**, not the published 0.58 eV — on its own this puts
   the cell outside everything section 3.1 reports;
2. **types the amplitudes in by hand**: `amplitudes = [0.70, 0.12, 0.11, 0.68, 1.2]`,
   which against the cell's printed row order (398.5 PdN4C10, 399.1 +1N, 399.3
   +1N, 398.6 PdN4CZ, 397.9 reference) gives exactly the triple above;
3. **scales each Gaussian by `/2`**, so the components are not unit-area and the
   weights are not peak-area fractions.

Work plan section 3 already marks cell 7 "(drop) — superseded by cells 9/10".
Its printed R² is 0.9902 at σ = 0.7 eV; carrying its amplitude *ratios* over to
the published σ = 0.58 eV gives R² = 0.932, against the **0.9842** the solver
reaches on the same five peaks. Either way it is a hand-drawn illustration, not
a fit.

**Why no fit reproduces it.** PdN4CZ extrapolates to 398.573 eV and PdN4C10 to
398.495 eV — 0.08 eV apart, 0.1 eV after the 0.1 eV rounding, against a
resolution limit of 0.60 eV at σ = 0.58. The exact solver gives

| | fitted |
|---|---|
| PdN4C10 | 0.0 % |
| PdN4CZ | 62.8 % |
| PdN4C10+1N | 37.2 % |
| R² | 0.9842 |

Unrounded positions give 0 / 60.1 / 39.9 — still nowhere near 44/14/42.

**One correction to how I first described this.** The 0/62.8 split is *not* a
numerical coin-flip: SSE is 1.7569e-2 for the support containing PdN4CZ against
1.8889e-2 for the one containing PdN4C10, a 7.5 % gap, and `cond` of the two
columns together is only 15.8, so the answer is determinate and stable across
BLAS implementations.

The honest statement is that the split is **determined but not meaningfully
determined**. Scanning the relative position of the two peaks (unrounded, σ =
0.58 eV), the assignment inverts **discontinuously at −0.078 eV** — exactly the
pair separation — as soon as PdN4CZ drops below PdN4C10: at −0.076 eV the split
is 0.0 / 58.2 and at −0.080 eV it is 58.2 / 0.0. In the other direction there is
no jump; the fit simply opens its support to hold both peaks (18.1 / 44.7 by
+0.100 eV, 27.1 / 35.7 by +0.130 eV) and the two cross 50/50 at +0.148 eV.

The near threshold, 0.078 eV, is **below the 0.10 eV ΔSCF MAE the paper quotes
for this method**, so which of the two sites is credited with 63 % of the sample
is decided inside the method's own error bar. It is not arbitrary — it is just
not evidence.

**What Phase 4 does.** It reports the fitted answer and warns, rather than
inventing a split:

> peaks PdN4C10 (398.50 eV) and PdN4CZ (398.60 eV) are 0.10 eV apart, well
> inside the 0.60 eV resolution limit at sigma 0.58 eV (PDF section 3.1). Their
> combined area is determined by the data but the split between them is not;
> report them together.

The threshold is 0.44 × FWHM, the paper's own ratio, expressed in σ so that it
carries to any sample. The published two-site pair (0.6 eV apart) is flagged one
tier down, as *close to* the limit — deliberately, since that fragility is the
paper's own finding and the threshold should not be tuned until the headline
case goes quiet.

**Nothing published moves.** PdN4CZ has ΔG_f = +3.45 eV, fails the ΔG_f ≤ 0
screen, and the paper itself says the three-site distribution "can be
disregarded from further analysis". The `sites.include` override works and is
tested; only its expected numbers change.

**What I need from you.** Either (a) confirm that work plan section 6.2's
44/14/42 row is replaced by the fitted 0 / 37.2 / 62.8 plus the degeneracy
warning — my recommendation, and what the tests assert now — or (b) tell me you
want cell 7's hand-set amplitudes reproduced as a documented "published
illustration" mode, which I would rather not add.

### J. PDF section 3.1 names the wrong corner for the 17 % / 83 % independent case

The **value** reproduces; the **prose describing which peaks moved** does not.

Section 3.1 says: "the pyridinic PdN4C10 and PdN4C10+1N peaks can be
particularly challenging to resolve if moved independently; PdN4C10 by +0.1 eV
and PdN4C10+1N by −0.1 eV … 17% and 83%". That sign pattern gives, depending on
which way the metal-free reference peak is moved:

| reference peak | PdN4C10 / PdN4C10+1N |
|---|---|
| −0.1 eV | 67.2 / 32.8 |
| unmoved | 55.8 / 44.2 |
| +0.1 eV | 37.4 / 62.6 |

None of them is 17/83. The corner that *does* give it is
**PdN4C10 −0.1, both PdN4C10+1N −0.1, reference +0.1**, which yields
16.574 / 83.426 — and that is also what the baseline's own
`xps_sensitivity_results.json` records as its "lower corner". So the paper
reports the extreme of the full 2^n independent scan and then describes it with
the wrong sign pattern.

The paper's *point* is unaffected: the separation does fall from 0.6 to 0.4 eV
under the pattern the text describes, and the decomposition really is close to
non-identifiable under independent ±0.1 eV shifts. Phase 4 runs the full corner
scan and asserts the 16.574/83.426 extreme, which meets work plan section 6.2's
1 % tolerance on 17/83. Only the sentence in section 3.1 would need rewording if
the text is ever revised.

### K. The optional PDF Table 1 validation is not buildable, and Table 1 was fitted on a different abscissa from Table 4

Work plan section 6.2 makes the Table 1 validation set conditional: *"Optional
(Phase 4, **if the validation ΔSCF outputs under the `validation` symlink are
complete**)"*. I checked. They are not, and separately the table turns out not
to have been produced by the procedure the paper describes. Phase 4 therefore
does **not** ship it, and this is the write-up rule 2 asks for.

#### There are no ΔSCF outputs under the `validation` symlink

`claude_revision/validation/` holds figures, two notebooks, `unified.py` and
`cnr_xps_validation.xlsx` — analysed numbers, no calculations.
`claude_revision/dtu_data/xps_validation/` has the five Table 1 systems in the
expected tree, but every leaf is an **input**: 47 `hole_input.job`, 24
`sp_input.job`, 20 `input.xyz`, and not one `.out`.

The real outputs are in the original run trees, which `unified.py` still points
at (`/home/energy/rogle/asm_orr_rxn/xps_xas/different_coordination_*` and
`edge_pyrrole_stone_wales`). Three of the twenty core-hole runs Table 1 needs
cannot be read from them:

| system | cluster | what is on disk |
|---|---|---|
| graphene | 5 | `hole_output.out` is 19.5 MB and **truncated** — no `Bond Energy`, no `NORMAL TERMINATION`. The spreadsheet has no value for it either, so the published fit used four clusters, not five. |
| N-doped pyridinic | 4 | the B3LYP `n/hole` directory is **gone**; only `n_pbe/hole` remains, a **PBE** run. Pairing it with the surviving B3LYP `n/valence_hole` gives 613.5 eV instead of 397.19 eV. The spreadsheet's `HOLE CORE = −1659.2369` eV is from the deleted B3LYP run. |
| edge N-doped pyrrolic (Stone-Wales) | 3 | the run **failed** — *"Attempting to store the results of the failed calculation"*. The spreadsheet's entry for it is `400.09`, a hand-typed round number, not a computed one. |

Everything else reproduces from the raw outputs to the spreadsheet's stored
`BE Lischner` row exactly. So the gap is three specific files, not a parsing
problem; restoring the pyridinic cluster-4 B3LYP output is the only one of the
three that could be recovered rather than rerun.

#### Table 1 regresses on Σ Z; Table 4 regresses on the atom count

This is the part that matters beyond the missing files, because it is a
statement about the method rather than about the archive.

PDF section 2.2 defines the extrapolation of Eqs. 6–7 unambiguously:

> Ecluster(N) = EXPS + m/√N … **where N is the number of atoms.**

Notebook cell 5 — the Pd path, which produced Table 4 and is what this package
ports — does exactly that: `len(read(input.xyz))**(-1/2)`.

`validation/unified.py` — the path that produced Table 1 — does not. It fits

```python
atoms.append(round(read(file).get_atomic_numbers().sum()**(-1/2), 4))
```

i.e. **Σ Z**, the electron count, read from `pristine.xyz`. Fitting the
baseline's own stored per-cluster binding energies both ways:

| Table 1 row | published | Σ Z fit | atom-count fit |
|---|---|---|---|
| graphene C 1s | 284.7 | 284.726 | **284.866** |
| N-doped graphitic N 1s | 400.7 | 400.727 | 400.713 |
| N-doped graphitic C 1s | 285.8 | 285.780 | 285.791 |
| N-doped pyridinic N 1s | 397.9 | 397.897 | **397.994** |
| edge N-doped pyrrolic N 1s | 400.1 | 400.112 | 400.114 |

Σ Z reproduces all five inside the 0.05 eV tolerance (worst 0.027). The atom
count — the paper's own definition — misses graphene by 0.166 eV and pyridinic
by 0.094 eV. Both regressors are defensible physically (Σ Z is dominated by the
C/N framework and so tracks the flake area, while the hydrogen terminators that
inflate the atom count sit on the perimeter), but only one of them is what
section 2.2 says.

**Table 4 is unaffected, and that is exactly the difficulty.** Every Pd cluster
series contains the same Pd atom and the same terminator fraction, so the two
abscissae are near-proportional there and the intercepts agree to 0.0006–0.003
eV — inside the 0.01 eV tolerance on all four environments. **No acceptance
number in section 6.2 can distinguish them.** The package follows the paper's
stated definition, and Phase 4 now pins it directly rather than through an
intercept that cannot see the difference:
`test_the_regressor_variable_is_the_atom_count_not_the_electron_count`.

#### What I need from you

Nothing is blocked; Phase 5 does not touch the validation set. When you want it:

1. **The three files.** Say whether the pyridinic cluster-4 B3LYP core-hole
   output can be restored, and whether graphene cluster 5 and Stone-Wales
   cluster 3 are worth rerunning. With four clean clusters per system and the
   Stone-Wales first point dropped (`config=1` in `unified.py`), the set is
   otherwise complete.
2. **The abscissa.** If Table 1 is ever regenerated it should be refitted on the
   atom count, which moves graphene to 284.9 and pyridinic to 398.0 and takes
   the VBM MAE from 0.107 to 0.154 eV (0.10 is the rounded column) — still
   comfortably the paper's
   qualitative claim, but not the printed numbers. The alternative is to correct
   section 2.2 to say Σ Z and refit Table 4 to match, which moves the four Pd
   binding energies by at most 0.003 eV and changes no conclusion. I would take
   the first: the text is right and one script drifted.

Until you rule, the package implements the paper's definition and ships no
Table 1 numbers.

---

## Decisions Phase 6 took that you may want to overrule

### L. Two Phase 6 choices, both small, both visible in every limiting potential

Neither blocked the build and both are defensible, but each moves a number and
each departs slightly from a figure written down elsewhere, so they are here
rather than buried in a commit message.

#### L1. The water pressure is computed, not the literature's 0.035 bar

Your ruling says "gas-phase H2O at the water/vapour equilibrium pressure --
0.035 bar at 298.15 K, the saturation pressure at the input temperature in
general". The general statement and the specific number disagree slightly, and
the build followed the general one: `performance/thermal.py` evaluates the
IAPWS-95 saturation line (Wagner & Pruss 2002) at the input temperature.

**0.035 bar is the saturation pressure at 300 K, not at 298.15 K.** At 298.15 K
the correlation gives **0.0317 bar**. The correlation is checked against a
number that is defined rather than measured -- it returns 1.0132 bar at
100 degC, the boiling point -- so it is the statement, not the literature value,
that is off by a couple of tenths of a kelvin.

What it costs: kT ln(0.035/0.0317) = **2.8 meV** per H2O in the reference, so
5.6 meV in Delta G(OOH*) and in U_L. That is why the work plan's +0.0861 eV for
a switch to 1 bar reads **+0.0887 eV** in the report -- same quantity, measured
from the saturation pressure instead of from 0.035 bar.

**Why computed rather than fixed:** work plan section 6.1 forbids hard-coding
298.15 K anywhere, and a fixed 0.035 bar is exactly that -- a room-temperature
constant that would silently stay put when someone runs the same input at
60 degC. `performance.water_reference: explicit` with
`water_pressure_bar: 0.035` reproduces the literature convention exactly, and
the report says which was used every time.

**To overrule:** say so and the example input file changes two lines.

#### L2. Selectivity falls back to the overpotential when U_L cannot discriminate

The work plan's criterion is "2e--favoured where U_L(2e-) > U_L(4e-)". On the
Pd data that comparison is a **tie for every single site**, and not by accident:
both paths share their first step, O2 + (H+ + e-) -> OOH*, and on the
weak-binding leg that step limits both, so the two limiting potentials are equal
by construction. Reporting nine ties would have been literally correct and
useless.

So when both limiting steps are that shared step, the verdict comes from the
overpotential against each path's own equilibrium potential instead: eta(2e-) =
0.43 V against eta(4e-) = 0.96 V for PdN4C10. A shared limiting step therefore
always favours peroxide -- the two differ by exactly 1.23 - 0.70 = 0.53 V -- and
**PdN4C10 comes out 2-electron selective**, which is work plan section 6.2's
acceptance row and the paper's qualitative finding.

Every result carries a `selectivity_basis` field saying which of the two
comparisons produced the verdict, and the report prints the explanation whenever
the fallback was used. **To overrule:** the fallback can be removed and the
criterion left to return "tie", in one function.

#### L3. The gas references are priced by two different routes (no ruling needed)

Recorded because it will look like an inconsistency to anyone reading the code,
and it is one -- a deliberate one.

The `_ref` rows for H2, N2 and NH3 carry the baseline's **rounded** corrections
(`zpe_ev: 0.27` for H2), and the published formation energies were built from
them: recomputing H2's ZPE from its own vibration run gives 0.282 eV, and that
12 meV travels through mu_N = n[G(NH3) - 3/2 G(H2)] + ... into every Delta G_f
as about **0.19 eV** -- enough to change which sites pass the screen. So those
kvps must not move.

Phase 6, however, needs a gas free energy at an arbitrary temperature and
pressure, which no cached constant provides. The build therefore **added the
real vibrational modes** to those three rows as a data array, changing no kvp,
using a new `vib_modes_only` manifest key. The identification half goes on using
the cached values through the NIST tables; the performance half uses the modes
through `IdealGasThermo`. The two routes differ by 8 meV in G(H2), 9 in G(N2)
and 26 in G(NH3), and the report discloses it.

Verified before the swap: the rebuilt `performance.db` differs from the previous
one in exactly three data arrays and in **no kvp, no energy and no structure**.

---

## Data gaps found in Phase 1 (not blocking, but the report must say so)

### D. Three sites have no implicit-solvent **clean slab** — sharper since Phase 6

`PdN4C8`, `PdN4C12` and `Pd4N3C10` have no `OUTCAR.opt_sol` in the
formation-energy backups. Their vacuum energies are complete, so PDF Table 3 (a
vacuum quantity) is unaffected.

**The ORR rows sharpened this rather than fixing it.** Those three sites *do*
have implicit-solvent `OOH`, `O` and `OH` rows — every adsorbate run in
`normal_algo_Pd` is solvated — so "does this site have an implicit row" no
longer finds the gap. What is missing is the solvated bare slab, and that is the
half that matters: ΔG(ads) = G(ads) − G(clean) is only meaningful at one
solvation, so without it no adsorption energy can be formed for them at all.

Phase 6 therefore reports those three as unavailable with the reason stated, and
refuses to pair a solvated adsorbate with a vacuum slab — which would put a
whole solvation energy into every ΔG. `stability.py` covers six of the nine
sites for the same reason and names the other three.

Both of the sites that actually pass the ΔG_f ≤ 0 screen (`PdN4C10`,
`PdN4C10+1N`) have solvated energies for all four states, so the headline result
is unaffected.

### E. Two ADF runs of `PdN4C8` produced no energy

- cluster 1 `hole` never ran;
- cluster 2 `valence_hole` terminated normally but printed no `Bond Energy`.

That leaves two complete run-type triplets, below the minimum of three, so
`PdN4C8`'s binding-energy extrapolation is skipped with a warning (rule 4.4.3).
`PdN4C8` is screened out on formation energy anyway (ΔG_f = 11.38 eV, the least
stable of the nine), so nothing published depends on it.

### F. Five ADF outputs contain an `ERROR` line

| site | environment | cluster | run |
|---|---|---|---|
| PdN4C10+1N | 5_n_1s | 4 | valence_hole |
| PdN4C8 | n_1s | 2 | hole |
| PdN4C8 | n_1s | 3 | hole |
| PdN4CA+1N | 5-n_1s | 3 | hole |
| PdN4CZ+1N | 5_n_1s | 4 | sp |

All five are `ERROR: Engine ADF failed to solve for single point calculation.`,
and all five nevertheless printed a bond energy and `NORMAL TERMINATION`.

Work plan section 5.1 says to keep such rows and flag them, which is what
happens: `has_error=True`, and `link.resolve_candidates` raises a warning naming
the affected environment.

**This one deserves a look.** `PdN4C10+1N 5_n_1s` is the graphitic environment
whose published E_B^VBM is 401.575 eV — and that value *is* reproduced exactly
from the stored energies, so the error did not corrupt the result. Still, an
engine that reports failure and an energy in the same file is worth a glance
before the paper's SI is cited on it.

### G. `PdN4C8` has no INCAR or KPOINTS in its backup

Only `OUTCAR.opt` survives. `ENCUT` is recovered from the OUTCAR header
instead; the k-point mesh is simply not recorded for that row (`kpoints` is an
optional column). The energy, which is all Table 3 needs, is unaffected.

---

## Work plan changes QA recommended — **applied 15 Sep 2026** under your ruling

All three were recorded here as "not mine to apply: the builder does not edit the
QA checklist or the work plan". Your 15 Sep ruling authorised them. All three are
now in the work plan, both copies byte-identical again, and the QA skill's trap
table was corrected in the same pass — the envelope wording, the Δ_exp cell, and
a new line on the extrapolation abscissa from item K.

### From Phase 4 QA: the 51–67 % row is a one-at-a-time envelope, not a combined one

Section 6.2 labels that row "Combined ±0.1 eV × ±10 % σ envelope → PdN4C10
51–67 %", and the QA skill's trap table repeats the wording. It cannot be read
that way: the combined grid actually spans **46.96–66.35 %**, so the *next* row
of the same table — "worst combined case (+0.1 eV, −10 % σ) → 47 %" — would sit
inside its own envelope.

The PDF supports the one-at-a-time reading. Section 3.1 applies the Table S3
perturbations singly ("realistic perturbations in the binding energy of all
peaks … and the assigned peak width"), reports "spans from 67% to 51% and
49%–33%", and only then introduces the combined case separately as the worst
case. The 67 % bound is the +10 % width row and the 51 % bound is the +0.1 eV
coherent row, exactly as the paper says ("the largest divergence … is observed
by perturbing the peak width by +10%").

Phase 4 therefore keeps the three ranges apart in `SensitivityResult`:
`envelope` (one-at-a-time, the published range), `combined_extremes` and
`independent_extremes`. Suggested wording for section 6.2 and for the skill's
trap table: **"one-at-a-time envelope (coherent ±0.1 eV or ±10 % σ, each
alone)"**. No number changes.

**Applied.** Section 6.2's row now reads "**One-at-a-time** envelope (coherent
±0.1 eV **or** ±10 % σ, each alone)", with a note below the table giving the
46.96–66.35 % combined span as the reason it cannot be the combined grid. The
skill's trap table carries the same correction.

### From Phase 4 QA: one extra line for the Phase 6 QA gate

Raised in the Phase 1 round-2 review. The gas reference rows now carry `zpe_ev`
and `cp_ev` but deliberately **no** `ts_ev` and no `dg_corr_ev` (see the
manifest comment for why). That is correct, but it leaves a trap for Phase 6: a
`thermal.free_energy()` that assembles `E + zpe + cp` and forgets the entropy
term reproduces exactly the error that was just removed — **+0.404 eV for H₂,
+0.592 for N₂, +0.596 for NH₃** at 298.15 K.

QA suggests one extra line in the **Phase 6 QA gate** of work plan section 7:

> `thermal.free_energy` must never assemble G for a `_ref` gas row from
> `zpe_ev` / `cp_ev` directly; a row with `geometry` set goes through
> `IdealGasThermo` or raises.

**Applied** to the Phase 6 QA gate, with the three per-gas error magnitudes
spelled out in the gate line itself so it says what getting it wrong costs.

**Honoured in the build.** `thermal._ideal_gas` raises `ThermalError` naming the
row when a `geometry` row has no `data["vib_energies_ev"]`; there is no fallback
to `zpe_ev + cp_ev` anywhere in the module.
`test_performance.py::test_a_gas_reference_without_modes_raises_rather_than_guessing`
strips the modes from the real H2 row and asserts the raise, and
`test_a_gas_reference_goes_through_ideal_gas_thermochemistry` checks the *size*
of the answer rather than only the label: the correction comes back negative,
which it can only be once T·S is in it.

### From Phase 4 QA: one extra line for the Phase 7 QA gate

Phase 4 shipped a call to `np.trapezoid`, which exists only from numpy 2.0 while
`pyproject.toml` declares `numpy>=1.24`. Every test passed, because the
development environment happens to have numpy 2.2 — the fit would simply have
died on any permitted install. It was caught by QA reading the diff, which is
not a control that scales.

`tests/test_hygiene.py::test_no_numpy_2_only_functions` now greps `src/` for the
numpy 2.0 array-API names, but a static blacklist is a stopgap: it only catches
the names someone thought to list. QA suggests one extra line in the **Phase 7
QA gate** of work plan section 7:

> a CI matrix job installs at the declared dependency floor
> (`numpy==1.24.*`, `scipy==1.10.*`) and runs the suite; the static
> `NUMPY_2_ONLY` grep in `tests/test_hygiene.py` is a stopgap for it.

**Applied** to the Phase 7 QA gate.

---

## Resolved or proceeding under the stated default

| # | Question | Status |
|---|---|---|
| 1 | Licence for PyPI | MIT, per the work plan default. Change before release if you want otherwise. |
| B | PDF Table 3 R-factors do not reproduce | **Ruled 2026-09-14: reproduce the notebook, ignore the paper's table.** Work plan section 6.2 R-factor rows replaced with the notebook values and the corrected ordering. See the B section above for the numbers and for what the report must disclose. |
| A | The graphene sheet reference energy | **Done.** Its OUTCAR became reachable once the build moved onto the Linux host itself; the earlier Windows `Z:` mount exposed only `/home/energy/rogle`, and the sheet lives in another group's project tree. 64 C atoms, E = -503.75023643 eV, so mu_C = -7.87109744 eV. All nine Table 3 formation energies now reproduce. |
| 3 | Strip `source_path` to relative in shipped databases | **Done.** Every row in all three shipped databases has a relative path; `test_every_source_path_is_relative` enforces it. |
| 4 | Ship 7.8 eV XANES shift or `auto` | Phase 3. Plan stands: ship 7.8 in the example, implement `auto` too. |
| 5 | Sensitivity scope in v1 | Phase 4. Coherent ±δ and σ ±10 % only, per the default. |

---

## Decisions Phase 1 took that you may want to overrule

1. **`natoms` and `charge` are not key-value pairs.** `ase.db` owns both names:
   it refuses to write a kvp called `natoms`, and — worse, because it is silent
   — a kvp called `charge` reads back as the structure's own total charge (0.0)
   rather than the value written. `natoms` is therefore ASE's intrinsic column
   (`row.natoms`), the ADF job file's own atom count is stored as `calc_natoms`
   so that rule 4.4.4 has two independent sources to compare, and the ADF total
   system charge is stored as `system_charge_e`.
   `schema.assert_no_reserved_names()` prevents a repeat.

2. **The FDMNES spectrum reader anchors on the column-title line**, rather than
   skipping the two header lines the work plan's section 4.2 suggests. Two fixed
   lines is right for `run.txt` but wrong for `run_conv.txt`, which has only one
   and would lose its first data point (the baseline notebook does lose it).
   Counting numeric lines instead fails the other way: `run.txt` opens with an
   edge-parameter line beginning `24350.000 46`, which would be read as a data
   point at 24 350 eV.

3. **`PdN4CZ+1N/edge_bound_h_maybe_not_physical_3n1s` is excluded.** The baseline
   glob (`*n_1s`) never matched it, and the directory name flags the geometry as
   questionable. It is excluded by name in `scripts/pd_paper_sites.yaml`, not in
   code.

4. **`PdN4CA+1N / 5-n_1s` is labelled graphitic, where the baseline would have
   called it pyridinic.** The baseline rule is `'5_n_1s' == k or 'graph' in k`,
   which fails on this site's hyphenated directory name (`5-n_1s`). Its
   extrapolated E_B^VBM is 401.13 eV — squarely graphitic, and 1.4 eV above the
   site's two pyridinic environments — so the label in `pd_paper_sites.yaml` is
   the correct one and the baseline's was a string-matching accident. The site
   never passes the ΔG_f screen, so nothing published moves. Flagged by QA.

5. **The environment type defaults to `pyridinic`**, with only the graphitic
   environments named in each site's `env_map`. This reproduces the baseline
   rule (`'5_n_1s' == k or 'graph' in k` → graphitic) without hard-coding a
   label in package code.
