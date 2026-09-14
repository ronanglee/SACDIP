# Open questions for Ronan

Work plan section 8 lists five; this file tracks their live status plus what the
Phase 1 build and its QA review turned up. Items marked **blocking** stop a named
phase from reproducing a published number.

Nothing is blocking a phase right now. **C** still needs a decision from you
before Phase 6 runs (which H2O convention the computational hydrogen electrode
should use), but Phases 2-5 do not touch it.

**A is closed.** The graphene reference is in `performance.db` and all nine
Table 3 formation energies reproduce; see "Resolved" below.

**B is closed by your ruling of 2026-09-14:** reproducing the baseline notebook's
R-factor is the acceptance criterion, and PDF Table 3 is not. Details below.

---

## Blocking

### C. ORR adsorbate OUTCARs — blocks Phase 6 (work plan question 2)

`performance.db` holds only `clean` site rows. Phase 6 needs `OOH`, `O` and
`OH` (vacuum and implicit) for the sites that pass screening, plus an `H2O`
reference for the computational hydrogen electrode. The work plan says the
adsorbate runs are somewhere under `asm_orr_rxn/paper1_pt_pd/pd/`.

**The H2O reference has been found**, in the same project tree as the graphene
sheet: `molecule/H2O/OUTCAR` under the `--reference-root` used for the build,
E = -12.839671 eV, BEEF-vdW, ENCUT 600 eV, with an `OUTCAR.vib` beside it.

It is **not** written as a row yet, on purpose. The other three gas references
carry `zpe_ev` and `h0_ev` from the baseline, and the baseline has no NIST table
for H2O (`thermo_data.py` defines H2, N2 and NH3 only); the computational
hydrogen electrode also fixes H2O at a chosen pressure, 0.035 bar in the usual
convention. Writing the row now would bake in a convention that no published
number in this paper can check — the same failure mode as the `ts_ev: 0.0` that
QA caught in Phase 1. **What is needed:** which convention Phase 6 should use.

Phases 1–5 are unaffected: identification and stability need none of this.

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

## Data gaps found in Phase 1 (not blocking, but the report must say so)

### D. Three sites were never run with implicit solvent

`PdN4C8`, `PdN4C12` and `Pd4N3C10` have no `OUTCAR.opt_sol` in the
formation-energy backups. Their vacuum energies are complete, so PDF Table 3 (a
vacuum quantity) is unaffected.

Phase 6's `stability.py` reports solvated ΔG_f, and will therefore cover six of
the nine sites. `link.resolve_candidates` falls back to vacuum for the other
three **with a warning** rather than silently mixing treatments; if the input
file explicitly asks for `implicit`, those sites get no performance data at all
rather than an answer under a treatment nobody asked for.

Both of the sites that actually pass the ΔG_f ≤ 0 screen (`PdN4C10`,
`PdN4C10+1N`) do have solvated energies, so the headline result is unaffected.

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

## A change to the work plan that QA recommends, for you or QA to make

Not mine to apply: the builder does not edit the QA checklist or the work plan.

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
