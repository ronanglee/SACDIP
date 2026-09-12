# Open questions for Ronan

Work plan section 8 lists five; this file tracks their live status plus what the
Phase 1 build and its QA review turned up. Items marked **blocking** stop a named
phase from reproducing a published number.

Two of them need a decision from you rather than a file:

- **A** — the graphene reference energy (two numbers would do), for Phase 2.
- **B** — seven of the nine Table 3 R-factors do not reproduce from the raw data,
  and the published ordering of the top two is inverted, for Phase 3.

---

## Blocking

### A. The graphene sheet reference OUTCAR — blocks Phase 2

Every formation energy in PDF Table 3 is measured against a graphene sheet:

```
ΔG_f = E(site) − μ_C·ΔN_C − μ_N·N_N − μ_Pd·N_Pd − μ_H·ΔN_H − E(graphene)
```

with `μ_C = E(graphene) / N_C(graphene)`. The baseline notebook read it from

```
/home/energy/projects/heih/tipapa/M_N4_X/carbon_sheet/grephene/OUTCAR.opt
```

That project directory is **not reachable from this machine**. `Z:` maps
`/home/energy/rogle`, and a recursive search of `Z:` for `carbon_sheet` /
`gre?hene` found nothing; `Y:` is a different user's tree and does not hold it
either.

Without it Phase 2 can compute μ_N, μ_H and the Boltzmann populations, but not
ΔG_f, so the Table 3 acceptance rows cannot be asserted.

**What is needed:** either the OUTCAR itself, or `E(graphene)` together with
`N_C(graphene)` — two numbers are enough, since only the total energy and the
carbon count enter. Add it to `scripts/pd_paper_perf_manifest.yaml`, where a
commented-out entry is waiting, and rebuild `performance.db`.

The test `test_the_graphene_reference_is_still_missing` in
`tests/test_db_pd_paper.py` documents the gap and is written to **fail once the
row exists**, as a reminder to delete it and add the Table 3 assertions.

### B. PDF Table 3 R-factors are not reproducible from the raw data — blocks Phase 3

**Found by QA during the Phase 1 review. This one needs your judgement before
Phase 3 starts, under work plan section 9 rule 2.**

Recomputing the R-factor with the baseline notebook's own formula (cell 0:
min–max normalise both spectra, shift the calculated one by +7.8 eV, cubic
interpolation onto the 74-point `experiments/wang_exp_vals.csv` grid,
Σ(μ_exp − μ_calc)² / Σμ_exp²) gives:

| site | recomputed | PDF Table 3 | rel. error |
|---|---|---|---|
| PdN4C10 | 0.00232 | 0.00231 | +0.4 % ✓ |
| PdN4C10+1N | **0.00221** | 0.00257 | −14 % ✗ |
| PdN4CZ | 0.00241 | 0.00260 | −7 % ✗ |
| PdN4CZ+1N | 0.00328 | 0.00404 | −19 % ✗ |
| PdN4CA | 0.00468 | 0.00585 | −20 % ✗ |
| PdN4CA+1N | 0.00486 | 0.00587 | −17 % ✗ |
| PdN4C12 | 0.00849 | 0.00959 | −11 % ✗ |
| PdN4C8 | 0.01276 | 0.01264 | +0.9 % ✓ |
| Pd4N3C10 | 0.02406 | 0.02681 | −10 % ✗ |

The work plan's tolerance (§6.2) is 5 % relative, so seven of the nine miss it.

**This is not an extraction bug.** QA got the same numbers three independent
ways: from the shipped `xanes_periodic.db`, by running the notebook cell
directly on the raw `run_conv.txt` files, and from the *second, independent* run
set at `claude_revision/paper_xanes_redo/<site>/fdmnes/...`. A scan over energy
shifts 5.0–11.0 eV crossed with cubic and linear interpolation cannot bring the
worst relative error below 14 %.

Two things are worth your attention:

1. **The published ordering `PdN4C10 < PdN4C10+1N` is inverted in the data**
   (0.00232 vs 0.00221). Note that PDF **Figure 1's x-axis lists `PdN4C10+1N`
   first**, which is consistent with the data rather than with Table 3's row
   order — so this may be a transcription slip in the table.
2. The two sites whose R-factors *do* reproduce are the first and the last of
   the series, which is the pattern you would expect if the table's middle rows
   came from a different run or a different normalisation window.

Nothing about the paper's *conclusion* moves: screening is on ΔG_f ≤ 0, and the
work plan is explicit that the R-factor is reported and never filters. But
Phase 3's acceptance rows cannot pass as written, and section 9 rule 2 forbids
loosening the tolerance.

**What is needed:** either the exact normalisation/shift/grid used for Table 3,
or confirmation that Table 3 should be regenerated from the current data (in
which case the work plan's §6.2 R-factor row and the ordering row both need
updating, and so does the paper's table).

### C. ORR adsorbate OUTCARs — blocks Phase 6 (work plan question 2)

`performance.db` currently holds only `clean` rows. Phase 6 needs `OOH`, `O` and
`OH` (vacuum and implicit) for the sites that pass screening, plus an `H2O`
reference for the computational hydrogen electrode. The work plan says they are
somewhere under `Z:/asm_orr_rxn/paper1_pt_pd/pd/`.

Phases 1–5 are unaffected: identification and stability need none of this.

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
