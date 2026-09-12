# Open questions for Ronan

Work plan section 8 lists five; this file tracks their live status plus the two
data gaps that Phase 1 discovered. Items marked **blocking** stop a named phase
from reproducing a published number.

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

### B. ORR adsorbate OUTCARs — blocks Phase 6 (work plan question 2)

`performance.db` currently holds only `clean` rows. Phase 6 needs `OOH`, `O` and
`OH` (vacuum and implicit) for the sites that pass screening, plus an `H2O`
reference for the computational hydrogen electrode. The work plan says they are
somewhere under `Z:/asm_orr_rxn/paper1_pt_pd/pd/`.

Phases 1–5 are unaffected: identification and stability need none of this.

---

## Data gaps found in Phase 1 (not blocking, but the report must say so)

### C. Three sites were never run with implicit solvent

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

### D. Two ADF runs of `PdN4C8` produced no energy

- cluster 1 `hole` never ran;
- cluster 2 `valence_hole` terminated normally but printed no `Bond Energy`.

That leaves two complete run-type triplets, below the minimum of three, so
`PdN4C8`'s binding-energy extrapolation is skipped with a warning (rule 4.4.3).
`PdN4C8` is screened out on formation energy anyway (ΔG_f = 11.38 eV, the least
stable of the nine), so nothing published depends on it.

### E. Five ADF outputs contain an `ERROR` line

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

### F. `PdN4C8` has no INCAR or KPOINTS in its backup

Only `OUTCAR.opt` survives. `ENCUT` is recovered from the OUTCAR header
instead; the k-point mesh is simply not recorded for that row (`kpoints` is an
optional column). The energy, which is all Table 3 needs, is unaffected.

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

4. **The environment type defaults to `pyridinic`**, with only the graphitic
   environments named in each site's `env_map`. This reproduces the baseline
   rule (`'5_n_1s' == k or 'graph' in k` → graphitic) without hard-coding a
   label in package code.
