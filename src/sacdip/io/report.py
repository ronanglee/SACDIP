"""The report: ``result.json``, ``report.md`` and the figures.

Two audiences, one source.  :func:`to_dict` turns a
:class:`~sacdip.pipeline.SacdipResult` into plain JSON-able Python -- that is
the machine-readable record, and it is what ``examples/pdnc/expected_output.json``
holds and the acceptance test compares against.  :func:`to_markdown` renders the
same content for a person.  Neither computes anything: every number they print
was produced by a pipeline stage, so the report can never disagree with the
result object it came from.

The report is required to state three kinds of thing, and does so in this order:

**What was assumed.**  Every choice the answer depends on -- both temperatures,
the NH3 richness, sigma and where it came from, the line shape, the solver, the
XANES shift and whether it was calibrated, the rounding grid, and whether a
metal-free reference peak was fitted and removed.  A distribution without these
is not reproducible.

**What is uncertain.**  The one-at-a-time envelope, the combined grid and the
independent corners are given separately and labelled, because they are three
different ranges and quoting the widest as "the" uncertainty would misstate the
analysis (PDF section 3.1).

**What does not reproduce.**  The disclosures: published values this package
does not reproduce from the baseline data, and the stages that were withdrawn
or are not built.  These are printed whether or not anyone asked.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..performance import orr

#: File names written into the output directory.
RESULT_JSON: str = "result.json"
REPORT_MD: str = "report.md"
FIGURES_DIR: str = "figures"


@dataclass(frozen=True)
class ReportPaths:
    """What :func:`write` produced, so a caller can print or test it."""

    directory: Path
    result_json: Path
    report_md: Path
    figures: tuple[Path, ...]


# --------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------
def _num(value: float | None) -> float | None:
    """A JSON number, or ``null`` where the quantity is undefined.

    NaN and the infinities are not JSON.  They also mean something here: the
    ``shift_ev`` of an independent-corner sensitivity row is NaN because that
    row has no single coherent shift -- it carries per-peak ``shifts_ev``
    instead.  Writing ``null`` says "not applicable" in a form every reader
    understands, and :func:`write` then serialises with ``allow_nan=False`` so
    that a non-finite number reaching the file at all is a loud failure rather
    than a ``NaN`` token that only Python will read back.
    """
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _floats(values: Sequence[float] | np.ndarray) -> list[float | None]:
    """A JSON list of plain floats from anything array-like."""
    return [_num(v) for v in values]


def _fractions(mapping: Mapping[str, float]) -> dict[str, float | None]:
    """A JSON mapping of plain floats."""
    return {str(k): _num(v) for k, v in mapping.items()}


def _spans(mapping: Mapping[str, tuple[float, float]]) -> dict[str, list[float]]:
    """``label -> [low, high]``."""
    return {str(k): [float(v[0]), float(v[1])] for k, v in mapping.items()}


def _screen_to_dict(stage) -> dict[str, Any]:
    """Steps [A] and [B] as JSON: PDF Table 3 and Figure 1."""
    result = stage.result
    return {
        "energy_shift_ev": float(result.energy_shift_ev),
        "shift_was_auto": bool(result.shift_was_auto),
        "passing": list(result.passing),
        "chemical_potentials_ev": {
            "mu_c": float(stage.potentials.mu_c_ev),
            "mu_metal": float(stage.potentials.mu_metal_ev),
            "mu_n": float(stage.potentials.mu_n_ev),
            "mu_h": float(stage.potentials.mu_h_ev),
        },
        "gas_free_energies_ev": _fractions(stage.potentials.gas_free_energies_ev),
        "reference_solvation": str(stage.potentials.reference_solvation),
        "sites": [
            {
                "site_id": site.site_id,
                "dg_f_ev": float(site.dg_f_ev),
                "solvation": str(stage.formation_energies[site.site_id].solvation),
                "dg_f_from_base": stage.formation_energies[site.site_id].base_site,
                "passes": bool(site.passes),
                "passes_thermodynamic": bool(site.passes_thermodynamic),
                "forced_by_user": bool(site.forced_by_user),
                "excluded_by_user": bool(site.excluded_by_user),
                "r_factor": (
                    None if site.r_factor is None else float(site.r_factor)
                ),
                "r_factor_outlier": bool(site.r_factor_outlier),
                "n_masked": (
                    None
                    if site.site_id not in stage.r_factors
                    else int(stage.r_factors[site.site_id].n_masked)
                ),
            }
            for site in result.sites
        ],
    }


def _extrapolation_to_dict(stage) -> list[dict[str, Any]]:
    """Step [C] as JSON: one entry per PDF Table 4 / Figure S10 environment."""
    return [
        {
            "site_id": be.site_id,
            "env_label": be.env_label,
            "env_type": be.env_type,
            "excited_element": be.excited_element,
            "core_level": be.core_level,
            "e_b_vbm_ev": float(be.e_b_vbm_ev),
            "slope_vbm_ev": float(be.slope_vbm_ev),
            "r_squared_vbm": float(be.r_squared_vbm),
            "e_b_epsilon_max_ev": (
                None if be.e_b_epsilon_max_ev is None else float(be.e_b_epsilon_max_ev)
            ),
            "cluster_sizes": [int(c) for c in be.cluster_sizes],
            "natoms": [int(n) for n in be.natoms],
            "e_b_vbm_per_cluster": _floats(be.e_b_vbm_per_cluster),
        }
        for be in stage.binding_energies
    ]


def _peak_to_dict(peak, amplitude_percent: float | None) -> dict[str, Any]:
    """One row of PDF Table 4."""
    entry: dict[str, Any] = {
        "label": peak.label,
        "env_label": peak.env_label,
        "env_type": peak.env_type,
        "e_b_ev": float(peak.e_b_ev),
        "position_ev": float(peak.position_ev),
        "delta_exp_ev": float(peak.delta_exp_ev),
        "reference_peak_ev": float(peak.reference_peak_ev),
        "is_reference": bool(peak.is_reference),
        "in_fit": bool(peak.in_fit),
    }
    if amplitude_percent is not None:
        entry["amplitude_percent"] = float(amplitude_percent)
    return entry


def _distribution_to_dict(stage) -> dict[str, Any]:
    """Step [D] as JSON: PDF Table 4, Figure 3 and the section 3.1 sweep."""
    result = stage.result
    amplitudes = result.amplitudes_percent
    out: dict[str, Any] = {
        "fractions_percent": _fractions(result.fractions),
        "fractions_with_reference_percent": _fractions(
            result.fractions_with_reference
        ),
        "r_squared": float(result.r_squared),
        "sigma_ev": float(result.sigma_ev),
        "fwhm_ev": float(result.fwhm_ev),
        "lineshape": result.lineshape,
        "gamma_ev": None if result.gamma_ev is None else float(result.gamma_ev),
        "solver": result.solver,
        "peaks": [
            _peak_to_dict(peak, amplitudes[index])
            for index, peak in enumerate(result.peaks)
        ],
        "reported_peaks": [
            _peak_to_dict(peak, None) for peak in result.reported_peaks
        ],
    }
    if stage.sensitivity is not None:
        sweep = stage.sensitivity
        out["sensitivity"] = {
            "one_at_a_time_envelope_percent": _spans(sweep.envelope),
            "one_at_a_time_envelope_with_reference_percent": _spans(
                sweep.envelope_with_reference
            ),
            "combined_extremes_percent": _spans(sweep.combined_extremes),
            "independent_extremes_percent": _spans(sweep.independent_extremes),
            "rows": [
                {
                    "group": row.group,
                    "variant": row.variant,
                    "shift_ev": _num(row.shift_ev),
                    "sigma_ev": _num(row.sigma_ev),
                    "shifts_ev": (
                        None if row.shifts is None else _floats(row.shifts)
                    ),
                    "fractions_percent": _fractions(row.fractions),
                    "fractions_with_reference_percent": _fractions(
                        row.fractions_with_reference
                    ),
                    "r_squared": _num(row.r_squared),
                }
                for row in sweep.rows
            ],
        }
    return out


def _free_energy_to_dict(entry) -> dict[str, Any]:
    """One :class:`~sacdip.performance.thermal.FreeEnergy`, with its route.

    ``method`` is carried because the four routes are not interchangeable: a
    number made by ``electronic`` has no entropy in it at all and one made by
    ``cached`` has somebody else's temperature in it, and a reader comparing
    two free energies needs to see that before comparing them.
    """
    return {
        "value_ev": _num(entry.value_ev),
        "energy_ev": _num(entry.energy_ev),
        "correction_ev": _num(entry.correction_ev),
        "zpe_ev": _num(entry.zpe_ev),
        "enthalpy_ev": _num(entry.enthalpy_ev),
        "entropy_term_ev": _num(entry.entropy_term_ev),
        "method": entry.method,
        "temperature_k": _num(entry.temperature_k),
        "pressure_bar": _num(entry.pressure_bar),
    }


def _site_performance_to_dict(site) -> dict[str, Any]:
    """One site's ORR energetics."""
    return {
        "site_id": site.site_id,
        "solvation": site.solvation,
        "dg_ooh_ev": _num(site.dg_ooh_ev),
        "dg_o_ev": _num(site.dg_o_ev),
        "dg_oh_ev": _num(site.dg_oh_ev),
        "descriptor_ev": _num(site.descriptor_ev),
        "descriptor_source": site.descriptor_source,
        "steps_4e_ev": _floats(site.steps_4e_ev),
        "steps_2e_ev": _floats(site.steps_2e_ev),
        "u_l_4e_v": _num(site.u_l_4e_v),
        "u_l_2e_v": _num(site.u_l_2e_v),
        "limiting_step_4e": site.limiting_step_4e,
        "limiting_step_2e": site.limiting_step_2e,
        "overpotential_4e_v": _num(site.overpotential_4e_v),
        "overpotential_2e_v": _num(site.overpotential_2e_v),
        "selectivity": site.selectivity,
        "selectivity_basis": site.selectivity_basis,
        "free_energies": {
            state: _free_energy_to_dict(entry)
            for state, entry in sorted(site.free_energies.items())
        },
        "warnings": list(site.warnings),
    }


def _performance_to_dict(stage) -> dict[str, Any]:
    """Step [F], including everything needed to re-derive its numbers by hand.

    The envelope samples are deliberately **not** written: they are a drawing
    aid reproducible in two lines from the descriptor, whereas the free
    energies behind each site are not reproducible from anything else here.
    """
    out: dict[str, Any] = {
        "available": bool(stage.available),
        "reason": stage.reason,
        "missing_references": list(stage.missing_references),
        "missing_adsorbates": {
            site: list(states) for site, states in stage.missing.items()
        },
        "solvation": dict(stage.solvation),
        "warnings": list(stage.warnings),
    }
    if stage.result is not None:
        result = stage.result
        out["temperature_k"] = _num(result.temperature_k)
        out["water_pressure_bar"] = _num(result.water_pressure_bar)
        out["water_reference"] = result.water_reference
        out["four_electron_steps"] = list(orr.FOUR_ELECTRON_STEPS)
        out["two_electron_steps"] = list(orr.TWO_ELECTRON_STEPS)
        out["sites"] = {
            site_id: _site_performance_to_dict(site)
            for site_id, site in sorted(result.sites.items())
        }
        ensemble = result.ensemble
        out["ensemble"] = None if ensemble is None else {
            "weights": _fractions(ensemble.weights),
            "dropped": list(ensemble.dropped),
            "descriptor_ev": _num(ensemble.descriptor_ev),
            "u_l_4e_v": _num(ensemble.u_l_4e_v),
            "u_l_2e_v": _num(ensemble.u_l_2e_v),
            "selectivity": ensemble.selectivity,
            "selectivity_basis": ensemble.selectivity_basis,
        }
    if stage.volcano is not None:
        out["volcano_peaks"] = {
            "four_electron": [
                _num(stage.volcano.peak_4e[0]),
                _num(stage.volcano.peak_4e[1]),
            ],
            "two_electron": [
                _num(stage.volcano.peak_2e[0]),
                _num(stage.volcano.peak_2e[1]),
            ],
        }
    if stage.stability is not None:
        out["stability"] = {
            "reference_solvation": dict(stage.stability.reference_solvation),
            "without_solvated_energy": list(
                stage.stability.without_solvated_energy
            ),
            "sites": {
                site_id: {
                    "dg_f_vacuum_ev": _num(entry.vacuum_ev),
                    "dg_f_implicit_ev": _num(entry.implicit_ev),
                    "difference_ev": _num(entry.difference_ev),
                }
                for site_id, entry in stage.stability.sites.items()
            },
            "warnings": list(stage.stability.warnings),
        }
    return out


def to_dict(result) -> dict[str, Any]:
    """Return the whole result as JSON-able Python.

    The shape is stable: it is what ``examples/pdnc/expected_output.json``
    records and what the acceptance test walks.  Adding a key is safe; renaming
    or removing one breaks that comparison and is a deliberate act.
    """
    inp = result.input
    return {
        "sacdip_version": result.version,
        "input_file": str(inp.source),
        "sample": {
            "name": inp.sample.name,
            "metal": inp.sample.metal,
            "reaction": inp.sample.reaction,
            "synthesis_temperature_c": float(inp.sample.synthesis_temperature_c),
            "experiment_temperature_c": float(inp.sample.experiment_temperature_c),
            "nh3_richness_n": float(inp.sample.nh3_richness_n),
        },
        "assumptions": dict(result.assumptions),
        "screen": _screen_to_dict(result.screen),
        "binding_energies": _extrapolation_to_dict(result.extrapolation),
        "distribution": _distribution_to_dict(result.distribution),
        "boltzmann": {
            "sites": list(result.boltzmann.sites),
            "synthesis_temperature_c": float(
                result.boltzmann.synthesis_temperature_c
            ),
            "populations_fraction": _fractions(result.boltzmann.populations),
            "mu_n_perturbed_fraction": {
                label: _fractions(populations)
                for label, populations in result.boltzmann.perturbed.items()
            },
        },
        "performance": _performance_to_dict(result.performance),
        "disclosures": list(result.disclosures),
        "warnings": list(result.warnings),
    }


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------
def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """A GitHub-flavoured markdown table."""
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _f(value: float | None, places: int = 3) -> str:
    """Format a number for a table cell; ``None`` becomes an en dash."""
    return "--" if value is None else format(float(value), "." + str(places) + "f")


def _show(value: Any) -> str:
    """One assumption rendered for a table cell.

    Floats go through ``%g`` at six significant figures.  A derived width such
    as the FWHM behind a sigma is a float with no exact decimal form, and
    printing its full repr in the assumptions block makes the block harder to
    read without making it more precise -- ``result.json`` carries the exact
    value for anything that needs it.
    """
    if isinstance(value, Mapping):
        return ", ".join(str(k) + ": " + _show(v) for k, v in value.items()) or "--"
    if isinstance(value, (list, tuple)):
        return ", ".join(_show(v) for v in value) or "(none)"
    if value is None:
        return "(none)"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".6g")
    return str(value)


def _assumption_lines(assumptions: Mapping[str, Any]) -> list[str]:
    """The assumptions block, one key per row, in the order they were collected."""
    return _table(
        ["assumption", "value"],
        [[key, _show(value)] for key, value in assumptions.items()],
    )


def _performance_lines(stage) -> list[str]:
    """The body of the ORR section: the tables, or the reason there are none."""
    if not stage.available or stage.result is None:
        lines = [str(stage.reason) + ".", ""]
        return lines + _stability_lines(stage.stability)

    result = stage.result
    lines = [
        "Free energies at " + _f(result.temperature_k, 2) + " K, with the "
        "computational hydrogen electrode referencing H2 at 1 bar and H2O at "
        + _f(result.water_pressure_bar, 5) + " bar (" + result.water_reference
        + ") -- liquid water, evaluated as the vapour it is in equilibrium "
        "with.",
        "",
        "Limiting potentials are vs RHE. The equilibrium potentials they are "
        "measured against, 1.23 V (4e-) and 0.70 V (2e-), are the 25 degC "
        "values and are not re-derived at other temperatures.",
        "",
    ]
    rows = []
    for site_id, site in sorted(result.sites.items()):
        if site.descriptor_ev is None:
            continue
        rows.append(
            [
                site_id,
                str(site.solvation or "-"),
                _f(site.dg_ooh_ev),
                _f(site.dg_o_ev),
                _f(site.dg_oh_ev),
                _f(site.u_l_4e_v),
                _f(site.u_l_2e_v),
                _f(site.overpotential_4e_v),
                _f(site.overpotential_2e_v),
                site.selectivity,
            ]
        )
    if rows:
        lines += _table(
            [
                "site",
                "solvation",
                "dG(OOH*) / eV",
                "dG(O*) / eV",
                "dG(OH*) / eV",
                "U_L(4e-) / V",
                "U_L(2e-) / V",
                "eta(4e-) / V",
                "eta(2e-) / V",
                "selectivity",
            ],
            rows,
        )
        lines.append("")

    step_rows = []
    for site_id, site in sorted(result.sites.items()):
        if not site.steps_4e_ev:
            continue
        step_rows.append(
            [site_id]
            + [_f(value) for value in site.steps_4e_ev]
            + [str(site.limiting_step_4e)]
        )
    if step_rows:
        lines.append("The four elementary steps, in eV at 0 V vs RHE:")
        lines.append("")
        lines += _table(
            ["site"] + ["[" + str(i + 1) + "]" for i in range(4)] + ["limiting"],
            step_rows,
        )
        lines.append("")
        for index, label in enumerate(orr.FOUR_ELECTRON_STEPS):
            lines.append("* [" + str(index + 1) + "] " + label)
        lines.append("")

    ensemble = result.ensemble
    if ensemble is not None and ensemble.descriptor_ev is not None:
        lines.append(
            "The sample as identified is a mixture, so the ensemble point is "
            "the descriptor averaged with the fitted weights ("
            + ", ".join(
                site_id + " " + _f(100.0 * weight, 1) + " %"
                for site_id, weight in ensemble.weights.items()
            )
            + "): dG(OOH*) = " + _f(ensemble.descriptor_ev) + " eV, U_L(4e-) = "
            + _f(ensemble.u_l_4e_v) + " V, U_L(2e-) = " + _f(ensemble.u_l_2e_v)
            + " V, " + ensemble.selectivity + "-selective."
        )
        if ensemble.dropped:
            lines.append(
                "Weight was redistributed off " + ", ".join(ensemble.dropped)
                + ", which carry a weight but no descriptor."
            )
        lines.append("")

    if any(
        s.selectivity_basis == "shared_limiting_step" for s in result.sites.values()
    ):
        lines.append(
            "Selectivity here is not from U_L(2e-) > U_L(4e-): both paths are "
            "limited by the same first step, " + orr.SHARED_FIRST_STEP + ", so "
            "their limiting potentials are equal by construction. It is from "
            "the overpotential against each path's own equilibrium potential, "
            "which differ by 1.23 - 0.70 = 0.53 V whenever that happens."
        )
        lines.append("")

    return lines + _stability_lines(stage.stability)


def _stability_lines(stability) -> list[str]:
    """Delta G_f in both solvation treatments, or nothing if it was not run."""
    if stability is None or not stability.sites:
        return []
    lines = [
        "### Stability",
        "",
        "Eq. 2 evaluated twice: from the vacuum energies, which is the "
        "published quantity and what the screen ran on, and from the "
        "implicit-solvent energies, which is the question an electrode asks.",
        "",
    ]
    lines += _table(
        ["site", "dG_f vacuum / eV", "dG_f implicit / eV", "difference / eV"],
        [
            [
                site_id,
                _f(entry.vacuum_ev),
                _f(entry.implicit_ev),
                _f(entry.difference_ev),
            ]
            for site_id, entry in stability.sites.items()
        ],
    )
    lines.append("")
    return lines


def to_markdown(result, *, figures: Sequence[Path] = ()) -> str:
    """Render the human-readable report.

    ``figures`` are linked relative to the report, which sits beside them.
    """
    inp = result.input
    screen = result.screen
    distribution = result.distribution
    lines: list[str] = []

    lines.append("# SACDIP inverted exploration -- " + inp.sample.name)
    lines.append("")
    lines.append(
        "Produced by sacdip " + result.version + " from `" + str(inp.source) + "`."
    )
    lines.append("")
    lines.append(
        "Method: Gleeson et al., *ChemSusChem* 2026, 19:e71026 "
        "(DOI 10.1002/cssc.71026). Equation, table and figure numbers below "
        "refer to that article."
    )
    lines.append("")

    # ---- headline -------------------------------------------------------
    lines.append("## Result")
    lines.append("")
    fractions = distribution.result.fractions
    envelope = (
        distribution.sensitivity.envelope
        if distribution.sensitivity is not None
        else {}
    )

    def _result_rows(
        shares: Mapping[str, float], spans: Mapping[str, tuple[float, float]]
    ) -> list[list[str]]:
        out = []
        for site, percent in shares.items():
            span = spans.get(site)
            out.append(
                [
                    site,
                    _f(percent, 1) + " %",
                    "--" if span is None else _f(span[0], 1) + "--" + _f(span[1], 1) + " %",
                ]
            )
        return out

    reference_labels = [
        peak.label for peak in distribution.result.peaks if peak.is_reference
    ]
    if reference_labels:
        lines.append(
            "### Including the metal-free peak (" + ", ".join(reference_labels)
            + ")"
        )
        lines.append("")
        lines.append(
            "Percent of the whole fitted " + inp.xps.fit_peak + " envelope, "
            "metal-free nitrogen included as a component of its own."
        )
        lines.append("")
        lines += _table(
            ["component", "abundance", "one-at-a-time range"],
            _result_rows(
                distribution.result.fractions_with_reference,
                distribution.sensitivity.envelope_with_reference
                if distribution.sensitivity is not None
                else {},
            ),
        )
        lines.append("")
        lines.append("### Metal sites only (metal-free peak removed)")
        lines.append("")
        lines.append(
            "The metal-free peak removed after the fit and the metal sites "
            "renormalised to 100 % (PDF section 3.1). This is the distribution "
            "used by steps [E] and [F]."
        )
        lines.append("")
    lines += _table(
        ["site", "abundance", "one-at-a-time range"],
        _result_rows(fractions, envelope),
    )
    lines.append("")
    lines.append(
        "Fit quality R^2 = " + _f(distribution.result.r_squared, 4)
        + " against the experimental " + inp.xps.fit_peak + " "
        + inp.xps.core_level + " peak (PDF Eq. 9, Figure 3)."
    )
    lines.append("")
    lines.append(
        "The range is the **one-at-a-time** envelope: the coherent "
        + _f(inp.xps.be_uncertainty_ev, 2) + " eV binding-energy shift and the "
        "+-10 % width variation, each applied alone. Two wider ranges are "
        "reported below and are not interchangeable with it."
    )
    lines.append("")

    # ---- assumptions ----------------------------------------------------
    lines.append("## Assumptions")
    lines.append("")
    lines += _assumption_lines(result.assumptions)
    lines.append("")

    # ---- [A] + [B] ------------------------------------------------------
    lines.append("## [A] Thermodynamic screen and [B] XANES sanity check")
    lines.append("")
    lines.append(
        "Screening criterion: Delta G_f <= 0 eV at "
        + _f(inp.sample.synthesis_temperature_c, 0) + " degC with n = "
        + _f(inp.sample.nh3_richness_n, 2) + " (PDF section 2.1.1, Table 3 "
        "caption). The R-factor (PDF Eq. 1) is reported beside it and never "
        "filters."
    )
    lines.append("")
    potentials = screen.potentials
    lines.append(
        "Chemical potentials (eV): mu_N = " + _f(potentials.mu_n_ev, 4)
        + ", mu_H = " + _f(potentials.mu_h_ev, 4)
        + ", mu_C = " + _f(potentials.mu_c_ev, 4)
        + ", mu_" + potentials.metal + " = " + _f(potentials.mu_metal_ev, 4) + "."
    )
    lines.append("")
    lines.append(
        "XANES energy shift: " + _f(screen.result.energy_shift_ev, 2) + " eV "
        + ("(calibrated on the most stable candidate)" if screen.result.shift_was_auto
           else "(taken from the input file)") + "."
    )
    lines.append("")
    rows = []
    for site in screen.result.sites:
        note = []
        base = screen.formation_energies[site.site_id].base_site
        if base is not None:
            note.append("dG_f of base " + base + " (screening.dgf_base_only)")
        if site.forced_by_user:
            note.append("forced by screening.sites.include")
        if site.excluded_by_user:
            note.append("removed by screening.sites.exclude")
        if site.r_factor_outlier:
            note.append("R-factor outlier among passing sites")
        rows.append(
            [
                site.site_id,
                _f(site.dg_f_ev, 3),
                "yes" if site.passes_thermodynamic else "no",
                "yes" if site.passes else "no",
                _f(site.r_factor, 6),
                "; ".join(note) or "",
            ]
        )
    lines += _table(
        ["site", "dG_f / eV", "dG_f <= 0", "in passing set", "R-factor", "note"],
        rows,
    )
    lines.append("")

    # ---- [C] ------------------------------------------------------------
    lines.append("## [C] Extrapolated binding energies")
    lines.append("")
    lines.append(
        "E_B^VBM = E(core hole) - E(valence hole) per cluster (PDF Eq. 4), "
        "extrapolated to N -> infinity through E(N) = E_XPS + m/sqrt(N) with N "
        "the number of atoms (PDF Eqs. 6-7, section 2.2)."
    )
    lines.append("")
    rows = []
    for be in result.extrapolation.binding_energies:
        rows.append(
            [
                be.site_id,
                be.env_label,
                be.env_type,
                _f(be.e_b_vbm_ev, 3),
                _f(be.slope_vbm_ev, 3),
                _f(be.r_squared_vbm, 4),
                ", ".join(str(n) for n in be.natoms),
            ]
        )
    lines += _table(
        [
            "site",
            "environment",
            "type",
            "E_B^VBM / eV",
            "slope / eV",
            "fit R^2",
            "cluster sizes (atoms)",
        ],
        rows,
    )
    lines.append("")

    # ---- [D] ------------------------------------------------------------
    lines.append("## [D] Distribution fit")
    lines.append("")
    amplitudes = distribution.result.amplitudes_percent
    rows = []
    for index, peak in enumerate(distribution.result.peaks):
        rows.append(
            [
                peak.label + (" (" + peak.env_label + ")" if peak.env_label else ""),
                _f(peak.e_b_ev, 3),
                _f(peak.position_ev, 2),
                _f(peak.delta_exp_ev, 2),
                _f(amplitudes[index], 1),
                "metal-free reference (removed for the metal-site distribution)"
                if peak.is_reference
                else "",
            ]
        )
    lines += _table(
        [
            "peak",
            "E_B^VBM / eV",
            "position / eV",
            "Delta_exp / eV",
            "amplitude / %",
            "note",
        ],
        rows,
    )
    lines.append("")
    if distribution.result.reported_peaks:
        lines.append(
            "Extrapolated but not fitted, because their env_type is not `"
            + inp.xps.fit_peak + "`:"
        )
        lines.append("")
        lines += _table(
            ["peak", "type", "E_B^VBM / eV", "Delta_exp / eV"],
            [
                [
                    peak.label + " (" + peak.env_label + ")",
                    peak.env_type,
                    _f(peak.e_b_ev, 3),
                    _f(peak.delta_exp_ev, 2),
                ]
                for peak in distribution.result.reported_peaks
            ],
        )
        lines.append("")

    if distribution.sensitivity is not None:
        sweep = distribution.sensitivity
        lines.append("### Sensitivity (PDF section 3.1, Table S3, Figure 3 shading)")
        lines.append("")
        lines.append(
            "Three ranges, and they are **not** the same number. The "
            "one-at-a-time envelope is what PDF section 3.1 quotes; the "
            "combined grid varies binding energy and width together and is "
            "wider; the independent corners move each peak separately and are "
            "wider still, which is how close this decomposition comes to being "
            "non-identifiable at this binding-energy accuracy."
        )
        lines.append("")
        labels = sorted(sweep.envelope)
        lines += _table(
            ["site", "one-at-a-time", "combined grid", "independent corners"],
            [
                [
                    label,
                    _f(sweep.envelope[label][0], 1) + "--" + _f(sweep.envelope[label][1], 1),
                    _f(sweep.combined_extremes[label][0], 1)
                    + "--"
                    + _f(sweep.combined_extremes[label][1], 1),
                    _f(sweep.independent_extremes[label][0], 1)
                    + "--"
                    + _f(sweep.independent_extremes[label][1], 1),
                ]
                for label in labels
            ],
        )
        lines.append("")

    # ---- [E] ------------------------------------------------------------
    lines.append("## [E] Boltzmann check")
    lines.append("")
    lines.append(
        "PDF Eq. 10 at the synthesis temperature, over the passing sites. It "
        "supports the spectroscopic distribution; it does not replace it."
    )
    lines.append("")
    boltzmann = result.boltzmann
    rows = []
    for site in boltzmann.populations:
        rows.append(
            [
                site,
                _f(100.0 * boltzmann.populations[site], 1),
                _f(100.0 * boltzmann.perturbed["+5%"].get(site, 0.0), 1),
                _f(100.0 * boltzmann.perturbed["-5%"].get(site, 0.0), 1),
                _f(fractions.get(site, 0.0), 1),
            ]
        )
    lines += _table(
        [
            "site",
            "P(i) / %",
            "mu_N +5 % / %",
            "mu_N -5 % / %",
            "XPS distribution / %",
        ],
        rows,
    )
    lines.append("")
    lines.append(
        "A 5 % change in mu_N moves the population far more than it moves the "
        "spectroscopic distribution. That is the point of showing it."
    )
    lines.append("")

    # ---- [F] ------------------------------------------------------------
    lines.append("## [F] ORR performance")
    lines.append("")
    incomplete = {
        site: states
        for site, states in result.performance.missing.items()
        if states
    }
    if incomplete:
        lines.append(
            "These identified sites are missing states the free-energy diagram "
            "needs, so what is reported for them below is partial:"
        )
        lines.append("")
        lines += _table(
            ["site", "adsorbate states missing from performance.db"],
            [[site, ", ".join(states)] for site, states in sorted(incomplete.items())],
        )
        lines.append("")
    if result.performance.missing_references:
        lines.append(
            "Missing from the `_ref` site, and needed once for every site: "
            + ", ".join(result.performance.missing_references)
            + ".  The computational hydrogen electrode references each "
            "intermediate to these, so no number of adsorbate calculations "
            "substitutes for them."
        )
        lines.append("")
    lines += _performance_lines(result.performance)

    # ---- figures --------------------------------------------------------
    if figures:
        lines.append("## Figures")
        lines.append("")
        for path in figures:
            lines.append("- [" + path.name + "](" + FIGURES_DIR + "/" + path.name + ")")
        lines.append("")

    # ---- disclosures and warnings ---------------------------------------
    lines.append("## Disclosures")
    lines.append("")
    for item in result.disclosures:
        lines.append("- " + item)
    lines.append("")

    if result.warnings:
        lines.append("## Warnings")
        lines.append("")
        for item in result.warnings:
            lines.append("- " + item)
        lines.append("")

    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------
def write(result, output_dir: str | Path, *, figures: bool = True) -> ReportPaths:
    """Write ``result.json``, ``report.md`` and (optionally) the figures.

    The directory is created if it does not exist.  Figures are drawn by
    :mod:`sacdip.plotting`, which is imported here and nowhere in the compute
    path, so a run with ``figures=False`` never imports matplotlib.
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    drawn: tuple[Path, ...] = ()
    if figures:
        from .. import plotting

        drawn = plotting.draw_all(result, directory / FIGURES_DIR)

    result_json = directory / RESULT_JSON
    result_json.write_text(
        json.dumps(to_dict(result), indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    report_md = directory / REPORT_MD
    report_md.write_text(to_markdown(result, figures=drawn), encoding="utf-8")

    return ReportPaths(
        directory=directory,
        result_json=result_json,
        report_md=report_md,
        figures=drawn,
    )


__all__ = [
    "FIGURES_DIR",
    "REPORT_MD",
    "RESULT_JSON",
    "ReportPaths",
    "to_dict",
    "to_markdown",
    "write",
]
