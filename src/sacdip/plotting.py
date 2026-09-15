"""Every figure ``sacdip`` draws.  Nothing here computes a result.

Work plan non-negotiable 3: compute and plot are separate, and a function that
does both is a defect.  So this module is given finished stage objects and only
*evaluates* things that are already determined -- a fitted Gaussian at the
positions and amplitudes the fit produced, a straight line at the slope and
intercept the extrapolation produced.  No fit, no screen and no distribution is
performed here, and no number appears in a figure that is not also in
``result.json``.

Four figures, one per stage that has something to show:

``screen.png``
    Delta G_f and the Eq. 1 R-factor for every candidate on one pair of axes --
    PDF Figure 1.  The Delta G_f = 0 line is the screen.
``xanes.png``
    The measured spectrum with the calculated spectrum of every passing site,
    shifted and min-max normalised exactly as Eq. 1 saw them.
``extrapolation.png``
    One panel per environment: E_B per cluster against N^(-1/2) with the fitted
    line and its intercept -- PDF Figure S10.
``distribution.png``
    The experimental peak, the fitted sum, each component, and the +-delta band
    each component sweeps under the input file's binding-energy uncertainty --
    PDF Figure 3.

LaTeX text rendering is never enabled -- mathtext only, and only for symbols
and exponents.  The Agg backend is selected explicitly so a run works with no
display, and the style is applied through a local ``rc_context`` so importing
this module never changes anybody else's matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .io.spectra import minmax_normalise
from .xps import distribution as distribution_module
from .xps import fit as fit_module
from .xps.lineshape import make_shape

#: Points per eV used when a smooth curve is drawn through a fitted model.
CURVE_POINTS: int = 800

#: Local style.  Applied through ``rc_context`` only -- never to the global
#: rcParams, which belong to whoever imported us.
STYLE: dict[str, object] = {
    "font.family": "sans-serif",
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
}


def _pyplot():
    """Import pyplot with the Agg backend selected.

    Deferred to call time so that ``import sacdip`` -- and any run with
    ``output.figures: false`` -- never imports matplotlib at all.
    """
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


def _component(x: np.ndarray, position: float, weight: float, shape) -> np.ndarray:
    """One fitted peak evaluated on ``x``.

    Evaluation, not fitting: ``position`` and ``weight`` come from the result.
    A :data:`~sacdip.xps.lineshape.Shape` is a function of the offset from the
    centre, which is why the centre is subtracted here rather than passed.
    """
    return float(weight) * shape(np.asarray(x, float) - float(position))


def _shape_of(result):
    """Rebuild the line shape a :class:`DistributionResult` was fitted with."""
    return make_shape(
        result.lineshape,
        result.sigma_ev,
        gamma_ev=result.gamma_ev or 0.0,
        total_fwhm_ev=result.fwhm_ev if result.lineshape == "voigt" else None,
    )


# --------------------------------------------------------------------------
# [A] + [B]
# --------------------------------------------------------------------------
def screen_figure(result, path: Path) -> Path:
    """PDF Figure 1: Delta G_f and the R-factor for every candidate.

    Delta G_f on the left axis with the screening line at zero, the R-factor on
    the right.  Sites are ordered by Delta G_f, which is the order the screening
    table is in.
    """
    plt = _pyplot()
    stage = result.screen
    sites = list(stage.result.sites)
    labels = [s.site_id for s in sites]
    dg_f = [s.dg_f_ev for s in sites]
    positions = np.arange(len(sites), dtype=float)
    passing = np.array([s.passes for s in sites], dtype=bool)

    with plt.rc_context(STYLE):
        figure, left = plt.subplots(figsize=(1.35 * max(len(sites), 4), 4.2))
        colours = ["#1b7837" if p else "#b2182b" for p in passing]
        left.bar(positions, dg_f, color=colours, width=0.6, label=None)
        left.axhline(0.0, color="black", linewidth=1.0)
        left.set_ylabel("$\\Delta G_f$ / eV")
        left.set_xticks(positions)
        left.set_xticklabels(labels, rotation=45, ha="right")
        left.set_title(
            "Thermodynamic screen and XANES sanity check "
            "($\\Delta G_f \\leq 0$ passes; R-factor never filters)"
        )

        right = left.twinx()
        right.grid(False)
        have_r = [
            (position, site.r_factor)
            for position, site in zip(positions, sites)
            if site.r_factor is not None
        ]
        if have_r:
            right.plot(
                [p for p, _ in have_r],
                [r for _, r in have_r],
                "o--",
                color="#2166ac",
                markersize=6,
                linewidth=1.0,
            )
        right.set_ylabel("R-factor (PDF Eq. 1)")
        right.spines["right"].set_visible(True)

        handles = [
            plt.Line2D([], [], color="#1b7837", marker="s", linestyle="", label="passes"),
            plt.Line2D([], [], color="#b2182b", marker="s", linestyle="", label="fails"),
            plt.Line2D([], [], color="#2166ac", marker="o", linestyle="--", label="R-factor"),
        ]
        left.legend(handles=handles, loc="upper left")
        figure.savefig(path)
        plt.close(figure)
    return path


def xanes_figure(result, path: Path) -> Path:
    """The experimental XANES with every passing site's calculated spectrum.

    Both are min-max normalised and the calculated energies carry the single
    shift the screen used, so this shows exactly the comparison Eq. 1 made.
    """
    plt = _pyplot()
    stage = result.screen
    shift = stage.result.energy_shift_ev

    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(figsize=(7.0, 4.2))
        axes.plot(
            stage.experimental.x,
            minmax_normalise(stage.experimental.y),
            color="black",
            linewidth=2.0,
            label="experiment",
        )
        for site in stage.result.passing:
            data = stage.calculated.get(site)
            if data is None:
                continue
            energy = np.asarray(data["energy_ev"], float) + shift
            mu = minmax_normalise(np.asarray(data["mu"], float))
            r = stage.r_factors.get(site)
            label = site if r is None else site + "  (R = " + format(r.r_factor, ".2e") + ")"
            axes.plot(energy, mu, linewidth=1.2, label=label)
        axes.set_xlim(*stage.experimental.x_range)
        axes.set_xlabel("energy relative to the edge / eV  (shift "
                        + format(shift, "+.2f") + " eV applied)")
        axes.set_ylabel("normalised $\\mu$")
        axes.set_title("XANES sanity check -- passing sites")
        axes.legend()
        figure.savefig(path)
        plt.close(figure)
    return path


# --------------------------------------------------------------------------
# [C]
# --------------------------------------------------------------------------
def extrapolation_figure(result, path: Path) -> Path:
    """PDF Figure S10: E_B per cluster against N^(-1/2), one panel each.

    The line drawn is the fitted one -- intercept from ``e_b_vbm_ev``, slope
    from ``slope_vbm_ev`` -- so a panel whose points miss the line is showing a
    real disagreement and not a redrawn fit.
    """
    plt = _pyplot()
    energies = list(result.extrapolation.binding_energies)
    columns = min(2, len(energies))
    rows = int(np.ceil(len(energies) / columns))

    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(4.6 * columns, 3.4 * rows),
            squeeze=False,
            layout="constrained",
        )
        for index, be in enumerate(energies):
            ax = axes[index // columns][index % columns]
            abscissa = np.asarray(be.natoms, float) ** -0.5
            ax.plot(abscissa, be.e_b_vbm_per_cluster, "o", color="#2166ac")
            grid = np.linspace(0.0, float(abscissa.max()) * 1.05, 50)
            ax.plot(
                grid,
                be.e_b_vbm_ev + be.slope_vbm_ev * grid,
                "-",
                color="#b2182b",
                linewidth=1.2,
            )
            ax.plot([0.0], [be.e_b_vbm_ev], "*", color="#b2182b", markersize=12)
            ax.set_title(
                be.site_id + " / " + be.env_label + " (" + be.env_type + ")",
                fontsize=10,
            )
            ax.set_xlabel("$N^{-1/2}$")
            ax.set_ylabel("$E_B^{VBM}$ / eV")
            ax.annotate(
                "intercept " + format(be.e_b_vbm_ev, ".3f") + " eV\n$R^2$ = "
                + format(be.r_squared_vbm, ".4f"),
                xy=(0.04, 0.05),
                xycoords="axes fraction",
                fontsize=9,
            )
        for empty in range(len(energies), rows * columns):
            axes[empty // columns][empty % columns].axis("off")
        figure.suptitle(
            "Cluster-size extrapolation (PDF Eqs. 6-7; N is the number of atoms)"
        )
        figure.savefig(path)
        plt.close(figure)
    return path


# --------------------------------------------------------------------------
# [D]
# --------------------------------------------------------------------------
def distribution_figure(result, path: Path) -> Path:
    """PDF Figure 3: the fit, its components, and the +-delta shading.

    The band around each component is the range it sweeps when its position
    moves by ``xps.be_uncertainty_ev`` -- the same uncertainty the sensitivity
    sweep applies, drawn so that the eye can see how far two components have to
    move before the decomposition changes.  It is a redrawing of the fitted
    component, not a refit.
    """
    plt = _pyplot()
    stage = result.distribution
    fitted = stage.result
    delta = float(result.input.xps.be_uncertainty_ev)
    shape = _shape_of(fitted)

    x = np.asarray(stage.x, float)
    grid = np.linspace(float(x.min()), float(x.max()), CURVE_POINTS)
    # The same area normalisation the fit applied, so experiment and model are
    # on one scale; it is the fit's own public helper, not a second recipe.
    measured = distribution_module.normalise_area(x, np.asarray(stage.y, float))
    model = fit_module.design_matrix(grid, fitted.fit.positions, shape) @ fitted.weights

    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(figsize=(7.4, 4.6))
        axes.plot(
            x,
            measured,
            "o",
            color="black",
            markersize=3,
            label="experiment (area-normalised)",
        )
        axes.plot(grid, model, "-", color="#b2182b", linewidth=2.0, label="fit")

        for index, peak in enumerate(fitted.peaks):
            weight = float(fitted.weights[index])
            centre = float(fitted.fit.positions[index])
            component = _component(grid, centre, weight, shape)
            low = _component(grid, centre - delta, weight, shape)
            high = _component(grid, centre + delta, weight, shape)
            style = "--" if peak.is_reference else "-"
            label = (
                peak.label
                + (" (" + peak.env_label + ")" if peak.env_label else "")
                + "  "
                + format(100.0 * weight, ".1f")
                + " %"
                + (" [removed after the fit]" if peak.is_reference else "")
            )
            line, = axes.plot(grid, component, style, linewidth=1.2, label=label)
            axes.fill_between(
                grid,
                np.minimum(low, high),
                np.maximum(low, high),
                color=line.get_color(),
                alpha=0.18,
                linewidth=0.0,
            )

        axes.invert_xaxis()
        axes.set_xlabel("binding energy / eV")
        axes.set_ylabel("intensity (area-normalised)")
        axes.set_title(
            "Distribution fit (PDF Eq. 9): $R^2$ = "
            + format(fitted.r_squared, ".4f")
            + ", $\\sigma$ = "
            + format(fitted.sigma_ev, ".2f")
            + " eV, shading $\\pm$"
            + format(delta, ".2f")
            + " eV"
        )
        axes.legend(fontsize=8, loc="upper left")
        figure.savefig(path)
        plt.close(figure)
    return path


# --------------------------------------------------------------------------
# All of them
# --------------------------------------------------------------------------
def draw_all(result, directory: str | Path) -> tuple[Path, ...]:
    """Draw every figure into ``directory`` and return the paths written.

    A figure that cannot be drawn from the data at hand is skipped with a
    warning rather than failing the run: the report and ``result.json`` carry
    the numbers, and losing a picture must not lose an analysis.
    """
    import warnings

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)

    jobs = (
        ("screen.png", screen_figure),
        ("xanes.png", xanes_figure),
        ("extrapolation.png", extrapolation_figure),
        ("distribution.png", distribution_figure),
    )
    written: list[Path] = []
    for name, draw in jobs:
        try:
            written.append(draw(result, target / name))
        except Exception as error:  # pragma: no cover - defensive
            warnings.warn(
                "could not draw " + name + ": " + str(error), RuntimeWarning
            )
    return tuple(written)


__all__ = [
    "CURVE_POINTS",
    "STYLE",
    "distribution_figure",
    "draw_all",
    "extrapolation_figure",
    "screen_figure",
    "xanes_figure",
]
