"""The screen: Delta G_f <= 0, with the R-factor reported beside it.

This module is steps [A] and [B] of the pipeline joined into the table that PDF
Fig. 1 plots and Table 3 lists: every candidate with its formation free energy
and its XANES R-factor, and a pass list.

**The screening criterion is Delta G_f <= 0 and nothing else** (PDF section
2.1.1, Table 3 caption).  The R-factor is "a complementary sanity check on the
thermodynamic analysis": it is computed for every candidate, reported next to
Delta G_f, and it never removes a site.

The only other thing that can change the passing set is the explicit user
override from the input file, and it is *additive*, not restrictive:

``screening.sites.include``
    Force these sites into the passing set even though their Delta G_f is above
    zero.  Work plan section 6.2 fixes the meaning: naming *one* extra site
    must give a **three**-site distribution, in which the two sites that pass
    on their own are still present.  Reading the key as "consider only these"
    would give a one-site distribution and silently discard the published
    result, so :func:`screen` names the argument ``force_pass``.
``screening.sites.exclude``
    Drop these sites from the passing set even though they pass.

Both are recorded per site and warned about, so a report can never present a
forced site as a thermodynamic result.

The one thing the R-factor does is raise a *warning*: if a site that passes the
thermodynamic screen has an R-factor more than ``warn_ratio`` times the best
R-factor among the passing sites, that is worth a human look, because a site
that is thermodynamically fine but spectroscopically poor is either a bad
structure or a bad spectrum.  The warning is recorded and reported.  It does not
filter.

A note the report must carry (docs/open_questions.md item B): the R-factors this
package computes are recomputed from the raw FDMNES output and differ from PDF
Table 3 by -7 % to -20 % on seven of the nine Pd sites, and the top two are
transposed relative to Table 3.  Ronan's ruling of 2026-09-14 is that
reproducing the baseline notebook is the acceptance criterion.  Nothing
published moves either way, because the R-factor never filters.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from ..errors import SacdipError
from ..thermo.formation import FormationEnergy
from .rfactor import AUTO_SHIFT, RFactorResult, auto_energy_shift

#: Default for ``xanes.rfactor_warn_ratio`` (work plan section 6.1).
DEFAULT_WARN_RATIO: float = 2.0


class ScreenError(SacdipError, ValueError):
    """The screen cannot be formed from the inputs as given."""


@dataclass(frozen=True)
class ScreenedSite:
    """One candidate's row of the PDF Fig. 1 / Table 3 table.

    Attributes
    ----------
    site_id:
        The canonical site key.
    dg_f_ev:
        Formation free energy, eV.
    passes:
        Whether this site is in the final passing set, i.e. whether it is
        carried into the XPS distribution.  Equal to ``passes_thermodynamic``
        unless the user override moved it.
    passes_thermodynamic:
        Whether ``dg_f_ev <= 0``, the published criterion on its own.  Kept
        separate so the report can always say what the thermodynamics said,
        whatever the override did.
    r_factor:
        Eq. 1 agreement with the experimental XANES, or ``None`` when the site
        has no spectrum in ``xanes_periodic.db``.
    r_factor_outlier:
        True when this site passes the screen but its R-factor exceeds
        ``warn_ratio`` times the best among the passing sites.  Reported, never
        acted on.
    forced_by_user:
        True when ``screening.sites.include`` put this site into the passing set
        despite ``dg_f_ev > 0``.  A report must never present such a site as a
        thermodynamic result.
    excluded_by_user:
        True when ``screening.sites.exclude`` removed this site despite it
        passing.  Distinguished from a thermodynamic failure so the report can
        say which it was.
    """

    site_id: str
    dg_f_ev: float
    passes: bool
    passes_thermodynamic: bool
    r_factor: float | None = None
    r_factor_outlier: bool = False
    forced_by_user: bool = False
    excluded_by_user: bool = False


@dataclass(frozen=True)
class ScreenResult:
    """The whole screening table, plus what it stood on.

    Attributes
    ----------
    sites:
        Every candidate considered, ordered by increasing ``dg_f_ev``.
    passing:
        The ``site_id`` values that passed, in the same order.  This is the set
        the XPS distribution of Phase 4 is built from.
    energy_shift_ev:
        The single XANES energy shift used for every candidate.
    shift_was_auto:
        Whether that shift was calibrated rather than taken from the input file.
    warnings:
        Human-readable notes for the report.  R-factor outliers land here.
    """

    sites: tuple[ScreenedSite, ...]
    passing: tuple[str, ...]
    energy_shift_ev: float
    shift_was_auto: bool
    warnings: tuple[str, ...]

    def __getitem__(self, site_id: str) -> ScreenedSite:
        for site in self.sites:
            if site.site_id == site_id:
                return site
        raise KeyError(site_id)


def most_stable_site(
    formation_energies: Mapping[str, FormationEnergy]
) -> str:
    """Return the ``site_id`` with the lowest formation free energy.

    This is the structure the energy-shift calibration is anchored to: the
    baseline chose its shift so that the most stable structure aligned best,
    on the argument that the most stable structure is the one most likely to
    actually be present.

    Raises
    ------
    ScreenError
        If there are no formation energies to choose from.
    """
    if not formation_energies:
        raise ScreenError("no formation energies, so no most stable site")
    return min(
        formation_energies, key=lambda s: formation_energies[s].dg_f_ev
    )


def resolve_energy_shift(
    requested: float | str,
    experimental,
    spectra: Mapping[str, object],
    formation_energies: Mapping[str, FormationEnergy],
    **kwargs: object,
) -> tuple[float, bool]:
    """Return ``(shift_ev, was_auto)`` for ``xanes.energy_shift_ev``.

    A number is used as given.  The string ``auto`` calibrates the shift on the
    *most stable* candidate -- never on each candidate separately, which would
    make the R-factors incomparable -- and the calibrated value goes into the
    report.

    Raises
    ------
    ScreenError
        If ``requested`` is neither a number nor ``auto``, or the most stable
        site has no spectrum to calibrate on.
    """
    if not isinstance(requested, str):
        return float(requested), False
    if requested.strip().lower() != AUTO_SHIFT:
        raise ScreenError(
            "xanes.energy_shift_ev must be a number in eV or "
            + repr(AUTO_SHIFT) + "; got " + repr(requested)
        )

    anchor = most_stable_site(formation_energies)
    if anchor not in spectra:
        raise ScreenError(
            "energy_shift_ev: 'auto' calibrates on the most stable site ("
            + anchor + "), which has no spectrum in xanes_periodic.db. "
            "Give a number instead, or add the spectrum."
        )
    return (
        auto_energy_shift(experimental, spectra[anchor], **kwargs),  # type: ignore[arg-type]
        True,
    )


def screen(
    formation_energies: Mapping[str, FormationEnergy],
    r_factor_results: Mapping[str, RFactorResult] | None = None,
    *,
    energy_shift_ev: float,
    shift_was_auto: bool = False,
    warn_ratio: float = DEFAULT_WARN_RATIO,
    force_pass: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
) -> ScreenResult:
    """Apply the screen and assemble the report table.

    Parameters
    ----------
    formation_energies:
        From :func:`sacdip.thermo.formation.formation_energies`.  Every site in
        it appears in the result, whatever the override does.
    r_factor_results:
        From :func:`sacdip.xanes.rfactor.r_factors`.  May be ``None`` or
        partial; a site without one is reported with ``r_factor=None`` and is
        screened on its formation energy exactly as any other.  A missing
        spectrum must never silently drop a site.
    energy_shift_ev, shift_was_auto:
        From :func:`resolve_energy_shift`, recorded for the report.
    warn_ratio:
        From ``xanes.rfactor_warn_ratio``.  A passing site whose R-factor
        exceeds this multiple of the best passing R-factor is flagged.
    force_pass:
        ``screening.sites.include``.  Sites forced into the passing set despite
        ``dg_f_ev > 0``.  **Additive**: naming one site does not restrict the
        result to that site (work plan section 6.2).
    exclude:
        ``screening.sites.exclude``.  Sites dropped from the passing set despite
        passing.  Applied after ``force_pass``, so a site named in both is
        excluded.

    Raises
    ------
    ScreenError
        If ``warn_ratio`` is not above zero, if the override names a site that
        is not a candidate, or if it leaves nothing passing.
    """
    if not formation_energies:
        raise ScreenError("no candidates to screen")
    if not warn_ratio > 0.0:
        raise ScreenError(
            "xanes.rfactor_warn_ratio must be positive; got "
            + format(warn_ratio, ".3f")
        )

    known = set(formation_energies)
    forced = set(force_pass) if force_pass else set()
    dropped = set(exclude) if exclude else set()
    for name, given in (("include", forced), ("exclude", dropped)):
        unknown = sorted(given - known)
        if unknown:
            raise ScreenError(
                "screening.sites." + name + " names "
                + ", ".join(unknown) + ", which "
                + ("is not a candidate" if len(unknown) == 1 else "are not candidates")
                + "; candidates are " + ", ".join(sorted(known))
            )

    results = dict(r_factor_results or {})
    warnings_out: list[str] = []

    thermodynamic = {
        site: energy.passes_screen for site, energy in formation_energies.items()
    }
    # Force first, drop second: a site named in both ends up excluded.
    final = {
        site: (passed or site in forced) and site not in dropped
        for site, passed in thermodynamic.items()
    }

    really_forced = sorted(s for s in forced if not thermodynamic[s] and final[s])
    really_dropped = sorted(s for s in dropped if thermodynamic[s])
    inert = sorted((forced | dropped) - set(really_forced) - set(really_dropped))

    if really_forced:
        warnings_out.append(
            "screening.sites.include forced "
            + ", ".join(
                s + " (dG_f = "
                + format(formation_energies[s].dg_f_ev, ".3f") + " eV)"
                for s in really_forced
            )
            + " into the passing set despite failing dG_f <= 0. This is a user "
            "choice, not a thermodynamic result, and the report must say so."
        )
    if really_dropped:
        warnings_out.append(
            "screening.sites.exclude removed "
            + ", ".join(really_dropped)
            + " from the passing set despite passing dG_f <= 0; this is a user "
            "choice, not a result"
        )
    if inert:
        warnings_out.append(
            "screening.sites named " + ", ".join(inert)
            + ", which changed nothing: include only adds a site that fails the "
            "screen, and exclude only removes one that passes"
        )

    passing = [s for s, ok in final.items() if ok]
    if not passing:
        raise ScreenError(
            "nothing passes the screen after screening.sites; include="
            + repr(sorted(forced)) + " exclude=" + repr(sorted(dropped))
        )

    # The outlier flag compares passing sites with each other only: a rejected
    # site's R-factor says nothing about the quality of the identified set.
    outliers: set[str] = set()
    passing_with_r = [s for s in passing if s in results]
    if len(passing_with_r) > 1:
        best = min(results[s].r_factor for s in passing_with_r)
        # A best of exactly zero makes the ratio meaningless (everything is
        # infinitely worse than a perfect match), so no site is flagged.  Only
        # a synthetic or degenerate spectrum reaches that.
        if best > 0.0:
            for site in passing_with_r:
                if results[site].r_factor > warn_ratio * best:
                    outliers.add(site)
                    warnings_out.append(
                        "site " + site + " passes the screen (dG_f = "
                        + format(formation_energies[site].dg_f_ev, ".3f")
                        + " eV) but its XANES R-factor, "
                        + format(results[site].r_factor, ".6f")
                        + ", is more than " + format(warn_ratio, ".3g")
                        + " times the best among the passing sites ("
                        + format(best, ".6f") + "). Reported only: the "
                        "R-factor never removes a site (PDF section 2.1.1)."
                    )

    missing_spectra = sorted(s for s in formation_energies if s not in results)
    if missing_spectra:
        warnings_out.append(
            "no XANES spectrum for " + ", ".join(missing_spectra)
            + "; screened on formation energy alone and reported without an "
            "R-factor"
        )

    rows = tuple(
        ScreenedSite(
            site_id=site,
            dg_f_ev=energy.dg_f_ev,
            passes=final[site],
            passes_thermodynamic=thermodynamic[site],
            r_factor=results[site].r_factor if site in results else None,
            r_factor_outlier=site in outliers,
            forced_by_user=site in really_forced,
            excluded_by_user=site in really_dropped,
        )
        for site, energy in sorted(
            formation_energies.items(), key=lambda kv: kv[1].dg_f_ev
        )
    )

    return ScreenResult(
        sites=rows,
        passing=tuple(
            sorted(passing, key=lambda s: formation_energies[s].dg_f_ev)
        ),
        energy_shift_ev=float(energy_shift_ev),
        shift_was_auto=bool(shift_was_auto),
        warnings=tuple(warnings_out),
    )


__all__ = [
    "DEFAULT_WARN_RATIO",
    "ScreenError",
    "ScreenResult",
    "ScreenedSite",
    "most_stable_site",
    "resolve_energy_shift",
    "screen",
]
