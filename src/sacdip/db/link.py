"""Resolve a candidate site across the three databases via its ``site_id``.

The cluster calculations that give the XPS binding energies and the periodic
calculations that give the XANES spectrum and the ORR energetics are different
models of the same active site.  They are joined on the ``site_id`` string and
on nothing else: geometries differ by construction, so matching by structure
would be wrong (work plan section 4).

:func:`resolve_candidates` performs that join once, up front, and returns a list
of :class:`Candidate` objects.  A candidate that is missing a piece is not
dropped silently: it carries the reason in :attr:`Candidate.warnings` and the
pipeline decides what it can still report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import query, schema
from .query import Row


@dataclass
class Environment:
    """One distinct core-excited environment of a site, across cluster sizes.

    Attributes
    ----------
    env_label:
        Label unique within the site, e.g. ``1_n_1s``.
    env_type:
        ``pyridinic`` / ``graphitic`` / ``pyrrolic``; selects the experimental
        reference peak.
    excited_element, core_level:
        What was excited, e.g. ``N`` and ``1s``.
    runs:
        ``{cluster_index: {run_type: Row}}``.
    """

    env_label: str
    env_type: str
    excited_element: str
    core_level: str
    runs: dict[int, dict[str, Row]] = field(default_factory=dict)

    @property
    def complete_sizes(self) -> list[int]:
        """Cluster indices that have the ``hole`` and ``valence_hole`` runs, sorted."""
        return sorted(
            idx
            for idx, by_type in self.runs.items()
            if set(schema.XPS_REQUIRED_RUN_TYPES).issubset(by_type)
        )

    def natoms(self, cluster_index: int) -> int:
        """Return the cluster size of ``cluster_index``.

        Raises
        ------
        KeyError
            If that cluster index has no rows.
        ValueError
            If the three run types of that cluster disagree on ``natoms``, which
            means they were not run on the same geometry.
        """
        sizes = {int(r.natoms) for r in self.runs[cluster_index].values()}
        if len(sizes) != 1:
            raise ValueError(
                self.env_label + " cluster " + str(cluster_index)
                + ": run types disagree on natoms " + repr(sorted(sizes))
            )
        return sizes.pop()


@dataclass
class Candidate:
    """A candidate active site joined across the three databases.

    Attributes
    ----------
    site_id:
        The canonical key, e.g. ``MN4C10+1N``.
    metal:
        Chemical symbol of the single-atom metal.
    environments:
        ``{env_label: Environment}`` from ``xps_clusters.db``.
    xanes:
        The ``xanes_periodic.db`` row, or ``None``.
    performance:
        ``{adsorbate: Row}`` from ``performance.db``, empty if none.
    solvation:
        The solvation treatment the performance rows were taken from, or
        ``None`` when the site has none.  Recorded because it is not always the
        globally preferred one: a site with no implicit-solvent calculation
        falls back to vacuum, and the report must say which was used.
    warnings:
        Human-readable reasons why part of the pipeline is unavailable.
    """

    site_id: str
    metal: str
    environments: dict[str, Environment] = field(default_factory=dict)
    xanes: Row | None = None
    performance: dict[str, Row] = field(default_factory=dict)
    solvation: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def has_xanes(self) -> bool:
        """``True`` if a periodic XANES spectrum is available for screening."""
        return self.xanes is not None

    def extrapolatable_environments(
        self, min_cluster_sizes: int = schema.MIN_CLUSTER_SIZES
    ) -> dict[str, Environment]:
        """Return the environments with enough complete cluster sizes to fit."""
        return {
            label: env
            for label, env in self.environments.items()
            if len(env.complete_sizes) >= min_cluster_sizes
        }

    def performance_ready(self, reaction: str) -> bool:
        """``True`` if the adsorbate states ``reaction`` requires are all present."""
        required = query.REACTION_REQUIRED.get(reaction, ())
        return all(a in self.performance for a in required)


@dataclass
class References:
    """The ``_ref`` rows of ``performance.db``, keyed by species name."""

    rows: dict[str, Row] = field(default_factory=dict)

    def __contains__(self, species: str) -> bool:
        """``True`` if a reference row exists for ``species``."""
        return species in self.rows

    def __getitem__(self, species: str) -> Row:
        """Return the reference row for ``species``.

        Raises
        ------
        query.DatabaseError
            With the list of available species, which is far more useful at the
            call site than a bare :class:`KeyError`.
        """
        try:
            return self.rows[species]
        except KeyError:
            raise query.DatabaseError(
                "performance.db has no reference row for " + repr(species)
                + "; available: " + (", ".join(sorted(self.rows)) or "none")
            ) from None

    def get(self, species: str, default: Row | None = None) -> Row | None:
        """Return the reference row for ``species``, or ``default``."""
        return self.rows.get(species, default)

    def missing(self, wanted: Sequence[str]) -> list[str]:
        """Return the entries of ``wanted`` that have no reference row."""
        return [s for s in wanted if s not in self.rows]


def resolve_candidates(
    xps_db: str | Path,
    xanes_db: str | Path,
    performance_db: str | Path | None = None,
    *,
    metal: str | None = None,
    core_level: str | None = None,
    reaction: str = "orr",
    solvation: str | None = None,
    only: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    candidate_filter: Mapping[str, Any] | None = None,
    min_cluster_sizes: int = schema.MIN_CLUSTER_SIZES,
) -> tuple[list[Candidate], References]:
    """Join the three databases on ``site_id`` and return the candidate sites.

    Parameters
    ----------
    xps_db, xanes_db, performance_db:
        Paths to the databases.  ``performance_db`` may be ``None`` while the
        ORR energetics are not yet available; every candidate is then warned
        about rather than dropped.
    metal, core_level:
        kvp filters applied to ``xps_clusters.db``.  ``core_level`` is the bare
        level, e.g. ``1s``; use :func:`query.split_core_level` on an input-file
        spec such as ``N1s`` first.
    reaction:
        Which adsorbate states the performance stage will need.
    solvation:
        Restrict performance rows to one treatment; ``None`` takes whatever the
        database holds and leaves the choice to :func:`query.preferred_solvation`.
    only, exclude:
        Optional ``site_id`` row filters: which candidates to read at all.  Not
        the input file's ``screening.sites``, whose ``include`` is an additive
        override on the *passing* set handled by
        :func:`sacdip.xanes.screen.screen` as ``force_pass``.
    candidate_filter:
        Further kvp filters from ``databases.candidate_filter``.
    min_cluster_sizes:
        Rule 4.4.3 threshold below which an environment cannot be extrapolated.

    Returns
    -------
    tuple
        ``(candidates, references)`` where ``candidates`` is sorted by
        ``site_id`` and ``references`` holds the ``_ref`` rows.
    """
    extra = dict(candidate_filter or {})
    grouped = query.select_xps_candidates(
        xps_db,
        metal=metal,
        core_level=core_level,
        only=only,
        exclude=exclude,
        **extra,
    )
    xanes_by_site = query.select_xanes(xanes_db, metal=metal)

    by_solvation: dict[str, dict[str, dict[str, Row]]] = {}
    preferred: str | None = None
    references = References()
    if performance_db is not None:
        by_solvation = query.select_performance_by_solvation(
            performance_db, with_atoms=True
        )
        preferred = query.preferred_solvation(performance_db, solvation)
        reference_rows = by_solvation.pop(schema.REFERENCE_SITE_ID, {})
        # Reference species are stored under whichever treatment they were run
        # in; flatten them, preferring the treatment chosen for the sites.
        flat: dict[str, Row] = {}
        for treatment in sorted(reference_rows, key=lambda s: s != preferred):
            for species, row in reference_rows[treatment].items():
                flat.setdefault(species, row)
        references = References(rows=flat)

    candidates: list[Candidate] = []
    for site_id, envs in grouped.items():
        candidate = _build_candidate(site_id, envs)
        candidate.xanes = xanes_by_site.get(site_id)
        if performance_db is not None:
            _attach_performance(
                candidate, by_solvation.get(site_id, {}), preferred, solvation
            )
        _warn(candidate, reaction, performance_db, min_cluster_sizes)
        candidates.append(candidate)

    return candidates, references


def _attach_performance(
    candidate: Candidate,
    by_solvation: Mapping[str, Mapping[str, Row]],
    preferred: str | None,
    requested: str | None,
) -> None:
    """Attach the performance rows of one site under a single solvation treatment.

    The preferred treatment (``implicit`` unless the input asks otherwise) is
    used where the site has it.  A site that was never run solvated falls back
    to what it does have -- but never silently: the fallback is recorded as a
    warning, because comparing a solvated free energy with a vacuum one across
    sites is exactly the kind of mixing the report must surface.

    When the input file *requested* a specific treatment, no fallback happens:
    the site is left without performance data rather than answered with a
    treatment the user did not ask for.
    """
    if not by_solvation:
        return
    if preferred is not None and preferred in by_solvation:
        candidate.solvation = preferred
        candidate.performance = dict(by_solvation[preferred])
        return
    if requested is not None:
        candidate.warnings.append(
            "no performance rows with the requested solvation "
            + repr(requested) + "; available for this site: "
            + ", ".join(sorted(by_solvation))
            + ". The site is left without performance data rather than answered "
            "with a treatment that was not asked for."
        )
        return
    fallback = sorted(by_solvation)[0]
    candidate.solvation = fallback
    candidate.performance = dict(by_solvation[fallback])
    candidate.warnings.append(
        "no " + str(preferred) + " performance rows; falling back to "
        + repr(fallback) + ". Its free energies are therefore not directly "
        "comparable with sites reported under " + repr(preferred) + "."
    )


def _build_candidate(site_id: str, envs: Mapping[str, list[Row]]) -> Candidate:
    """Assemble one :class:`Candidate` from its grouped ``xps_clusters`` rows."""
    metals = {str(r["metal"]) for rows in envs.values() for r in rows}
    if len(metals) != 1:
        raise query.DatabaseError(
            "site_id " + repr(site_id) + " carries more than one metal "
            + repr(sorted(metals)) + " in xps_clusters.db"
        )
    candidate = Candidate(site_id=site_id, metal=metals.pop())

    for label, rows in envs.items():
        types = {str(r["env_type"]) for r in rows}
        if len(types) != 1:
            raise query.DatabaseError(
                site_id + " " + label + ": rows disagree on env_type "
                + repr(sorted(types))
            )
        elements = {str(r["excited_element"]) for r in rows}
        levels = {str(r["core_level"]) for r in rows}
        env = Environment(
            env_label=label,
            env_type=types.pop(),
            excited_element=sorted(elements)[0],
            core_level=sorted(levels)[0],
        )
        for row in rows:
            by_type = env.runs.setdefault(int(row["cluster_index"]), {})
            run_type = str(row["run_type"])
            if run_type in by_type:
                raise query.DatabaseError(
                    site_id + " " + label + " cluster " + str(row["cluster_index"])
                    + ": duplicate " + run_type + " rows (ids "
                    + str(by_type[run_type].id) + " and " + str(row.id) + ")"
                )
            by_type[run_type] = row
        candidate.environments[label] = env
    return candidate


def _warn(
    candidate: Candidate,
    reaction: str,
    performance_db: str | Path | None,
    min_cluster_sizes: int,
) -> None:
    """Record on ``candidate`` every reason a later stage will be degraded."""
    for label, env in candidate.environments.items():
        errored = sorted(
            {
                (index, run_type)
                for index, by_type in env.runs.items()
                for run_type, row in by_type.items()
                if row.get("has_error")
            }
        )
        if errored:
            candidate.warnings.append(
                "environment " + label + " uses ADF output(s) that contained an "
                "ERROR line: " + ", ".join(
                    "cluster " + str(i) + " " + r for i, r in errored
                ) + ". The energies were kept (work plan section 5.1) but they "
                "are not trustworthy; check them before relying on this "
                "environment's extrapolated binding energy."
            )
        complete = env.complete_sizes
        if len(complete) < min_cluster_sizes:
            have = sorted(env.runs)
            missing = {
                idx: sorted(set(schema.XPS_REQUIRED_RUN_TYPES) - set(env.runs[idx]))
                for idx in have
                if not set(schema.XPS_REQUIRED_RUN_TYPES).issubset(env.runs[idx])
            }
            candidate.warnings.append(
                "environment " + label + " has complete run-type triplets for "
                + str(len(complete)) + " cluster size(s), below the minimum of "
                + str(min_cluster_sizes) + "; its binding energy cannot be "
                "extrapolated. Incomplete sizes: " + repr(missing)
            )

    if not candidate.has_xanes:
        candidate.warnings.append(
            "no row in xanes_periodic.db; the site cannot be screened against the "
            "experimental spectrum (work plan rule 4.4.1)"
        )

    if performance_db is None:
        candidate.warnings.append(
            "no performance database supplied; the site can be identified but its "
            + reaction.upper() + " performance will not be reported"
        )
        return
    missing = query.missing_adsorbates(candidate.performance, reaction)
    required = [a for a in missing if a in query.REACTION_REQUIRED.get(reaction, ())]
    if required:
        candidate.warnings.append(
            "no performance data (" + ", ".join(required) + " missing from "
            "performance.db); the site can be identified but its "
            + reaction.upper() + " performance will not be reported "
            "(work plan rule 4.4.2)"
        )
    elif missing:
        candidate.warnings.append(
            "performance rows " + ", ".join(missing) + " are missing; the "
            + reaction.upper() + " analysis will fall back to the reduced set"
        )


def check_databases(
    xps_db: str | Path,
    xanes_db: str | Path,
    performance_db: str | Path,
    *,
    min_cluster_sizes: int = schema.MIN_CLUSTER_SIZES,
) -> schema.IntegrityReport:
    """Run the section 4.4 integrity rules over three databases on disk.

    This is what ``sacdip db check`` and ``build_dbs.py check`` both call, so
    that the build-time tool and the runtime cannot drift apart.
    """
    xps_rows = [
        dict(r.kvp, len_atoms=r.natoms)
        for r in query.iter_rows(xps_db, with_data=False)
    ]
    xanes_rows = [r.kvp for r in query.iter_rows(xanes_db, with_data=False)]
    perf_rows = [r.kvp for r in query.iter_rows(performance_db, with_data=False)]
    return schema.check_integrity(
        xps_rows, xanes_rows, perf_rows, min_cluster_sizes=min_cluster_sizes
    )


__all__ = [
    "Candidate",
    "Environment",
    "References",
    "check_databases",
    "resolve_candidates",
]
