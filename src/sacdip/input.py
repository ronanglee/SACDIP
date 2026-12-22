"""The input file: schema, validation and the :class:`SacdipInput` dataclass.

Work plan section 6.1.  ``input.yaml`` is the only thing a user writes, so it
carries every sample-specific number in the run: the two temperatures, the
NH3 richness, the experimental reference peaks, the line shape, the solver and
the three databases.  Nothing here has a scientific default -- a key that is
missing and matters is an error, never a silently assumed value.

Three rules the rest of the package depends on:

**Every path is relative to the input file**, not to the working directory.
``sacdip run examples/pdnc/input.yaml`` therefore works from anywhere, and an
input file plus its directory is a self-contained, movable unit.  An absolute
path is left alone.

**Unknown keys are refused.**  The two temperatures are mission-critical and
have no defaults, so a typo in ``synthesis_temperature_c`` must not read as
"absent"; the only way to be sure of that is to refuse keys the schema does not
know.  The error names the keys that are accepted at that level.

**Loading is separate from validating.**  :func:`load` reads the YAML and
builds the dataclasses, checking only what can be checked from the file itself.
:func:`validate` then opens the spectra and the databases and checks the input
against them -- that the core level exists, that every candidate's ``env_type``
has a reference peak, that an overridden site is a real site.  ``sacdip
validate`` runs both; ``sacdip run`` runs both and then the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .db import query, schema
from .errors import SacdipError
from .io.spectra import SpectrumError, read_spectrum
from .xps.lineshape import sigma_from_fwhm

#: The only ``sacdip_version`` this release understands.
SCHEMA_VERSION: int = 1

#: The only reaction implemented (work plan section 1.3).
REACTIONS: tuple[str, ...] = ("orr",)

#: The only screening criterion implemented: PDF section 2.1.1, Table 3 caption.
CRITERIA: tuple[str, ...] = ("dgf_le_zero",)

#: ``xps.background``: the spectrum arrives corrected, or is corrected here.
BACKGROUNDS: tuple[str, ...] = ("shirley_applied", "raw")

#: ``xps.lineshape`` (work plan section 1.3: Gaussian is the published one).
LINESHAPES: tuple[str, ...] = ("gaussian", "voigt")

#: ``xps.solver``: the deterministic active-set default, or multi-start SLSQP.
SOLVERS: tuple[str, ...] = ("exact", "slsqp")

#: ``performance.solvation``: the treatments ``performance.db`` distinguishes.
SOLVATIONS: tuple[str, ...] = ("implicit", "vacuum")

#: ``xanes.normalisation``: PDF Eq. 1 min-max normalises both spectra.
NORMALISATIONS: tuple[str, ...] = ("minmax",)

#: The sentinel that asks for the XANES shift to be calibrated rather than given.
AUTO: str = "auto"

#: The sentinel that asks for ``sigma`` to be derived from ``xps.fwhm_ev``.
FROM_FWHM: str = "from_fwhm"


class InputError(SacdipError, ValueError):
    """The input file cannot be read as a valid ``sacdip`` input."""


# --------------------------------------------------------------------------
# The dataclasses
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Sample:
    """The ``sample`` block: what was made, how, and where it is being used.

    Attributes
    ----------
    name:
        A label for the report.  Never used in a calculation.
    metal:
        Chemical symbol of the single-atom metal, e.g. ``Pd``.  Filters all
        three databases.
    reaction:
        Which reaction the performance stage will report.  Only ``orr`` in v1.
    synthesis_temperature_c:
        The synthesis temperature.  Enters PDF Eq. 3 (mu_N), the gas free
        energies G(T) behind mu_N and mu_H, and Eq. 10 (Boltzmann).  **Never**
        a performance temperature.
    experiment_temperature_c:
        The temperature of the electrochemical experiment.  Every Phase 6 free
        energy is evaluated here.  Required in v1 even though Phase 6 is not
        built: a result that does not state it cannot be re-used later, and the
        work plan makes both temperatures mission-critical.
    nh3_richness_n:
        The adjustable ``n`` of PDF Eq. 3.  ``n > 2`` is NH3-rich synthesis.
        d(Delta G_f)/dn is about -0.95 eV per unit of n, so this is a sensitive
        input and the report always states what it was.
    """

    name: str
    metal: str
    reaction: str
    synthesis_temperature_c: float
    experiment_temperature_c: float
    nh3_richness_n: float

    @property
    def synthesis_temperature_k(self) -> float:
        """``synthesis_temperature_c`` in Kelvin."""
        from .constants import CELSIUS_TO_KELVIN

        return float(self.synthesis_temperature_c) + CELSIUS_TO_KELVIN

    @property
    def experiment_temperature_k(self) -> float:
        """``experiment_temperature_c`` in Kelvin."""
        from .constants import CELSIUS_TO_KELVIN

        return float(self.experiment_temperature_c) + CELSIUS_TO_KELVIN


@dataclass(frozen=True)
class XpsInput:
    """The ``xps`` block: the measured peak and how the candidates are fitted to it.

    Attributes
    ----------
    file:
        Two-column experimental spectrum, resolved against the input file.
    core_level:
        e.g. ``N1s``.  Split into ``excited_element`` and ``level`` for the db
        query; ``N 1s`` is the identification core level for M-N-C (work plan
        section 1.3).
    background:
        ``shirley_applied`` when the file is already corrected (the Pd example),
        ``raw`` to subtract an iterative Shirley background in-package.
    reference_peaks:
        ``env_type -> experimental binding energy in eV``.  Every ``env_type``
        among the candidates needs one, because PDF Table 4's ``Delta_exp`` is
        undefined without it.
    fit_peak:
        Which of those experimental peaks the candidate peaks are fitted into.
    metal_free_reference:
        ``(label, binding energy)`` of the metal-free peak that is fitted and
        then removed (PDF section 3.1: metal-free N-doped pyridinic sites are
        inactive in acidic media).  ``None`` omits it, which changes the answer
        materially; the report says which was done.
    sigma_ev:
        The Gaussian width of PDF Eq. 9, already resolved to a sigma.
    fwhm_ev:
        The FWHM ``sigma_ev`` was derived from, when ``sigma_ev: from_fwhm`` was
        used; ``None`` when sigma was given directly.  Recorded only so the
        report can say which was written.
    lineshape, gamma_ev:
        ``gaussian`` (published) or ``voigt``.  ``gamma_ev`` pins the Lorentzian
        half-width of a Voigt fit; left out, the Voigt branch scans it at fixed
        total FWHM, which is the PDF Figure S11 construction.
    solver:
        ``exact`` (deterministic active set, the default) or ``slsqp``.
    be_uncertainty_ev:
        The +-delta of the sensitivity sweep, in eV.
    round_positions_to_ev:
        Grid the peak positions are snapped to, by rounding ``Delta_exp`` and
        rebuilding the absolute energy.  ``None`` keeps the raw intercepts; 0.1
        reproduces the paper.
    """

    file: Path
    core_level: str
    background: str
    reference_peaks: Mapping[str, float]
    fit_peak: str
    metal_free_reference: tuple[str, float] | None
    sigma_ev: float
    fwhm_ev: float | None
    lineshape: str
    gamma_ev: float | None
    solver: str
    be_uncertainty_ev: float
    round_positions_to_ev: float | None

    @property
    def excited_element(self) -> str:
        """``N`` from ``N1s``; empty when only a level was given."""
        return query.split_core_level(self.core_level)[0]

    @property
    def level(self) -> str:
        """``1s`` from ``N1s``."""
        return query.split_core_level(self.core_level)[1]


@dataclass(frozen=True)
class XanesInput:
    """The ``xanes`` block: the measured spectrum and the Eq. 1 comparison.

    Attributes
    ----------
    file:
        Two-column experimental spectrum (energy relative to the edge, mu).
    edge:
        e.g. ``Pd-K``.  Split into absorber element and edge letter to filter
        ``xanes_periodic.db``.
    energy_shift_ev:
        A number in eV, or ``auto`` to calibrate the shift on the most stable
        candidate.  One shift is used for every candidate: calibrating each
        separately would let every structure buy its own agreement.
    normalisation:
        ``minmax`` -- PDF Eq. 1 min-max normalises both spectra.
    rfactor_warn_ratio:
        A passing site whose R-factor exceeds this multiple of the best passing
        R-factor is flagged in the report.  It never filters.
    """

    file: Path
    edge: str
    energy_shift_ev: float | str
    normalisation: str
    rfactor_warn_ratio: float

    @property
    def absorber_element(self) -> str:
        """``Pd`` from ``Pd-K``."""
        return self.edge.split("-", 1)[0].strip()

    @property
    def edge_letter(self) -> str:
        """``K`` from ``Pd-K``; empty when the edge carries no letter."""
        parts = self.edge.split("-", 1)
        return parts[1].strip() if len(parts) == 2 else ""


@dataclass(frozen=True)
class ScreeningInput:
    """The ``screening`` block: the criterion and the two user overrides.

    Attributes
    ----------
    criterion:
        ``dgf_le_zero``, the only one in v1 (PDF section 2.1.1).
    include:
        **Additive.**  Sites forced into the passing set although their
        ``Delta G_f > 0``.  It does not mean "consider only these"; that reading
        would turn the published three-site sensitivity case into a one-site
        run (work plan section 6.1).
    exclude:
        Sites dropped from the passing set although they pass.  Applied after
        ``include``, so a site named in both is excluded.
    dgf_base_only:
        ``screening.dgf_base_only``, default false.  When true, Delta G_f is
        computed on the bare structures only, and each adsorbate-bearing site
        (``X_O2``) takes the Delta G_f -- and so the verdict -- of its base
        (``X``).  Forcing ``X`` through ``include`` forces its variants
        too.  See :func:`sacdip.thermo.formation.formation_energies_from_bases`.
    variants:
        ``screening.variants``, default ``None``.  ``None`` keeps every
        adsorbate-bearing site (``X_O2``, ``X_O2_bridge``, ...) and, under
        ``dgf_base_only``, lets each take its base's Delta G_f.  A list keeps
        only the adsorbate sites it names: every other one is removed from the
        candidates before step [A], so it gets no R-factor, screen row, peak or
        performance.  ``[]`` analyses the bare sites alone.  A non-empty list
        needs ``dgf_base_only``, the only way a variant gets a Delta G_f.
    """

    criterion: str
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    dgf_base_only: bool = False
    variants: tuple[str, ...] | None = None


@dataclass(frozen=True)
class DatabasesInput:
    """The ``databases`` block: where the three ASE databases are.

    ``candidate_filter`` is an optional extra set of key-value-pair filters
    applied to the candidate query, for a database holding more than one study.
    """

    xps_clusters: Path
    xanes_periodic: Path
    performance: Path
    candidate_filter: Mapping[str, Any] = field(default_factory=dict)

    def as_mapping(self) -> dict[str, Path]:
        """``{role: path}`` for the three databases."""
        return {
            "xps_clusters": self.xps_clusters,
            "xanes_periodic": self.xanes_periodic,
            "performance": self.performance,
        }


#: What ``performance.water_reference`` may say.
WATER_REFERENCES: tuple[str, ...] = ("saturation", "explicit")


@dataclass(frozen=True)
class PerformanceInput:
    """Step [F]: how the ORR energetics are to be evaluated.

    Attributes
    ----------
    solvation:
        Which treatment the performance rows are taken from, or ``None`` to let
        the database decide (``implicit`` where it exists, else ``vacuum``).
        Naming one is never answered with another: a site that lacks it is
        reported as having no performance data.
    water_reference:
        ``saturation`` -- the default and the convention -- evaluates the H2O
        reference as gas-phase water at the saturation pressure of the
        experiment temperature, which is how liquid water is priced from a
        gas-phase calculation.  ``explicit`` uses ``water_pressure_bar``
        instead, for reproducing a published number that fixed a pressure.
    water_pressure_bar:
        The pressure for ``explicit``; ``None`` for ``saturation``.

    Notes
    -----
    This block is why the water convention is an input key rather than a
    constant.  It is not a preference: the 4.92 eV and 3.52 eV in the limiting
    potentials and the 1.23 V / 0.70 V equilibrium potentials are liquid-water
    quantities, and referencing gas-phase H2O at 1 bar instead moves every
    adsorbate free energy by about +0.089 eV per H2O.  Anyone who changes it is
    changing which reaction is being modelled, so they have to write it down.

    The work plan and open question C quote **+0.0861 eV** for that shift.  That
    is the same quantity measured from the literature's 0.035 bar, which is the
    saturation pressure at 300 K; measured from the saturation pressure at the
    standard temperature, 0.0317 bar, it is +0.0887 eV.  The package reports the
    figure it actually computed rather than the one that was written down.
    """

    solvation: str | None
    water_reference: str
    water_pressure_bar: float | None


@dataclass(frozen=True)
class OutputInput:
    """The ``output`` block: where the report goes and whether figures are drawn."""

    dir: Path
    figures: bool


@dataclass(frozen=True)
class SacdipInput:
    """A whole validated input file.

    ``source`` is the file it was read from and ``base_dir`` its directory, the
    root every relative path in it was resolved against.  Both are carried into
    the report so a result can be traced back to the file that produced it.
    """

    sacdip_version: int
    sample: Sample
    xps: XpsInput
    xanes: XanesInput
    screening: ScreeningInput
    databases: DatabasesInput
    performance: PerformanceInput
    output: OutputInput
    source: Path
    base_dir: Path


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def _require_mapping(value: Any, where: str) -> dict[str, Any]:
    """Return ``value`` as a dict, or explain why it is not a block."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise InputError(
            where + " must be a block of keys, not " + type(value).__name__
        )
    return dict(value)


def _check_keys(block: Mapping[str, Any], allowed: Sequence[str], where: str) -> None:
    """Refuse keys the schema does not know.

    A misspelt key is otherwise indistinguishable from an absent one, and two
    of the keys here -- the temperatures -- have no defaults precisely because
    assuming one would be a scientific error.
    """
    unknown = sorted(set(block) - set(allowed))
    if unknown:
        raise InputError(
            where + " has unknown key(s): " + ", ".join(unknown)
            + ". Accepted keys are " + ", ".join(sorted(allowed))
        )


def _required(block: Mapping[str, Any], key: str, where: str) -> Any:
    """Fetch a key that must be present and not null."""
    if key not in block or block[key] is None:
        raise InputError(where + " is missing the required key " + repr(key))
    return block[key]


def _number(value: Any, where: str) -> float:
    """Coerce to float, refusing bools and strings that are not numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError(
            where + " must be a number; got " + repr(value)
        )
    return float(value)


def _choice(value: Any, allowed: Sequence[str], where: str) -> str:
    """Coerce to one of ``allowed``."""
    text = str(value).strip()
    if text not in allowed:
        raise InputError(
            where + " must be one of " + ", ".join(allowed) + "; got " + repr(value)
        )
    return text


def is_adsorbate_site(site_id: str) -> bool:
    """True for a site carrying an ORR adsorbate: ``X_O2``, ``X_O2_bridge``, ``X_porp_OH``.

    Read from the name, so it holds whether or not the bare ``X`` is in any
    database.  ``X_porp`` is not one: ``porp`` names a structure, not an adsorbate.
    """
    adsorbates = set(schema.ORR_ADSORBATES) - {"clean"}
    return any(token in adsorbates for token in site_id.split("_")[1:])


def dropped_variants(inp: "SacdipInput", site_ids: Sequence[str]) -> list[str]:
    """The adsorbate sites ``screening.variants`` leaves out, in the order given."""
    if inp.screening.variants is None:
        return []
    keep = set(inp.screening.variants)
    return [s for s in site_ids if is_adsorbate_site(s) and s not in keep]


def _string_list(value: Any, where: str) -> tuple[str, ...]:
    """Coerce a possibly-absent YAML list of names to a tuple of strings."""
    if value is None:
        return ()
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise InputError(where + " must be a list of site_id strings")
    return tuple(str(v) for v in value)


def _resolve(path_like: Any, base: Path, where: str) -> Path:
    """Resolve one path from the input file against the file's own directory."""
    text = str(path_like).strip()
    if not text:
        raise InputError(where + " is empty")
    path = Path(text)
    return path if path.is_absolute() else (base / path)


def _parse_sample(block: Mapping[str, Any]) -> Sample:
    """Build :class:`Sample`; both temperatures are required with no default."""
    where = "sample"
    _check_keys(
        block,
        (
            "name",
            "metal",
            "reaction",
            "synthesis_temperature_c",
            "experiment_temperature_c",
            "nh3_richness_n",
        ),
        where,
    )
    reaction = _choice(
        _required(block, "reaction", where), REACTIONS, where + ".reaction"
    )
    return Sample(
        name=str(_required(block, "name", where)),
        metal=str(_required(block, "metal", where)).strip(),
        reaction=reaction,
        synthesis_temperature_c=_number(
            _required(block, "synthesis_temperature_c", where),
            where + ".synthesis_temperature_c",
        ),
        experiment_temperature_c=_number(
            _required(block, "experiment_temperature_c", where),
            where + ".experiment_temperature_c",
        ),
        nh3_richness_n=_number(
            _required(block, "nh3_richness_n", where), where + ".nh3_richness_n"
        ),
    )


def _parse_reference_peaks(block: Mapping[str, Any]) -> dict[str, float]:
    """``env_type -> binding energy`` from ``xps.reference_peaks``."""
    peaks = _require_mapping(block, "xps.reference_peaks")
    if not peaks:
        raise InputError(
            "xps.reference_peaks is empty; every env_type among the candidates "
            "needs an experimental anchor, or Delta_exp has no meaning"
        )
    return {
        str(key): _number(value, "xps.reference_peaks." + str(key))
        for key, value in peaks.items()
    }


def _parse_metal_free_reference(value: Any) -> tuple[str, float] | None:
    """``(label, binding energy)`` from ``xps.metal_free_reference``, or ``None``."""
    if value is None:
        return None
    block = _require_mapping(value, "xps.metal_free_reference")
    _check_keys(block, ("label", "binding_energy_ev"), "xps.metal_free_reference")
    return (
        str(_required(block, "label", "xps.metal_free_reference")),
        _number(
            _required(block, "binding_energy_ev", "xps.metal_free_reference"),
            "xps.metal_free_reference.binding_energy_ev",
        ),
    )


def _parse_sigma(block: Mapping[str, Any]) -> tuple[float, float | None]:
    """Return ``(sigma_ev, fwhm_ev)`` from ``xps.sigma_ev`` / ``xps.fwhm_ev``.

    ``sigma_ev: from_fwhm`` reads the width as a FWHM, which is what a
    spectrometer reports and what PDF section 3.1 quotes; a number is taken as
    the sigma itself.  Giving both would be two claims about one width, so it
    is refused rather than resolved by precedence.
    """
    raw = _required(block, "sigma_ev", "xps")
    if isinstance(raw, str):
        if raw.strip().lower() != FROM_FWHM:
            raise InputError(
                "xps.sigma_ev must be a number in eV or " + repr(FROM_FWHM)
                + "; got " + repr(raw)
            )
        fwhm = _number(_required(block, "fwhm_ev", "xps"), "xps.fwhm_ev")
        if not fwhm > 0.0:
            raise InputError("xps.fwhm_ev must be positive; got " + format(fwhm, ".4f"))
        return sigma_from_fwhm(fwhm), fwhm
    sigma = _number(raw, "xps.sigma_ev")
    if not sigma > 0.0:
        raise InputError("xps.sigma_ev must be positive; got " + format(sigma, ".4f"))
    if "fwhm_ev" in block and block["fwhm_ev"] is not None:
        raise InputError(
            "xps gives both a numeric sigma_ev and an fwhm_ev; they would "
            "disagree. Write sigma_ev: " + FROM_FWHM + " to use the FWHM."
        )
    return sigma, None


def _parse_xps(block: Mapping[str, Any], base: Path) -> XpsInput:
    """Build :class:`XpsInput`."""
    where = "xps"
    _check_keys(
        block,
        (
            "file",
            "core_level",
            "background",
            "reference_peaks",
            "fit_peak",
            "metal_free_reference",
            "sigma_ev",
            "fwhm_ev",
            "lineshape",
            "gamma_ev",
            "solver",
            "be_uncertainty_ev",
            "round_positions_to_ev",
        ),
        where,
    )
    sigma_ev, fwhm_ev = _parse_sigma(block)
    core_level = str(_required(block, "core_level", where)).strip()
    try:
        query.split_core_level(core_level)
    except ValueError as error:
        raise InputError("xps.core_level: " + str(error)) from None

    be_uncertainty = _number(
        block.get("be_uncertainty_ev", 0.1), where + ".be_uncertainty_ev"
    )
    if be_uncertainty < 0.0:
        raise InputError(
            "xps.be_uncertainty_ev must not be negative; got "
            + format(be_uncertainty, ".4f")
        )

    rounding = block.get("round_positions_to_ev", 0.1)
    round_to = None if rounding is None else _number(
        rounding, where + ".round_positions_to_ev"
    )
    if round_to is not None and not round_to > 0.0:
        raise InputError(
            "xps.round_positions_to_ev must be positive or null; got "
            + format(round_to, ".4f")
        )

    gamma = block.get("gamma_ev")
    gamma_ev = None if gamma is None else _number(gamma, where + ".gamma_ev")
    lineshape = _choice(
        block.get("lineshape", "gaussian"), LINESHAPES, where + ".lineshape"
    )
    if gamma_ev is not None and lineshape != "voigt":
        raise InputError(
            "xps.gamma_ev is a Lorentzian width and only applies to "
            "lineshape: voigt; got lineshape: " + lineshape
        )

    reference_peaks = _parse_reference_peaks(_required(block, "reference_peaks", where))
    fit_peak = str(_required(block, "fit_peak", where)).strip()
    if fit_peak not in reference_peaks:
        raise InputError(
            "xps.fit_peak is " + repr(fit_peak) + " but xps.reference_peaks has "
            "no entry for it; it names " + ", ".join(sorted(reference_peaks))
        )

    return XpsInput(
        file=_resolve(_required(block, "file", where), base, where + ".file"),
        core_level=core_level,
        background=_choice(
            block.get("background", "shirley_applied"),
            BACKGROUNDS,
            where + ".background",
        ),
        reference_peaks=reference_peaks,
        fit_peak=fit_peak,
        metal_free_reference=_parse_metal_free_reference(
            block.get("metal_free_reference")
        ),
        sigma_ev=sigma_ev,
        fwhm_ev=fwhm_ev,
        lineshape=lineshape,
        gamma_ev=gamma_ev,
        solver=_choice(block.get("solver", "exact"), SOLVERS, where + ".solver"),
        be_uncertainty_ev=be_uncertainty,
        round_positions_to_ev=round_to,
    )


def _parse_xanes(block: Mapping[str, Any], base: Path) -> XanesInput:
    """Build :class:`XanesInput`."""
    where = "xanes"
    _check_keys(
        block,
        ("file", "edge", "energy_shift_ev", "normalisation", "rfactor_warn_ratio"),
        where,
    )
    raw_shift = _required(block, "energy_shift_ev", where)
    if isinstance(raw_shift, str):
        if raw_shift.strip().lower() != AUTO:
            raise InputError(
                "xanes.energy_shift_ev must be a number in eV or " + repr(AUTO)
                + "; got " + repr(raw_shift)
            )
        shift: float | str = AUTO
    else:
        shift = _number(raw_shift, where + ".energy_shift_ev")

    warn_ratio = _number(
        block.get("rfactor_warn_ratio", 2.0), where + ".rfactor_warn_ratio"
    )
    if not warn_ratio > 0.0:
        raise InputError(
            "xanes.rfactor_warn_ratio must be positive; got "
            + format(warn_ratio, ".3f")
        )

    return XanesInput(
        file=_resolve(_required(block, "file", where), base, where + ".file"),
        edge=str(_required(block, "edge", where)).strip(),
        energy_shift_ev=shift,
        normalisation=_choice(
            block.get("normalisation", "minmax"),
            NORMALISATIONS,
            where + ".normalisation",
        ),
        rfactor_warn_ratio=warn_ratio,
    )


def _parse_screening(block: Mapping[str, Any]) -> ScreeningInput:
    """Build :class:`ScreeningInput`."""
    where = "screening"
    _check_keys(block, ("criterion", "sites", "dgf_base_only", "variants"), where)
    sites = _require_mapping(block.get("sites"), where + ".sites")
    _check_keys(sites, ("include", "exclude"), where + ".sites")
    base_only = block.get("dgf_base_only", False)
    if not isinstance(base_only, bool):
        raise InputError(
            where + ".dgf_base_only must be true or false; got " + repr(base_only)
        )
    variants = None
    if block.get("variants") is not None:
        variants = _string_list(block["variants"], where + ".variants")
        if variants and not base_only:
            raise InputError(
                where + ".variants lists sites but needs " + where + ".dgf_base_only: "
                "true to give them a Delta G_f; use variants: [] to drop every "
                "adsorbate site"
            )
    return ScreeningInput(
        criterion=_choice(
            block.get("criterion", CRITERIA[0]), CRITERIA, where + ".criterion"
        ),
        include=_string_list(sites.get("include"), where + ".sites.include"),
        exclude=_string_list(sites.get("exclude"), where + ".sites.exclude"),
        dgf_base_only=base_only,
        variants=variants,
    )


def _parse_databases(block: Mapping[str, Any], base: Path) -> DatabasesInput:
    """Build :class:`DatabasesInput`."""
    where = "databases"
    _check_keys(
        block,
        ("xps_clusters", "xanes_periodic", "performance", "candidate_filter"),
        where,
    )
    return DatabasesInput(
        xps_clusters=_resolve(
            _required(block, "xps_clusters", where), base, where + ".xps_clusters"
        ),
        xanes_periodic=_resolve(
            _required(block, "xanes_periodic", where), base, where + ".xanes_periodic"
        ),
        performance=_resolve(
            _required(block, "performance", where), base, where + ".performance"
        ),
        candidate_filter=dict(
            _require_mapping(
                block.get("candidate_filter"), where + ".candidate_filter"
            )
        ),
    )


def _parse_performance(block: Mapping[str, Any]) -> PerformanceInput:
    """Build :class:`PerformanceInput`.

    An explicit water reference must come with a pressure and a saturation one
    must not, rather than either being ignored: a file that says ``explicit``
    and gives no pressure has not said what it means, and one that gives a
    pressure beside ``saturation`` believes a number that will not be used.
    """
    where = "performance"
    _check_keys(
        block, ("solvation", "water_reference", "water_pressure_bar"), where
    )
    solvation = block.get("solvation")
    if solvation is not None:
        solvation = _choice(solvation, SOLVATIONS, where + ".solvation")

    reference = _choice(
        block.get("water_reference", WATER_REFERENCES[0]),
        WATER_REFERENCES,
        where + ".water_reference",
    )
    pressure = block.get("water_pressure_bar")
    if reference == "explicit":
        if pressure is None:
            raise InputError(
                where + ".water_reference is 'explicit' but no "
                "water_pressure_bar was given; say which pressure the water "
                "reference is at, or use 'saturation'"
            )
        pressure = _number(pressure, where + ".water_pressure_bar")
        if pressure <= 0.0:
            raise InputError(
                where + ".water_pressure_bar must be positive; got "
                + repr(pressure)
            )
    elif pressure is not None:
        raise InputError(
            where + ".water_pressure_bar was given but water_reference is "
            + repr(reference) + ", which computes the pressure from the "
            "experiment temperature and would ignore it; set water_reference "
            "to 'explicit' to use it"
        )
    return PerformanceInput(
        solvation=solvation,
        water_reference=reference,
        water_pressure_bar=None if reference != "explicit" else float(pressure),
    )


def _parse_output(block: Mapping[str, Any], base: Path) -> OutputInput:
    """Build :class:`OutputInput`."""
    where = "output"
    _check_keys(block, ("dir", "figures"), where)
    figures = block.get("figures", True)
    if not isinstance(figures, bool):
        raise InputError("output.figures must be true or false; got " + repr(figures))
    return OutputInput(
        dir=_resolve(block.get("dir", "results"), base, where + ".dir"),
        figures=figures,
    )


def loads(text: str, *, source: str | Path = "<string>") -> SacdipInput:
    """Parse an input file that is already in memory.

    Separated from :func:`load` so that the schema can be tested without a
    temporary file for every case.

    Raises
    ------
    InputError
        On anything the file itself can be wrong about: bad YAML, a missing
        block, an unknown key, an out-of-range number.
    """
    import yaml

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise InputError(str(source) + " is not valid YAML: " + str(error)) from None

    document = _require_mapping(raw, str(source))
    if not document:
        raise InputError(str(source) + " is empty")
    _check_keys(
        document,
        (
            "sacdip_version",
            "sample",
            "xps",
            "xanes",
            "screening",
            "databases",
            "performance",
            "output",
        ),
        str(source),
    )

    version = _required(document, "sacdip_version", str(source))
    if int(version) != SCHEMA_VERSION:
        raise InputError(
            "sacdip_version is " + repr(version) + "; this release reads version "
            + str(SCHEMA_VERSION) + " input files"
        )

    path = Path(source)
    base = path.parent if path.parent != Path("") else Path(".")

    return SacdipInput(
        sacdip_version=SCHEMA_VERSION,
        sample=_parse_sample(_require_mapping(_required(document, "sample", str(source)), "sample")),
        xps=_parse_xps(_require_mapping(_required(document, "xps", str(source)), "xps"), base),
        xanes=_parse_xanes(
            _require_mapping(_required(document, "xanes", str(source)), "xanes"), base
        ),
        screening=_parse_screening(_require_mapping(document.get("screening"), "screening")),
        databases=_parse_databases(
            _require_mapping(_required(document, "databases", str(source)), "databases"),
            base,
        ),
        performance=_parse_performance(
            _require_mapping(document.get("performance"), "performance")
        ),
        output=_parse_output(_require_mapping(document.get("output"), "output"), base),
        source=path,
        base_dir=base,
    )


def load(path: str | Path) -> SacdipInput:
    """Read and parse an input file.

    Raises
    ------
    InputError
        If the file does not exist, cannot be read, is not UTF-8, or does not
        parse.  The last three are wrapped rather than allowed to surface as
        ``IsADirectoryError`` / ``UnicodeDecodeError``: each is something the
        user can fix, and ``cli.py`` promises those arrive as one
        ``sacdip: ...`` line rather than a traceback.
    """
    p = Path(path)
    if not p.exists():
        raise InputError("input file not found: " + str(p))
    if p.is_dir():
        raise InputError(
            "input path is a directory, not a file: " + str(p)
            + "; name the input file inside it"
        )
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise InputError(
            "input file is not valid UTF-8: " + str(p) + " (" + str(error) + ")"
        ) from error
    except OSError as error:
        raise InputError(
            "input file cannot be read: " + str(p) + " (" + str(error) + ")"
        ) from error
    return loads(text, source=p)


def candidate_filter_extras(inp: SacdipInput) -> dict[str, Any]:
    """Return ``databases.candidate_filter`` with the already-applied keys removed.

    ``metal`` and ``core_level`` reach the candidate query as named arguments,
    from ``sample.metal`` and ``xps.core_level``.  Work plan section 6.1's own
    example of ``candidate_filter`` is ``{metal: Pd}``, which repeats one of
    them, so a filter that merely *agrees* with what is already being applied
    is dropped here rather than passed on twice.

    A filter that **disagrees** is an error and not a silent narrowing: an
    input file asking for ``sample.metal: Pd`` and ``candidate_filter: {metal:
    Fe}`` has two answers to one question, and guessing which was meant would
    produce a result nobody asked for.

    Raises
    ------
    InputError
        If a repeated key contradicts the value already in use.
    """
    applied = {"metal": inp.sample.metal, "core_level": inp.xps.level}
    extras: dict[str, Any] = {}
    for key, value in inp.databases.candidate_filter.items():
        if key in applied:
            if str(value) != str(applied[key]):
                raise InputError(
                    "databases.candidate_filter sets " + key + " = "
                    + repr(value) + ", which contradicts the "
                    + repr(applied[key]) + " already in use from "
                    + ("sample.metal" if key == "metal" else "xps.core_level")
                    + "; remove one of the two"
                )
            continue
        extras[key] = value
    return extras


# --------------------------------------------------------------------------
# Validation against the data
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ValidationReport:
    """What :func:`validate` found.

    ``errors`` are conditions that would make a run meaningless or make it fail
    later and less clearly; ``notes`` are things worth saying that do not stop a
    run.  ``ok`` is simply "no errors".
    """

    errors: tuple[str, ...]
    notes: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True when nothing blocking was found."""
        return not self.errors

    def __str__(self) -> str:
        lines = [("error: " + e) for e in self.errors]
        lines += [("note:  " + n) for n in self.notes]
        return "\n".join(lines) if lines else "input is valid"


def _validate_spectra(inp: SacdipInput, errors: list[str], notes: list[str]) -> None:
    """Check that both experimental files exist and read as monotonic spectra."""
    for label, path in (("xps.file", inp.xps.file), ("xanes.file", inp.xanes.file)):
        if not path.exists():
            errors.append(label + ": file not found: " + str(path))
            continue
        try:
            spectrum = read_spectrum(path)
        except SpectrumError as error:
            errors.append(label + ": " + str(error))
            continue
        if spectrum.was_reordered:
            notes.append(
                label + " was written in descending x and has been reversed "
                "(the usual XPS binding-energy convention; no physics in it)"
            )


def _validate_databases(inp: SacdipInput, errors: list[str]) -> bool:
    """Check the three databases exist; return whether they can be queried."""
    ok = True
    for role, path in inp.databases.as_mapping().items():
        if not path.exists():
            errors.append("databases." + role + ": file not found: " + str(path))
            ok = False
    return ok


def _validate_against_databases(
    inp: SacdipInput, errors: list[str], notes: list[str]
) -> None:
    """Check the input's names against what the databases actually hold."""
    from .db import link

    xps_db = inp.databases.xps_clusters
    element, level = inp.xps.excited_element, inp.xps.level

    try:
        levels = query.core_levels(xps_db, metal=inp.sample.metal)
    except query.DatabaseError as error:
        errors.append("databases.xps_clusters: " + str(error))
        return
    if level not in levels:
        errors.append(
            "xps.core_level is " + repr(inp.xps.core_level) + " but "
            + str(xps_db) + " holds core level(s) "
            + (", ".join(levels) if levels else "none")
            + " for metal " + repr(inp.sample.metal)
        )
        return

    try:
        candidates, _ = link.resolve_candidates(
            xps_db,
            inp.databases.xanes_periodic,
            inp.databases.performance,
            metal=inp.sample.metal,
            core_level=level,
            reaction=inp.sample.reaction,
            candidate_filter=candidate_filter_extras(inp),
        )
    except (query.DatabaseError, schema.SchemaError) as error:
        errors.append("the databases cannot be joined: " + str(error))
        return

    if not candidates:
        errors.append(
            "no candidate site in " + str(xps_db) + " matches metal "
            + repr(inp.sample.metal) + " and core level " + repr(inp.xps.core_level)
        )
        return

    if element:
        excited = {
            env.excited_element
            for candidate in candidates
            for env in candidate.environments.values()
        }
        if element not in excited:
            errors.append(
                "xps.core_level names element " + repr(element) + " but the "
                "candidates excite " + (", ".join(sorted(excited)) or "nothing")
            )

    env_types = sorted(
        {
            env.env_type
            for candidate in candidates
            for env in candidate.environments.values()
        }
    )
    uncovered = [t for t in env_types if t not in inp.xps.reference_peaks]
    if uncovered:
        errors.append(
            "xps.reference_peaks has no entry for env_type "
            + ", ".join(uncovered) + "; the candidates use "
            + ", ".join(env_types) + " and Delta_exp is undefined without an "
            "experimental anchor for each"
        )

    known = {candidate.site_id for candidate in candidates}
    dropped = dropped_variants(inp, sorted(known))
    if dropped:
        notes.append(
            "screening.variants leaves out " + ", ".join(dropped)
            + "; they are removed from every step"
        )
        known -= set(dropped)
    for name, given in (
        ("sites.include", inp.screening.include),
        ("sites.exclude", inp.screening.exclude),
        ("variants", inp.screening.variants or ()),
    ):
        unknown = sorted(set(given) - known)
        if unknown:
            errors.append(
                "screening." + name + " names " + ", ".join(unknown)
                + ", which is not a candidate; candidates are "
                + ", ".join(sorted(known))
            )

    for candidate in candidates:
        for warning in candidate.warnings:
            notes.append(warning)


def validate(inp: SacdipInput) -> ValidationReport:
    """Check an input file against its spectra and its databases.

    Work plan section 6.1 requires that this rejects: missing files,
    non-monotonic or duplicated ``x``, an unknown ``reaction``, a ``core_level``
    absent from the database, reference peaks that do not cover every
    ``env_type`` present among the candidates, and a missing
    ``experiment_temperature_c`` or ``synthesis_temperature_c``.  The last two
    and the reaction are caught in :func:`loads`, which must run first; the rest
    need the data and are caught here.

    Never raises on a bad input -- it reports.  The caller decides whether a
    report with errors stops a run.
    """
    errors: list[str] = []
    notes: list[str] = []

    _validate_spectra(inp, errors, notes)
    if _validate_databases(inp, errors):
        _validate_against_databases(inp, errors, notes)

    return ValidationReport(errors=tuple(errors), notes=tuple(dict.fromkeys(notes)))


__all__ = [
    "AUTO",
    "BACKGROUNDS",
    "CRITERIA",
    "DatabasesInput",
    "FROM_FWHM",
    "InputError",
    "LINESHAPES",
    "NORMALISATIONS",
    "OutputInput",
    "REACTIONS",
    "SCHEMA_VERSION",
    "SOLVERS",
    "SacdipInput",
    "Sample",
    "candidate_filter_extras",
    "ScreeningInput",
    "ValidationReport",
    "XanesInput",
    "XpsInput",
    "load",
    "loads",
    "validate",
]
