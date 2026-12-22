"""Phase 5 -- the input file schema and validator (work plan section 6.1).

Section 6.1 names six things ``sacdip validate`` must reject.  Each has a test
here, named after it:

* missing files
* non-monotonic or duplicated ``x`` in a spectrum
* an unknown ``reaction``
* a ``core_level`` absent from the database
* reference peaks that do not cover every ``env_type`` among the candidates
* a missing ``experiment_temperature_c`` or ``synthesis_temperature_c``

Two of those -- the temperatures and the reaction -- are caught while parsing,
before any file is opened, because they are properties of the document.  The
rest need the data and are caught by :func:`sacdip.input.validate`.

Beyond the list, the rule this module is really enforcing is that **nothing
scientific has a default**.  A test that only checked the happy path would not
notice a schema that quietly filled in 298.15 K.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from sacdip import input as input_module
from sacdip.input import InputError, load, loads, validate

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "pdnc"


@pytest.fixture(scope="module")
def document() -> dict:
    """The shipped input file as a plain dict, to be edited per test."""
    return yaml.safe_load((EXAMPLE / "input.yaml").read_text())


def _parse(document: dict, tmp_path: Path | None = None):
    """Parse an edited document, resolving paths against the example directory."""
    source = (tmp_path or EXAMPLE) / "input.yaml"
    return loads(yaml.safe_dump(document), source=source)


def _edited(document: dict, block: str, **changes) -> dict:
    """A deep-enough copy of ``document`` with one block's keys changed.

    ``None`` deletes a key, so a test can say "this key is missing" without
    rebuilding the file.
    """
    import copy

    out = copy.deepcopy(document)
    for key, value in changes.items():
        if value is None:
            out[block].pop(key, None)
        else:
            out[block][key] = value
    return out


# --------------------------------------------------------------------------
# The shipped file
# --------------------------------------------------------------------------
def test_the_shipped_example_parses():
    parsed = load(EXAMPLE / "input.yaml")
    assert parsed.sample.metal == "Pd"
    assert parsed.sample.reaction == "orr"
    assert parsed.xps.level == "1s"
    assert parsed.xps.excited_element == "N"
    assert parsed.xanes.absorber_element == "Pd"
    assert parsed.xanes.edge_letter == "K"


def test_every_path_resolves_against_the_input_file_not_the_cwd():
    """An input file plus its directory must be a movable unit."""
    parsed = load(EXAMPLE / "input.yaml")
    for path in (
        parsed.xps.file,
        parsed.xanes.file,
        *parsed.databases.as_mapping().values(),
        parsed.output.dir,
    ):
        assert path.parent == EXAMPLE or path.is_relative_to(EXAMPLE), path
    assert parsed.xps.file.exists()


# --------------------------------------------------------------------------
# Section 6.1's rejection list
# --------------------------------------------------------------------------
def test_a_missing_file_is_rejected(document, tmp_path):
    edited = _edited(document, "xps", file="nowhere.csv")
    report = validate(_parse(edited))
    assert not report.ok
    assert any("nowhere.csv" in e for e in report.errors)


def test_a_non_monotonic_spectrum_is_rejected(document, tmp_path):
    """Two scans in one file sort into a plausible-looking comb; refuse them."""
    for name in (
        "wang_et_al_xps_pyridinic_background_corrected.csv",
        "wang_exp_vals.csv",
        "xps_clusters.db",
        "xanes_periodic.db",
        "performance.db",
    ):
        (tmp_path / name).write_bytes((EXAMPLE / name).read_bytes())
    broken = tmp_path / "two_scans.csv"
    broken.write_text("396.0,1.0\n397.0,2.0\n396.5,3.0\n398.0,4.0\n")

    edited = _edited(document, "xps", file="two_scans.csv")
    report = validate(_parse(edited, tmp_path))
    assert not report.ok
    assert any("not monotonic" in e for e in report.errors)


def test_a_duplicated_x_is_rejected(document, tmp_path):
    for name in (
        "wang_exp_vals.csv",
        "xps_clusters.db",
        "xanes_periodic.db",
        "performance.db",
    ):
        (tmp_path / name).write_bytes((EXAMPLE / name).read_bytes())
    broken = tmp_path / "repeated.csv"
    broken.write_text("396.0,1.0\n397.0,2.0\n397.0,3.0\n398.0,4.0\n")

    edited = _edited(document, "xps", file="repeated.csv")
    report = validate(_parse(edited, tmp_path))
    assert not report.ok
    assert any("repeats" in e for e in report.errors)


def test_an_unknown_reaction_is_rejected(document):
    edited = _edited(document, "sample", reaction="her")
    with pytest.raises(InputError, match="reaction"):
        _parse(edited)


def test_a_core_level_absent_from_the_database_is_rejected(document):
    edited = _edited(document, "xps", core_level="N2p")
    report = validate(_parse(edited))
    assert not report.ok
    assert any("core level" in e for e in report.errors)


def test_reference_peaks_must_cover_every_env_type(document):
    """Delta_exp is undefined for an env_type with no experimental anchor."""
    peaks = dict(document["xps"]["reference_peaks"])
    peaks.pop("graphitic")
    edited = _edited(document, "xps", reference_peaks=peaks)
    report = validate(_parse(edited))
    assert not report.ok
    assert any("graphitic" in e for e in report.errors)


@pytest.mark.parametrize(
    "key", ["synthesis_temperature_c", "experiment_temperature_c"]
)
def test_neither_temperature_has_a_default(document, key):
    """The trap the work plan names twice; absent must never mean 298.15 K."""
    edited = _edited(document, "sample", **{key: None})
    with pytest.raises(InputError, match=key):
        _parse(edited)


# --------------------------------------------------------------------------
# Beyond the list
# --------------------------------------------------------------------------
def test_an_unknown_key_is_refused_and_the_accepted_ones_are_named(document):
    """A misspelt key is otherwise indistinguishable from an absent one."""
    edited = _edited(document, "sample", synthesis_temp_c=900)
    with pytest.raises(InputError) as error:
        _parse(edited)
    message = str(error.value)
    assert "unknown key" in message
    assert "synthesis_temp_c" in message
    assert "synthesis_temperature_c" in message


def test_a_wrong_schema_version_is_refused(document):
    edited = dict(document)
    edited["sacdip_version"] = 2
    with pytest.raises(InputError, match="sacdip_version"):
        _parse(edited)


def test_sigma_can_be_derived_from_a_fwhm(document):
    """``sigma_ev: from_fwhm`` is what a spectrometer actually reports."""
    import math

    fwhm = 1.2
    edited = _edited(document, "xps", sigma_ev="from_fwhm", fwhm_ev=fwhm)
    parsed = _parse(edited)
    assert parsed.xps.fwhm_ev == fwhm
    assert parsed.xps.sigma_ev == pytest.approx(
        fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    )


def test_giving_both_a_sigma_and_a_fwhm_is_refused(document):
    """Two claims about one width; guessing which was meant is not an option."""
    edited = _edited(document, "xps", fwhm_ev=1.2)
    with pytest.raises(InputError, match="fwhm_ev"):
        _parse(edited)


def test_a_fit_peak_with_no_reference_peak_is_refused(document):
    edited = _edited(document, "xps", fit_peak="pyrrolic")
    with pytest.raises(InputError, match="fit_peak"):
        _parse(edited)


def test_gamma_is_refused_on_a_gaussian_fit(document):
    """A Lorentzian width under a Gaussian line shape would be silently ignored."""
    edited = _edited(document, "xps", gamma_ev=0.1)
    with pytest.raises(InputError, match="gamma_ev"):
        _parse(edited)


def test_an_override_naming_an_unknown_site_is_rejected(document):
    edited = dict(document)
    edited["screening"] = {
        "criterion": "dgf_le_zero",
        "sites": {"include": ["NotASite"], "exclude": []},
    }
    report = validate(_parse(edited))
    assert not report.ok
    assert any("NotASite" in e for e in report.errors)


def test_dgf_base_only_defaults_off_and_must_be_a_bool(document):
    """Off unless asked for, so the published per-site screen is the default."""
    assert _parse(document).screening.dgf_base_only is False
    on = _edited(document, "screening", dgf_base_only=True)
    assert _parse(on).screening.dgf_base_only is True
    wrong = _edited(document, "screening", dgf_base_only="yes")
    with pytest.raises(InputError, match="dgf_base_only"):
        _parse(wrong)


def test_variants_defaults_to_all_and_a_list_needs_dgf_base_only(document):
    """Omitted, every variant stays; [] drops them all; a non-empty list must be priced."""
    assert _parse(document).screening.variants is None
    on = _edited(document, "screening", dgf_base_only=True, variants=["PdN4C10_O2"])
    assert _parse(on).screening.variants == ("PdN4C10_O2",)
    # [] needs no Delta G_f for any variant, so it works with or without dgf_base_only.
    assert _parse(_edited(document, "screening", variants=[])).screening.variants == ()
    alone = _edited(document, "screening", variants=["PdN4C10_O2"])
    with pytest.raises(InputError, match="dgf_base_only"):
        _parse(alone)


def test_adsorbate_sites_are_read_from_the_name():
    assert input_module.is_adsorbate_site("FeN4C12_O2")
    assert input_module.is_adsorbate_site("FeN4C12_O2_bridge")
    assert input_module.is_adsorbate_site("CoN3C10_porp_O2")
    assert not input_module.is_adsorbate_site("CoN3C10_porp")
    assert not input_module.is_adsorbate_site("PdN4C10+1N")


def test_the_metal_free_reference_may_be_omitted(document):
    """Omitting it changes the answer materially, so it must be possible and stated."""
    edited = _edited(document, "xps", metal_free_reference=None)
    parsed = _parse(edited)
    assert parsed.xps.metal_free_reference is None


def test_a_candidate_filter_that_repeats_an_applied_key_is_dropped(document):
    """Work plan section 6.1's own example repeats ``metal``; it must not be passed twice."""
    parsed = _parse(document)
    assert parsed.databases.candidate_filter == {"metal": "Pd"}
    assert input_module.candidate_filter_extras(parsed) == {}


def test_a_candidate_filter_that_contradicts_an_applied_key_is_refused(document):
    """Two answers to one question; narrowing silently would be worse."""
    edited = _edited(document, "databases", candidate_filter={"metal": "Fe"})
    parsed = _parse(edited)
    with pytest.raises(InputError, match="contradicts"):
        input_module.candidate_filter_extras(parsed)


def test_validation_notes_are_not_errors(document):
    """The shipped case has real data gaps; they are reported and do not block."""
    report = validate(_parse(document))
    assert report.ok
    assert report.notes
    assert any("ERROR line" in n for n in report.notes)
