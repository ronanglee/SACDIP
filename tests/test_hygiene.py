"""Repository hygiene rules from the work plan (sections 2 and 9) and the QA skill.

These are automated so that the universal QA checks cannot silently regress in a
later phase.  Every rule here mirrors a bullet in
``.claude/skills/sacdip-qa/SKILL.md``.

The rules are deliberately stricter than the text of the skill where the skill's
own shell one-liners are leaky: absolute paths are matched with forward *and*
backslashes, and the forbidden-literal scan covers ``constants.py`` as well, so
that a sample-specific number cannot be smuggled in by calling it a constant.
Each guard is itself guarded by a test that feeds it known-bad strings.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "sacdip"

#: Directories whose sources must be free of absolute paths.  ``scripts`` and
#: ``examples`` are included because that is where HPC paths creep in (work plan
#: sections 4.3 and 5.3, and open question 3).
PATH_SCAN_DIRS = ("src", "scripts", "examples")


def _source_files(exclude: frozenset[str] = frozenset()) -> list[Path]:
    """Python sources of the package itself, excluding the given basenames."""
    return sorted(p for p in SRC.rglob("*.py") if p.name not in exclude)


def _path_scan_files() -> list[Path]:
    """Every source-like file that must not contain an absolute path."""
    out: list[Path] = []
    for directory in PATH_SCAN_DIRS:
        root = REPO / directory
        if not root.exists():
            continue
        for pattern in ("*.py", "*.yaml", "*.yml", "*.toml", "*.cfg"):
            out.extend(root.rglob(pattern))
    return sorted(out)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_there_are_source_files():
    assert _source_files(), "no python sources found under src/sacdip"


#: Absolute-path patterns.  The Windows branch requires a single drive letter
#: not preceded by another letter (so that ``https://`` does not match) followed
#: by either slash, which catches both the ``C:\Users\...`` and the
#: ``Z:/asm_orr_rxn/...`` forms that appear in the baseline.
ABSOLUTE_PATH_PATTERNS = [
    r"/home/",
    r"/dtu/",
    r"(?<![A-Za-z])[A-Za-z]:[\\/]",
    r"\.\./\.\./",
    r"\\\\wsl",
]


@pytest.mark.parametrize("pattern", ABSOLUTE_PATH_PATTERNS)
def test_no_absolute_or_escaping_paths(pattern):
    """Work plan section 2: no absolute paths; everything comes from input or db."""
    rx = re.compile(pattern)
    offenders = [
        f"{p.relative_to(REPO)}:{i}: {line.strip()}"
        for p in _path_scan_files()
        for i, line in enumerate(_read(p).splitlines(), 1)
        if rx.search(line)
    ]
    assert not offenders, offenders


def test_the_absolute_path_patterns_actually_catch_real_paths():
    """Guard the guard: the patterns must fire on known-bad strings."""
    compiled = [re.compile(p) for p in ABSOLUTE_PATH_PATTERNS]
    # Assembled from fragments so that this file never itself contains a
    # greppable absolute path (see _DRAFT_NAMES for the same trick).
    drive = chr(92)
    bad = [
        "BASELINE = r'C" + ":" + drive + "Users" + drive + "rogle'",
        "DATA = 'Z" + ":" + "/asm_orr_rxn/local_structure'",
        "OUT = '/ho" + "me/energy/rogle/results'",
        "REF = '.." + "/../baseline'",
    ]
    for line in bad:
        assert any(rx.search(line) for rx in compiled), line
    good = [
        "see https://doi.org/10.1002/cssc.71026",
        "path = Path('examples/pdnc/input.yaml')",
        "url = 'http://localhost:8000/x'",
    ]
    for line in good:
        assert not any(rx.search(line) for rx in compiled), line


def test_matplotlib_only_in_plotting_and_report():
    """Work plan section 9.3: compute and plot are separate.

    Matched on the path relative to the package root, not on the basename, so
    that a stray ``xps/report.py`` cannot import pyplot.
    """
    allowed = {Path("plotting.py"), Path("io/report.py")}
    offenders = [
        str(p.relative_to(REPO))
        for p in _source_files()
        if p.relative_to(SRC) not in allowed
        and re.search(r"^\s*(import|from)\s+(matplotlib|pylab|seaborn)", _read(p), re.M)
    ]
    assert not offenders, offenders


#: numpy functions that only exist from numpy 2.0.  ``pyproject.toml`` supports
#: numpy 1.24 upwards, so using one of these makes the package unimportable --
#: or, worse, importable and broken at the first call -- on a permitted install.
#: ``np.trapezoid`` got into the XPS fit target this way and was caught only by
#: a QA review, because the development environment happened to have numpy 2.
#: The list is the numpy 2.0 array-API aliases people reach for by habit, not
#: just the one that actually bit; each is a one-line entry and any of them
#: would fail the same way.
_NUMPY_2_NAMES = (
    "trapezoid",
    "concat",
    "pow",
    "permute_dims",
    "vecdot",
    "bitwise_count",
    "unique_values",
    "unique_counts",
    "unique_inverse",
    "astype",
    "matvec",
    "vecmat",
)

NUMPY_2_ONLY = tuple(
    r"\b(?:np|numpy)\." + name + r"\b" for name in _NUMPY_2_NAMES
)


def test_no_numpy_2_only_functions():
    """Every numpy call must work on the oldest numpy ``pyproject.toml`` allows.

    Use ``scipy.integrate.trapezoid``, which is spelled the same on numpy 1 and
    2 and whose package is already a hard dependency.
    """
    offenders = []
    for path in _source_files():
        for i, line in enumerate(_read(path).splitlines(), 1):
            for pattern in NUMPY_2_ONLY:
                if re.search(pattern, line):
                    offenders.append(f"{path.relative_to(REPO)}:{i}: {line.strip()}")
    assert not offenders, offenders


def test_no_latex_text_rendering():
    offenders = [
        str(p.relative_to(REPO)) for p in _source_files() if "text.usetex" in _read(p)
    ]
    assert not offenders, offenders


#: Sample-specific values that must never appear in package code.  Keys are
#: regexes, values say what the number is.  Scanned over every source file,
#: ``constants.py`` included: none of these is a constant of nature.
FORBIDDEN_LITERALS = {
    r"\bPdN4C": "structure name",
    r"\bPd4N3C": "structure name",
    r"\bCoPc\b": "structure name",
    r"(?<![\d.])398\.2(?![\d])": "experimental pyridinic reference peak (eV)",
    r"(?<![\d.])397\.9(?![\d])": "metal-free pyridinic reference peak (eV)",
    r"(?<![\d.])400\.8(?![\d])": "experimental graphitic reference peak (eV)",
    r"(?<![\d.])-1\.96(?![\d])": "mu_Pd (eV)",
    r"(?<![\d.])0\.58(?![\d])": "fitted sigma of the Pd case (eV)",
    r"(?<![\d.])1\.37(?![\d])": "experimental FWHM of the Pd case (eV)",
    r"(?<![\d.])7\.8(?![\d])": "XANES calibration shift of the Pd case (eV)",
    r"(?<![\d.])2\.6(?![\d])": "NH3 richness n of the Pd case",
    r"(?<![\d.])5\.67(?![\d])": "mu_N of the Pd case (eV)",
    r"0\.002565": "draft-era R-factor cut-off (work plan section 3: do not port)",
}


def test_no_sample_specific_literals_anywhere_in_src():
    """Work plan section 9.1: no hard-coded structure names, energies or peaks.

    ``constants.py`` is not exempt.  It is the home of physical constants and of
    the CHE reference potentials only; a Pd-N-C number there is the same defect
    as anywhere else.
    """
    offenders = []
    for path in _source_files():
        for i, line in enumerate(_read(path).splitlines(), 1):
            for pattern, what in FORBIDDEN_LITERALS.items():
                if re.search(pattern, line):
                    offenders.append(
                        f"{path.relative_to(REPO)}:{i} ({what}): {line.strip()}"
                    )
    assert not offenders, offenders


def test_the_forbidden_literal_patterns_actually_fire():
    """Guard the guard, including inside ``constants.py``."""
    compiled = {re.compile(p) for p in FORBIDDEN_LITERALS}
    bad = [
        "PYRIDINIC_REF_EV = 398.2",
        "MU_PD_EV = -1.96",
        "SIGMA_EV = 0.58",
        'SITE = "PdN4C10"',
        'SITE = "Pd4N3C10"',
        "ENERGY_SHIFT_EV = 7.8",
        "R_CUTOFF = 0.002565",
        "FWHM_EV = 1.37",
        "N_RICHNESS = 2.6",
    ]
    for line in bad:
        assert any(rx.search(line) for rx in compiled), line
    for line in [
        "U0_ORR_4E_V = 1.23",
        "DG_ORR_4E_TOTAL_EV = 4.92",
        "KB_EV_PER_K = 8.617333262145e-5",
        "DG_OOH_2E_LEG_EV = 3.52",
    ]:
        assert not any(rx.search(line) for rx in compiled), line


#: The one exemption to the "no 298 outside constants.py" rule: a row of a NIST
#: gas-phase table whose *tabulated temperature* is the standard one.  The rule
#: exists to catch a calculation defaulting to 298.15 K (work plan Phase 6 gate,
#: QA skill "two temperatures"); a table row is measured data, not a default.
#: The pattern is deliberately tight -- a bare ``298`` must be the leading
#: element of a parenthesised row -- so that any other use of the number in
#: that file, an assignment or a default argument included, still fails.  It
#: does not accept ``298.15``: the fractional standard temperature is never
#: tabulated data, and
#: :func:`test_the_standard_temperature_literal_lives_only_in_constants`
#: forbids it everywhere outside ``constants.py``.
_NIST_TABLE_ROW = re.compile(r"^\s*\(298,\s")

#: The only file that exemption applies in.
_NIST_MODULE = "thermo/nist.py"


def _is_exempt_298(path: Path, line: str) -> bool:
    """True for a NIST table row in the thermochemistry table module."""
    relative = path.relative_to(REPO).as_posix()
    return relative.endswith(_NIST_MODULE) and bool(_NIST_TABLE_ROW.match(line))


def test_298_appears_only_in_constants():
    """QA skill 'two temperatures' trap: nothing may default to 298.15 K.

    ``thermo/nist.py`` may carry 298 as the temperature column of a NIST table
    row and nowhere else; see :data:`_NIST_TABLE_ROW`.
    """
    offenders = [
        f"{p.relative_to(REPO)}:{i}: {line.strip()}"
        for p in _source_files(exclude=frozenset({"constants.py"}))
        for i, line in enumerate(_read(p).splitlines(), 1)
        if "298" in line and not _is_exempt_298(p, line)
    ]
    assert not offenders, offenders


def test_the_nist_table_exemption_is_narrow():
    """Guard the exemption: only a leading temperature column may carry 298."""
    nist_path = SRC / "thermo" / "nist.py"
    assert _is_exempt_298(nist_path, "            (298, 28.84, 130.7, -0.00),")
    for line in [
        # 298.15 is never tabulated data; it is the default the trap is about.
        "    (298.15, 1.0, 2.0, 3.0),",
        "STANDARD_T = 298.15",
        "def g(t_k: float = 298.15) -> float:",
        "    temperature_k = 298.15",
        "    return cp * 298",
        "            (300, 28.85, 130.9, 0.05),  # was 298",
    ]:
        assert not _is_exempt_298(nist_path, line), line
    # ... and the exemption does not travel to any other module.
    assert not _is_exempt_298(
        SRC / "performance" / "thermal.py", "            (298, 1.0, 2.0, 3.0),"
    )


def test_the_nist_tables_are_the_only_298_in_the_package():
    """The exemption is currently used exactly twice, both H2 and NH3 rows.

    If a later phase adds a third, this test makes that a deliberate act.
    """
    exempted = [
        (p.relative_to(REPO).as_posix(), i)
        for p in _source_files(exclude=frozenset({"constants.py"}))
        for i, line in enumerate(_read(p).splitlines(), 1)
        if "298" in line and _is_exempt_298(p, line)
    ]
    assert len(exempted) == 2, exempted


def test_the_standard_temperature_literal_lives_only_in_constants():
    """Added by QA: 298.15 is the number the "two temperatures" trap is about.

    The NIST exemption above covers a bare ``298`` in a table's leading
    temperature column, and its regex would also accept ``298.15`` there.  The
    fractional standard temperature, however, is never tabulated data -- it is
    the room-temperature default that the Phase 6 gate forbids -- so it may
    appear nowhere outside ``constants.py``, the NIST module included.
    """
    offenders = [
        f"{p.relative_to(REPO)}:{i}: {line.strip()}"
        for p in _source_files(exclude=frozenset({"constants.py"}))
        for i, line in enumerate(_read(p).splitlines(), 1)
        if "298.15" in line
    ]
    assert not offenders, offenders


#: Assembled from fragments so that the QA skill's own audit grep over ``src/``
#: and ``tests/`` returns genuinely nothing rather than hitting this file.
_DRAFT_NAMES = re.compile(
    "|".join(
        [
            "main" + r"\.tex",
            "si" + "_render",
            "SI" + r"\.pdf",
            "PdNC-" + "Workflow-paper",
        ]
    )
)


def test_no_reference_to_the_pre_revision_drafts():
    """Work plan section 9.6: the published PDF is the only paper document."""
    searched = list(SRC.rglob("*.py"))
    searched += [REPO / "README.md"]
    searched += sorted((REPO / "tests").rglob("*.py"))
    searched += sorted((REPO / "docs").rglob("*.md"))
    searched += sorted((REPO / "scripts").rglob("*.py"))
    offenders = [
        str(p.relative_to(REPO))
        for p in searched
        if p.exists() and _DRAFT_NAMES.search(_read(p))
    ]
    assert not offenders, offenders


def test_the_draft_name_pattern_actually_fires():
    """Guard the guard."""
    for name in ["main" + ".tex", "si" + "_render.tex", "SI" + ".pdf"]:
        assert _DRAFT_NAMES.search(f"see the draft {name} for details"), name


#: Unseeded-randomness patterns.  Both spellings are unacceptable: the legacy
#: global ``np.random.*`` API, and ``np.random.default_rng()`` with no seed.
RANDOMNESS_PATTERNS = [
    r"np\.random\.default_rng\(\s*(None|seed\s*=\s*None)?\s*\)",
    r"np\.random\.(?!default_rng\b)",
    r"^\s*import\s+random\b",
    r"(?<![\w.])random\.(?:random|randint|choice|shuffle|uniform|gauss)\(",
]


def test_no_unseeded_random():
    """QA skill determinism check."""
    offenders = [
        f"{p.relative_to(REPO)}:{i}: {line.strip()}"
        for p in _source_files()
        for i, line in enumerate(_read(p).splitlines(), 1)
        for pat in RANDOMNESS_PATTERNS
        if re.search(pat, line)
    ]
    assert not offenders, offenders


def test_the_randomness_patterns_actually_fire():
    """Guard the guard: unseeded spellings caught, seeded ones allowed."""
    compiled = [re.compile(p) for p in RANDOMNESS_PATTERNS]
    for line in [
        "rng = np.random.default_rng()",
        "rng = np.random.default_rng(None)",
        "rng = np.random.default_rng(seed=None)",
        "x = np.random.rand(10)",
        "import random",
        "y = random.choice(items)",
    ]:
        assert any(rx.search(line) for rx in compiled), line
    for line in [
        "rng = np.random.default_rng(seed)",
        "rng = np.random.default_rng(20260912)",
    ]:
        assert not any(rx.search(line) for rx in compiled), line


def test_every_public_function_has_a_docstring():
    offenders = []
    for path in _source_files():
        tree = ast.parse(_read(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name.startswith("_"):
                    continue
                if ast.get_docstring(node) is None:
                    offenders.append(
                        f"{path.relative_to(REPO)}:{node.lineno} {node.name}"
                    )
    assert not offenders, offenders


def test_package_modules_declare_their_purpose():
    for path in _source_files():
        assert ast.get_docstring(ast.parse(_read(path))) is not None, path


# ---------------------------------------------------------------------------
# Every deliberate error is catchable as one family
# ---------------------------------------------------------------------------
#: ``errors.py`` defines the base itself, so it is not required to inherit it.
_ERROR_BASE_MODULE = "errors.py"

#: Private stubs the CLI converts to an exit code before it leaves the process.
#: ``_Unimplemented`` is caught by name in ``main`` and never escapes.
_ERROR_EXEMPT = frozenset({"_Unimplemented"})


def _error_classes() -> list[tuple[Path, str, list[str]]]:
    """Every ``class *Error`` defined under ``src/sacdip``, with its base names."""
    found: list[tuple[Path, str, list[str]]] = []
    for path in _source_files():
        if path.name == _ERROR_BASE_MODULE:
            continue
        tree = ast.parse(_read(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            if not (node.name.endswith("Error") or node.name in _ERROR_EXEMPT):
                continue
            bases = [ast.unparse(base) for base in node.bases]
            found.append((path, node.name, bases))
    return found


def test_there_are_error_classes_to_check():
    """Guard the guard: a rename that empties the scan must not pass silently."""
    assert len(_error_classes()) >= 13


@pytest.mark.parametrize(
    "name", [c[1] for c in _error_classes()], ids=[c[1] for c in _error_classes()]
)
def test_every_error_is_a_sacdip_error(name):
    """The CLI promises a ``sacdip: ...`` line, never a traceback, for these.

    It keeps that promise by catching ``SacdipError``.  An error class that does
    not inherit it -- directly, or through another error that does -- escapes as
    a traceback the first time a user hits it.  That is exactly how Phase 5's
    ``sacdip run`` broke on ``ScreenError``: it was a plain ``ValueError``, and
    ``_cmd_run`` caught only ``PipelineError``.

    Checked on the imported classes rather than on the source text, so that
    inheriting through an intermediate counts and a base renamed in one place
    cannot pass by spelling.  Every class here happens to inherit directly
    today: ``IntegrityError`` looked like an intermediate case and is not -- it
    is a *sibling* of ``SchemaError``, which is how this guard caught it.

    What this cannot see is an exception the package lets through without
    wrapping, such as ``sqlite3.DatabaseError`` from a corrupt database file.
    ``test_cli.py`` covers those from the outside, by exit code.
    """
    import importlib

    from sacdip.errors import SacdipError

    if name in _ERROR_EXEMPT:
        pytest.skip(name + " is a private CLI stub, converted to an exit code")

    path = next(p for p, n, _ in _error_classes() if n == name)
    module_name = "sacdip." + str(path.relative_to(SRC).with_suffix("")).replace("/", ".")
    cls = getattr(importlib.import_module(module_name), name)
    assert issubclass(cls, SacdipError), (
        module_name + "." + name + " does not inherit SacdipError, so the CLI "
        "cannot catch it and a user meets it as a traceback"
    )


def test_a_plain_value_error_is_not_caught_by_the_family():
    """The catch must not have widened into "swallow everything".

    A ``ValueError`` from a genuine bug has to keep reaching the user as a
    traceback; that is the difference between this and ``except Exception``.
    """
    from sacdip.errors import SacdipError

    assert not issubclass(ValueError, SacdipError)
    assert not issubclass(RuntimeError, SacdipError)
    assert issubclass(SacdipError, Exception)


#: Gas free energies the group's ORR baseline hard-codes in
#: ``mkm_analysis/ORR_MKM/base_model/grep_values.py``.  They were built from a
#: different set of DFT settings than ``performance.db`` holds -- ``dg_h2 =
#: -7.124`` cannot be rebuilt from the database's H2 row under any convention --
#: so importing one as a literal silently mixes two calculations.
BASELINE_GAS_LITERALS: tuple[str, ...] = ("7.124", "12.759", "12.839671")


def test_no_baseline_gas_free_energy_is_hard_coded():
    """Work plan Phase 6 gate: every gas reference is recomputed from the db.

    A string scan rather than a numeric one, because the failure this guards
    against is somebody pasting a number out of the baseline script to make a
    comparison come out -- and that arrives as a literal, spelled the same way.
    """
    offenders = [
        f"{p.relative_to(REPO)}:{i}: {line.strip()}"
        for p in _source_files()
        for i, line in enumerate(_read(p).splitlines(), 1)
        for literal in BASELINE_GAS_LITERALS
        if literal in line
    ]
    assert not offenders, offenders
