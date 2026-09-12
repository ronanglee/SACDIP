"""Repository hygiene rules from the work plan (sections 2 and 9) and the QA skill.

These are automated so that the universal QA checks cannot silently regress in a
later phase.  Every rule here mirrors a bullet in
``.claude/skills/sacdip-qa/SKILL.md``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "sacdip"
REPO = Path(__file__).resolve().parents[1]


def _source_files(exclude: set[str] = frozenset()) -> list[Path]:
    return sorted(p for p in SRC.rglob("*.py") if p.name not in exclude)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_there_are_source_files():
    assert _source_files(), "no python sources found under src/sacdip"


@pytest.mark.parametrize(
    "pattern",
    [
        r"/home/",
        r"[A-Za-z]:\\\\",       # a Windows drive letter followed by a backslash
        r"\.\./\.\./",
        r"/dtu/",
        r"\\wsl",
    ],
)
def test_no_absolute_or_escaping_paths_in_src(pattern):
    """Work plan section 2: no absolute paths.  Everything comes from input or db."""
    rx = re.compile(pattern)
    offenders = [
        f"{p.relative_to(REPO)}:{i}"
        for p in _source_files()
        for i, line in enumerate(_read(p).splitlines(), 1)
        if rx.search(line)
    ]
    assert not offenders, offenders


def test_matplotlib_only_in_plotting_and_report():
    """Work plan section 9.3: compute and plot are separate."""
    allowed = {"plotting.py", "report.py"}
    offenders = [
        str(p.relative_to(REPO))
        for p in _source_files()
        if p.name not in allowed and re.search(r"^\s*(import|from)\s+matplotlib", _read(p), re.M)
    ]
    assert not offenders, offenders


def test_no_latex_text_rendering():
    offenders = [
        str(p.relative_to(REPO))
        for p in _source_files()
        if "text.usetex" in _read(p)
    ]
    assert not offenders, offenders


def test_no_sample_specific_literals_outside_constants():
    """Work plan section 9.1: no hard-coded structure names, energies or peaks.

    The numbers below are Pd-N-C sample values (binding energies, chemical
    potentials, the XANES calibration shift, the fitted sigma).  They belong in
    the input file or the database, never in package code.
    """
    forbidden = {
        r"\bPdN4C": "structure name",
        r"\bPd4N3C": "structure name",
        r"\bCoPc\b": "structure name",
        r"(?<![\d.])398\.2(?![\d])": "experimental pyridinic reference peak",
        r"(?<![\d.])397\.9(?![\d])": "metal-free pyridinic reference peak",
        r"(?<![\d.])400\.8(?![\d])": "experimental graphitic reference peak",
        r"(?<![\d.])-1\.96(?![\d])": "mu_Pd",
        r"(?<![\d.])0\.58(?![\d])": "fitted sigma of the Pd case",
        r"(?<![\d.])2\.6(?![\d])": "NH3 richness n of the Pd case",
        r"(?<![\d.])5\.67(?![\d])": "mu_N of the Pd case",
    }
    offenders = []
    for path in _source_files(exclude={"constants.py"}):
        text = _read(path)
        for pattern, what in forbidden.items():
            for i, line in enumerate(text.splitlines(), 1):
                if re.search(pattern, line):
                    offenders.append(f"{path.relative_to(REPO)}:{i} ({what}): {line.strip()}")
    assert not offenders, offenders


def test_298_appears_only_in_constants():
    """QA skill 'two temperatures' trap: nothing may default to 298.15 K."""
    offenders = [
        f"{p.relative_to(REPO)}:{i}: {line.strip()}"
        for p in _source_files(exclude={"constants.py"})
        for i, line in enumerate(_read(p).splitlines(), 1)
        if "298" in line
    ]
    assert not offenders, offenders


def test_no_reference_to_the_pre_revision_drafts():
    """Work plan section 9.6: the published PDF is the only paper document."""
    forbidden = re.compile(r"main\.tex|si_render|SI\.pdf|PdNC-Workflow-paper")
    searched = list(SRC.rglob("*.py"))
    searched += [REPO / "README.md"]
    searched += [
        q for q in sorted((REPO / "tests").rglob("*.py")) if q != Path(__file__).resolve()
    ]  # this file names the drafts in order to forbid them
    searched += sorted((REPO / "docs").rglob("*.md"))
    offenders = [
        str(p.relative_to(REPO))
        for p in searched
        if p.exists() and forbidden.search(_read(p))
    ]
    assert not offenders, offenders


def test_no_unseeded_random():
    """QA skill determinism check."""
    offenders = [
        f"{p.relative_to(REPO)}:{i}"
        for p in _source_files()
        for i, line in enumerate(_read(p).splitlines(), 1)
        if re.search(r"np\.random\.(?!default_rng\()", line)
    ]
    assert not offenders, offenders


def test_every_public_function_has_a_docstring():
    import ast

    offenders = []
    for path in _source_files():
        tree = ast.parse(_read(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name.startswith("_"):
                    continue
                if ast.get_docstring(node) is None:
                    offenders.append(f"{path.relative_to(REPO)}:{node.lineno} {node.name}")
    assert not offenders, offenders


def test_package_modules_declare_their_purpose():
    for path in _source_files():
        import ast

        assert ast.get_docstring(ast.parse(_read(path))) is not None, path
