"""The documentation build fails on reStructuredText that renders wrong without a warning.

Each test builds a one-page Sphinx project with the extension of ``docs/_ext`` and looks
at the warnings it emits: ``sphinx-build -W`` turns them into a failed build.
"""

from __future__ import annotations

import io
import textwrap
from pathlib import Path

import pytest
from sphinx.application import Sphinx

EXTENSIONS = Path(__file__).resolve().parents[1] / "docs" / "_ext"


def build(tmp_path: Path, page: str) -> list[str]:
    """The warnings about ``page`` emitted while building it as the only page of a project.

    Warnings about anything else are left out: a second Sphinx application in the same
    process warns that the nodes of the first are registered again.
    """
    source = tmp_path / "source"
    source.mkdir()
    (source / "conf.py").write_text(
        f'import sys\nsys.path.insert(0, {str(EXTENSIONS)!r})\nextensions = ["rendering_checks"]\n'
    )
    (source / "index.rst").write_text("Title\n=====\n\n" + textwrap.dedent(page))
    warnings = io.StringIO()
    app = Sphinx(
        srcdir=source,
        confdir=source,
        outdir=tmp_path / "out",
        doctreedir=tmp_path / "doctrees",
        buildername="dummy",
        status=None,
        warning=warnings,
        freshenv=True,
    )
    app.build()
    return [line for line in warnings.getvalue().splitlines() if "index.rst" in line]


def test_a_page_without_defects_builds_without_warnings(tmp_path):
    page = r"""
    MAP\@20 and nDCG\@k are escaped; P@1 is not an address.

    Math is in a role, :math:`\frac{a}{b} = \log_2 x_{u}`, or in a directive:

    .. math::

        \mathrm{AP@}k(u) = \frac{1}{x_u} \sum_{p=1}^{k} P@p(u)

    Code is a literal, ``k = 10``, or a block, where anything goes:

    .. code-block:: python

        total = "$" + r"\frac{a}{b}" + "``"

    A link, `the paper <https://example.org/>`_, and the address user@example.org.
    """
    assert build(tmp_path, page) == []


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("The value of MAP@20 is printed.", "mailto"),
        ("See :func: `recsyslearn.accuracy.map` for details.", "role"),
        ("Single backticks, `k`, render as a citation.", "single backticks"),
        (r"The ratio $\frac{a}{b}$ is shown as typed.", "LaTeX"),
        (r"The ratio \\frac{a}{b} is shown as typed.", "LaTeX"),
        ("An empty literal ``  `` is shown as typed.", "literal"),
    ],
    ids=[
        "mailto",
        "role-as-text",
        "single-backticks",
        "dollar-math",
        "latex-command",
        "empty-literal",
    ],
)
def test_a_silent_rendering_defect_is_a_warning_at_its_line(tmp_path, line, message):
    (warning,) = build(tmp_path, f"Some text.\n\n{line}\n")
    assert f"index.rst:6: WARNING: {message}".lower() in warning.lower()
