"""Warn about reStructuredText that renders wrong without a warning of its own.

docutils accepts some mistakes silently and renders them as something else: ``MAP@20``
becomes an email link, a role with a stray space is shown as text, LaTeX outside a math
role loses its backslashes. This extension inspects every resolved document and emits a
warning, located at the source line, for each of these defects, so that
``sphinx-build -W`` fails on them. The rules behind it are in
the section "reStructuredText" of ``docs/development/writing.md``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from docutils import nodes
from sphinx.util import logging

if TYPE_CHECKING:
    from sphinx.application import Sphinx

logger = logging.getLogger(__name__)

#: Nodes whose text is shown as written, where markup characters are expected.
VERBATIM = (nodes.FixedTextElement, nodes.literal, nodes.math, nodes.raw, nodes.comment)

#: A role whose markup did not parse: ``:func:`` left in the text.
ROLE_AS_TEXT = re.compile(r"(?<![\w:]):[a-z][\w+-]*(?::[a-z][\w+-]*)?:(?=`|\s*$)")

#: LaTeX that reached the text: a command, ``$...$`` delimiters, or a script in braces.
LATEX = re.compile(r"\\[A-Za-z]+|\$[^$\s][^$]*\$|[_^]\{|\bfrac\{")


def check_doctree(app: Sphinx, doctree: nodes.document, docname: str) -> None:
    """Emit a warning for every silent rendering defect of ``doctree``."""
    for node in doctree.findall(nodes.reference):
        if node.get("refuri", "").startswith("mailto:") and node.astext() == node[
            "refuri"
        ].removeprefix("mailto:"):
            # An address written as such stays a link; only the autolinked ones are checked.
            if re.search(r"\.[A-Za-z]{2,}$", node.astext()):
                continue
            warn(node, f"mailto link from {node.astext()!r}: escape the @ as '\\@'")
    for node in doctree.findall(nodes.title_reference):
        before = node.previous_sibling()
        if isinstance(before, nodes.Text) and ROLE_AS_TEXT.search(str(before)):
            continue
        warn(node, f"single backticks around {node.astext()!r} render as a citation")
    for node in doctree.findall(nodes.Text):
        if any(isinstance(parent, VERBATIM) for parent in ancestors(node)):
            continue
        text = str(node)
        if ROLE_AS_TEXT.search(text):
            warn(node, f"role shown as text in {text.strip()!r}")
        if LATEX.search(text):
            warn(node, f"LaTeX outside math in {text.strip()!r}")
        if "``" in text:
            warn(node, f"literal shown as text in {text.strip()!r}")


def ancestors(node: nodes.Node) -> list[nodes.Node]:
    """The parents of ``node``, from the nearest to the document."""
    found = []
    while node.parent is not None:
        node = node.parent
        found.append(node)
    return found


def warn(node: nodes.Node, message: str) -> None:
    """A warning located at the source line of ``node`` or of its nearest parent with one."""
    located = next((n for n in [node, *ancestors(node)] if n.line), node)
    logger.warning(message, location=located, type="rendering")


def setup(app: Sphinx) -> dict[str, object]:
    """Register the checks with Sphinx."""
    app.connect("doctree-resolved", check_doctree)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
