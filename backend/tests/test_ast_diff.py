"""C15 — AST diff.

`plan.md` §6.2 gate: **semantic changes on reformatted code == exactly 0.**
That is the claim the whole AST path exists to make, so it is tested first and
across every shipped language.
"""

from __future__ import annotations

import pytest

from app.diff.ast_diff import (
    DEFAULT_LANGUAGES,
    diff_code,
    language_for_extension,
    parse_source,
)

PY_ORIGINAL = '''
import os


class Service:
    def __init__(self, name):
        self.name = name

    def deliver(self, days):
        if days > 30:
            return False
        return True
'''

# Same program: reindented, re-wrapped, blank lines moved, comments added.
PY_REFORMATTED = '''
import os

class Service:

    def __init__(
        self,
        name
    ):
        # store the supplier name
        self.name = name
    def deliver(self, days):
        if days > 30:
            return False

        return True
'''

PY_BODY_CHANGED = '''
import os


class Service:
    def __init__(self, name):
        self.name = name

    def deliver(self, days):
        if days > 45:
            return False
        return True
'''

PY_SIGNATURE_CHANGED = '''
import os


class Service:
    def __init__(self, name):
        self.name = name

    def deliver(self, days, expedited):
        if days > 30:
            return False
        return True
'''

JS_ORIGINAL = """
function deliver(days) {
  if (days > 30) { return false; }
  return true;
}
"""

JS_REFORMATTED = """
function deliver(days)
{
    if (days > 30)
    {
        return false;
    }

    return true;
}
"""

JAVA_ORIGINAL = """
class Service {
  boolean deliver(int days) { return days <= 30; }
}
"""

JAVA_REFORMATTED = """
class Service
{
    boolean deliver(int days)
    {
        return days <= 30;
    }
}
"""

CS_ORIGINAL = """
class Service {
  public bool Deliver(int days) { return days <= 30; }
}
"""

CS_REFORMATTED = """
class Service
{
    public bool Deliver(int days)
    {
        return days <= 30;
    }
}
"""


def test_all_four_shipped_grammars_load():
    """plan.md OQ-8 — Python/Java/JS/C#. C# was the one flagged as needing
    confirmation in the language pack."""
    for lang in DEFAULT_LANGUAGES:
        root, ratio = parse_source("", lang)
        assert root is not None
        assert ratio <= 1.0


@pytest.mark.parametrize(
    "lang,before,after",
    [
        ("python", PY_ORIGINAL, PY_REFORMATTED),
        ("javascript", JS_ORIGINAL, JS_REFORMATTED),
        ("java", JAVA_ORIGINAL, JAVA_REFORMATTED),
        ("c_sharp", CS_ORIGINAL, CS_REFORMATTED),
    ],
)
def test_reformatted_code_yields_zero_semantic_changes(lang, before, after):
    """The C15 gate. A text diff reports every line here; we must report none."""
    result = diff_code(before, after, lang)
    assert not result.degraded, result.warning
    assert result.semantic_changes() == [], (
        f"{lang}: expected 0 semantic changes on reformatted-but-identical code, "
        f"got {[(c.kind, c.name) for c in result.semantic_changes()]}"
    )
    assert result.formatting_only is True
    assert len(result.changes) == 1
    assert result.changes[0].kind == "formatting_only"


def test_identical_source_yields_no_changes_at_all():
    result = diff_code(PY_ORIGINAL, PY_ORIGINAL, "python")
    assert result.changes == []
    assert result.formatting_only is False


def test_body_change_is_one_change_not_many_lines():
    result = diff_code(PY_ORIGINAL, PY_BODY_CHANGED, "python")
    kinds = [(c.kind, c.name) for c in result.changes]
    assert ("body_changed", "Service.deliver") in kinds
    assert len(result.semantic_changes()) == 1, kinds


def test_signature_change_is_classified_separately_from_body():
    result = diff_code(PY_ORIGINAL, PY_SIGNATURE_CHANGED, "python")
    kinds = {c.kind for c in result.semantic_changes()}
    assert "signature_changed" in kinds
    assert "body_changed" not in kinds


def test_added_and_deleted_declarations():
    added = PY_ORIGINAL + '''
    def cancel(self):
        return None
'''
    result = diff_code(PY_ORIGINAL, added, "python")
    assert any(c.kind == "added" for c in result.changes)

    reverse = diff_code(added, PY_ORIGINAL, "python")
    assert any(c.kind == "deleted" for c in reverse.changes)


def test_renamed_declaration():
    renamed = PY_ORIGINAL.replace("def deliver(", "def dispatch(")
    result = diff_code(PY_ORIGINAL, renamed, "python")
    kinds = {c.kind for c in result.semantic_changes()}
    assert kinds <= {"renamed", "signature_changed"}
    assert kinds


def test_syntax_error_degrades_to_a_warning_not_an_exception():
    """A Python file with a syntax error mid-edit is a common real input
    (§4.1.2). The honest path is text-diff fallback, not a 4xx."""
    broken = "def f(:\n  return ((((\n"
    result = diff_code(PY_ORIGINAL, broken, "python")
    assert result.degraded is True
    assert result.warning and "SYNTAX_UNAVAILABLE" in result.warning


def test_extension_to_language_mapping():
    assert language_for_extension(".py") == "python"
    assert language_for_extension(".cs") == "c_sharp"
    assert language_for_extension(".java") == "java"
    assert language_for_extension(".js") == "javascript"
    assert language_for_extension(".rs") is None
