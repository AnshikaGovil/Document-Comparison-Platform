"""C7 + C15 — tree-sitter parsing and GumTree-style AST differencing.

`design_document.md` §4.2.5. The headline behaviour, and the thing that justifies
the whole AST path:

> A file that is reformatted (indentation, line wrapping, brace style) but
> semantically unchanged produces **zero** semantic changes and one
> `formatting_only` change for the file. A text diff reports every line.

`plan.md` §6.2 makes that a hard gate — C15's target is *exactly 0* semantic
changes on reformatted code, not "few".

Three phases, per GumTree:

1. **Top-down.** Greedily match the largest isomorphic subtrees by structural
   hash. This anchors functions, classes and unchanged blocks immediately.
2. **Bottom-up.** Match parents whose children are already substantially matched
   (>50% by default), then run a fine-grained recovery pass inside them.
3. **Classify** the mapping into developer-meaningful changes: a method whose
   body changed but whose signature did not is `body_changed`, not 40 line
   changes.

Language-specific node-type mappings live in ``LANGUAGE_SPEC`` so that adding Go
or Rust is configuration plus a grammar, not engine code.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable

from .. import config

# --------------------------------------------------------------------------
# Language configuration (§4.2.5: "per-language config file, not engine code")
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LanguageSpec:
    """Which tree-sitter node types mean what, per language."""

    name: str
    declarations: frozenset[str]
    signature_fields: frozenset[str]
    body_fields: frozenset[str]
    #: Purely lexical nodes dropped when projecting the CST to a normalized AST.
    ignored: frozenset[str]
    identifier_types: frozenset[str]


_COMMENTS = frozenset({"comment", "line_comment", "block_comment"})

LANGUAGE_SPEC: dict[str, LanguageSpec] = {
    "python": LanguageSpec(
        name="python",
        declarations=frozenset({"function_definition", "class_definition",
                                "decorated_definition"}),
        signature_fields=frozenset({"name", "parameters", "return_type",
                                    "superclasses"}),
        body_fields=frozenset({"body"}),
        ignored=_COMMENTS,
        identifier_types=frozenset({"identifier", "dotted_name"}),
    ),
    "java": LanguageSpec(
        name="java",
        declarations=frozenset({"class_declaration", "interface_declaration",
                                "method_declaration", "constructor_declaration",
                                "enum_declaration", "record_declaration"}),
        signature_fields=frozenset({"name", "parameters", "type",
                                    "type_parameters", "superclass",
                                    "interfaces", "modifiers"}),
        body_fields=frozenset({"body"}),
        ignored=_COMMENTS,
        identifier_types=frozenset({"identifier", "type_identifier"}),
    ),
    "javascript": LanguageSpec(
        name="javascript",
        declarations=frozenset({"function_declaration", "class_declaration",
                                "method_definition", "generator_function_declaration",
                                "lexical_declaration"}),
        signature_fields=frozenset({"name", "parameters"}),
        body_fields=frozenset({"body"}),
        ignored=_COMMENTS,
        identifier_types=frozenset({"identifier", "property_identifier"}),
    ),
    "typescript": LanguageSpec(
        name="typescript",
        declarations=frozenset({"function_declaration", "class_declaration",
                                "method_definition", "interface_declaration",
                                "type_alias_declaration"}),
        signature_fields=frozenset({"name", "parameters", "return_type",
                                    "type_parameters"}),
        body_fields=frozenset({"body"}),
        ignored=_COMMENTS,
        identifier_types=frozenset({"identifier", "property_identifier",
                                    "type_identifier"}),
    ),
    "c_sharp": LanguageSpec(
        name="c_sharp",
        declarations=frozenset({"class_declaration", "interface_declaration",
                                "method_declaration", "constructor_declaration",
                                "struct_declaration", "record_declaration",
                                "property_declaration"}),
        signature_fields=frozenset({"name", "parameters", "type",
                                    "type_parameters", "modifiers", "bases"}),
        body_fields=frozenset({"body"}),
        ignored=_COMMENTS,
        identifier_types=frozenset({"identifier"}),
    ),
}

#: `plan.md` OQ-8 — the four languages that ship first. C# is confirmed present
#: in tree-sitter-language-pack, so the design's Python/Java/JS/C# set stands.
DEFAULT_LANGUAGES = ("python", "java", "javascript", "c_sharp")

#: Map our language ids to tree-sitter-language-pack grammar names.
_GRAMMAR_NAME = {
    "python": "python",
    "java": "java",
    "javascript": "javascript",
    "typescript": "typescript",
    "c_sharp": "csharp",
}

_EXT_LANGUAGE = {
    ".py": "python",
    ".java": "java",
    ".js": "javascript",
    ".mjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".cs": "c_sharp",
}


def language_for_extension(ext: str) -> str | None:
    return _EXT_LANGUAGE.get(ext.lower())


# --------------------------------------------------------------------------
# Normalized AST
# --------------------------------------------------------------------------


@dataclass
class AstNode:
    """A CST node projected to a normalized AST.

    ``value`` carries the source text only for identifier-like leaves. That is
    the whole trick behind format-insensitivity: whitespace, line breaks and
    brace placement never become node content, so a reformat cannot change the
    tree.
    """

    type: str
    value: str | None = None
    start_byte: int = 0
    end_byte: int = 0
    start_row: int = 0
    field_name: str | None = None
    children: list["AstNode"] = field(default_factory=list)
    parent: "AstNode | None" = field(default=None, repr=False, compare=False)
    _hash: str | None = field(default=None, repr=False, compare=False)
    _size: int | None = field(default=None, repr=False, compare=False)

    def structural_hash(self) -> str:
        """Isomorphic-subtree key for the top-down phase."""
        if self._hash is None:
            payload = f"{self.type}\x1f{self.value or ''}\x1f" + "".join(
                c.structural_hash() for c in self.children
            )
            self._hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
        return self._hash

    def size(self) -> int:
        if self._size is None:
            self._size = 1 + sum(c.size() for c in self.children)
        return self._size

    def walk(self) -> Iterable["AstNode"]:
        yield self
        for c in self.children:
            yield from c.walk()

    def child_by_field(self, name: str) -> "AstNode | None":
        for c in self.children:
            if c.field_name == name:
                return c
        return None

    def qualified_name(self, spec: LanguageSpec) -> str:
        """Human-facing identity of a declaration, e.g. ``Foo.bar``."""
        parts: list[str] = []
        cur: AstNode | None = self
        while cur is not None:
            if cur.type in spec.declarations:
                name = cur.child_by_field("name")
                if name is not None and name.value:
                    parts.append(name.value)
            cur = cur.parent
        return ".".join(reversed(parts)) or self.type


class SyntaxUnavailable(RuntimeError):
    """Maps to the `SYNTAX_UNAVAILABLE` warning (Appendix B) — a *warning*, not
    an error. A Python file with a syntax error mid-edit is a common real input;
    the honest degradation is plain-text diffing, not a 4xx."""


def _load_parser(language: str):
    try:
        from tree_sitter_language_pack import get_parser
    except ImportError as exc:  # pragma: no cover
        raise SyntaxUnavailable(f"tree-sitter-language-pack unavailable: {exc}") from exc

    grammar = _GRAMMAR_NAME.get(language)
    if grammar is None:
        raise SyntaxUnavailable(f"no grammar configured for {language!r}")
    try:
        return get_parser(grammar)
    except Exception as exc:  # pragma: no cover - grammar load failure
        raise SyntaxUnavailable(f"grammar {grammar!r} failed to load: {exc}") from exc


def parse_source(source: str, language: str) -> tuple[AstNode, float]:
    """Parse to a normalized AST. Returns (root, error_node_ratio).

    §4.1.2: accept the parse if the error-node ratio is below 5%, otherwise the
    caller should fall back to plain-text diffing and flag `syntax_unavailable`.
    """
    spec = LANGUAGE_SPEC.get(language)
    if spec is None:
        raise SyntaxUnavailable(f"unsupported language {language!r}")

    parser = _load_parser(language)
    tree = parser.parse(source.encode("utf-8"))

    total = 0
    errors = 0

    def convert(ts_node: Any, field_name: str | None, parent: AstNode | None) -> AstNode | None:
        nonlocal total, errors
        if ts_node.type in spec.ignored:
            return None
        total += 1
        if ts_node.type == "ERROR" or ts_node.is_missing:
            errors += 1

        node = AstNode(
            type=ts_node.type,
            start_byte=ts_node.start_byte,
            end_byte=ts_node.end_byte,
            start_row=ts_node.start_point[0],
            field_name=field_name,
            parent=parent,
        )
        if ts_node.type in spec.identifier_types or ts_node.child_count == 0:
            text = source.encode("utf-8")[ts_node.start_byte:ts_node.end_byte]
            decoded = text.decode("utf-8", "replace")
            # Anonymous punctuation leaves ("{", ";") carry no information the
            # diff should react to; named leaves (identifiers, literals) do.
            if ts_node.is_named:
                node.value = decoded

        for i in range(ts_node.child_count):
            child = ts_node.child(i)
            child_field = ts_node.field_name_for_child(i)
            converted = convert(child, child_field, node)
            if converted is not None:
                node.children.append(converted)
        return node

    root = convert(tree.root_node, None, None)
    if root is None:  # pragma: no cover
        raise SyntaxUnavailable("empty parse")
    ratio = (errors / total) if total else 1.0
    return root, ratio


# --------------------------------------------------------------------------
# GumTree matching
# --------------------------------------------------------------------------


@dataclass
class Mapping:
    a_to_b: dict[int, AstNode] = field(default_factory=dict)
    b_to_a: dict[int, AstNode] = field(default_factory=dict)

    def add(self, a: AstNode, b: AstNode) -> None:
        self.a_to_b[id(a)] = b
        self.b_to_a[id(b)] = a

    def has_a(self, a: AstNode) -> bool:
        return id(a) in self.a_to_b

    def has_b(self, b: AstNode) -> bool:
        return id(b) in self.b_to_a

    def get(self, a: AstNode) -> AstNode | None:
        return self.a_to_b.get(id(a))


def _top_down(root_a: AstNode, root_b: AstNode, mapping: Mapping) -> None:
    """Phase 1 — greedy largest-isomorphic-subtree match by structural hash.

    Processed largest-first so that a whole unchanged class is matched as one
    unit rather than being consumed piecemeal by its own leaves.
    """
    by_hash_b: dict[str, list[AstNode]] = {}
    for n in root_b.walk():
        by_hash_b.setdefault(n.structural_hash(), []).append(n)

    candidates = sorted(root_a.walk(), key=lambda n: -n.size())
    for a in candidates:
        if mapping.has_a(a):
            continue
        bucket = by_hash_b.get(a.structural_hash())
        if not bucket:
            continue
        for b in bucket:
            if mapping.has_b(b):
                continue
            # Match the whole isomorphic subtree, node for node.
            for na, nb in zip(a.walk(), b.walk()):
                if not mapping.has_a(na) and not mapping.has_b(nb):
                    mapping.add(na, nb)
            break


def _dice(a: AstNode, b: AstNode, mapping: Mapping) -> float:
    """Fraction of a's descendants already mapped into b's subtree."""
    b_ids = {id(n) for n in b.walk()}
    common = sum(
        1
        for n in a.walk()
        if n is not a and mapping.has_a(n) and id(mapping.a_to_b[id(n)]) in b_ids
    )
    denom = max(a.size() - 1, b.size() - 1)
    return (common / denom) if denom else 0.0


def _bottom_up(root_a: AstNode, root_b: AstNode, mapping: Mapping) -> None:
    """Phase 2 — match parents whose children are substantially matched."""
    unmatched_b = [n for n in root_b.walk() if not mapping.has_b(n)]
    for a in sorted(
        (n for n in root_a.walk() if not mapping.has_a(n)), key=lambda n: -n.size()
    ):
        best: AstNode | None = None
        best_score = config.AST_BOTTOM_UP_MIN_CHILD_MATCH
        for b in unmatched_b:
            if mapping.has_b(b) or b.type != a.type:
                continue
            score = _dice(a, b, mapping)
            if score > best_score:
                best, best_score = b, score
        if best is not None:
            mapping.add(a, best)


def match_asts(root_a: AstNode, root_b: AstNode) -> Mapping:
    mapping = Mapping()
    _top_down(root_a, root_b, mapping)
    _bottom_up(root_a, root_b, mapping)
    return mapping


# --------------------------------------------------------------------------
# Classification into developer-meaningful changes
# --------------------------------------------------------------------------


@dataclass
class CodeChange:
    kind: str  # added | deleted | moved | renamed | signature_changed |
    #            body_changed | formatting_only
    name: str
    node_type: str
    line_a: int | None = None
    line_b: int | None = None
    detail: str = ""


@dataclass
class AstDiffResult:
    changes: list[CodeChange] = field(default_factory=list)
    formatting_only: bool = False
    degraded: bool = False
    warning: str | None = None
    nodes_a: int = 0
    nodes_b: int = 0
    matched: int = 0

    def semantic_changes(self) -> list[CodeChange]:
        return [c for c in self.changes if c.kind != "formatting_only"]

    def structural_similarity(self) -> float:
        denom = max(self.nodes_a, self.nodes_b)
        return (self.matched / denom) if denom else 1.0


def _declarations(root: AstNode, spec: LanguageSpec) -> list[AstNode]:
    return [n for n in root.walk() if n.type in spec.declarations]


def _subtree_signature(node: AstNode, spec: LanguageSpec) -> str:
    parts = []
    for f in sorted(spec.signature_fields):
        child = node.child_by_field(f)
        parts.append(f"{f}={child.structural_hash() if child else ''}")
    return "|".join(parts)


def _subtree_body(node: AstNode, spec: LanguageSpec) -> str:
    parts = []
    for f in sorted(spec.body_fields):
        child = node.child_by_field(f)
        parts.append(f"{f}={child.structural_hash() if child else ''}")
    return "|".join(parts)


def diff_code(source_a: str, source_b: str, language: str) -> AstDiffResult:
    """Full C15 path: parse both sides, match, classify."""
    spec = LANGUAGE_SPEC.get(language)
    if spec is None:
        return AstDiffResult(degraded=True, warning="SYNTAX_UNAVAILABLE")

    try:
        root_a, err_a = parse_source(source_a, language)
        root_b, err_b = parse_source(source_b, language)
    except SyntaxUnavailable as exc:
        return AstDiffResult(degraded=True, warning=f"SYNTAX_UNAVAILABLE: {exc}")

    if max(err_a, err_b) > config.CODE_ERROR_NODE_RATIO_MAX:
        return AstDiffResult(
            degraded=True,
            warning=(
                f"SYNTAX_UNAVAILABLE: error-node ratio "
                f"{max(err_a, err_b):.1%} exceeds "
                f"{config.CODE_ERROR_NODE_RATIO_MAX:.0%}; fall back to text diff"
            ),
        )

    mapping = match_asts(root_a, root_b)
    result = AstDiffResult(
        nodes_a=root_a.size(),
        nodes_b=root_b.size(),
        matched=len(mapping.a_to_b),
    )

    decls_a = _declarations(root_a, spec)
    decls_b = _declarations(root_b, spec)
    matched_b: set[int] = set()

    # Verdicts are collected before they are emitted, because a change to a
    # method necessarily also changes the enclosing class's body subtree hash.
    # Reporting both would be exactly the double-counting §4.2.5 rules out — the
    # user wants "Service.deliver body changed", not that plus "Service body
    # changed". So an ancestor's `body_changed` is suppressed once a nested
    # declaration already accounts for the edit.
    verdicts: list[tuple[AstNode, CodeChange]] = []
    #: A-side declarations whose change is already explained by something nested.
    explained_by_descendant: set[int] = set()

    def _mark_ancestors(node: AstNode | None) -> None:
        cur = node.parent if node else None
        while cur is not None:
            if cur.type in spec.declarations:
                explained_by_descendant.add(id(cur))
            cur = cur.parent

    for a in decls_a:
        b = mapping.get(a)
        if b is None or b.type not in spec.declarations:
            verdicts.append((
                a,
                CodeChange(
                    kind="deleted",
                    name=a.qualified_name(spec),
                    node_type=a.type,
                    line_a=a.start_row + 1,
                ),
            ))
            _mark_ancestors(a)
            continue
        matched_b.add(id(b))

        name_a = a.child_by_field("name")
        name_b = b.child_by_field("name")
        renamed = (
            name_a is not None
            and name_b is not None
            and name_a.value != name_b.value
        )
        sig_changed = _subtree_signature(a, spec) != _subtree_signature(b, spec)
        body_changed = _subtree_body(a, spec) != _subtree_body(b, spec)

        if renamed:
            verdicts.append((
                a,
                CodeChange(
                    kind="renamed",
                    name=a.qualified_name(spec),
                    node_type=a.type,
                    line_a=a.start_row + 1,
                    line_b=b.start_row + 1,
                    detail=f"{name_a.value} -> {name_b.value}",
                ),
            ))
            _mark_ancestors(a)
        elif sig_changed:
            verdicts.append((
                a,
                CodeChange(
                    kind="signature_changed",
                    name=a.qualified_name(spec),
                    node_type=a.type,
                    line_a=a.start_row + 1,
                    line_b=b.start_row + 1,
                ),
            ))
            _mark_ancestors(a)
        elif body_changed:
            # One change for the declaration, not 40 line changes.
            verdicts.append((
                a,
                CodeChange(
                    kind="body_changed",
                    name=a.qualified_name(spec),
                    node_type=a.type,
                    line_a=a.start_row + 1,
                    line_b=b.start_row + 1,
                ),
            ))
            _mark_ancestors(a)
        elif a.start_row != b.start_row and _declaration_order(a, decls_a) != _declaration_order(b, decls_b):
            verdicts.append((
                a,
                CodeChange(
                    kind="moved",
                    name=a.qualified_name(spec),
                    node_type=a.type,
                    line_a=a.start_row + 1,
                    line_b=b.start_row + 1,
                ),
            ))
            _mark_ancestors(a)

    for b in decls_b:
        if id(b) in matched_b or mapping.has_b(b):
            continue
        result.changes.append(
            CodeChange(
                kind="added",
                name=b.qualified_name(spec),
                node_type=b.type,
                line_b=b.start_row + 1,
            )
        )
        # The A-side ancestor of an addition also has a changed body; suppress it.
        cur = b.parent
        while cur is not None:
            if cur.type in spec.declarations:
                counterpart = mapping.b_to_a.get(id(cur))
                if counterpart is not None:
                    explained_by_descendant.add(id(counterpart))
            cur = cur.parent

    for node, change in verdicts:
        if change.kind == "body_changed" and id(node) in explained_by_descendant:
            continue
        result.changes.append(change)

    result.changes.sort(key=lambda c: (c.line_a or c.line_b or 0, c.name))

    # The headline behaviour: identical ASTs, differing text -> exactly one
    # formatting_only change for the file and zero semantic changes.
    if not result.changes and root_a.structural_hash() == root_b.structural_hash():
        if source_a != source_b:
            result.formatting_only = True
            result.changes.append(
                CodeChange(
                    kind="formatting_only",
                    name="<file>",
                    node_type="program",
                    detail="AST-identical; text differs",
                )
            )
    return result


def _declaration_order(node: AstNode, decls: list[AstNode]) -> int:
    try:
        return decls.index(node)
    except ValueError:  # pragma: no cover
        return -1
