"""Local assumptions and names introduced by simple mathematical imperatives."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Optional, TYPE_CHECKING

from .graph import ContextHeadEdge, ContextNode, ContextNodeContent, GraphLabels
from .parse import ParsedSentence

if TYPE_CHECKING:
    from .semantic_graph import SemanticGraph


@dataclass(frozen=True)
class Declaration:
    context: str
    symbols: tuple[str, ...]
    term: str
    assumptions: tuple[str, ...] = ()
    definition: Optional[str] = None

    def __str__(self):
        if self.definition:
            reading = f"{self.symbols[0]} := {self.definition}"
        elif self.assumptions:
            reading = " ∧ ".join(self.assumptions)
        else:
            reading = f"unresolved: {', '.join(self.symbols)} / {self.term}"
        return f"{self.context}: {reading}"


# Distribute only predicates known to apply to each conjunct individually.
_PLURALS = {
    "groups": "group",
    "Lie groups": "Lie group",
    "matrix Lie groups": "matrix Lie group",
    "finite groups": "finite group",
    "vector spaces": "vector space",
    "topological spaces": "topological space",
    "compactly generated topological spaces": "compactly generated topological space",
}

# Each entry licenses specific consequences. Multiword modifiers stay intact.
_READINGS = {
    "finite group": ("group({x})", "finite(carrier({x}))"),
    "finite abelian group": ("group({x})", "abelian({x})", "finite(carrier({x}))"),
    "abelian group": ("group({x})", "abelian({x})"),
    "finite CW complex": ("CW_complex({x})", "finite(cells({x}))"),
    "locally compact space": ("space({x})", "locally_compact({x})"),
    "locally compact topological space": ("topological_space({x})", "locally_compact({x})"),
    "locally compact Hausdorff topological space": (
        "topological_space({x})", "Hausdorff({x})", "locally_compact({x})"),
    "locally compact abelian topological group": (
        "topological_group({x})", "abelian({x})", "locally_compact({x})"),
    "finitely generated abelian group": ("group({x})", "abelian({x})", "finitely_generated({x})"),
}

_SYMBOL = r"(?:[A-Za-z]|\$\s*[A-Za-z]\s*\$)"
_LET = re.compile(
    rf"[Ll]et (?P<first>{_SYMBOL})(?: and (?P<second>{_SYMBOL}))? be "
    r"(?:(?P<article>a|an|the) )?(?P<term>[A-Za-z]+(?: [A-Za-z]+)*)\.?"
)


def match_declaration(sentence: str):
    match = _LET.fullmatch(" ".join(sentence.split()))
    if not match:
        return None
    if re.search(r"\b(and|or|if|then|that|which|such|not)\b", match["term"]):
        return None
    if match["second"]:
        if match["first"].strip("$ ") == match["second"].strip("$ "):
            return None
        if match["article"] or match["term"] not in _PLURALS:
            return None
    elif not match["article"]:
        return None
    return match


def _symbol_lemma(symbol: str) -> str:
    # The base GKR role mapper filters the article "a" by lemma alone.
    return "[a]" if symbol == "a" else symbol


def symbol_tokens(parsed: ParsedSentence, match) -> ParsedSentence:
    """Keep formula spelling even when the parser lemmatized I as a pronoun."""
    tokens = parsed.tokens.copy()
    for index, name in ((2, "first"), (4, "second")):
        if not match[name]:
            continue
        key = f"{index}.0"
        token = tokens.get(key)
        symbol = match[name].strip("$ ")
        if token and token.word.strip("$ ") == symbol:
            tokens[key] = replace(token, word=symbol, lemma=_symbol_lemma(symbol), tag="SYM")
    return replace(parsed, tokens=tokens)


def interpret(graph: SemanticGraph, match) -> Optional[Declaration]:
    """Check the two observed control patterns before binding a local symbol."""
    symbols = tuple(match[k].strip("$ ") for k in ("first", "second") if match[k])
    roles = graph.role_graph
    root = graph.root_node
    if root is None or root.label != "let_1":
        return None
    complements = [e for e in roles.get_out_edges(root)
                   if e.label in (GraphLabels.COMP, GraphLabels.XCOMP)]
    if len(complements) != 1:
        return None
    edge = complements[0]
    head = roles.get_end_node(edge)
    # GUM has let(obj, xcomp). CoreNLP often supplies ccomp with its own subject.
    if edge.label == GraphLabels.XCOMP:
        governor, relation = root, GraphLabels.OBJ
    else:
        governor, relation = head, GraphLabels.SUBJ
    bound = set()
    for role in roles.get_out_edges(governor):
        if role.label == relation:
            node = roles.get_end_node(role)
            members = [e.dest_vertex_id for e in roles.get_out_edges(node)
                       if e.label == GraphLabels.IS_ELEMENT]
            bound.update(members or [node.label])
    expected = {f"{_symbol_lemma(symbol)}_{index}" for symbol, index in zip(symbols, (2, 4))}
    if bound != expected:
        return None

    scope = f"ctx({head.label})"
    contexts = graph.context_graph
    links = [e for e in contexts.get_edges() if e.source_vertex_id == "ctx(let_1)"
             and e.dest_vertex_id == scope and e.label in (GraphLabels.VER, "let")]
    if not links:
        return None
    let_context = contexts.get_start_node(links[0])
    if not contexts.get_in_edges(let_context):
        let_context.label = "ctx(let_1)"
        imperative = ContextNode("ctx(imperative)", ContextNodeContent())
        graph.add_context_edge(ContextHeadEdge(GraphLabels.IMPERATIVE),
                               imperative, let_context)
        imperative.label = "top"
    if not any(e.label == GraphLabels.IMPERATIVE for e in contexts.get_in_edges(let_context)):
        return None

    # Keep only the nominal complement. Sentence-level adjuncts can follow it.
    first = 2 * len(symbols) + 2 + int(bool(match["article"]))
    positions = {node.content.position for node in graph.dependency_graph.get_out_reach(head)}
    words = match["term"].split()
    # CoreNLP sometimes attaches this temporal adjunct to the noun itself.
    if words[-2:] == ["for", "now"]:
        words = words[:-2]
    # A trailing adverb of let is outside the noun phrase.
    deps = graph.dependency_graph
    adverbs = {deps.get_end_node(edge).content.position
               for edge in deps.get_out_edges(root) if edge.label == "advmod"}
    while words and first + len(words) - 1 in adverbs:
        words.pop()
    span = range(first, first + len(words))
    if head.content.position not in span or not positions.issuperset(span):
        return None
    term = " ".join(words)
    # Only allow reviewed postnominal modifiers in simple declarations.
    if head.content.position != span[-1] and term != "manifold with boundary":
        return None
    if match["article"] == "the":
        name = "unit_interval" if term == "unit interval" else None
        return Declaration(scope, symbols, term, definition=name)
    if len(symbols) == 2:
        if term not in _PLURALS:
            return None
        term = _PLURALS[term]
    templates = _READINGS.get(term, (term.replace(" ", "_") + "({x})",))
    facts = tuple(template.format(x=s) for s in symbols for template in templates)
    return Declaration(scope, symbols, term, facts)
