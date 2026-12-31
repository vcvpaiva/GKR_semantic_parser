"""Exercise the two dependency structures for mathematical imperatives."""
from types import SimpleNamespace

import pytest

from gkr import DepGraphToSemanticGraph
from gkr.parse import convert_ud2


def parse_let(subject, complement, *, clausal=False):
    # The student GUM parses use obj+xcomp. CoreNLP uses ccomp+nsubj.
    words = []

    def add(text, lemma, tag, head, relation):
        words.append(SimpleNamespace(id=len(words) + 1, text=text, lemma=lemma,
                                     xpos=tag, head=head, deprel=relation))

    terms = complement.split()
    head = 1 + len(subject.split(" and ")) * 2 + len(terms)
    add("Let", "let", "VB", 0, "root")
    first, *rest = subject.split(" and ")
    add(first, "we" if first == "I" else first.lower(), "NNS",
        head if clausal else 1, "nsubj" if clausal else "obj")
    if rest:
        add("and", "and", "CC", 4, "cc")
        add(rest[0], rest[0].lower(), "NN", 2, "conj")
    add("be", "be", "VB", head, "cop")
    for word in terms[:-1]:
        if word in ("a", "an", "the"):
            add(word, word, "DT", head, "det")
        elif word in ("locally", "finitely"):
            add(word, word, "RB", len(words) + 2, "advmod")
        else:
            add(word, word.lower(), "JJ", head, "amod")
    add(terms[-1], terms[-1].rstrip("s"), "NN", 1, "ccomp" if clausal else "xcomp")
    return convert_ud2(words)


@pytest.mark.parametrize("clausal", [True, False])
@pytest.mark.parametrize("subject, term, expected", [
    ("G and H", "groups", ("group(G)", "group(H)")),
    ("a and b", "finite groups", ("group(a)", "finite(carrier(a))", "group(b)", "finite(carrier(b))")),
    ("G", "a matrix Lie group", ("matrix_Lie_group(G)",)),
    ("G", "a finite group", ("group(G)", "finite(carrier(G))")),
    ("X", "a finite CW complex", ("CW_complex(X)", "finite(cells(X))")),
    ("X", "a locally compact space", ("space(X)", "locally_compact(X)")),
    ("G", "a finitely generated abelian group", ("group(G)", "abelian(G)", "finitely_generated(G)")),
    ("x", "a prime number", ("prime_number(x)",)),
    ("a", "a group", ("group(a)",)),
])
def test_scoped_assumptions(subject, term, expected, clausal):
    parsed = parse_let(subject, term, clausal=clausal)
    graph = DepGraphToSemanticGraph(mathematical=True).parse_to_graph(
        parsed, f"Let {subject} be {term}.")
    assert graph.declaration.assumptions == expected
    assert graph.declaration.context in {node.label for node in graph.context_graph.get_nodes()}
    assert sum(e.label == "imperative" for e in graph.context_graph.get_edges()) == 1
    contexts = graph.context_graph
    assert [n.label for n in contexts.get_nodes() if not contexts.get_in_edges(n)] == ["top"]
    assert parsed.token("2.0").tag == "NNS"


def test_name_and_parser_input():
    parsed = parse_let("I", "the unit interval")

    def parse(text):
        assert text == "Let I be the unit interval."
        return parsed

    converter = DepGraphToSemanticGraph(SimpleNamespace(parse=parse), mathematical=True)
    graph = converter.sentence_to_graph("Let $ I $ be the unit interval.")
    assert graph.declaration.symbols == ("I",)
    assert graph.declaration.definition == "unit_interval"
    assert graph.declaration.assumptions == ()
    assert parsed.token("2.0").lemma == "we"
    assert "I := unit_interval" in graph.display_as_string()


def test_opt_in_and_scope_guards():
    parsed = parse_let("G", "a group")
    assert DepGraphToSemanticGraph().parse_to_graph(parsed, "Let G be a group.").declaration is None
    converter = DepGraphToSemanticGraph(mathematical=True)
    assert converter.parse_to_graph(parsed, "Let G be a group and consider H.").declaration is None
    assert converter.parse_to_graph(parsed, "Let H be a group.").declaration is None
    pair = parse_let("G and H", "isomorphic")
    assert converter.parse_to_graph(pair, "Let G and H be isomorphic.").declaration is None


@pytest.mark.parametrize("attachment", ["1.0", "6.0"])
def test_exclude_adjunct(attachment):
    from gkr.parse import DepEdge, Token

    parsed = parse_let("G", "a finite group")
    parsed.tokens["7.0"] = Token("7.0", 7, "for", "for", "IN")
    parsed.tokens["8.0"] = Token("8.0", 8, "now", "now", "RB")
    parsed.edges.extend([DepEdge(attachment, "8.0", "nmod:for"), DepEdge("8.0", "7.0", "case")])
    graph = DepGraphToSemanticGraph(mathematical=True).parse_to_graph(
        parsed, "Let G be a finite group for now.")
    assert graph.declaration.term == "finite group"


def test_trailing_adverb_of_let():
    from gkr.parse import DepEdge, Token

    parsed = parse_let("G", "a finite group")
    parsed.tokens["7.0"] = Token("7.0", 7, "throughout", "throughout", "RB")
    parsed.edges.append(DepEdge("1.0", "7.0", "advmod"))
    graph = DepGraphToSemanticGraph(mathematical=True).parse_to_graph(
        parsed, "Let G be a finite group throughout.")
    assert graph.declaration.term == "finite group"
