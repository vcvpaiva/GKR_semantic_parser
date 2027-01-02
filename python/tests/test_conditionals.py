"""Logical scope of ordinary conditional clauses."""
import pytest

from gkr.parse import DepEdge, ParsedSentence, Token


def parse(words, edges, root):
    tokens = {str(i): Token(str(i), i, word, word.lower(), tag)
              for i, (word, tag) in enumerate(words, 1)}
    return ParsedSentence(tokens, [DepEdge(str(a), str(b), rel) for a, rel, b in edges], str(root))


def targets(contexts, node, relation):
    return [contexts.get_end_node(e) for e in contexts.get_out_edges(node) if e.label == relation]


def test_if_first(converter):
    parsed = parse([("If", "IN"), ("A", "NNP"), ("holds", "VBZ"), ("B", "NNP"), ("follows", "VBZ")],
                   [(5, "advcl", 3), (3, "mark", 1), (3, "nsubj", 2), (5, "nsubj", 4)], 5)
    graph = converter.parse_to_graph(parsed, "If A holds, B follows.")
    con = graph.context_graph
    root, = [n for n in con.get_nodes() if not con.get_in_edges(n)]
    assert targets(con, root, "antecedent")[0].label == "ctx(holds_3)"
    assert targets(con, root, "consequent")[0].label == "ctx(follows_5)"
    assert "antecedent" in graph.display_as_string()
    assert set(con.get_edges()) <= set(graph.distr_graph.get_edges())


@pytest.mark.parametrize("coord", ["and", "or"])
def test_coordinated_premise_with_local_negation(converter, coord):
    # The enhanced parse propagates advcl:if to both conjuncts.
    parsed = parse([("S", "NNP"), ("is", "VBZ"), ("perfect", "JJ"), ("if", "IN"),
                    ("it", "PRP"), ("is", "VBZ"), ("closed", "VBN"), (coord, "CC"),
                    ("contains", "VBZ"), ("no", "DT"), ("isolated", "JJ"), ("points", "NNS")],
                   [(3, "nsubj", 1), (3, "cop", 2), (3, "advcl:if", 7), (7, "mark", 4),
                    (7, "nsubjpass", 5), (7, "auxpass", 6), (7, "cc", 8), (7, "conj:" + coord, 9),
                    (3, "advcl:if", 9), (9, "nsubj", 5), (9, "dobj", 12), (12, "neg", 10),
                    (12, "amod", 11)], 3)
    graph = converter.parse_to_graph(parsed, f"S is perfect if it is closed {coord} contains no isolated points.")
    con = graph.context_graph
    root, = [n for n in con.get_nodes() if not con.get_in_edges(n)]
    premise, = targets(con, root, "antecedent")
    conclusion, = targets(con, root, "consequent")
    assert conclusion.label == "ctx(perfect_3)"
    closed, negative = targets(con, premise, "coord_" + coord)
    assert closed.label == "ctx(closed_7)"
    assert targets(con, negative, "antiveridical")[0].label == "ctx(contains_9)"
    assert not targets(con, root, "veridical")
    assert len(con.get_out_edges(root)) == 2


@pytest.mark.parametrize("words, relation", [
    ("if", "ccomp"), ("only if", "advcl:if"), ("if and only if", "advcl:if"),
])
def test_other_if_constructions_are_not_plain_implications(converter, words, relation):
    markers = words.split()
    last = 2 + len(markers)
    parsed = parse([("ask", "VB")] + [(word, "IN") for word in markers] + [("ready", "JJ")],
                   [(1, relation, last)] + [(last, "mark", i) for i in range(2, last)], 1)
    graph = converter.parse_to_graph(parsed, f"ask {words} ready")
    assert not any(e.label == "antecedent" for e in graph.context_graph.get_edges())


def test_embedding_takes_the_whole_implication(converter):
    parsed = parse([("We", "PRP"), ("say", "VBP"), ("X", "NNP"), ("is", "VBZ"),
                    ("inconsistent", "JJ"), ("if", "IN"), ("it", "PRP"), ("is", "VBZ"),
                    ("not", "RB"), ("consistent", "JJ")],
                   [(2, "nsubj", 1), (2, "ccomp", 5), (5, "nsubj", 3), (5, "cop", 4),
                    (5, "advcl:if", 10), (10, "mark", 6), (10, "nsubj", 7), (10, "cop", 8),
                    (10, "neg", 9)], 2)
    graph = converter.parse_to_graph(parsed, "We say X is inconsistent if it is not consistent.")
    con = graph.context_graph
    root, = [n for n in con.get_nodes() if not con.get_in_edges(n)]
    implication, = targets(con, root, "veridical")
    premise, = targets(con, implication, "antecedent")
    assert premise.label == "ctx(not_9)"
    assert targets(con, implication, "consequent")[0].label == "ctx(inconsistent_5)"


@pytest.mark.parametrize("verb, relation", [("make-believe", "antiveridical"),
                                            ("pretend", "averidical")])
def test_embedding_scopes_over_conditional(converter, verb, relation):
    parsed = parse([("Alice", "NNP"), ("pretends", "VBZ"), ("if", "IN"), ("Bob", "NNP"),
                    ("calls", "VBZ"), ("she", "PRP"), ("is", "VBZ"), ("asleep", "JJ")],
                   [(2, "nsubj", 1), (2, "ccomp", 8), (8, "advcl:if", 5), (5, "mark", 3),
                    (5, "nsubj", 4), (8, "nsubj", 6), (8, "cop", 7)], 2)
    parsed.tokens["2"].lemma = verb
    graph = converter.parse_to_graph(parsed, "Alice pretends that if Bob calls, she is asleep.")
    con = graph.context_graph
    root, = [n for n in con.get_nodes() if not con.get_in_edges(n)]
    implication, = targets(con, root, relation)
    assert targets(con, implication, "antecedent")[0].label == "ctx(calls_5)"
    assert targets(con, implication, "consequent")[0].label == "ctx(asleep_8)"


@pytest.mark.parametrize("negated", [False, True])
def test_pretend_keeps_complement_truth_open(converter, negated):
    if negated:
        words = [("Alice", "NNP"), ("does", "VBZ"), ("not", "RB"), ("pretend", "VB")]
        edges = [(4, "aux", 2), (4, "neg", 3)]
    else:
        words = [("Alice", "NNP"), ("pretends", "VBZ")]
        edges = []
    verb = len(words)
    words.extend([("that", "IN"), ("she", "PRP"), ("is", "VBZ"), ("asleep", "JJ")])
    head = len(words)
    edges.extend([(verb, "nsubj", 1), (verb, "ccomp", head), (head, "mark", head - 3),
                  (head, "nsubj", head - 2), (head, "cop", head - 1)])
    parsed = parse(words, edges, verb)
    parsed.tokens[str(verb)].lemma = "pretend"
    graph = converter.parse_to_graph(parsed, " ".join(word for word, tag in words) + ".")
    contexts = graph.context_graph
    complement, = [n for n in contexts.get_nodes() if n.label == f"ctx(asleep_{head})"]
    embedding, = contexts.get_in_edges(complement)
    assert embedding.label == "averidical"
    pretend_context = contexts.get_start_node(embedding)
    assert pretend_context.label == ("ctx(pretend_4)" if negated else "top")
    if negated:
        negation, = contexts.get_in_edges(pretend_context)
        assert negation.label == "antiveridical"


def test_pretend_as_conclusion_does_not_embed_condition(converter):
    parsed = parse([("If", "IN"), ("Bob", "NNP"), ("calls", "VBZ"), ("Alice", "NNP"),
                    ("pretends", "VBZ"), ("that", "IN"), ("she", "PRP"), ("is", "VBZ"),
                    ("asleep", "JJ")],
                   [(5, "advcl:if", 3), (3, "mark", 1), (3, "nsubj", 2),
                    (5, "nsubj", 4), (5, "ccomp", 9), (9, "mark", 6),
                    (9, "nsubj", 7), (9, "cop", 8)], 5)
    parsed.tokens["5"].lemma = "pretend"
    graph = converter.parse_to_graph(parsed, "If Bob calls, Alice pretends that she is asleep.")
    con = graph.context_graph
    root, = [n for n in con.get_nodes() if not con.get_in_edges(n)]
    assert targets(con, root, "antecedent")[0].label == "ctx(calls_3)"
    pretend, = targets(con, root, "consequent")
    assert pretend.label == "ctx(pretend_5)"
    assert targets(con, pretend, "averidical")[0].label == "ctx(asleep_9)"


def test_reduced_condition_keeps_its_negation(converter):
    parsed = parse([("If", "IN"), ("not", "RB"), ("finite", "JJ"),
                    ("choose", "VB"), ("a", "DT"), ("subsequence", "NN")],
                   [(4, "advcl:if", 3), (3, "mark", 1), (3, "neg", 2),
                    (4, "dobj", 6), (6, "det", 5)], 4)
    graph = converter.parse_to_graph(parsed, "If not finite, choose a subsequence.")
    con = graph.context_graph
    antecedent, = [e for e in con.get_edges() if e.label == "antecedent"]
    negative = con.get_end_node(antecedent)
    assert targets(con, negative, "antiveridical")[0].label == "ctx(finite_3)"
    consequent, = targets(con, con.get_start_node(antecedent), "consequent")
    assert consequent.label == "ctx(choose_4)"


def test_fronted_condition_scopes_over_coordinated_conclusion(converter):
    parsed = parse([("If", "IN"), ("it", "PRP"), ("rains", "VBZ"), ("Alice", "NNP"),
                    ("stays", "VBZ"), ("or", "CC"), ("leaves", "VBZ")],
                   [(5, "advcl:if", 3), (3, "mark", 1), (3, "nsubj", 2), (5, "nsubj", 4),
                    (5, "cc", 6), (5, "conj:or", 7), (7, "nsubj", 4), (7, "advcl:if", 3)], 5)
    graph = converter.parse_to_graph(parsed, "If it rains, Alice stays or leaves.")
    con = graph.context_graph
    root, = [n for n in con.get_nodes() if not con.get_in_edges(n)]
    conclusion, = targets(con, root, "consequent")
    assert {n.label for n in targets(con, conclusion, "coord_or")} == {
        "ctx(stays_5)", "ctx(leaves_7)"}
    assert len(con.get_out_edges(root)) == 2


def test_fronted_condition_keeps_independent_statement_outside(converter):
    parsed = parse([("If", "IN"), ("it", "PRP"), ("rains", "VBZ"), ("Alice", "NNP"),
                    ("stays", "VBZ"), ("and", "CC"), ("Bob", "NNP"), ("leaves", "VBZ"),
                    ("regardless", "RB")],
                   [(5, "advcl:if", 3), (3, "mark", 1), (3, "nsubj", 2), (5, "nsubj", 4),
                    (5, "cc", 6), (5, "conj:and", 8), (8, "nsubj", 7), (8, "advmod", 9)], 5)
    graph = converter.parse_to_graph(parsed, "If it rains, Alice stays and Bob leaves regardless.")
    con = graph.context_graph
    edge, = [e for e in con.get_edges() if e.label == "consequent"]
    assert con.get_end_node(edge).label == "ctx(stays_5)"


def test_shared_modal_and_negation_scope_over_coordination(converter):
    parsed = parse([("If", "IN"), ("it", "PRP"), ("rains", "VBZ"), ("Alice", "NNP"),
                    ("can", "MD"), ("not", "RB"), ("stay", "VB"), ("or", "CC"),
                    ("leave", "VB")],
                   [(7, "advcl:if", 3), (3, "mark", 1), (3, "nsubj", 2), (7, "nsubj", 4),
                    (7, "aux", 5), (7, "neg", 6), (7, "cc", 8), (7, "conj:or", 9)], 7)
    graph = converter.parse_to_graph(parsed, "If it rains, Alice cannot stay or leave.")
    con = graph.context_graph
    edge, = [e for e in con.get_edges() if e.label == "consequent"]
    neg = con.get_end_node(edge)
    modal, = targets(con, neg, "antiveridical")
    group, = targets(con, modal, "can")
    assert {n.label for n in targets(con, group, "coord_or")} == {
        "ctx(stay_7)", "ctx(leave_9)"}


def test_coordinated_branches_keep_separate_scopes(converter):
    parsed = parse([("If", "IN"), ("Alice", "NNP"), ("falls", "VBZ"), ("or", "CC"),
                    ("faints", "VBZ"), ("she", "PRP"), ("needs", "VBZ"), ("and", "CC"),
                    ("requests", "VBZ"), ("help", "NN")],
                   [(7, "advcl:if", 3), (3, "mark", 1), (3, "nsubj", 2), (3, "cc", 4),
                    (3, "conj:or", 5), (5, "nsubj", 2), (7, "nsubj", 6), (7, "cc", 8),
                    (7, "conj:and", 9), (9, "nsubj", 6), (9, "dobj", 10)], 7)
    graph = converter.parse_to_graph(parsed, "If Alice falls or faints, she needs and requests help.")
    con = graph.context_graph
    root, = [n for n in con.get_nodes() if not con.get_in_edges(n)]
    assert {e.label for e in con.get_out_edges(root)} == {"antecedent", "consequent"}
    assert set(graph.role_graph.get_edges()) <= set(graph.graph.get_edges())
    assert all(con.get_edges(n) for n in con.get_nodes())
