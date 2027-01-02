from conftest import edge_lines
from gkr.context_mapper import load_implicatives
from gkr.distributional import DistributionMapper
from gkr.viz import to_dot


def test_implicatives_resource():
    impl = load_implicatives()
    assert impl["manage_to"] == "P_N"
    assert impl["forget_to"] == "N_P"
    assert impl["pretend_other"] == "U_U"


def test_negation_context(converter):
    lines = edge_lines(converter.sentence_to_graph("The dog is not eating the food."))
    assert "ctx ctx(not_4) antiveridical ctx(eat_5)" in lines
    assert "role eat_5 sem_subj dog_2" in lines
    assert "role eat_5 sem_obj food_7" in lines


def test_implicative_context(converter):
    lines = edge_lines(converter.sentence_to_graph("Mary managed to open the box."))
    assert "ctx ctx(manage_2) veridical ctx(open_4)" in lines


def test_dot_and_distribution(converter):
    g = converter.sentence_to_graph("John or Mary will come.")
    dot = to_dot(g, "roles_ctx")
    assert dot.startswith("digraph") and "come_5" in dot
    reps = DistributionMapper(g).map_ctxs_to_distr_reps()
    assert reps and all(r == sorted(r, key=lambda n: n.position) for r in reps)


def test_noun_can(converter):
    from gkr.parse import DepEdge, ParsedSentence, Token
    tokens = {str(i): Token(str(i), i, word, lemma, tag) for i, (word, lemma, tag) in enumerate([
        ("I", "I", "PRP"), ("opened", "open", "VBD"), ("a", "a", "DT"), ("can", "can", "MD")
    ], 1)}
    parsed = ParsedSentence(tokens, [DepEdge("2", "1", "nsubj"), DepEdge("2", "3", "dobj"),
                                     DepEdge("3", "4", "dep")], "2")
    graph = converter.parse_to_graph(parsed, "I opened a can")
    assert all(e.label != "can" for e in graph.context_graph.get_edges())
    assert any(e.label == "sem_obj" and e.dest_vertex_id == "can_4" for e in graph.role_graph.get_edges())
    assert parsed.token("4").tag == "MD"
