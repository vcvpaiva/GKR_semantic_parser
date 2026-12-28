from conftest import edge_lines
from gkr.context_mapper import load_implicatives
from gkr.distributional import DistributionMapper
from gkr.viz import to_dot


def test_implicatives_resource():
    impl = load_implicatives()
    assert impl["manage_to"] == "P_N"
    assert impl["forget_to"] == "N_P"


def test_negation_context(converter):
    lines = edge_lines(converter.sentence_to_graph("The dog is not eating the food."))
    assert "ctx ctx(not_4) antiveridical ctx(eat_5)" in lines
    assert "role eat_5 sem_subj dog_2" in lines
    assert "role eat_5 sem_obj food_7" in lines


def test_implicative_context(converter):
    lines = edge_lines(converter.sentence_to_graph("Mary managed to open the box."))
    assert "ctx ctx(manage_2) veridical ctx(open_4)" in lines


def test_dot_and_distribution(converter):
    g = converter.sentence_to_graph("The boy and the girl are walking.")
    dot = to_dot(g, "roles_ctx")
    assert dot.startswith("digraph") and "walk_6" in dot
    reps = DistributionMapper(g).map_ctxs_to_distr_reps()
    assert reps and all(r == sorted(r, key=lambda n: n.position) for r in reps)
