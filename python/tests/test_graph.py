from gkr.graph import (ContextHeadEdge, ContextNode, ContextNodeContent, GraphLabels, RoleEdge,
                       SkolemNode, SkolemNodeContent)
from gkr.semantic_graph import SemanticGraph


def skolem(stem, pos, tag="NN"):
    c = SkolemNodeContent(surface=stem, stem=stem, pos_tag=tag, part_of_speech=tag, position=pos,
                          skolem=f"{stem}_{pos}")
    return SkolemNode(c.skolem, c)


def test_layers_follow_java_semantics():
    g = SemanticGraph()
    eat, dog = skolem("eat", 2, "VBZ"), skolem("dog", 1)
    role = RoleEdge(GraphLabels.SUBJ)
    g.add_role_edge(role, eat, dog)
    assert role in g.role_graph.get_edges()
    assert role in g.property_graph.get_edges() and role in g.lex_graph.get_edges()
    ctx = ContextNode("top", ContextNodeContent())
    hd = ContextHeadEdge(GraphLabels.CONTEXT_HEAD)
    g.add_context_edge(hd, ctx, eat)
    assert hd in g.context_graph.get_edges() and hd in g.distr_graph.get_edges()
    assert hd not in g.role_graph.get_edges()
    assert g.get_start_node(role) is eat and g.get_finish_node(role) is dog
    assert set(g.graph.get_edges()) == {role, hd}
    g.remove_role_edge(role)
    assert role not in g.role_graph.get_edges()


def test_graph_traversal():
    g = SemanticGraph()
    a, b, c = skolem("a", 1), skolem("b", 2), skolem("c", 3)
    g.add_role_edge(RoleEdge("x"), a, b)
    g.add_role_edge(RoleEdge("y"), b, c)
    assert g.role_graph.get_out_reach(a)[-1] is c
    assert len(g.get_shortest_path(a, c)) == 2
    assert g.role_graph.get_in_neighbors(c) == [b]
