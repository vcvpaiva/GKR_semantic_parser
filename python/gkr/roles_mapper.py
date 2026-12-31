"""Port of ``sem.mapper.RolesMapper``: dependency graph -> concept (role) graph."""
from __future__ import annotations

from typing import Dict, List, Set

from .graph import GraphLabels, RoleEdge, SemanticEdge, SemanticNode, SemGraph, SkolemNode, \
    SkolemNodeContent, TermNode, TermNodeContent
from .semantic_graph import SemanticGraph

SPECIFIERS = ["a", "an", "the", "many", "few", "much", "little", "most", "some", "several", "all", "every"]


def _stem_of_label(label: str) -> str:
    i = label.find("_")
    return label[:i] if i >= 0 else label


class RolesMapper:
    def __init__(self, graph: SemanticGraph, verbal_forms: List[str], noun_forms: List[str]):
        self.graph = graph
        self.dep_graph = graph.dependency_graph
        self.passive = False
        self.passive_perm = False
        self.verb_coord = False
        self.clausal_coord = False
        self.coord = False
        self.verbal_forms = verbal_forms
        self.noun_forms = noun_forms
        self.subjs_of_first_pred: List[SemanticNode] = []
        self.subjs_of_second_pred: List[SemanticNode] = []
        self.graphs_to_process: List[SemGraph] = []
        self.graphs_to_add: List[SemGraph] = []
        self.comb_edges: List[SemanticEdge] = []
        self.edges_to_add: Dict[str, SemanticEdge] = {}
        self.edges_to_remove: List[SemanticEdge] = []
        self.found_subj = False
        self.specifiers = SPECIFIERS

    def integrate_all_roles(self) -> None:
        self._integrate_all_roles()
        g = self.graph
        negative_fragment = (g.root_node.content.pos_tag.startswith("NN") and any(
            child.content.stem == "no" for child in self.dep_graph.get_out_neighbors(g.root_node)))
        if negative_fragment:
            g.role_graph.add_node(g.root_node)
            g.property_graph.add_node(g.root_node)
            g.lex_graph.add_node(g.root_node)
        if not negative_fragment and (g.role_graph.is_empty() or not self.found_subj) and not self.passive_perm:
            subj = SkolemNode("you_0", SkolemNodeContent(skolem="you_0", surface="you", stem="you",
                                                         pos_tag="PRP", part_of_speech="PRP"))
            top = g.root_node
            for n in g.role_graph.get_nodes():
                if not g.role_graph.get_in_edges(n):
                    top = n
            g.add_role_edge(RoleEdge(GraphLabels.SUBJ), top, subj)
            if isinstance(g.root_node, SkolemNode):
                g.root_node.content.context = "top"
                subj.content.context = "top"
        self._check_for_more_than_double_coordination()
        self._check_for_none()

    def _integrate_all_roles(self) -> None:
        dep_graph = self.graph.dependency_graph
        if not self.graphs_to_process:
            self.graphs_to_process.append(dep_graph)
        i = 0
        while i < len(self.graphs_to_process):
            current = self.graphs_to_process[i]
            for edge in current.get_edges():
                self._check_coordination(edge, current)
                if self.clausal_coord:
                    del self.graphs_to_process[i]
                    self.edges_to_add.clear()
                    break
                start = dep_graph.get_start_node(edge)
                finish = dep_graph.get_end_node(edge)
                self._integrate_coordinating_roles(start, finish, edge, edge.label)
                self.verb_coord = False
                self.coord = False
                if "pass" in edge.label:
                    self.passive = True
                    self.passive_perm = True
            self._integrate_plain_edges()
            self.edges_to_add.clear()
            self.comb_edges.clear()
            if self.clausal_coord:
                self.graphs_to_process.extend(self.graphs_to_add)
                self.graphs_to_add.clear()
                self.passive = False
                self.clausal_coord = False
                self.verb_coord = False
                self.coord = False
                continue
            self.passive = False
            self.clausal_coord = False
            i += 1

    # -- "none" handling --------------------------------------------------
    def _check_for_none(self) -> None:
        g = self.graph
        nodes_to_remove: List[SemanticNode] = []
        edg_to_remove: List[SemanticEdge] = []
        edges_to_add = []
        for edge in g.role_graph.get_edges():
            dep_of_none = None
            start = g.role_graph.get_start_node(edge)
            finish = g.role_graph.get_end_node(edge)
            if "none" in finish.label.lower():
                for n in g.role_graph.get_out_neighbors(finish):
                    dep_of_none = n
                    if isinstance(n, SkolemNode):
                        self._check_for_of_of_none(n, nodes_to_remove, edg_to_remove)
                    else:
                        for child in g.role_graph.get_out_neighbors(n):
                            self._check_for_of_of_none(child, nodes_to_remove, edg_to_remove)
                edges_to_add.append((RoleEdge(edge.label), start, dep_of_none))
                edg_to_remove.append(edge)
                nodes_to_remove.append(finish)
        for e in edg_to_remove:
            g.remove_role_edge(e)
        for n in nodes_to_remove:
            g.remove_role_node(n)
        for e, s, f in edges_to_add:
            g.add_role_edge(e, s, f)

    def _check_for_of_of_none(self, node, nodes_to_remove, edg_to_remove) -> None:
        for e in self.graph.role_graph.get_out_edges(node):
            if "pmod" in e.label:
                edg_to_remove.append(e)
                nodes_to_remove.append(self.graph.get_finish_node(e))
                break

    # -- plain edges ------------------------------------------------------
    def _integrate_plain_edges(self) -> None:
        traversed: List[SemanticEdge] = []
        if not self.edges_to_add:
            return
        for edge in list(self.edges_to_add.values()):
            if edge in self.comb_edges or edge in traversed or edge in self.edges_to_remove:
                continue
            start = self.dep_graph.get_start_node(edge)
            finish = self.dep_graph.get_end_node(edge)
            if _stem_of_label(finish.label) in self.specifiers:
                continue
            self._integrate_basic_roles(start, finish, edge.label)
            traversed.append(edge)
        added_comb: List[List[SemanticNode]] = []
        rg = self.graph.role_graph
        for edge in self.comb_edges:
            start = self.dep_graph.get_start_node(edge)
            finish = self.dep_graph.get_end_node(edge)
            begin, end = start, finish
            for r in rg.get_nodes():
                if r is start:
                    for ed in rg.get_in_edges(r):
                        if ed.label == "is_element":
                            begin = self.graph.get_start_node(ed)
                elif r is finish:
                    for ed in rg.get_in_edges(r):
                        if ed.label == "is_element":
                            end = self.graph.get_start_node(ed)
            if _stem_of_label(finish.label) in self.specifiers:
                continue
            pair = [begin, end]
            if begin is not end and not any(p[0] is begin and p[1] is end for p in added_comb):
                self._integrate_basic_roles(begin, end, edge.label)
                added_comb.append(pair)

    def _create_subgraph(self, current, node, node_to_exclude, sub_edges: Dict, sub_nodes: Dict) -> SemGraph:
        for sub_edge in current.get_out_edges(node):
            fin = self.graph.get_finish_node(sub_edge)
            if fin is node_to_exclude or sub_edge in sub_edges:
                continue
            sub_edges[sub_edge] = None
            sub_nodes.setdefault(self.graph.get_start_node(sub_edge), None)
            sub_nodes.setdefault(fin, None)
            self._create_subgraph(current, fin, node_to_exclude, sub_edges, sub_nodes)
        return self.graph.get_sub_graph(list(sub_nodes), list(sub_edges))

    def _check_coordination(self, edge: SemanticEdge, current: SemGraph) -> None:
        g = self.graph
        start = self.dep_graph.get_start_node(edge)
        finish = self.dep_graph.get_end_node(edge)
        start_tag = start.content.pos_tag if isinstance(start, SkolemNode) else ""
        has_in = bool(self.dep_graph.get_in_edges(start))
        if "conj" in edge.label and start_tag not in self.verbal_forms and has_in:
            self.coord = True
        elif "conj" in edge.label and (start_tag in self.verbal_forms or not has_in):
            self.verb_coord = True
            for ne in g.get_out_edges(g.get_finish_node(edge)):
                if "subj" in ne.label:
                    f = g.get_finish_node(ne)
                    if f not in self.subjs_of_second_pred:
                        self.subjs_of_second_pred.append(f)
            for ne in g.get_out_edges(g.get_start_node(edge)):
                if "subj" in ne.label:
                    f = g.get_finish_node(ne)
                    if f not in self.subjs_of_first_pred:
                        self.subjs_of_first_pred.append(f)
        key_dest = f"{edge.label}_{edge.dest_vertex_id}"
        key_source = f"{edge.label}_{edge.source_vertex_id}"
        if key_dest not in self.edges_to_add:
            self.edges_to_add[key_dest] = edge
        else:
            self.comb_edges.append(self.edges_to_add[key_dest])
            self.edges_to_remove.append(edge)
            self.comb_edges.append(edge)
        if key_source not in self.edges_to_add:
            self.edges_to_add[key_source] = edge
        else:
            if self.dep_graph.get_start_node(self.edges_to_add[key_source]) is g.get_start_node(edge):
                self.comb_edges.append(self.edges_to_add[key_source])
                self.edges_to_remove.append(edge)
                self.comb_edges.append(edge)
            else:
                self.edges_to_add[key_dest] = edge
        if self.verb_coord and not all(s in self.subjs_of_first_pred for s in self.subjs_of_second_pred):
            self.coord = False
            self.verb_coord = False
            main_sub = self._create_subgraph(current, start, finish, {}, {})
            self.subjs_of_first_pred.clear()
            self.subjs_of_second_pred.clear()
            sub = self._create_subgraph(current, finish, start, {}, {})
            self.graphs_to_add.append(main_sub)
            self.graphs_to_add.append(sub)
            self.clausal_coord = True

    def _integrate_coordinating_roles(self, start, finish, edge, edge_label: str) -> None:
        g = self.graph
        if "cc:" in edge_label or "conj:" in edge_label:
            if not g.role_graph.get_edges(start, finish):
                comb = TermNode(f"{start}_{edge_label[5:]}_{finish}", TermNodeContent())
                g.add_role_edge(RoleEdge(GraphLabels.IS_ELEMENT), comb, start)
                g.add_role_edge(RoleEdge(GraphLabels.IS_ELEMENT), comb, finish)
        if isinstance(start, SkolemNode) and isinstance(finish, SkolemNode):
            start.content.context = "top"
            finish.content.context = "top"

    def _check_for_more_than_double_coordination(self) -> None:
        g = self.graph
        coord_nodes: List[SemanticNode] = []
        term_nodes: List[SemanticNode] = []
        for node in g.role_graph.get_nodes():
            is_el = [e for e in g.get_out_edges(node)
                     if e.label == "is_element" and isinstance(g.get_start_node(e), TermNode)]
            if len(is_el) > 1:
                for ele in is_el:
                    s = g.get_start_node(ele)
                    outs = g.get_out_neighbors(s)
                    if not all(o in coord_nodes for o in outs):
                        coord_nodes.extend(outs)
                    if s not in term_nodes:
                        term_nodes.append(s)
        if len(term_nodes) == 1:
            return
        label = ""
        out_edges: List[SemanticEdge] = []
        import re
        for node in term_nodes:
            parts = re.split(r"_(?=(?:and|or))", node.label)
            if len(parts) < 2:
                continue
            if parts[0] + "_" not in label:
                label += parts[0]
            ele = parts[1][:parts[1].find("_")]
            label += "_" + ele + "_"
            label += parts[1][parts[1].find("_") + 1:]
            for e in g.role_graph.get_edges(node):
                if e not in out_edges:
                    out_edges.append(e)
        comb = TermNode(label, TermNodeContent())
        to_remove: List[SemanticNode] = []
        for ed in out_edges:
            start = g.get_start_node(ed)
            finish = g.get_finish_node(ed)
            re_edge = RoleEdge(ed.label)
            found = any((e.label == re_edge.label and e.dest_vertex_id == finish.label and e.source_vertex_id == comb.label)
                        or (e.label == re_edge.label and e.dest_vertex_id == comb.label and e.source_vertex_id == start.label)
                        for e in g.role_graph.get_edges())
            if not found and isinstance(start, SkolemNode) and isinstance(finish, TermNode):
                g.add_role_edge(re_edge, start, comb)
            if not found and isinstance(start, TermNode) and isinstance(finish, SkolemNode):
                g.add_role_edge(re_edge, comb, finish)
            if start not in to_remove and not isinstance(start, SkolemNode):
                to_remove.append(start)
        for n in to_remove:
            g.remove_role_node(n)

    _BASIC = {
        "ccomp": GraphLabels.COMP, "xcomp": GraphLabels.XCOMP, "dobj": GraphLabels.OBJ,
        "iobj": GraphLabels.IOBJ, "nmod:than": GraphLabels.NMOD_COMP, "amod": GraphLabels.AMOD,
        "advmod": GraphLabels.AMOD, "acl:relcl": GraphLabels.RESTRICTION,
        "compound": GraphLabels.COMPOUND, "dep": GraphLabels.MOD,
    }

    def _integrate_basic_roles(self, start, finish, edge_label: str) -> None:
        role = ""
        if edge_label in self._BASIC:
            role = self._BASIC[edge_label]
        elif edge_label in ("nsubj", "csubj", "nsubj:xsubj"):
            role = GraphLabels.SUBJ
            self.found_subj = True
        elif edge_label == "auxpass":
            self.passive = True
        elif edge_label in ("nsubjpass", "nsubjpass:xsubj", "csubjpass"):
            role = GraphLabels.OBJ
            self.passive = True
            self.found_subj = True
        elif edge_label in ("nmod:agent", "nmod:by"):
            if self.passive:
                role = GraphLabels.SUBJ
                self.found_subj = True
        if not role:
            if "nmod" in edge_label or "acl" in edge_label or "appos" in edge_label:
                role = GraphLabels.NMOD
            elif "advcl" in edge_label:
                role = GraphLabels.AMOD
        if role:
            self.graph.add_role_edge(RoleEdge(role), start, finish)
            if isinstance(start, SkolemNode):
                start.content.context = "top"
            if isinstance(finish, SkolemNode):
                finish.content.context = "top"
