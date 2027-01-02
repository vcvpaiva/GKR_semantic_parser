"""Port of ``sem.mapper.ContextMapper``: builds the context graph (negation, modals,
implicatives, coordination, clausal embeddings, imperatives and interrogatives)."""
from __future__ import annotations

import os
from typing import Dict, List, Optional

from .graph import (ContextHeadEdge, ContextNode, ContextNodeContent, GraphLabels, SemanticNode,
                    SkolemNode, SkolemNodeContent, TermNode)
from .semantic_graph import SemanticGraph

MODALS = ["might", "should", "must", "may", "can", "could", "ought", "need", "would"]
NEGS = ["not", "no", "n't", "none", "never", "neither"]
INTERR_VERBS = ["ask", "wonder", "inquire", "query"]
_IMPLICATIVES_FILE = os.path.join(os.path.dirname(__file__), "resources", "implicatives3.txt")
_IMPL_CACHE: Optional[Dict[str, str]] = None


def load_implicatives(path: str = _IMPLICATIVES_FILE) -> Dict[str, str]:
    """Reads ``implicatives3.txt`` into a map ``word_complement -> signature``."""
    impl: Dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("#") or "=" not in line:
                continue
            sign = line[:line.rfind("_")]
            words = line[line.find("= ") + 2:]
            comple = line[line.rfind("_"):line.find("=") - 1]
            for word in words.split(" "):
                impl[word.replace(",", "") + comple] = sign
    return impl


def _first(items):
    for i in items:
        return i
    raise LookupError("expected a non-empty collection")


def _ctx_word(label: str) -> str:
    """``label.substring(4, label.indexOf("_"))`` of the Java code."""
    i = label.find("_")
    return label[4:i] if i >= 4 else ""


class ContextMapper:
    def __init__(self, graph: SemanticGraph, verbal_forms: List[str], interrogative: bool):
        global _IMPL_CACHE
        self.verbal_forms = verbal_forms
        self.graph = graph
        self.dep_graph = graph.dependency_graph
        self.neg_ctxs: Dict[SemanticNode, SemanticNode] = {}
        self.coord_ctxs: Dict[SemanticNode, str] = {}
        self.coord = False
        self.verb_coord = False
        self.clausal_coord = False
        self.disjunction = False
        self.impl_ctxs: Dict[SemanticNode, str] = {}
        self.traversed_neighbors: List[SemanticNode] = []
        self.interrogative = interrogative
        self.modals = MODALS
        self.negs = NEGS
        if _IMPL_CACHE is None:
            _IMPL_CACHE = load_implicatives()
        self.map_of_impl = _IMPL_CACHE

    # ------------------------------------------------------------------
    def integrate_all_contexts(self) -> None:
        g = self.graph
        self._integrate_implicative_contexts()
        self._integrate_clausal_contexts()
        conditional = self._conditional_edge()
        premise_parts, conclusion_parts = self._conditional_coordination(conditional)
        self._integrate_coordinating_contexts(premise_parts + conclusion_parts)
        self._integrate_negative_contexts()
        self._integrate_modal_contexts()
        if not self.coord:
            self._check_for_post_integration_mistakes()
        con = g.context_graph
        pred_node = None
        for node in g.role_graph.get_nodes():
            if not g.role_graph.get_in_neighbors(node):
                found = any(c is node or c.label == f"ctx({node.label})" for c in con.get_nodes())
                if not found:
                    self._add_self_context(node, True)
            else:
                for ed in g.role_graph.get_in_edges(node):
                    if ed.label == "rstr":
                        pred_node = g.get_start_node(ed)
                        break
        if con.is_empty() and pred_node is not None:
            self._add_self_context(pred_node, True)
        if conditional:
            self.integrate_hypothetical_contexts(conditional, premise_parts, conclusion_parts)
        self._integrate_imperative_contexts()
        self._integrate_interrogative_contexts()
        no_of_tops = 0
        list_of_tops: List[SemanticNode] = []
        first_top = None
        for c in con.get_nodes():
            if not con.get_in_edges(c):
                no_of_tops += 1
                if no_of_tops > 1:
                    for edge in con.get_edges(c):
                        g.add_context_edge(ContextHeadEdge(edge.label), first_top, g.get_finish_node(edge))
                    list_of_tops.append(c)
                    continue
                c.label = "top"
                first_top = c
        for t in list_of_tops:
            g.remove_context_node(t)

    def _check_for_post_integration_mistakes(self) -> None:
        g = self.graph
        con = g.context_graph
        node_labels: Dict[str, SemanticNode] = {}
        same_nodes: List[List[SemanticNode]] = []
        for c in con.get_nodes():
            if c.label not in node_labels:
                node_labels[c.label] = c
            else:
                same_nodes.append([c, node_labels[c.label]])
        if not same_nodes:
            return
        top = connector = node_to_embed = None
        nodes_to_remove: List[SemanticNode] = []
        edges_to_remove = []
        map_with_negations: Dict[SemanticNode, List[str]] = {}
        for pair in same_nodes:
            for node in pair:
                if not con.get_in_neighbors(node):
                    node_to_embed = node
                    continue
                for ctx in con.get_in_neighbors(node):
                    if "negation" in ctx.label:
                        map_with_negations[ctx] = [_first(con.get_edges(ctx, node)).label, node.label]
                        continue
                    ctx_head = self._get_head_of_context(ctx)
                    node_head = self._get_head_of_context(node)
                    word = _ctx_word(ctx.label)
                    if (ctx_head in self.impl_ctxs or (node_head in self.impl_ctxs and word in self.negs)
                            or word in self.modals):
                        top = ctx
                        connector = _first(con.get_edges(ctx, node))
                        for out in con.get_out_edges(node):
                            if out.label != "ctx_hd":
                                nodes_to_remove.append(g.get_finish_node(out))
                        edges_to_remove.extend(con.get_out_edges(node))
                        nodes_to_remove.append(node)
                        edges_to_remove.append(connector)
                    else:
                        node_to_embed = ctx
            if connector is not None:
                g.add_context_edge(ContextHeadEdge(connector.label), top, node_to_embed)
        for n in nodes_to_remove:
            g.remove_context_node(n)
        for e in edges_to_remove:
            g.remove_context_edge(e)
        for neg_node, (label, finish_label) in map_with_negations.items():
            finish = None
            for n in con.get_nodes():
                if n.label == finish_label:
                    finish = n
            g.add_context_edge(ContextHeadEdge(label), neg_node, finish)
        to_remove = None
        for n in con.get_nodes():
            if n.label == "negation":
                child = _first(con.get_out_neighbors(n))
                instan = _first(con.get_edges(n, child))
                g.remove_context_edge(instan)
                parent_of_child = _first(con.get_in_neighbors(child))
                parent_of_parent = _first(con.get_in_neighbors(parent_of_child))
                g.add_context_edge(ContextHeadEdge(instan.label), parent_of_parent, child)
                to_remove = n
        if to_remove is not None:
            g.remove_context_node(to_remove)

    # ------------------------------------------------------------------
    def _integrate_imperative_contexts(self) -> None:
        g = self.graph
        con = g.context_graph
        top_node = None
        for edge in g.role_graph.get_edges():
            if edge.label == "sem_subj" and "you_0" in g.role_graph.get_end_node(edge).label:
                for c in con.get_nodes():
                    if not con.get_in_edges(c):
                        top_node = c
            g.add_context_edge(ContextHeadEdge(GraphLabels.IMPERATIVE),
                               ContextNode("ctx(imperative)", ContextNodeContent()), top_node)

    def _integrate_interrogative_contexts(self) -> None:
        g = self.graph
        con = g.context_graph
        rg = g.role_graph
        ctx_finish = ctx_start = None
        for r in rg.get_nodes():
            if isinstance(r, SkolemNode) and not self.interrogative and r.content.stem in INTERR_VERBS:
                child = None
                for e in rg.get_out_edges(r):
                    if e.label in ("sem_comp", "sem_xcomp"):
                        child = g.get_finish_node(e)
                if child is not None:
                    if not con.contains_node(child):
                        ctx_finish = self._add_self_context(child, True)
                    else:
                        ctx_finish = _first(con.get_in_neighbors(child))
                ctx_start = self._add_self_context(r, True)
                self.interrogative = True
        if self.interrogative:
            if ctx_finish is None:
                for c in con.get_nodes():
                    if not con.get_in_edges(c):
                        ctx_finish = c
            if ctx_start is None:
                ctx_start = ContextNode("ctx(interrogative)", ContextNodeContent())
            g.add_context_edge(ContextHeadEdge(GraphLabels.INTERROGATIVE), ctx_start, ctx_finish)

    def _integrate_modal_contexts(self) -> None:
        g = self.graph
        con = g.context_graph
        for node in self.dep_graph.get_nodes():
            stem = node.content.stem
            if stem not in self.modals or node.content.pos_tag.startswith("NN"):
                continue
            aux = next((edge for edge in self.dep_graph.get_in_edges(node)
                        if edge.label == "aux" or (edge.label == "dep" and node.content.pos_tag == "MD")), None)
            if aux is None:
                continue
            modal_node = self._add_self_context(node, False)
            head = self.dep_graph.get_start_node(aux)
            neg_modal_node = None
            for k, v in self.neg_ctxs.items():
                if v is head:
                    neg_modal_node = k
            if not self.neg_ctxs or neg_modal_node is None:
                # Insert the modal between an implicative and its existing complement.
                head_node = None
                for ctx in con.get_in_neighbors(head):
                    for edge in list(con.get_in_edges(ctx)):
                        parent = con.get_start_node(edge)
                        if parent.label == "negation" or self._get_head_of_context(parent) in self.impl_ctxs:
                            head_node = ctx
                            g.remove_context_edge(edge)
                            g.add_context_edge(ContextHeadEdge(edge.label), parent, modal_node)
                if head_node is None:
                    head_node = self._add_self_context(head, True)
                g.add_context_edge(ContextHeadEdge(stem), modal_node, head_node)
                head.content.context = head_node.label
            elif stem in ("can", "could", "may", "need", "would"):
                head_node = None
                for s_node in con.get_out_neighbors(neg_modal_node):
                    for s_edge in con.get_edges(s_node):
                        if s_edge.label == "antiveridical":
                            head_node = con.get_end_node(s_edge)
                            g.remove_context_edge(s_edge)
                g.add_context_edge(ContextHeadEdge(stem), modal_node, head_node)
                g.add_context_edge(ContextHeadEdge(GraphLabels.ANTIVER), neg_modal_node, modal_node)
                if head_node is not None:
                    head.content.context = head_node.label
                node.content.context = modal_node.label
            else:
                g.add_context_edge(ContextHeadEdge(stem), modal_node, neg_modal_node)
                for s in con.get_out_edges(neg_modal_node):
                    if s.label == "ctx_hd":
                        neg = g.get_finish_node(s)
                        if isinstance(neg.content, SkolemNodeContent):
                            neg.content.context = neg_modal_node.label
                    elif s.label == "antiveridical":
                        head.content.context = g.get_finish_node(s).label

    # -- negation ---------------------------------------------------------
    def _integrate_negative_contexts(self) -> None:
        for node in self.dep_graph.get_nodes():
            stem = node.content.stem
            if not self.dep_graph.get_in_neighbors(node):
                continue
            if stem in ("not", "n't", "none", "never", "neither"):
                self._integrate_not_contexts(node)
            elif stem == "no":
                self._integrate_no_contexts(node)
            elif stem in ("nobody", "nothing", "noone"):
                self._integrate_nobody_contexts(node)

    def _negated_head(self, dep_head, neg_on_copula: bool, fallback):
        # A reduced clause such as "if not finite" has no overt copula.
        if any(e.label == "advcl:if" for e in self.dep_graph.get_in_edges(dep_head)):
            return fallback
        if dep_head.content.pos_tag not in self.verbal_forms and not neg_on_copula:
            return next(iter(self.dep_graph.get_in_neighbors(dep_head)), fallback)
        return fallback

    def _verbal_coord_ctx_head(self, dep_head, neg_node):
        con = self.graph.context_graph
        if self.disjunction:
            ctx_of_dep_head = _first(con.get_in_neighbors(dep_head))
            ctx_head = _first(con.get_in_neighbors(ctx_of_dep_head))
            if self.clausal_coord:
                self._move_or_edge(ctx_head, neg_node)
            return ctx_head
        return _first(con.get_in_neighbors(dep_head))

    def _move_or_edge(self, ctx_head, neg_node) -> None:
        g = self.graph
        or_edge = _first(g.context_graph.get_in_edges(ctx_head))
        top = g.get_start_node(or_edge)
        g.remove_context_edge(or_edge)
        g.add_context_edge(ContextHeadEdge(GraphLabels.OR), top, neg_node)

    def _integrate_not_contexts(self, node) -> None:
        g = self.graph
        dep_head = _first(self.dep_graph.get_in_neighbors(node))
        neg_on_copula = any(e.label == "cop" for e in self.dep_graph.get_out_edges(dep_head))
        kind = self.coord_ctxs.get(dep_head)
        if kind == "verbal":
            head = _first(g.role_graph.get_in_neighbors(dep_head))
            neg_node = self._add_self_context(node, False)
            ctx_head = self._verbal_coord_ctx_head(dep_head, neg_node)
        elif (kind is not None and kind != "verbal") or self.coord:
            neg_node = self._add_self_context(node, False)
            if self.disjunction and kind == "clausal":
                head = None
                ctx_head = _first(g.context_graph.get_in_neighbors(dep_head))
                self._move_or_edge(ctx_head, neg_node)
            else:
                head = self._negated_head(dep_head, neg_on_copula,
                                          _first(self.dep_graph.get_in_neighbors(node)))
                ctx_head = self._add_self_context(head, True)
        else:
            neg_node = self._add_self_context(node, False)
            head = self._negated_head(dep_head, neg_on_copula, dep_head)
            ctx_head = self._add_self_context(head, True)
        g.add_context_edge(ContextHeadEdge(GraphLabels.ANTIVER), neg_node, ctx_head)
        self.neg_ctxs[neg_node] = head
        if isinstance(head, SkolemNode):
            head.content.context = ctx_head.label
        if head is not None:
            self._set_contexts_recursively(head, head)

    def _integrate_no_contexts(self, node) -> None:
        g = self.graph
        con = g.context_graph
        head = _first(self.dep_graph.get_in_neighbors(node))
        head_of_head = next(iter(self.dep_graph.get_in_neighbors(head)), head)
        kind = self.coord_ctxs.get(head_of_head)
        if kind == "verbal":
            neg_node = self._add_self_context(node, False)
            ctx_head = self._verbal_coord_ctx_head(head_of_head, neg_node)
            for child in g.get_out_neighbors(ctx_head):
                if isinstance(child, SkolemNode):
                    child.content.context = ctx_head.label
                self._set_contexts_recursively(child, child)
        elif (kind is not None and kind != "verbal") or self.coord:
            neg_node = self._add_self_context(node, False)
            if self.disjunction and kind == "clausal":
                ctx_head = _first(con.get_in_neighbors(head_of_head))
                self._move_or_edge(ctx_head, neg_node)
            else:
                head = _first(self.dep_graph.get_in_neighbors(node))
                ctx_head = self._add_self_context(head_of_head, True)
        else:
            neg_node = self._add_self_context(node, False)
            head = _first(self.dep_graph.get_in_neighbors(node))
            ctx_head = self._add_self_context(head_of_head, True)
        g.add_context_edge(ContextHeadEdge(GraphLabels.ANTIVER), neg_node, ctx_head)
        g.add_context_edge(ContextHeadEdge(GraphLabels.VER), ctx_head, head)
        if isinstance(head, SkolemNode):
            head.content.context = ctx_head.label
        self._set_contexts_recursively(head, head)
        self.neg_ctxs[neg_node] = head_of_head
        if isinstance(head_of_head, SkolemNode):
            head_of_head.content.context = ctx_head.label
        self._set_contexts_recursively(head_of_head, head_of_head)
        if self.coord:
            comb_head = _first(g.role_graph.get_in_neighbors(head))
            for child in g.role_graph.get_out_neighbors(comb_head):
                if isinstance(child, SkolemNode) and child is not head:
                    child.content.context = ctx_head.label
                    g.add_context_edge(ContextHeadEdge(GraphLabels.VER), ctx_head, child)
                self._set_contexts_recursively(child, child)

    def _integrate_nobody_contexts(self, node) -> None:
        g = self.graph
        con = g.context_graph
        dep_head = _first(self.dep_graph.get_in_neighbors(node))
        kind = self.coord_ctxs.get(dep_head)
        head = None
        if kind == "verbal":
            head = _first(g.role_graph.get_in_neighbors(dep_head))
            neg_node = self._add_self_context(node, False)
            ctx_head = self._verbal_coord_ctx_head(dep_head, neg_node)
        elif (kind is not None and kind != "verbal") or self.coord:
            neg_node = self._add_self_context(node, False)
            if self.disjunction and kind == "clausal":
                ctx_head = _first(con.get_in_neighbors(dep_head))
                self._move_or_edge(ctx_head, neg_node)
            else:
                head = _first(self.dep_graph.get_in_neighbors(node))
                ctx_head = self._add_self_context(head, True)
        else:
            neg_node = self._add_self_context(node, False)
            head = _first(self.dep_graph.get_in_neighbors(node))
            ctx_head = self._add_self_context(head, True)
        g.add_context_edge(ContextHeadEdge(GraphLabels.ANTIVER), neg_node, ctx_head)
        stem = node.content.stem
        finish = None
        if stem in ("nobody", "nothing"):
            word = "person" if stem == "nobody" else "thing"
            pos = node.content.position * -1
            content = SkolemNodeContent(surface=word, stem=word, pos_tag="NN", part_of_speech="NN",
                                        position=pos, derived=False, skolem=f"{word}_{pos}")
            finish = SkolemNode(content.skolem, content)
        if finish is not None:
            g.add_context_edge(ContextHeadEdge(GraphLabels.VER), ctx_head, finish)
            finish.content.context = ctx_head.label
            self._set_contexts_recursively(finish, finish)
        self.neg_ctxs[neg_node] = head
        if isinstance(head, SkolemNode):
            head.content.context = ctx_head.label
        if head is not None:
            self._set_contexts_recursively(head, head)

    # -- helpers -----------------------------------------------------------
    def _add_self_context(self, node, is_concept: bool):
        start = ContextNode(f"ctx({node.label})", ContextNodeContent())
        pos = node.content.part_of_speech if isinstance(node, SkolemNode) else ""
        for c in self.graph.context_graph.get_nodes():
            if start.label == c.label and pos not in self.verbal_forms:
                start = c
        if is_concept:
            self.graph.add_context_edge(ContextHeadEdge(GraphLabels.CONTEXT_HEAD), start, node)
        return start

    def _set_contexts_recursively(self, first_parent, parent) -> None:
        g = self.graph
        for neighbor in g.role_graph.get_out_neighbors(parent):
            if neighbor in self.traversed_neighbors:
                continue
            if isinstance(neighbor, SkolemNode):
                if (not g.context_graph.contains_node(neighbor)
                        and neighbor.content.pos_tag in self.verbal_forms):
                    ins = g.context_graph.get_in_neighbors(first_parent)
                    if ins:
                        neighbor.content.context = ins[0].label
            self.traversed_neighbors.append(neighbor)
            self._set_contexts_recursively(first_parent, neighbor)

    def _get_head_of_context(self, ctx_node):
        head = None
        for out in self.graph.context_graph.get_out_edges(ctx_node):
            if out.label == "ctx_hd":
                head = self.graph.get_finish_node(out)
        return head

    @staticmethod
    def _truth_edge(truth: str) -> Optional[ContextHeadEdge]:
        label = {"N": GraphLabels.ANTIVER, "P": GraphLabels.VER, "U": GraphLabels.AVER}.get(truth)
        return ContextHeadEdge(label) if label else None

    # -- coordination ------------------------------------------------------
    def _integrate_disjunction(self, edge) -> None:
        g = self.graph
        self.disjunction = True
        start = self.dep_graph.get_start_node(edge)
        finish = self.dep_graph.get_end_node(edge)
        ctx_start = self._add_self_context(start, True)
        ctx_finish = self._add_self_context(finish, True)
        if self.dep_graph.get_in_neighbors(start):
            parent = self.dep_graph.get_in_neighbors(start)[0]
            ctx_parent = self._add_self_context(parent, True)
            g.add_context_edge(ContextHeadEdge(GraphLabels.OR), ctx_parent, ctx_start)
            g.add_context_edge(ContextHeadEdge(GraphLabels.OR), ctx_parent, ctx_finish)
            self.coord = True
            self.coord_ctxs.setdefault(start, "other")
            self.coord_ctxs.setdefault(finish, "other")
        elif g.role_graph.get_in_neighbors(start) and g.role_graph.get_in_neighbors(finish):
            comb = g.role_graph.get_in_neighbors(start)[0]
            top = ContextNode(f"ctx({comb.label})", ContextNodeContent())
            g.add_node(top)
            g.add_context_edge(ContextHeadEdge(GraphLabels.OR), top, ctx_start)
            start.content.context = ctx_start.label
            g.add_context_edge(ContextHeadEdge(GraphLabels.OR), top, ctx_finish)
            finish.content.context = ctx_finish.label
            self.verb_coord = True
            if self.coord_ctxs.get(start, "clausal") == "clausal":
                self.coord_ctxs[start] = "verbal"
            self.coord_ctxs.setdefault(finish, "verbal")
        else:
            top = ContextNode("top", ContextNodeContent())
            g.add_node(top)
            if self.verb_coord:
                ctx_start = _first(g.context_graph.get_in_neighbors(ctx_start))
            g.add_context_edge(ContextHeadEdge(GraphLabels.OR), top, ctx_start)
            start.content.context = ctx_start.label
            g.add_context_edge(ContextHeadEdge(GraphLabels.OR), top, ctx_finish)
            finish.content.context = ctx_finish.label
            self.clausal_coord = True
            self.coord_ctxs.setdefault(start, "clausal")
            self.coord_ctxs.setdefault(finish, "clausal")

    def _integrate_conjunction(self, edge) -> None:
        g = self.graph
        start = self.dep_graph.get_start_node(edge)
        finish = self.dep_graph.get_end_node(edge)
        if g.role_graph.get_in_neighbors(start) and g.role_graph.get_in_neighbors(finish):
            if not self.dep_graph.get_in_neighbors(start):
                comb = g.role_graph.get_in_neighbors(start)[0]
                label = f"ctx({comb.label})"
                ctx_comb = None
                for c in g.context_graph.get_nodes():
                    if c.label == label:
                        ctx_comb = c
                if ctx_comb is None:
                    ctx_comb = ContextNode(label, ContextNodeContent())
                found1 = found2 = False
                for ce in g.context_graph.get_edges():
                    if ce.label == "ctx_hd" and ce.source_vertex_id == ctx_comb.label:
                        if ce.dest_vertex_id == start.label:
                            found1 = True
                        if ce.dest_vertex_id == finish.label:
                            found2 = True
                if not found1:
                    g.add_context_edge(ContextHeadEdge(GraphLabels.CONTEXT_HEAD), ctx_comb, start)
                if not found2:
                    g.add_context_edge(ContextHeadEdge(GraphLabels.CONTEXT_HEAD), ctx_comb, finish)
                self.verb_coord = True
                if self.coord_ctxs.get(start, "clausal") == "clausal":
                    self.coord_ctxs[start] = "verbal"
                self.coord_ctxs.setdefault(finish, "verbal")
            else:
                self.coord = True
                self.coord_ctxs.setdefault(start, "other")
                self.coord_ctxs.setdefault(finish, "other")
        else:
            self.clausal_coord = True
            self.coord_ctxs.setdefault(start, "clausal")
            self.coord_ctxs.setdefault(finish, "clausal")

    def _integrate_coordinating_contexts(self, scoped_edges=()) -> None:
        for edge in self.dep_graph.get_edges():
            if edge in scoped_edges:
                continue
            if edge.label == "conj:or":
                self._integrate_disjunction(edge)
            elif edge.label in ("conj:and", "conj:nor"):
                self._integrate_conjunction(edge)

    def _integrate_clausal_contexts(self) -> None:
        g = self.graph
        for edge in g.role_graph.get_edges():
            if edge.label in ("sem_comp", "sem_xcomp"):
                start = g.get_start_node(edge)
                finish = g.get_finish_node(edge)
                if start in self.impl_ctxs:
                    continue
                ctx_start = self._add_self_context(start, True)
                ctx_finish = self._add_self_context(finish, True)
                label = start.label[:start.label.find("_")] if "_" in start.label else start.label
                g.add_context_edge(ContextHeadEdge(label), ctx_start, ctx_finish)
                if isinstance(finish, SkolemNode):
                    finish.content.context = ctx_start.label

    def _set_ctx_of_complement(self, child, ctx_label: str) -> None:
        if isinstance(child, SkolemNode):
            child.content.context = ctx_label
        else:
            for elem in self.graph.get_out_neighbors(child):
                if isinstance(elem, SkolemNode):
                    elem.content.context = ctx_label

    def _integrate_implicative_contexts(self) -> None:
        g = self.graph
        rg = g.role_graph
        for node in rg.get_nodes():
            if not isinstance(node, SkolemNode):
                continue
            stem = node.content.stem
            is_neg = any(e.label == "neg" for e in self.dep_graph.get_out_edges(node))
            comple = "_n"
            for edge in rg.get_out_edges(node):
                if edge.label == "sem_xcomp":
                    comple = "_to"
                    break
                if edge.label == "sem_comp":
                    comple = "_that"
                    break
                if edge.label == "sem_obj":
                    comple = "_other"
            if stem + comple not in self.map_of_impl:
                if comple != "_n":
                    comple = "_other"
                if stem + comple not in self.map_of_impl:
                    continue
            signature = self.map_of_impl[stem + comple].split("_")
            # Negating pretend scopes over the pretense alone.
            negation = (ContextNode("negation", ContextNodeContent())
                        if is_neg and stem != "pretend" else None)
            self.impl_ctxs[node] = "impl"
            label_edge = self._truth_edge(signature[0])
            ctx_impl = self._add_self_context(node, True)
            children = rg.get_out_neighbors(node)
            found = False
            for wanted in (("sem_comp", "sem_xcomp"), ("sem_obj",)):
                if found:
                    break
                for child in children:
                    if not isinstance(child, TermNode):
                        continue
                    if _first(rg.get_edges(node, child)).label not in wanted:
                        continue
                    ctx_child = self._add_self_context(child, True)
                    g.add_context_edge(label_edge, ctx_impl, ctx_child)
                    self._set_ctx_of_complement(child, ctx_impl.label)
                    found = True
                    if negation is not None:
                        label_edge = self._truth_edge(signature[1])
                        g.add_context_edge(label_edge, negation, ctx_child)

    def _clause_scope(self, predicate):
        """Include local negation and modality, stopping at embedding predicates."""
        con = self.graph.context_graph
        ctx = next((con.get_start_node(e) for e in con.get_in_edges(predicate)
                    if e.label == GraphLabels.CONTEXT_HEAD), None)
        if ctx is None:
            return self._add_self_context(predicate, True)
        while True:
            parents = con.get_in_edges(ctx)
            if len(parents) != 1:
                break
            edge = parents[0]
            parent = con.get_start_node(edge)
            if edge.label not in self.modals and not (
                    edge.label == GraphLabels.ANTIVER and parent in self.neg_ctxs):
                break
            ctx = parent
        return ctx

    def _conditional_edge(self):
        """Find a single ordinary if-clause, ignoring enhanced copies on conjuncts."""
        deps = self.dep_graph
        candidates = [e for e in deps.get_edges() if e.label in ("advcl:if", "advcl")]
        if not candidates:
            return None
        words = {n.content.position: n.content.surface.lower() for n in deps.get_nodes()}
        markers = [i for i, word in words.items() if word == "if"]
        # Repeated if (including iff) needs a separate scope analysis.
        if len(markers) > 1 or (markers and words.get(markers[0] - 1) in ("only", "even", "as")):
            return None
        for edge in candidates:
            condition = deps.get_end_node(edge)
            children = deps.get_out_edges(condition)
            marked = any(e.label == "mark" and deps.get_end_node(e).content.stem.lower() == "if"
                         for e in children)
            if not marked and (markers or edge.label != "advcl:if"):
                continue
            operators = {e.label for e in children if e.label.startswith("conj")}
            if operators and operators not in ({"conj:and"}, {"conj:or"}):
                return None
            return edge
        return None

    def _conditional_coordination(self, edge):
        if edge is None:
            return [], []
        deps = self.dep_graph
        premise = deps.get_end_node(edge)
        conclusion = deps.get_start_node(edge)
        premise_parts = [e for e in deps.get_out_edges(premise)
                         if e.label in ("conj:and", "conj:or")]
        conclusion_parts = []
        if premise.content.position < conclusion.content.position:
            # A fronted if-clause can scope over a coordinated conclusion.
            subjects = self._subjects(conclusion)
            parts = [e for e in deps.get_out_edges(conclusion)
                     if e.label.startswith("conj")
                     and self._subjects(deps.get_end_node(e)) <= subjects]
            if parts and {e.label for e in parts} in ({"conj:and"}, {"conj:or"}):
                conclusion_parts = parts
        return premise_parts, conclusion_parts

    def _subjects(self, predicate):
        return {self.dep_graph.get_end_node(e) for e in self.dep_graph.get_out_edges(predicate)
                if e.label.startswith(("nsubj", "csubj"))}

    def _coordinate_clause(self, scope, parts, index):
        if not parts:
            return scope
        operator = GraphLabels.AND if parts[0].label == "conj:and" else GraphLabels.OR
        group = ContextNode(f"ctx({operator}_{index})", ContextNodeContent())
        deps = self.dep_graph
        con = self.graph.context_graph
        head = deps.get_start_node(parts[0])
        # An auxiliary shared by the coordinated predicates scopes the group.
        # A conjunct with its own auxiliary or subject can have separate scope.
        shared_aux = any(e.label == "aux" and deps.get_end_node(e).content.stem in self.modals
                         for e in deps.get_out_edges(head))
        conjuncts = [deps.get_end_node(e) for e in parts]
        shared_aux &= all(not self._subjects(n) - self._subjects(head)
                          and not any(e.label.startswith("aux") for e in deps.get_out_edges(n))
                          for n in conjuncts)
        first = scope
        if shared_aux:
            wrapper = next((e for n in con.get_out_reach(scope) for e in con.get_out_edges(n)
                            if (e.label == GraphLabels.ANTIVER or e.label in self.modals)
                            and head in con.get_out_neighbors(con.get_end_node(e))), None)
            if wrapper is not None:
                parent = con.get_start_node(wrapper)
                first = con.get_end_node(wrapper)
                self.graph.remove_context_edge(wrapper)
                self.graph.add_context_edge(ContextHeadEdge(wrapper.label), parent, group)
        self.graph.add_context_edge(ContextHeadEdge(operator), group, first)
        for conjunct in parts:
            part = self._clause_scope(self.dep_graph.get_end_node(conjunct))
            self.graph.add_context_edge(ContextHeadEdge(operator), group, part)

        return scope if first is not scope else group

    def _scope_combined_heads(self, premise_parts, conclusion_parts, premise, conclusion):
        """Keep synthetic role heads from asserting the two branches together."""
        con = self.graph.context_graph
        roles = self.graph.role_graph
        groups = {}
        for parts, scope in ((premise_parts, premise), (conclusion_parts, conclusion)):
            if parts:
                members = {self.dep_graph.get_start_node(parts[0])}
                members.update(self.dep_graph.get_end_node(e) for e in parts)
                groups[frozenset(members)] = scope
        if not groups:
            return
        combined = frozenset().union(*groups)
        for ctx in list(con.get_nodes()):
            edges = con.get_out_edges(ctx)
            if con.get_in_edges(ctx) or len(edges) != 1 or edges[0].label != GraphLabels.CONTEXT_HEAD:
                continue
            head = con.get_end_node(edges[0])
            members = frozenset(roles.get_end_node(e) for e in roles.get_out_edges(head)
                                if e.label == GraphLabels.IS_ELEMENT)
            if members in groups:
                self.graph.remove_context_node(ctx)
                self.graph.add_context_edge(ContextHeadEdge(GraphLabels.CONTEXT_HEAD), groups[members], head)
            elif len(groups) == 2 and members == combined:
                self.graph.remove_context_node(ctx)
                # Keep the predicate in the role and combined graphs. It has
                # no proposition of its own in the context layer.
                if not con.get_edges(head):
                    con.remove_node(head)
                if not self.graph.distr_graph.get_edges(head):
                    self.graph.distr_graph.remove_node(head)

    def integrate_hypothetical_contexts(self, edge, premise_parts, conclusion_parts) -> None:
        """Represent Q if P as one implication with two scoped arguments."""
        deps = self.dep_graph
        con = self.graph.context_graph
        condition = deps.get_end_node(edge)
        result = deps.get_start_node(edge)
        conclusion = self._clause_scope(result)
        premise = self._clause_scope(condition)
        if conclusion is premise:
            return

        implication = ContextNode(f"ctx(if_{condition.content.position})", ContextNodeContent())
        # In "we say that Q if P", say embeds the entire implication.
        for parent_edge in list(con.get_in_edges(conclusion)):
            parent = con.get_start_node(parent_edge)
            self.graph.remove_context_edge(parent_edge)
            self.graph.add_context_edge(ContextHeadEdge(parent_edge.label), parent, implication)
        premise = self._coordinate_clause(premise, premise_parts, condition.content.position)
        conclusion = self._coordinate_clause(conclusion, conclusion_parts, result.content.position)
        self._scope_combined_heads(premise_parts, conclusion_parts, premise, conclusion)
        self.graph.add_context_edge(ContextHeadEdge(GraphLabels.ANTECEDENT), implication, premise)
        self.graph.add_context_edge(ContextHeadEdge(GraphLabels.CONSEQUENT), implication, conclusion)
