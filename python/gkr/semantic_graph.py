"""Port of ``sem.graph.SemanticGraph``: the layered GKR graph."""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from .declarations import Declaration
from .graph import (ContextNode, GraphLabels, LexEdge, RoleEdge, SemanticEdge, SemanticNode,
                    SemGraph, SenseNode, SkolemNode, TermNode)

ROLE, CONTEXT, PROPERTY, LEX, LINK, DEPENDENCY, DISTRIBUTION = (
    "role", "context", "property", "lex", "link", "dependency", "distribution")


class SemanticGraph:
    """A semantic graph comprising concept (role), context, property, lexical, link
    (coreference), dependency and distributional sub-graphs."""

    def __init__(self) -> None:
        self.graph = SemGraph()
        self.role_graph = SemGraph()
        self.context_graph = SemGraph()
        self.property_graph = SemGraph()
        self.lex_graph = SemGraph()
        self.link_graph = SemGraph()
        self.dependency_graph = SemGraph()
        self.distr_graph = SemGraph()
        self.root_node: Optional[SemanticNode] = None
        self.name = ""
        self.declaration: Optional[Declaration] = None

    # -- combined views ---------------------------------------------------
    def _union(self, *graphs: SemGraph) -> SemGraph:
        nodes: Dict[SemanticNode, None] = {}
        edges: Dict[SemanticEdge, None] = {}
        for g in graphs:
            nodes.update(dict.fromkeys(g.get_nodes()))
            edges.update(dict.fromkeys(g.get_edges()))
        return self.get_sub_graph(nodes, edges)

    def get_roles_and_ctx_graph(self) -> SemGraph:
        return self._union(self.role_graph, self.context_graph)

    def get_roles_ctx_and_properties_graph(self) -> SemGraph:
        return self._union(self.role_graph, self.context_graph, self.property_graph)

    def get_roles_and_coref_graph(self) -> SemGraph:
        if self.link_graph.is_empty():
            return SemGraph()
        return self._union(self.role_graph, self.link_graph)

    def subgraphs(self) -> Dict[str, SemGraph]:
        return {"dependency": self.dependency_graph, "roles": self.role_graph,
                "contexts": self.context_graph, "properties": self.property_graph,
                "lexical": self.lex_graph, "coreference": self.link_graph,
                "distributional": self.distr_graph}

    # -- mutation -----------------------------------------------------------
    def add_node(self, node: SemanticNode) -> None:
        self.graph.add_node(node)

    def _add_directed_edge(self, edge, start, finish, sub: str) -> None:
        if edge is None or start is None or finish is None:
            return
        self.graph.add_edge(start, finish, edge)
        if sub == LEX:
            self.lex_graph.add_edge(start, finish, edge)
        elif sub == PROPERTY:
            self.property_graph.add_edge(start, finish, edge)
        elif sub == LINK:
            self.link_graph.add_edge(start, finish, edge)
        elif sub == DEPENDENCY:
            self.dependency_graph.add_edge(start, finish, edge)
        elif sub == CONTEXT:
            self.context_graph.add_edge(start, finish, edge)
            self.distr_graph.add_edge(start, finish, edge)
        elif sub == ROLE:
            self.property_graph.add_edge(start, finish, edge)
            self.lex_graph.add_edge(start, finish, edge)
            self.role_graph.add_edge(start, finish, edge)
        elif sub == DISTRIBUTION:
            self.distr_graph.add_edge(start, finish, edge)

    def add_role_edge(self, edge, start, finish):
        self._add_directed_edge(edge, start, finish, ROLE)

    def add_context_edge(self, edge, start, finish):
        self._add_directed_edge(edge, start, finish, CONTEXT)

    def add_lex_edge(self, edge, start, finish):
        self._add_directed_edge(edge, start, finish, LEX)

    def add_property_edge(self, edge, start, finish):
        self._add_directed_edge(edge, start, finish, PROPERTY)

    def add_link_edge(self, edge, start, finish):
        self._add_directed_edge(edge, start, finish, LINK)

    def add_dependency_edge(self, edge, start, finish):
        self._add_directed_edge(edge, start, finish, DEPENDENCY)

    def add_distributional_edge(self, edge, start, finish):
        self._add_directed_edge(edge, start, finish, DISTRIBUTION)

    def _remove_edge(self, edge, sub: str) -> None:
        self.graph.remove_edge(edge)
        if sub == ROLE:
            self.property_graph.remove_edge(edge)
            self.lex_graph.remove_edge(edge)
            self.role_graph.remove_edge(edge)
        else:
            self._sub(sub).remove_edge(edge)
            if sub == CONTEXT:
                self.distr_graph.remove_edge(edge)

    def _remove_node(self, node, sub: str) -> None:
        self.graph.remove_node(node)
        if sub == ROLE:
            self.property_graph.remove_node(node)
            self.lex_graph.remove_node(node)
            self.role_graph.remove_node(node)
        else:
            self._sub(sub).remove_node(node)
            if sub == CONTEXT:
                self.distr_graph.remove_node(node)

    def _sub(self, sub: str) -> SemGraph:
        return {LEX: self.lex_graph, PROPERTY: self.property_graph, LINK: self.link_graph,
                DEPENDENCY: self.dependency_graph, CONTEXT: self.context_graph,
                DISTRIBUTION: self.distr_graph}[sub]

    def remove_role_edge(self, e): self._remove_edge(e, ROLE)
    def remove_context_edge(self, e): self._remove_edge(e, CONTEXT)
    def remove_lex_edge(self, e): self._remove_edge(e, LEX)
    def remove_property_edge(self, e): self._remove_edge(e, PROPERTY)
    def remove_link_edge(self, e): self._remove_edge(e, LINK)
    def remove_dependency_edge(self, e): self._remove_edge(e, DEPENDENCY)
    def remove_role_node(self, n): self._remove_node(n, ROLE)
    def remove_context_node(self, n): self._remove_node(n, CONTEXT)
    def remove_lex_node(self, n): self._remove_node(n, LEX)
    def remove_property_node(self, n): self._remove_node(n, PROPERTY)
    def remove_link_node(self, n): self._remove_node(n, LINK)
    def remove_dependency_node(self, n): self._remove_node(n, DEPENDENCY)

    def merge(self, other: "SemanticGraph") -> None:
        self.graph.merge(other.graph)
        self.role_graph.merge(other.role_graph)
        self.context_graph.merge(other.context_graph)
        self.property_graph.merge(other.property_graph)
        self.lex_graph.merge(other.lex_graph)
        self.link_graph.merge(other.link_graph)
        self.dependency_graph.merge(other.dependency_graph)

    # -- whole-graph queries ------------------------------------------------
    def get_out_neighbors(self, node): return self.graph.get_out_neighbors(node)
    def get_in_neighbors(self, node): return self.graph.get_in_neighbors(node)
    def get_out_edges(self, node): return self.graph.get_out_edges(node)
    def get_in_edges(self, node): return self.graph.get_in_edges(node)
    def get_start_node(self, edge): return self.graph.get_start_node(edge)
    def get_finish_node(self, edge): return self.graph.get_end_node(edge)
    def get_sub_graph(self, nodes, edges): return self.graph.get_sub_graph(nodes, edges)
    def get_shortest_path(self, s, e): return self.role_graph.get_shortest_path(s, e)
    def get_shortest_undirected_path(self, s, e): return self.role_graph.get_shortest_undirected_path(s, e)
    def is_empty(self) -> bool: return self.graph.is_empty()

    def has_lexical_nodes(self, term) -> bool:
        return self.lex_graph.contains_node(term) and any(
            type(e) is LexEdge for e in self.lex_graph.get_out_edges(term))

    def get_term_nodes(self) -> List[TermNode]:
        ret = [n for n in self.role_graph.get_nodes() if isinstance(n, TermNode)]
        ret += [n for n in self.context_graph.get_nodes() if isinstance(n, TermNode) and n not in ret]
        return ret

    def get_skolems_and_derived_skolems(self) -> List[SkolemNode]:
        return [n for n in self.graph.get_nodes() if isinstance(n, SkolemNode)]

    def get_derived_skolems(self) -> List[SkolemNode]:
        role = set(self.role_graph.get_nodes())
        return [n for n in self.lex_graph.get_nodes() if n not in role and isinstance(n, SkolemNode)]

    def get_skolems(self) -> List[SkolemNode]:
        return [n for n in self.role_graph.get_nodes() if isinstance(n, SkolemNode)]

    def get_linked_nodes(self) -> List[TermNode]:
        return [n for n in self.link_graph.get_nodes() if isinstance(n, TermNode)]

    def get_links(self, node=None) -> List[SemanticEdge]:
        if node is None:
            return self.link_graph.get_edges()
        return self.link_graph.get_out_edges(node)

    def get_in_links(self, node) -> List[SemanticEdge]:
        return self.link_graph.get_in_edges(node)

    def get_context_nodes(self) -> List[ContextNode]:
        return [n for n in self.context_graph.get_nodes() if type(n) is ContextNode]

    def get_derived_term_nodes(self) -> List[TermNode]:
        return [n for n in self.lex_graph.get_nodes() if isinstance(n, TermNode)]

    def get_senses(self, term) -> List[SenseNode]:
        return [n for n in self.lex_graph.get_out_neighbors(term) if isinstance(n, SenseNode)]

    def get_restrictions(self, term) -> List[TermNode]:
        return [self.get_finish_node(e) for e in self.role_graph.get_out_edges(term) if e.label == "rstr"]

    def get_direct_modifiers(self, node) -> List[SkolemNode]:
        ret: List[SkolemNode] = []
        for role in self.role_graph.get_out_edges(node):
            if type(role) is RoleEdge and role.label != "rstr":
                n = self.get_finish_node(role)
                if isinstance(n, SkolemNode):
                    ret.append(n)
                elif isinstance(n, TermNode):
                    ret += [h for h in self.role_graph.get_out_neighbors(n) if isinstance(h, SkolemNode)]
        return ret

    def get_lex_modifiers(self, node) -> List[SkolemNode]:
        ret: List[SkolemNode] = []
        if not self.role_graph.contains_node(node) and self.lex_graph.contains_node(node):
            ret = [n for n in self.lex_graph.get_out_neighbors(node) if isinstance(n, SkolemNode)]
        elif self.lex_graph.contains_node(node):
            for s in self.lex_graph.get_out_neighbors(node):
                if isinstance(s, SenseNode):
                    ret += [n for n in self.lex_graph.get_out_neighbors(s) if isinstance(n, SkolemNode)]
        return ret

    def get_all_modifiers(self, node) -> List[SkolemNode]:
        ret: List[SkolemNode] = []
        if not self.role_graph.contains_node(node):
            return ret
        ins = self.role_graph.get_in_neighbors(node)
        if ins:
            inc = ins[0]
            if isinstance(inc, TermNode) and not isinstance(inc, SkolemNode):
                for n in self.role_graph.get_out_reach(inc):
                    es = self.role_graph.get_edges(inc, n)
                    if (isinstance(n, SkolemNode) and n is not node and not self.is_rstr(n)
                            and len(es) == 1 and es[0].label != "is_element"):
                        ret.append(n)
        for n in self.role_graph.get_out_reach(node):
            if isinstance(n, SkolemNode) and n is not node and not self.is_rstr(n) and n not in ret:
                ret.append(n)
        return ret

    def get_all_lex_modifiers(self, node) -> List[SkolemNode]:
        return [n for n in self.lex_graph.get_out_reach(node)
                if isinstance(n, SkolemNode) and not self.role_graph.contains_node(n)]

    def is_lex_co_ref(self, node) -> bool:
        return bool(self.link_graph.get_in_edges(node))

    def is_rstr(self, node) -> bool:
        if self.role_graph.contains_node(node):
            return any(e.label in ("rstr", "ref") for e in self.get_in_edges(node))
        return False

    def is_lexical(self, node) -> bool:
        return self.lex_graph.contains_node(node) and not self.role_graph.contains_node(node)

    # -- textual output (displayAsString) -----------------------------------
    def _node_and_properties_as_text(self, node) -> str:
        if node is None:
            return ""
        text = "(" + node.label
        for prop in self.property_graph.get_out_edges(node):
            if prop.label in GraphLabels.propertyEdgeLabels:
                text += "," + prop.dest_vertex_id
        ctx = ""
        if self.context_graph.contains_node(node):
            ins = self.context_graph.get_in_neighbors(node)
            parent_ctx = ins[0] if ins else None
            if parent_ctx is not None:
                if parent_ctx.label == f"ctx({node.label})":
                    pp = self.context_graph.get_in_neighbors(parent_ctx)
                    if pp:
                        link = self.context_graph.get_edges(pp[0], parent_ctx)[0]
                        ctx = f",{pp[0]}_{link}"
                elif "ctx(" in parent_ctx.label:
                    link = self.context_graph.get_edges(parent_ctx, node)[0]
                    ctx = f",{parent_ctx}_{link}"
                elif parent_ctx.label == "top":
                    ctx = ",top"
        elif isinstance(node, SkolemNode):
            ctx = f",{node.content.context}_veridical"
        return text + ctx + ")"

    def _modals_as_text(self, string: str, ctx_root) -> str:
        to_add = ""
        if ctx_root is None:
            return to_add
        for e in self.context_graph.get_out_edges(ctx_root):
            end = self.context_graph.get_end_node(e)
            if e.label == "ctx_hd":
                continue
            if re.search(r"\(" + re.escape(end.label) + r",.+top_" + re.escape(e.label) + r"\)", string):
                continue
            inner = end.label[4:-1]
            if not re.search(r"\(" + re.escape(inner) + r",.+top_" + re.escape(e.label) + r"\)", string):
                to_add += f"({end.label},top_{e})\n"
        return to_add

    def display_as_string(self) -> str:
        """Indented textual rendering used for test suites (``displayAsString``)."""
        out = ""
        traversed: Dict[str, List[SemanticEdge]] = {}
        ctx_root = None
        for n in self.context_graph.get_nodes():
            if not self.context_graph.get_in_edges(n):
                ctx_root = n
        role_roots = [n for n in self.role_graph.get_nodes() if not self.role_graph.get_in_edges(n)]
        role_root = None
        for edge in self.role_graph.get_edges():
            start = self.role_graph.get_start_node(edge)
            finish = self.role_graph.get_end_node(edge)
            for n in role_roots:
                if n is start or start in self.role_graph.get_out_reach(n):
                    role_root = n
                    break
            if role_root is None:
                return "Sentence was parsed but not converted to string because of unconnected nodes in role graph"
            dist_start = self.role_graph.get_shortest_path(role_root, start)
            dist_finish = dist_start + self.role_graph.get_shortest_path(start, finish)
            t_start = self._node_and_properties_as_text(start)
            t_finish = self._node_and_properties_as_text(finish)
            traversed[t_start] = dist_start
            if t_finish in traversed:
                traversed[t_finish + "$"] = dist_finish
            else:
                traversed[t_finish] = dist_finish
        inserted: List[str] = []
        for key, path in sorted(traversed.items(), key=lambda kv: len(kv[1])):
            label = ""
            idx_after = 0
            if path:
                last = path[-1]
                label = last.label
                parent_text = self._node_and_properties_as_text(self.graph.get_start_node(last))
                idx = out.find(parent_text)
                idx_after = idx + len(parent_text)
                if idx < 0:
                    idx_after = len(parent_text) - 1
            to_insert = "\t" * len(path) + label + ":" + key.replace("$", "")
            if to_insert not in inserted:
                idx_after = max(0, min(idx_after, len(out)))
                out = out[:idx_after] + "\n" + to_insert + out[idx_after:]
                inserted.append(to_insert)
        out = out[1:]
        text = self._modals_as_text(out, ctx_root) + out
        if self.declaration:
            text += f"\n{self.declaration}"
        return text

    def __str__(self) -> str:
        return self.display_as_string()
