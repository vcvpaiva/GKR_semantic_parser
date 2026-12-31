"""Graph layer of GKR (port of the Java ``sem.graph`` package).

Nodes and edges are compared by identity, exactly as in the Java code (which
does not override ``equals``/``hashCode``). Containers keep insertion order so
that results are deterministic.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Optional, Set, Tuple


# --------------------------------------------------------------------------
# Labels (GraphLabels.java)
# --------------------------------------------------------------------------
class GraphLabels:
    CONTEXT_HEAD = "ctx_hd"
    OR = "coord_or"
    AND = "coord_and"
    ANTECEDENT = "antecedent"
    CONSEQUENT = "consequent"
    VER = "veridical"
    ANTIVER = "antiveridical"
    AVER = "averidical"
    IMPERATIVE = "imperative"
    INTERROGATIVE = "interrogative"
    MUST = "must"
    MAY = "may"
    MIGHT = "might"
    SHOULD = "should"
    OUGHT = "ought"
    NEED = "need"
    contextEdgeLabels = {CONTEXT_HEAD, OR, AND, ANTECEDENT, CONSEQUENT,
                         IMPERATIVE, INTERROGATIVE, MUST, MAY, MIGHT,
                         SHOULD, OUGHT, NEED, VER, ANTIVER, AVER}

    PRONOUN_RESOLUTION = "prounoun_res"
    NAME_RESOLUTION = "name_res"
    IDENTICAL_TO = "identical_to"
    APPOS_IDENTICAL_TO = "appos_identical_to"
    linkEdgeLabels = {PRONOUN_RESOLUTION, NAME_RESOLUTION, IDENTICAL_TO, APPOS_IDENTICAL_TO}

    CARDINAL = "cardinality"
    SPECIFIER = "specifier"
    TENSE = "tense"
    ASPECT = "aspect"
    PART_OF = "part_of"
    NTYPE = "name"
    propertyEdgeLabels = {CARDINAL, SPECIFIER, TENSE, ASPECT, PART_OF, NTYPE}

    LEX = "lex"
    AMOD = "amod"
    IS_ELEMENT = "is_element"
    RESTRICTION = "rstr"
    PMOD = "pmod"
    SUBJ = "sem_subj"
    OBJ = "sem_obj"
    IOBJ = "sem_iobj"
    COMP = "sem_comp"
    XCOMP = "sem_xcomp"
    NMOD = "nmod"
    NMOD_COMP = "nmod_comp"
    MOD = "mod"
    COMPOUND = "cmp"
    roleEdgeLabels = {AMOD, IS_ELEMENT, RESTRICTION, PMOD, SUBJ, OBJ, COMP, XCOMP, NMOD,
                      NMOD_COMP, COMPOUND, MOD, IOBJ}


# --------------------------------------------------------------------------
# Node contents
# --------------------------------------------------------------------------
class NodeContent:
    def __str__(self) -> str:
        return ""


class TermNodeContent(NodeContent):
    pass


class ContextNodeContent(TermNodeContent):
    pass


class ValueNodeContent(NodeContent):
    pass


class DistributionalNodeContent(NodeContent):
    pass


class SkolemNodeContent(TermNodeContent):
    def __init__(self, skolem: str = "", surface: str = "", stem: str = "",
                 part_of_speech: str = "", sub_part_of_speech: str = "", pos_tag: str = "",
                 context: str = "", position: int = 0, derived: bool = False):
        self.skolem = skolem
        self.surface = surface
        self.stem = stem
        self.part_of_speech = part_of_speech
        self.sub_part_of_speech = sub_part_of_speech
        self.pos_tag = pos_tag
        self.context = context
        self.position = position
        self.derived = derived

    def __str__(self) -> str:
        return (f"{self.skolem}({self.stem},{self.surface},{self.part_of_speech},"
                f"{self.sub_part_of_speech},{self.pos_tag},{self.context},{self.position},"
                f"{str(self.derived).lower()})")


class SenseNodeContent(NodeContent):
    def __init__(self, sense_id: str = ""):
        self.sense_id = sense_id
        self.sense_key = ""
        self.embed = None
        self.concepts: List[str] = []
        self.synonyms: List[str] = []
        self.hypernyms: List[str] = []
        self.hyponyms: List[str] = []
        self.antonyms: List[str] = []
        self.hierarchy_precomputed = False
        self.sub_concepts: Optional[Dict[str, int]] = None
        self.super_concepts: Optional[Dict[str, int]] = None
        self.sense_score = 0.0

    def add_concept(self, concept: str) -> None:
        self.concepts.append(concept)

    def add_super_concept(self, concept: str, distance: int) -> None:
        if self.super_concepts is None:
            self.super_concepts = {}
        self.super_concepts[concept] = distance

    def add_sub_concept(self, concept: str, distance: int) -> None:
        if self.sub_concepts is None:
            self.sub_concepts = {}
        self.sub_concepts[concept] = distance

    def get_super_concept_distance(self, concept: str) -> int:
        if self.super_concepts is None:
            return -1
        if concept in self.super_concepts:
            return self.super_concepts[concept]
        return 0 if concept in self.concepts else -1

    def get_sub_concept_distance(self, concept: str) -> int:
        if self.sub_concepts is None:
            return -1
        if concept in self.sub_concepts:
            return self.sub_concepts[concept]
        return 0 if concept in self.concepts else -1

    def is_concept_hierarchy_precomputed(self) -> bool:
        return bool(self.hierarchy_precomputed or self.sub_concepts or self.super_concepts)

    def __str__(self) -> str:
        return f"{self.sense_id}([ {' '.join(self.concepts)} ],[ "


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------
class SemanticNode:
    def __init__(self, label: str, content: Optional[NodeContent] = None):
        self.label = label
        self.content = content

    @property
    def id(self) -> str:
        return self.label

    def __str__(self) -> str:
        return self.label

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.label!r})"

    def __lt__(self, other: "SemanticNode") -> bool:
        return (self.label, str(self.content)) < (other.label, str(other.content))


class TermNode(SemanticNode):
    pass


class ContextNode(TermNode):
    pass


class SkolemNode(TermNode):
    content: SkolemNodeContent

    @property
    def stem(self) -> str:
        return self.content.stem

    @property
    def position(self) -> int:
        return self.content.position

    @property
    def part_of_speech(self) -> str:
        return self.content.part_of_speech

    @property
    def surface(self) -> str:
        return self.content.surface

    @property
    def context(self) -> str:
        return self.content.context

    @property
    def skolem(self) -> str:
        return self.content.skolem


class SenseNode(SemanticNode):
    content: SenseNodeContent


class ValueNode(SemanticNode):
    pass


class DistributionalNode(SemanticNode):
    pass


# --------------------------------------------------------------------------
# Edges
# --------------------------------------------------------------------------
class SemanticEdge:
    def __init__(self, label: str, content: object = None):
        self.label = label
        self.content = content
        self.source_vertex_id: Optional[str] = None
        self.dest_vertex_id: Optional[str] = None

    @property
    def id(self) -> str:
        return f"{self.source_vertex_id}-{self.label}-{self.dest_vertex_id}"

    def __str__(self) -> str:
        return self.label

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.source_vertex_id}-{self.label}->{self.dest_vertex_id})"

    def __lt__(self, other: "SemanticEdge") -> bool:
        return (self.label, self.source_vertex_id or "", self.dest_vertex_id or "") < \
            (other.label, other.source_vertex_id or "", other.dest_vertex_id or "")


class RoleEdge(SemanticEdge):
    pass


class ContextEdge(SemanticEdge):
    pass


class ContextHeadEdge(SemanticEdge):
    pass


class PropertyEdge(SemanticEdge):
    pass


class LexEdge(SemanticEdge):
    pass


class LinkEdge(SemanticEdge):
    pass


class LexCoRefEdgeLex(LinkEdge):
    pass


# --------------------------------------------------------------------------
# SemGraph (port of SemJGraphT: a directed multigraph)
# --------------------------------------------------------------------------
class SemGraph:
    """Directed multigraph over SemanticNodes/SemanticEdges (identity semantics)."""

    def __init__(self) -> None:
        self._nodes: Dict[SemanticNode, None] = {}
        self._edges: Dict[SemanticEdge, Tuple[SemanticNode, SemanticNode]] = {}
        self._out: Dict[SemanticNode, Dict[SemanticEdge, None]] = {}
        self._in: Dict[SemanticNode, Dict[SemanticEdge, None]] = {}

    # -- mutation ---------------------------------------------------------
    def add_node(self, node: SemanticNode) -> None:
        if node not in self._nodes:
            self._nodes[node] = None
            self._out[node] = {}
            self._in[node] = {}

    def add_edge(self, start: SemanticNode, end: SemanticNode, edge: SemanticEdge) -> None:
        self.add_node(start)
        self.add_node(end)
        if edge in self._edges:
            return
        self._edges[edge] = (start, end)
        self._out[start][edge] = None
        self._in[end][edge] = None
        edge.source_vertex_id = start.label
        edge.dest_vertex_id = end.label

    def remove_edge(self, edge: SemanticEdge) -> None:
        if edge not in self._edges:
            return
        start, end = self._edges.pop(edge)
        self._out[start].pop(edge, None)
        self._in[end].pop(edge, None)

    def remove_node(self, node: SemanticNode) -> None:
        if node not in self._nodes:
            return
        for e in list(self._out[node]) + list(self._in[node]):
            self.remove_edge(e)
        del self._nodes[node]
        del self._out[node]
        del self._in[node]

    # -- queries ------------------------------------------------------------
    def contains_node(self, node: SemanticNode) -> bool:
        return node in self._nodes

    def contains_edge(self, edge: SemanticEdge) -> bool:
        return edge in self._edges

    def get_nodes(self) -> List[SemanticNode]:
        return list(self._nodes)

    def get_edges(self, start: Optional[SemanticNode] = None,
                  end: Optional[SemanticNode] = None) -> List[SemanticEdge]:
        if start is None:
            return list(self._edges)
        if end is None:
            if start not in self._nodes:
                return []
            return list(dict.fromkeys(list(self._out[start]) + list(self._in[start])))
        if start not in self._nodes or end not in self._nodes:
            return []
        return [e for e in self._out[start] if self._edges[e][1] is end]

    def get_in_edges(self, node: SemanticNode) -> List[SemanticEdge]:
        return list(self._in.get(node, ()))

    def get_out_edges(self, node: SemanticNode) -> List[SemanticEdge]:
        return list(self._out.get(node, ()))

    def get_in_neighbors(self, node: SemanticNode) -> List[SemanticNode]:
        return list(dict.fromkeys(self._edges[e][0] for e in self._in.get(node, ())))

    def get_out_neighbors(self, node: SemanticNode) -> List[SemanticNode]:
        return list(dict.fromkeys(self._edges[e][1] for e in self._out.get(node, ())))

    def get_neighbors(self, node: SemanticNode) -> List[SemanticNode]:
        return list(dict.fromkeys(self.get_in_neighbors(node) + self.get_out_neighbors(node)))

    def get_start_node(self, edge: SemanticEdge) -> Optional[SemanticNode]:
        se = self._edges.get(edge)
        return se[0] if se else None

    def get_end_node(self, edge: SemanticEdge) -> Optional[SemanticNode]:
        se = self._edges.get(edge)
        return se[1] if se else None

    def _bfs(self, node: SemanticNode, reverse: bool = False):
        """Yield (node, spanning-tree edge) pairs in breadth-first order."""
        if node not in self._nodes:
            return
        seen = {node}
        queue = deque([node])
        yield node, None
        adj = self._in if reverse else self._out
        while queue:
            cur = queue.popleft()
            for e in adj[cur]:
                nxt = self._edges[e][0] if reverse else self._edges[e][1]
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
                    yield nxt, e

    def breadth_first_traversal(self, node: SemanticNode) -> List[SemanticNode]:
        return [n for n, _ in self._bfs(node)]

    def breadth_first_traversal_edges(self, node: SemanticNode) -> List[Optional[SemanticEdge]]:
        return [e for _, e in self._bfs(node)]

    def get_out_reach(self, node: SemanticNode) -> List[SemanticNode]:
        return self.breadth_first_traversal(node)

    def get_out_reach_edges(self, node: SemanticNode) -> List[Optional[SemanticEdge]]:
        return self.breadth_first_traversal_edges(node)

    def get_in_reach(self, node: SemanticNode) -> List[SemanticNode]:
        return [n for n, _ in self._bfs(node, reverse=True)]

    def _shortest_path(self, start, end, undirected: bool) -> List[SemanticEdge]:
        if start not in self._nodes or end not in self._nodes:
            return []
        if start is end:
            return []
        prev: Dict[SemanticNode, Tuple[SemanticNode, SemanticEdge]] = {}
        seen = {start}
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            cand = [(e, self._edges[e][1]) for e in self._out[cur]]
            if undirected:
                cand += [(e, self._edges[e][0]) for e in self._in[cur]]
            for e, nxt in cand:
                if nxt in seen:
                    continue
                seen.add(nxt)
                prev[nxt] = (cur, e)
                if nxt is end:
                    path = []
                    n = end
                    while n is not start:
                        p, pe = prev[n]
                        path.append(pe)
                        n = p
                    return list(reversed(path))
                queue.append(nxt)
        return []

    def get_shortest_path(self, start: SemanticNode, end: SemanticNode) -> List[SemanticEdge]:
        return self._shortest_path(start, end, undirected=False)

    def get_shortest_undirected_path(self, start: SemanticNode, end: SemanticNode) -> List[SemanticEdge]:
        return self._shortest_path(start, end, undirected=True)

    def merge(self, other: "SemGraph") -> None:
        for n in other.get_nodes():
            self.add_node(n)
        for e in other.get_edges():
            if e not in self._edges:
                self.add_edge(other.get_start_node(e), other.get_end_node(e), e)

    def get_sub_graph(self, nodes: Iterable[SemanticNode], edges: Iterable[SemanticEdge]) -> "SemGraph":
        sub = SemGraph()
        node_set = [n for n in nodes if n in self._nodes]
        for n in node_set:
            sub.add_node(n)
        members = set(node_set)
        for e in edges:
            se = self._edges.get(e)
            if se and se[0] in members and se[1] in members:
                sub._edges[e] = se
                sub._out[se[0]][e] = None
                sub._in[se[1]][e] = None
        return sub

    def is_empty(self) -> bool:
        return not self._nodes

    def __len__(self) -> int:
        return len(self._nodes)
