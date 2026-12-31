"""Port of ``sem.mapper.DepGraphToSemanticGraph``: builds the layered GKR graph
from a (CoreNLP-style enhanced++) dependency parse."""
from __future__ import annotations

from typing import Dict, List, Optional

from . import declarations
from .graph import (GraphLabels, LexEdge, LinkEdge, PropertyEdge, RoleEdge, SemanticNode,
                    SenseNode, SenseNodeContent, SkolemNode, SkolemNodeContent, ValueNode,
                    ValueNodeContent)
from .parse import DepEdge, ParsedSentence, Token
from .roles_mapper import RolesMapper
from .semantic_graph import SemanticGraph

VERBAL_FORMS = ["MD", "VB", "VBD", "VBG", "VBN", "VBP", "VBZ"]
NOUN_FORMS = ["NN", "NNP", "NNS", "NNPS"]
QUANTIFIERS = ["many", "much", "plenty", "several", "some", "most", "all", "every"]
WH_INTERROGATIVES = ["who", "when", "where", "why", "how", "which", "what", "whose", "whom",
                     "whether", "if"]
INTERROGATIVE_LABELS = {"who": "personal", "where": "locative", "when": "temporal",
                        "why": "causal", "what": "object", "which": "group", "how": "manner",
                        "whose": "possessive", "whom": "pers.acc."}


class DepGraphToSemanticGraph:
    """Converts a sentence to a GKR :class:`SemanticGraph`.

    :param parser: object with ``parse(sentence) -> ParsedSentence``
        (see :mod:`gkr.parse`).
    :param retriever: a :class:`gkr.senses.SenseMappingsRetriever` (or ``None`` to skip the
        lexical graph).
    """

    def __init__(self, parser=None, retriever=None, *, mathematical=False):
        self.mathematical = mathematical
        self.parser = parser
        self.retriever = retriever
        self.verbal_forms = list(VERBAL_FORMS)
        self.noun_forms = list(NOUN_FORMS)
        self.quantifiers = list(QUANTIFIERS)
        self.wh_interrogatives = list(WH_INTERROGATIVES)
        self.interrogative = False
        self.graph: Optional[SemanticGraph] = None
        self.stan_graph: Optional[ParsedSentence] = None
        self._traversed: List[DepEdge] = []

    # -- public API ------------------------------------------------------
    def sentence_to_graph(self, sentence: str, whole_ctx: Optional[str] = None) -> SemanticGraph:
        if whole_ctx is None:
            whole_ctx = sentence
        text = sentence
        if self.mathematical and declarations.match_declaration(sentence):
            text = " ".join(sentence.replace("$", "").split())
        return self.parse_to_graph(self.parser.parse(text), sentence, whole_ctx)

    def parse_to_graph(self, parsed: ParsedSentence, sentence: str,
                       whole_ctx: Optional[str] = None) -> SemanticGraph:
        """Like :meth:`sentence_to_graph` but for an already parsed sentence."""
        if "?" in sentence:
            self.interrogative = True
        try:
            return self.get_graph(parsed, sentence, whole_ctx if whole_ctx is not None else sentence)
        finally:
            self.interrogative = False

    def get_graph(self, stan_graph: ParsedSentence, sentence: str, whole_ctx: str) -> SemanticGraph:
        match = declarations.match_declaration(sentence) if self.mathematical else None
        if match:
            stan_graph = declarations.symbol_tokens(stan_graph, match)
        self.stan_graph = stan_graph
        self.graph = SemanticGraph()
        self.graph.name = sentence
        self._traversed = []
        self.integrate_dependencies()
        self.integrate_roles()
        self.integrate_contexts()
        if match:
            self.graph.declaration = declarations.interpret(self.graph, match)
        self.integrate_properties()
        if self.retriever is not None:
            self.integrate_lexical_features(whole_ctx)
        self.integrate_coref_links(stan_graph)
        return self.graph

    # -- dependencies --------------------------------------------------------
    @staticmethod
    def _skolem_for(tok: Token) -> SkolemNode:
        content = SkolemNodeContent(surface=tok.word, stem=tok.lemma, pos_tag=tok.tag,
                                    part_of_speech=tok.tag, position=tok.index, derived=False,
                                    skolem=f"{tok.lemma}_{tok.index}")
        return SkolemNode(content.skolem, content)

    def _children_to_sem_graph(self, parent_key: str, parent_node: SkolemNode) -> None:
        sg = self.stan_graph
        for child in sg.outgoing(parent_key):
            if child in self._traversed:
                break
            self._traversed.append(child)
            finish = self._skolem_for(sg.token(child.dep))
            for node in self.graph.dependency_graph.get_nodes():
                if node.label == finish.label and "conj" not in child.rel:
                    finish = node
            if parent_node is not finish:
                self.graph.add_dependency_edge(RoleEdge(child.rel), parent_node, finish)
            self._children_to_sem_graph(child.dep, finish)

    def integrate_dependencies(self) -> None:
        sg = self.stan_graph
        # CoreNLP 3.9.2 can parse “opened a can” as dobj(open, a), dep(a, can/MD).
        # Repair this local noun phrase on a copy so callers can replay the original parse.
        for edge in sg.edges:
            if edge.rel != "dobj" or sg.token(edge.dep).tag != "DT":
                continue
            children = sg.outgoing(edge.dep)
            if len(children) != 1 or children[0].rel != "dep":
                continue
            child = children[0]
            noun = sg.token(child.dep)
            if noun.tag == "MD" and noun.lemma == "can" and not sg.outgoing(child.dep):
                from dataclasses import replace
                edges = list(sg.edges)
                edges[edges.index(edge)] = replace(edge, dep=child.dep)
                edges[edges.index(child)] = replace(child, gov=child.dep, dep=edge.dep, rel="det")
                tokens = {**sg.tokens, child.dep: replace(noun, tag="NN")}
                sg = replace(sg, tokens=tokens, edges=edges)
                self.stan_graph = sg
        root_key = sg.root
        root = self._skolem_for(sg.token(root_key))
        self.graph.root_node = root
        if not sg.outgoing(root_key):
            self.graph.dependency_graph.add_node(root)
            self.graph.graph.add_node(root)
        else:
            self._children_to_sem_graph(root_key, root)
        g = self.graph
        heads_of_quant = []
        for node in list(g.dependency_graph.get_nodes()):
            stem = node.content.stem
            if (stem in ("ought", "need") and not g.get_in_edges(node)
                    and any(e.label in ("xcomp", "ccomp") for e in g.get_out_edges(node))):
                for out in list(g.get_out_edges(node)):
                    if out.label in ("xcomp", "ccomp"):
                        g.add_dependency_edge(RoleEdge("aux"), g.get_finish_node(out), node)
                    g.remove_dependency_edge(out)
            elif stem == "few":
                heads = g.get_in_neighbors(node)
                heads_of_heads = g.get_in_neighbors(heads[0]) if heads else []
                if heads_of_heads:
                    heads_of_quant.append(heads_of_heads[0])
        for head_of_head in heads_of_quant:
            content = SkolemNodeContent(surface="not", stem="not", pos_tag="RB", part_of_speech="RB",
                                        position=0, derived=False, skolem="not_0")
            g.add_dependency_edge(RoleEdge("neg"), head_of_head, SkolemNode(content.skolem, content))

    # -- roles / contexts ------------------------------------------------------
    def integrate_roles(self) -> None:
        RolesMapper(self.graph, self.verbal_forms, self.noun_forms).integrate_all_roles()

    def integrate_contexts(self) -> None:
        from .context_mapper import ContextMapper
        ContextMapper(self.graph, self.verbal_forms, self.interrogative).integrate_all_contexts()

    # -- properties -------------------------------------------------------------
    def integrate_properties(self) -> None:
        g = self.graph
        dep = g.dependency_graph
        for node in dep.get_nodes():
            tense = aspect = cardinality = name = specifier = part_of = ""
            pos = node.part_of_speech
            if pos in self.verbal_forms:
                aspect = "not progressive"
                if pos in ("VB", "VBP", "VBZ"):
                    tense = "present"
                elif pos in ("VBD", "VBN"):
                    tense = "past"
                elif pos == "VBG":
                    aspect = "progressive"
                in_edges = dep.get_in_edges(node)
                if in_edges and in_edges[0].label == "aux":
                    if tense:
                        g.add_property_edge(PropertyEdge(GraphLabels.TENSE),
                                            dep.get_in_neighbors(node)[0],
                                            ValueNode(tense, ValueNodeContent()))
                    continue
                if tense:
                    g.add_property_edge(PropertyEdge(GraphLabels.TENSE), node,
                                        ValueNode(tense, ValueNodeContent()))
                if aspect:
                    g.add_property_edge(PropertyEdge(GraphLabels.ASPECT), node,
                                        ValueNode(aspect, ValueNodeContent()))
            elif pos in self.noun_forms and "none" not in node.label.lower():
                cardinality, name = {"NN": ("sg", "common"), "NNP": ("sg", "proper"),
                                     "NNPS": ("pl", "proper"), "NNS": ("pl", "common")}[pos]
                exists_qmod = False
                for edge in dep.get_out_edges(node):
                    rel = edge.label
                    fin = g.get_finish_node(edge)
                    determiner = fin.content.stem if fin is not None else ""
                    if rel == "det" and not exists_qmod:
                        specifier = determiner
                    elif rel == "nummod" and not exists_qmod:
                        specifier = determiner
                    elif rel == "nummod" and exists_qmod:
                        part_of = determiner
                    elif rel == "det:qmod":
                        specifier = determiner
                        exists_qmod = True
                        for out in dep.get_out_edges(dep.get_end_node(edge)):
                            if out.label == "det":
                                specifier = out.dest_vertex_id[:out.dest_vertex_id.find("_")]
                    elif rel == "amod" and determiner.lower() in self.quantifiers:
                        specifier = determiner
                    elif determiner == "no":
                        specifier = "some"
                    elif determiner == "few":
                        specifier = "many"
                        c = fin.content
                        c.surface = "many"
                        c.stem = "many"
                        c.skolem = f"many_{c.position}"
                        fin.label = c.skolem
                for edge in dep.get_in_edges(node):
                    if edge.label == "nmod:of" and "none" in dep.get_start_node(edge).label.lower():
                        specifier = "none"
                g.add_property_edge(PropertyEdge(GraphLabels.CARDINAL), node,
                                    ValueNode(cardinality, ValueNodeContent()))
                g.add_property_edge(PropertyEdge(GraphLabels.NTYPE), node,
                                    ValueNode(name, ValueNodeContent()))
                g.add_property_edge(PropertyEdge(GraphLabels.SPECIFIER), node,
                                    ValueNode(specifier or "bare", ValueNodeContent()))
                if part_of:
                    g.add_property_edge(PropertyEdge(GraphLabels.PART_OF), node,
                                        ValueNode(part_of, ValueNodeContent()))
            elif self.interrogative and node.content.stem in self.wh_interrogatives:
                label = INTERROGATIVE_LABELS.get(node.content.stem, "unk")
                g.add_property_edge(PropertyEdge(GraphLabels.SPECIFIER), node,
                                    ValueNode(label, ValueNodeContent()))

    # -- lexical graph ----------------------------------------------------------
    def _add_sense(self, node, sense: str, concept: str, score: float, relations) -> None:
        content = SenseNodeContent(sense)
        content.add_concept(concept)
        content.hierarchy_precomputed = True
        if relations is not None:
            content.sub_concepts = dict(relations.sub_concepts)
            content.super_concepts = dict(relations.super_concepts)
            content.synonyms = list(relations.synonyms)
            content.hypernyms = list(relations.hypernyms)
            content.hyponyms = list(relations.hyponyms)
            content.antonyms = list(relations.antonyms)
            content.sense_key = relations.sense_key
        else:
            content.sub_concepts, content.super_concepts = {}, {}
        content.embed = self.retriever.get_embed(node) if isinstance(node, SkolemNode) else None
        content.sense_score = score
        self.graph.add_lex_edge(LexEdge(GraphLabels.LEX), node, SenseNode(sense, content))

    def integrate_lexical_features(self, whole_ctx: str) -> None:
        r = self.retriever
        senses = r.disambiguate_senses(whole_ctx, self.stan_graph)
        for node in self.graph.role_graph.get_nodes():
            if not isinstance(node, SkolemNode):
                continue
            lex_sem = r.map_node_to_sense_and_concept(node, self.graph, senses)
            if not lex_sem and "someone" in node.label:
                rel = r.get_lex_relations_of_synset(node.stem, "00007846", node.part_of_speech)
                self._add_sense(node, "00007846", "Human=", 0, rel)
            elif not lex_sem:
                self._add_sense(node, "00000000", "", 0, None)
            for sense, concepts in lex_sem.items():
                rel = r.get_lex_relations_of_synset(node.stem, sense, node.part_of_speech)
                concept, score = next(iter(concepts.items()))
                self._add_sense(node, sense, concept, score, rel)
        for ctx in self.graph.context_graph.get_nodes():
            if "person_" in ctx.label or "thing_" in ctx.label:
                if "person" in ctx.label:
                    sense, concept, stem = "00007846", "Human=", "person"
                else:
                    sense, concept, stem = "04424218", "Artifact=", "thing"
                rel = r.get_lex_relations_of_synset(stem, sense, "NN")
                self._add_sense(ctx, sense, concept, 0, rel)

    # -- coreference ------------------------------------------------------------
    def integrate_coref_links(self, parsed: ParsedSentence) -> None:
        g = self.graph
        for chain in parsed.coref_chains:
            start = finish = None
            for head_index in chain:
                for n in g.role_graph.get_nodes():
                    if isinstance(n, SkolemNode) and n.content.position == head_index:
                        if start is None:
                            start = n
                        else:
                            finish = n
                if start is not None and finish is not None:
                    g.add_link_edge(LinkEdge(GraphLabels.PRONOUN_RESOLUTION), start, finish)
        for dep_edge in g.dependency_graph.get_edges():
            if dep_edge.label == "appos":
                g.add_link_edge(LinkEdge(GraphLabels.APPOS_IDENTICAL_TO),
                                g.get_start_node(dep_edge), g.get_finish_node(dep_edge))
