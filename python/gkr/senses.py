"""Port of ``sem.mapper.SenseMappingsRetriever``: WordNet senses, lexical relations,
SUMO concepts and (optional) BERT embeddings for the lexical graph.

WordNet is accessed through NLTK (WordNet 3.0, same synset offsets as the original MIT JWI
setup). JIGSAW, the Java-only WSD tool used originally, is replaced by a Python
disambiguator (``wsd="lesk"`` or ``wsd="mfs"``), so sense rankings can differ.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .graph import SkolemNode

HASH_OF_POS = {"JJ": "a", "JJR": "a", "JJS": "a", "MD": "v", "NN": "n", "NNP": "n", "NNPS": "n",
               "NNS": "n", "RB": "r", "RBR": "r", "RBS": "r", "VB": "v", "VBD": "v", "VBG": "v",
               "VBN": "v", "VBP": "v", "VBZ": "v", "CD": "n"}
SUMO_FILE = os.path.join(os.path.dirname(__file__), "resources", "WordNetMappings30-all.txt")
_STOP = set("a an the of to in on at by for with and or but is are was were be been being it its "
            "this that these those he she they we you i his her their our your my me him them us "
            "not no as from".split())


@dataclass
class LexRelations:
    sense_key: str = ""
    synonyms: List[str] = field(default_factory=list)
    hypernyms: List[str] = field(default_factory=list)
    hyponyms: List[str] = field(default_factory=list)
    antonyms: List[str] = field(default_factory=list)
    super_concepts: Dict[str, int] = field(default_factory=dict)
    sub_concepts: Dict[str, int] = field(default_factory=dict)


def _wn():
    from nltk.corpus import wordnet
    try:
        wordnet.ensure_loaded()
    except LookupError:
        import nltk
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
    return wordnet


def _tokens(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z]+", text.lower()) if t not in _STOP]


class SenseMappingsRetriever:
    """
    :param wsd: ``"lesk"`` (gloss-overlap WSD weighted by sense frequency) or ``"mfs"``
        (most frequent sense ranking).
    :param sumo_file: WordNet->SUMO mapping file (defaults to the bundled
        ``WordNetMappings30-all.txt``).
    :param embedder: optional :class:`gkr.distributional.BertEmbedder` for node embeddings.
    """

    def __init__(self, wsd: str = "lesk", sumo_file: str = SUMO_FILE, embedder=None):
        self.wsd = wsd
        self.wn = _wn()
        with open(sumo_file, encoding="utf-8", errors="replace") as fh:
            self.sumo_index: Dict[tuple[str, str], str] = {}
            for line in fh:
                if len(line) > 12 and line[:8].isdigit():
                    pos = "a" if line[12] == "s" else line[12]
                    self.sumo_index.setdefault((pos, line[:8]), line.rstrip("\n"))
        self.embedder = embedder
        self._embed_map: Dict[str, object] = {}

    # -- WordNet ---------------------------------------------------------
    def _synsets(self, lemma: str, tag: str):
        pos = HASH_OF_POS.get(tag)
        if pos is None:
            return []
        syns = self.wn.synsets(lemma.replace(" ", "_"), pos=pos)
        if pos == "a":
            syns += [s for s in self.wn.synsets(lemma, pos="s") if s not in syns]
        return syns

    def access_pwn_and_extract_senses(self, lemma: str, tag: str) -> Optional[List[str]]:
        syns = self._synsets(lemma, tag)
        return [f"{s.offset():08d}" for s in syns] if syns else None

    def get_lex_relations_of_synset(self, lemma: str, synset_id: str, tag: str) -> LexRelations:
        rel = LexRelations()
        for s in self._synsets(lemma, tag):
            if f"{s.offset():08d}" != synset_id:
                continue
            lemma_obj = next((l for l in s.lemmas() if l.name().lower() == lemma.lower().replace(" ", "_")),
                             s.lemmas()[0])
            rel.sense_key = lemma_obj.key()
            rel.synonyms = [l.name() for l in s.lemmas()]
            rel.hypernyms = [l.name() for h in s.hypernyms() for l in h.lemmas()]
            rel.hyponyms = [l.name() for h in s.hyponyms() for l in h.lemmas()]
            rel.antonyms = [a.name() for a in lemma_obj.antonyms()]
            break
        rel.super_concepts, rel.sub_concepts = self._concept_hierarchy(synset_id, tag)
        return rel

    # -- SUMO --------------------------------------------------------------
    def _sumo_line(self, synset: str, tag: str) -> str:
        return self.sumo_index.get((HASH_OF_POS.get(tag), synset), "")

    def extract_sumo_mapping(self, synset: str, tag: str) -> str:
        if tag not in HASH_OF_POS:
            return ""
        matched = self._sumo_line(synset, tag)
        if "&%" in matched:
            return matched[matched.rfind("&%") + 2:]
        return ""

    def _concept_hierarchy(self, synset: str, tag: str):
        """Super/sub-concepts (direct WordNet hypernyms/hyponyms that have a SUMO mapping)
        with their depth, as computed by ``extractSUMOMappingFromSUMO``."""
        sup: Dict[str, int] = {}
        sub: Dict[str, int] = {}
        matched = self._sumo_line(synset, tag)
        bar = matched.find("|")
        if bar < 0:
            return sup, sub
        if "@" in matched and matched.find("@") != len(matched) - 1:
            for depth, h in enumerate(matched[matched.find("@") + 1:bar].split("@")):
                hyper = h[:9].replace(" ", "")
                if self._sumo_line(hyper, tag):
                    sup[hyper] = depth
        if "~" in matched:
            for depth, h in enumerate(matched[matched.find("~") + 1:bar].split("~")):
                hypo = h[1:9]
                if self._sumo_line(hypo, tag):
                    sub[hypo] = depth
        return sup, sub

    # -- WSD (replaces JIGSAW) ------------------------------------------------
    def disambiguate_senses(self, whole_ctx: str, parsed=None) -> Dict[str, Dict[str, float]]:
        """Returns ``{"<index-1>_<lowercased token>": {offset: score, ...}}`` sorted by score."""
        if parsed is not None:
            toks = [(t.index, t.word, t.lemma, t.tag) for t in parsed.tokens.values() if t.copy == 0]
        else:
            toks = [(i + 1, w, w, "") for i, w in enumerate(re.findall(r"\w+|[^\w\s]", whole_ctx))]
        ctx_words = set(_tokens(whole_ctx))
        result: Dict[str, Dict[str, float]] = {}
        for index, word, lemma, tag in toks:
            syns = self._synsets(lemma, tag) or self._synsets(word.lower(), tag)
            key = f"{index - 1}_{word.lower()}"
            if not syns:
                result[key] = {}
                continue
            scores: Dict[str, float] = {}
            for rank, s in enumerate(syns):
                freq = sum(l.count() for l in s.lemmas() if l.name().lower() == lemma.lower()) + 1
                if self.wsd == "mfs":
                    score = freq / (rank + 1)
                else:
                    sig = set(_tokens(s.definition() + " " + " ".join(s.examples())))
                    for h in s.hypernyms() + s.hyponyms()[:10]:
                        sig |= set(_tokens(h.definition())) | {l.name().lower() for l in h.lemmas()}
                    overlap = len(sig & (ctx_words - {word.lower(), lemma.lower()}))
                    score = (1 + overlap) * (freq ** 0.5) / (rank + 1) ** 0.5
                off = f"{s.offset():08d}"
                scores[off] = max(scores.get(off, 0.0), score)
            total = sum(scores.values())
            result[key] = dict(sorted(((k, v / total) for k, v in scores.items()),
                                      key=lambda kv: -kv[1]))
        if self.embedder is not None:
            self._embed_map = self.embedder.embed_tokens(
                [(t[1], t[0]) for t in toks])
        return result

    def map_node_to_sense_and_concept(self, node: SkolemNode, graph, senses) -> Dict[str, Dict[str, float]]:
        lex_sem: Dict[str, Dict[str, float]] = {}
        key = f"{node.position - 1}_{node.surface.lower()}"
        sense_prop = senses.get(key) if senses else None
        if sense_prop:
            for sense in list(sense_prop)[:5]:
                lex_sem[sense] = {self.extract_sumo_mapping(sense, node.part_of_speech): sense_prop[sense]}
        for edge in graph.dependency_graph.get_out_edges(node):
            if edge.label == "compound":
                compound = (edge.dest_vertex_id[:edge.dest_vertex_id.find("_")] + " " +
                            edge.source_vertex_id[:edge.source_vertex_id.find("_")])
                pos = graph.dependency_graph.get_start_node(edge).part_of_speech
                comp = self.access_pwn_and_extract_senses(compound, pos)
                if comp:
                    lex_sem["cmp_" + comp[0]] = {self.extract_sumo_mapping(comp[0], node.part_of_speech): 1.0}
        return lex_sem

    def get_embed(self, node: SkolemNode):
        return self._embed_map.get(f"{node.surface}_{node.position}")
