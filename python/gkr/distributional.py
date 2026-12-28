"""Port of ``sem.mapper.DistributionMapper`` plus an optional BERT embedder
(the Java code used easy-bert with ``bert-base-uncased``)."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .graph import SkolemNode
from .semantic_graph import SemanticGraph


class DistributionMapper:
    def __init__(self, graph: SemanticGraph):
        self.graph = graph
        self.role_graph = graph.role_graph
        self.ctx_graph = graph.context_graph

    def heads_to_represent(self) -> List:
        heads, potential = [], []
        for edge in self.ctx_graph.get_edges():
            if edge.label.startswith("ctx_hd"):
                start = self.ctx_graph.get_start_node(edge)
                finish = self.ctx_graph.get_end_node(edge)
                (heads if self.ctx_graph.get_in_edges(start) else potential).append(finish)
        return heads or potential

    def map_ctxs_to_distr_reps(self) -> List[List[SkolemNode]]:
        """For each context head, the skolems it reaches in the role graph, in sentence order
        (``mapCtxsToDistrReps``; the Java version accumulates skolems across heads)."""
        result, children = [], []
        for head in self.heads_to_represent():
            children += [n for n in self.role_graph.get_out_reach(head) if isinstance(n, SkolemNode)]
            result.append(sorted(children, key=lambda n: n.position))
        return result


class BertEmbedder:
    """Contextual token embeddings from the last BERT layer, first word piece of each token
    (as ``matchOriginalTokens2BERTTokens`` + ``easy-bert`` ``embedTokens``)."""

    def __init__(self, model: str = "bert-base-uncased"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).eval()

    def embed_tokens(self, tokens: Sequence[Tuple[str, int]]) -> Dict[str, list]:
        words = [w for w, _ in tokens]
        enc = self.tokenizer(words, is_split_into_words=True, return_tensors="pt", truncation=True)
        with self.torch.no_grad():
            out = self.model(**enc).last_hidden_state[0]
        first: Dict[int, int] = {}
        for i, wid in enumerate(enc.word_ids()):
            if wid is not None and wid not in first:
                first[wid] = i
        return {f"{w}_{pos}": out[first[i]].tolist() for i, (w, pos) in enumerate(tokens) if i in first}
