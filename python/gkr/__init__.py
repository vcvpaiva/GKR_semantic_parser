"""GKR (Graphical Knowledge Representation) semantic parser – Python port of
https://github.com/kkalouli/GKR_semantic_parser (Kalouli & Crouch)."""
from .dep_to_sem import DepGraphToSemanticGraph
from .semantic_graph import SemanticGraph

__all__ = ["DepGraphToSemanticGraph", "SemanticGraph", "make_converter"]
__version__ = "0.1.0"


def make_converter(parser: str = "auto", corenlp_home=None, lexical: bool = True, wsd: str = "lesk",
                   mathematical: bool = False):
    """Builds a :class:`DepGraphToSemanticGraph`.

    :param parser: ``"corenlp"`` (original CoreNLP 3.9.2, needs Java and ``CORENLP_HOME``),
        ``"stanza"`` or ``"auto"`` (CoreNLP if available, otherwise Stanza).
    :param lexical: build the lexical graph (WordNet senses + SUMO concepts).
    """
    from .parse import CoreNLPParser, StanzaParser
    if parser == "corenlp":
        p = CoreNLPParser(corenlp_home)
    elif parser == "stanza":
        p = StanzaParser()
    else:
        try:
            p = CoreNLPParser(corenlp_home)
        except Exception:
            p = StanzaParser()
    retriever = None
    if lexical:
        from .senses import SenseMappingsRetriever
        retriever = SenseMappingsRetriever(wsd=wsd)
    return DepGraphToSemanticGraph(p, retriever, mathematical=mathematical)
