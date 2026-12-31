import json
import os

import pytest

from gkr.parse import ParsedSentence

DATA = os.path.join(os.path.dirname(__file__), "data")


def edge_lines(g):
    lines = []
    for name, sub in (("ctx", g.context_graph), ("link", g.link_graph),
                      ("prop", g.property_graph), ("role", g.role_graph)):
        lines += [f"{name} {e.source_vertex_id} {e.label} {e.dest_vertex_id}" for e in sub.get_edges()]
    return sorted(lines)


@pytest.fixture(scope="session")
def parses():
    out = {}
    with open(os.path.join(DATA, "corenlp_parses.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            out[d["sentence"]] = ParsedSentence.from_json(d["parse"])
    return out


class FixtureParser:
    """Replays stored CoreNLP 3.9.2 parses, so tests need neither Java nor models."""

    def __init__(self, parses):
        self.parses = parses

    def parse(self, sentence):
        return self.parses[sentence]


@pytest.fixture
def converter(parses):
    from gkr.dep_to_sem import DepGraphToSemanticGraph
    return DepGraphToSemanticGraph(FixtureParser(parses), None)
