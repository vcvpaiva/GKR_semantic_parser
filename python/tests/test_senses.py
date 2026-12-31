import pytest

nltk = pytest.importorskip("nltk")
try:
    from nltk.corpus import wordnet
    wordnet.ensure_loaded()
except LookupError:
    pytest.skip("WordNet data not installed", allow_module_level=True)

from gkr.senses import SenseMappingsRetriever  # noqa: E402


@pytest.fixture(scope="module")
def retriever():
    return SenseMappingsRetriever()


def test_sumo_and_relations(retriever):
    assert retriever.extract_sumo_mapping("00007846", "NN") == "Human="
    rel = retriever.get_lex_relations_of_synset("person", "00007846", "NN")
    assert rel.sense_key == "person%1:03:00::"
    assert "individual" in rel.synonyms and "organism" in rel.hypernyms
    assert "00004475" in rel.super_concepts


def test_wsd_ranks_senses(retriever, parses):
    sent = "The dog is not eating the food."
    senses = retriever.disambiguate_senses(sent, parses[sent])
    dog = senses["1_dog"]
    assert abs(sum(dog.values()) - 1) < 1e-6
    assert next(iter(dog)) == "02084071"


def test_lexical_graph(retriever, parses):
    from conftest import FixtureParser
    from gkr.dep_to_sem import DepGraphToSemanticGraph
    conv = DepGraphToSemanticGraph(FixtureParser(parses), retriever)
    g = conv.sentence_to_graph("The dog is not eating the food.")
    labels = {n.label for n in g.lex_graph.get_nodes()}
    assert "02084071" in labels or any("02084071" in l for l in labels)


def test_sumo_offsets_are_pos_specific(retriever):
    assert retriever.extract_sumo_mapping("00001740", "VB") == "Breathing="
    assert retriever.extract_sumo_mapping("00001740", "JJ") == "capability="
