"""Compares the Python graphs with the output of the original Java implementation
(``tests/data/java_expected.json``, produced by the Java ``sem.mapper`` code on the same
CoreNLP 3.9.2 parses, with lexical resources disabled)."""
import json
import os

import pytest

from conftest import DATA, edge_lines

with open(os.path.join(DATA, "java_expected.json"), encoding="utf-8") as fh:
    EXPECTED = json.load(fh)

# Java iterates over HashSets: these sentences hit rules that pick "the first" of several
# candidate nodes, and Java's hash order picks a different (equally valid) one.
HASH_ORDER = {
    "How many managers are there of projects? ",
    "Without knowing who interviewed him, it is hard to evaluate Devito.",
}
# The Java converter leaks the interrogative flag from the preceding question.
JAVA_STATE_LEAK = {"Nobody came to the party."}


@pytest.mark.parametrize("sentence", sorted(EXPECTED))
def test_same_graph_as_java(converter, sentence):
    if sentence in HASH_ORDER | JAVA_STATE_LEAK:
        pytest.skip("known Java-specific difference")
    g = converter.sentence_to_graph(sentence, sentence)
    expected = EXPECTED[sentence]
    # Java deletes both copies of the complement when repairing duplicate contexts.
    if sentence.strip() in {"He promised that he would interview a programmer now.",
                            "He promised that he would interview a programmer then."}:
        expected = sorted(expected + [
            "ctx ctx(promise_2) averidical ctx(would_5)",
            "ctx ctx(would_5) would ctx(interview_6)",
            "ctx ctx(interview_6) ctx_hd interview_6",
        ])
    assert edge_lines(g) == expected
