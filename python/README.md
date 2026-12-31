# GKR semantic parser (Python)

Python port of the [GKR semantic parser](https://github.com/kkalouli/GKR_semantic_parser)
(Kalouli & Crouch). It turns an English sentence into a **Graphical Knowledge
Representation**: a layered graph with a concept (role) graph, context graph, property graph,
lexical graph, coreference graph and dependency graph.

This port follows the 2022 upstream Java code rule by rule (`sem.graph` and `sem.mapper`).

## Install

```bash
cd python
pip install -U pip                        # editable installs need pip >= 21.3
pip install -e ".[stanza,web]"          # core + Stanza parser + web demo
python -c "import nltk; nltk.download('wordnet')"
```

### Parsers

| Back-end | Needs | Output vs. the Java system |
|---|---|---|
| `corenlp` (default when available) | Java 8+ and the CoreNLP **3.9.2** jars (`stanford-corenlp-3.9.2.jar`, `-models.jar` and dependencies) in `$CORENLP_HOME` | The same parser and settings as the Java code |
| `stanza` | `pip install stanza` (models download on first use) | UD v2 dependencies are converted to CoreNLP enhanced++. On the HP test suite 432 of 770 graphs match the Java output exactly; the rest differ because the two parsers attach words differently. There is no coreference |

With `corenlp`, a small Java bridge (`gkr/java/GKRCoreNLPBridge.java`) is compiled to
`~/.cache/gkr/java` on first use.

## Usage

```bash
python -m gkr "The dog is not eating the food."
python -m gkr --no-lexical -f sentences.txt
python -m gkr --format dot --view roles_ctx "Max forgot to close the door." | dot -Tpng > g.png
python -m gkr --draw out/graph "John might apply for the position."   # out/graph1.png
python -m gkr --serve --port 8080                                      # web demo
```

```python
from gkr import make_converter
conv = make_converter(parser="corenlp")          # or "stanza" / "auto"
g = conv.sentence_to_graph("Did Ann manage to close the window?")
print(g.display_as_string())
for e in g.context_graph.get_edges():
    print(e.source_vertex_id, e.label, e.dest_vertex_id)
```

## Conditional contexts

When the dependency parse identifies an ordinary conditional clause, Python GKR
adds an implication context with two outgoing edges. The `antecedent` edge
points to the condition and the `consequent` edge points to the conclusion.
For example, in “S is perfect if it is closed and contains no isolated points,”
`coord_and` groups closedness and negated containment below the antecedent.
The two branches express one implication. Each branch retains its own scope
for negation and modality.

The rule uses the dependency attachments, including conjunction attachments.
It handles one ordinary *if* per sentence and leaves *only if*, *if and only if*,
and embedded questions to separate rules. A definitional use of *if* may have
a stronger reading in context. The graph records the forward implication.


## Module map

| Java | Python |
|---|---|
| `sem.graph.*` (`SemanticGraph`, `SemJGraphT`, node/edge types, `GraphLabels`) | `gkr.graph`, `gkr.semantic_graph` |
| `StanfordParser` | `gkr.parse` |
| `DepGraphToSemanticGraph` | `gkr.dep_to_sem` |
| `RolesMapper` | `gkr.roles_mapper` |
| `ContextMapper` (+ `implicatives3.txt`) | `gkr.context_mapper` |
| `SenseMappingsRetriever` | `gkr.senses` |
| JGraphX views, `GKRServlet` + JSPs | `gkr.viz`, `gkr.web` (Flask) |

## Differences from the Java version

- **Word-sense disambiguation.** JIGSAW only exists in Java. It is replaced by a gloss-overlap
  (Lesk-style) disambiguator weighted by WordNet sense frequency (`--wsd lesk`), or by a
  most-frequent-sense ranking (`--wsd mfs`). Sense rankings in the lexical graph can therefore differ.
- **WordNet and SUMO.** WordNet 3.0 comes from NLTK. SUMO concepts come from the bundled
  `WordNetMappings30-all.txt`. No local WordNet/SUMO install or `gkr.properties` paths are needed.
  Super- and sub-concepts are computed per sense. The Java code accumulated them on the first sense.
- **BERT embeddings.** These were optional in the Java code and switched off in its pipeline.
  `SenseMappingsRetriever(embedder=...)` accepts an embedder, but none is enabled by default.
- **Graph iteration order.** Java iterates over `HashSet`s, while Python keeps insertion order.
  A few rules that pick "the first" node can therefore choose a different, equally valid node.

## Agreement with the Java implementation

The Java `sem.mapper` code was compiled with the lexical resources stubbed out. Both versions were then
run with CoreNLP 3.9.2 on the 785 sentences of `evaluation/HP_testsuite_version_for_evaluating_GKR.txt`
plus 10 extra sentences. The role, context, property and coreference edges were compared.
The test suite in `tests/` replays these cases offline from stored CoreNLP parses.

## Tests

```bash
pip install pytest && pytest
```

Two fixtures with “He promised that he would interview a programmer” check three extra
context edges. Python preserves the modal complement that Java drops during context repair.

### Mathematical declarations

Enable the experimental rules with `python -m gkr --math --no-lexical 'Let $G$ be a finite group.'`
or `make_converter(mathematical=True)`. The returned graph has a `declaration`
attribute with a complement context label, case-sensitive symbols, term, assumptions
and optional definition. Text output includes the reading. The assumptions are
local to this sentence and are stored separately from role edges.

For example, a finite group yields `group(G) ∧ finite(carrier(G))`, a finite CW
complex yields `CW_complex(X) ∧ finite(cells(X))`, and “Let I be the unit interval”
yields `I := unit_interval`. Other definite descriptions remain unresolved.
Unknown indefinite terms are kept whole. The rules support single Latin letters
and selected distributive pairs such as “G and H be groups”. They require matching
role and context edges. Unsupported structures can return `declaration=None`.
For pre-parsed input, pass one token per symbol and the original sentence to
`DepGraphToSemanticGraph(mathematical=True).parse_to_graph(parsed, sentence)`.
