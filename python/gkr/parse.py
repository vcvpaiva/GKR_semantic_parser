"""Dependency parsing back-ends producing CoreNLP-style enhanced++ graphs.

* :class:`CoreNLPParser` runs Stanford CoreNLP 3.9.2 (the parser of the original Java
  system, same configuration) through a tiny Java bridge: exact parity with the original.
* :class:`StanzaParser` is pure Python. Stanza emits UD v2 basic dependencies, which are
  converted to the CoreNLP 3.9.2 (UD v1 enhanced++) labels and structure that GKR's
  mappers expect; output may differ from CoreNLP on some sentences.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Token:
    key: str
    index: int
    word: str
    lemma: str
    tag: str
    copy: int = 0


@dataclass
class DepEdge:
    gov: str
    dep: str
    rel: str


@dataclass
class ParsedSentence:
    tokens: Dict[str, Token]
    edges: List[DepEdge]
    root: str
    coref_chains: List[List[int]] = field(default_factory=list)

    def token(self, key: str) -> Token:
        return self.tokens[key]

    def outgoing(self, key: str) -> List[DepEdge]:
        return [e for e in self.edges if e.gov == key]

    @classmethod
    def from_json(cls, d: dict) -> "ParsedSentence":
        toks = {t["key"]: Token(t["key"], t["index"], t["word"], t["lemma"], t["tag"], t.get("copy", 0))
                for t in d["tokens"]}
        return cls(toks, [DepEdge(e["gov"], e["dep"], e["rel"]) for e in d["edges"]], d["root"],
                   [list(c) for c in d.get("coref", [])])


# ---------------------------------------------------------------------------
# CoreNLP (exact parity)
# ---------------------------------------------------------------------------
_JAVA_DIR = os.path.join(os.path.dirname(__file__), "java")


class CoreNLPParser:
    """Runs CoreNLP 3.9.2 via ``GKRCoreNLPBridge``.

    :param corenlp_home: directory with ``stanford-corenlp-3.9.2.jar``, the models jar and
        their dependencies (defaults to ``$CORENLP_HOME``).
    """

    def __init__(self, corenlp_home: Optional[str] = None, java: str = "java", memory: str = "4g"):
        home = corenlp_home or os.environ.get("CORENLP_HOME")
        if not home or not glob.glob(os.path.join(home, "stanford-corenlp-*.jar")):
            raise RuntimeError("CoreNLP jars not found; set CORENLP_HOME or pass corenlp_home")
        cp = os.pathsep.join([os.path.join(home, "*"), self._compile(home)])
        self._proc = subprocess.Popen([java, f"-mx{memory}", "-cp", cp, "GKRCoreNLPBridge"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        self._lock = threading.Lock()
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("CoreNLP bridge failed to start")
            if line.strip() == "READY":
                break

    @staticmethod
    def _compile(home: str) -> str:
        out = os.path.join(os.path.expanduser("~"), ".cache", "gkr", "java")
        cls = os.path.join(out, "GKRCoreNLPBridge.class")
        src = os.path.join(_JAVA_DIR, "GKRCoreNLPBridge.java")
        if not os.path.exists(cls) or os.path.getmtime(cls) < os.path.getmtime(src):
            os.makedirs(out, exist_ok=True)
            subprocess.run(["javac", "-cp", os.path.join(home, "*"), "-d", out, src], check=True)
        return out

    def parse(self, sentence: str) -> ParsedSentence:
        with self._lock:
            self._proc.stdin.write(" ".join(sentence.splitlines()) + "\n")
            self._proc.stdin.flush()
            d = json.loads(self._proc.stdout.readline())
        if "error" in d:
            raise RuntimeError(d["error"])
        return ParsedSentence.from_json(d)

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.stdin.close()
            self._proc.wait(timeout=10)


# ---------------------------------------------------------------------------
# Stanza (pure Python)
# ---------------------------------------------------------------------------
_NEG = {"not", "n't", "never"}


# CoreNLP's Morphology lemmatises object pronouns to the subject form; Stanza keeps them.
_CORENLP_PRONOUN_LEMMAS = {"me": "I", "him": "he", "her": "she", "us": "we",
                           "them": "they", "whom": "whom"}


class StanzaParser:
    def __init__(self, pipeline=None, use_gpu: bool = False):
        if pipeline is None:
            import stanza
            pipeline = stanza.Pipeline("en", processors="tokenize,pos,lemma,depparse",
                                       use_gpu=use_gpu, verbose=False, tokenize_no_ssplit=True)
        self.nlp = pipeline

    def parse(self, sentence: str) -> ParsedSentence:
        doc = self.nlp(sentence[:-1] if len(sentence) > 1 and sentence.endswith((".", "?", "!")) else sentence)
        words = [w for s in doc.sentences for w in s.words]
        return convert_ud2(words)


def convert_ud2(words) -> ParsedSentence:
    """Converts UD v2 basic dependencies (Stanza words with ``id``, ``text``, ``lemma``,
    ``xpos``, ``head``, ``deprel``) to CoreNLP 3.9.2-style enhanced++ dependencies."""
    toks: Dict[str, Token] = {}
    basic: List[DepEdge] = []
    offset = {}
    n = 0
    for w in words:
        n += 1
        offset[id(w)] = n
    by_pos = {}
    sent_start = 0
    for w in words:
        if w.id == 1 and by_pos:
            sent_start = len(by_pos)
        idx = sent_start + w.id
        by_pos[idx] = w
        lemma = w.lemma or w.text
        if w.xpos in ("NNP", "NNPS"):
            lemma = w.text
        if w.xpos in ("PRP", "WP") and w.text.lower() in _CORENLP_PRONOUN_LEMMAS:
            lemma = _CORENLP_PRONOUN_LEMMAS[w.text.lower()]
        if lemma == "not" and w.text.lower() == "n't":
            lemma = "not"
        toks[f"{idx}.0"] = Token(f"{idx}.0", idx, w.text, lemma, w.xpos or "", 0)
    sent_start = 0
    seen = 0
    for w in words:
        if w.id == 1 and seen:
            sent_start = seen
        seen += 1
        idx = sent_start + w.id
        gov = 0 if w.head == 0 else sent_start + w.head
        basic.append(DepEdge(f"{gov}.0", f"{idx}.0", w.deprel or "dep"))
    edges = _enhance(toks, basic)
    roots = [e.dep for e in edges if e.gov == "0.0"]
    root = roots[0] if roots else next(iter(toks))
    edges = [e for e in edges if e.gov != "0.0"]
    return ParsedSentence(toks, edges, root, [])


def _enhance(toks: Dict[str, Token], basic: List[DepEdge]) -> List[DepEdge]:
    def kids(k):
        return [e for e in basic if e.gov == k]

    def lem(k):
        return toks[k].lemma.lower() if k in toks else ""

    out: List[DepEdge] = []
    for e in basic:
        rel = e.rel
        base, _, sub = rel.partition(":")
        case = [c.dep for c in kids(e.dep) if c.rel in ("case", "mark")]
        prep = "_".join(lem(c) for c in case if c in toks)
        if rel == "obj":
            rel = "dobj"
        elif rel == "nsubj:pass":
            rel = "nsubjpass"
        elif rel == "csubj:pass":
            rel = "csubjpass"
        elif rel == "aux:pass":
            rel = "auxpass"
        elif rel == "flat" or rel == "flat:name":
            rel = "compound"
        elif rel == "fixed":
            rel = "mwe"
        elif rel == "advmod" and lem(e.dep) in _NEG:
            rel = "neg"
        elif rel == "det" and lem(e.dep) == "no":
            rel = "neg"
        elif base in ("obl", "nmod") and sub not in ("poss", "tmod", "npmod"):
            if sub == "agent" or (prep == "by" and any(c.rel == "aux:pass" for c in kids(e.gov))):
                rel = "nmod:agent"
            else:
                rel = f"nmod:{prep}" if prep else "nmod"
        elif base in ("obl", "nmod"):
            rel = f"nmod:{sub}"
        elif base in ("advcl", "acl") and sub != "relcl":
            marks = [lem(c.dep) for c in kids(e.dep) if c.rel == "mark" and lem(c.dep) not in ("to",)]
            rel = f"{base}:{marks[0]}" if marks else base
        elif rel == "conj":
            ccs = [lem(c.dep) for c in kids(e.dep) if c.rel == "cc"]
            rel = f"conj:{ccs[0]}" if ccs else "conj"
        elif rel in ("compound:prt",):
            rel = "compound:prt"
        out.append(DepEdge(e.gov, e.dep, rel))
    # conjunct propagation: governor relation shared by all conjuncts
    extra: List[DepEdge] = []
    for c in [e for e in out if e.rel.startswith("conj")]:
        first, other = c.gov, c.dep
        for e in out:
            if e.dep == first and not e.rel.startswith("conj") and e.gov != "0.0" and \
                    not any(x.gov == e.gov and x.dep == other for x in out + extra):
                extra.append(DepEdge(e.gov, other, e.rel))
        # shared subject for conjoined verbs without their own subject
        if toks[other].tag.startswith("VB") and not any(x.gov == other and "subj" in x.rel for x in out):
            for e in out:
                if e.gov == first and "subj" in e.rel:
                    extra.append(DepEdge(other, e.dep, e.rel))
    out += extra
    # controlled subjects (xsubj)
    for x in [e for e in out if e.rel == "xcomp"]:
        if toks[x.dep].tag.startswith("VB"):
            ctrl = [e for e in out if e.gov == x.gov and e.rel == "dobj"] or \
                   [e for e in out if e.gov == x.gov and e.rel in ("nsubj", "nsubjpass")]
            if ctrl and not any(e.gov == x.dep and "subj" in e.rel for e in out):
                rel = "nsubjpass:xsubj" if any(e.gov == x.dep and e.rel == "auxpass" for e in out) else "nsubj:xsubj"
                out.append(DepEdge(x.dep, ctrl[0].dep, rel))
    # relative clauses: antecedent replaces the relative pronoun, plus a ref edge
    for r in [e for e in out if e.rel == "acl:relcl"]:
        for e in list(out):
            if e.gov == r.dep and toks[e.dep].tag in ("WDT", "WP", "WP$") and \
                    e.rel in ("nsubj", "dobj", "nsubjpass", "nmod:poss"):
                out.remove(e)
                out.append(DepEdge(r.dep, r.gov, e.rel))
                out.append(DepEdge(r.gov, e.dep, "ref"))
    return out
