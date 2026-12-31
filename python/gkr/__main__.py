"""Command-line interface: ``python -m gkr "The dog is not eating."``"""
from __future__ import annotations

import argparse
import sys

from . import make_converter
from .viz import VIEWS, draw, to_dot


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gkr", description="GKR semantic parser")
    ap.add_argument("sentences", nargs="*", help="sentences to convert (default: read stdin, one per line)")
    ap.add_argument("-f", "--file", help="file with one sentence per line")
    ap.add_argument("--parser", choices=["auto", "corenlp", "stanza"], default="auto")
    ap.add_argument("--corenlp-home", help="directory with the CoreNLP 3.9.2 jars (default $CORENLP_HOME)")
    ap.add_argument("--no-lexical", action="store_true", help="skip WordNet/SUMO lexical graph")
    ap.add_argument("--math", action="store_true", help="interpret simple mathematical Let declarations")
    ap.add_argument("--wsd", choices=["lesk", "mfs"], default="lesk")
    ap.add_argument("--format", choices=["text", "dot"], default="text")
    ap.add_argument("--view", choices=VIEWS, default="roles_ctx_props", help="graph layers for dot/draw")
    ap.add_argument("--draw", metavar="PREFIX", help="write PREFIX<n>.png images of the graphs")
    ap.add_argument("--serve", action="store_true", help="start the web demo")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(argv)

    conv = make_converter(args.parser, args.corenlp_home, not args.no_lexical, args.wsd,
                          mathematical=args.math)
    if args.serve:
        from .web import serve
        serve(conv, port=args.port)
        return 0
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            sents = [l.strip() for l in fh if l.strip()]
    elif args.sentences:
        sents = args.sentences
    else:
        sents = [l.strip() for l in sys.stdin if l.strip()]
    for i, s in enumerate(sents, 1):
        g = conv.sentence_to_graph(s, s)
        if args.format == "dot":
            print(to_dot(g, args.view))
        else:
            print(f"### {s}")
            print(g.display_as_string())
        if args.draw:
            draw(g, f"{args.draw}{i}.png", args.view)
    return 0


if __name__ == "__main__":
    sys.exit(main())
