"""Graph export and drawing (replaces the JGraphX views of the Java version)."""
from __future__ import annotations

import shutil
import subprocess
from typing import Optional

from .semantic_graph import SemanticGraph

LAYER_COLORS = {"role": "black", "context": "dimgray", "property": "blue", "lex": "darkgreen",
                "link": "red", "dependency": "orange", "distribution": "purple"}
VIEWS = ("all", "roles", "roles_ctx", "roles_ctx_props", "roles_coref", "context", "property",
         "lex", "link", "dependency")


def select(graph: SemanticGraph, view: str = "roles_ctx_props"):
    if view == "all":
        return graph.graph
    if view == "roles":
        return graph.role_graph
    if view == "roles_ctx":
        return graph.get_roles_and_ctx_graph()
    if view == "roles_ctx_props":
        return graph.get_roles_ctx_and_properties_graph()
    if view == "roles_coref":
        return graph.get_roles_and_coref_graph()
    return _layers(graph)[view]


def _layers(graph: SemanticGraph):
    return {"context": graph.context_graph, "link": graph.link_graph,
            "dependency": graph.dependency_graph, "role": graph.role_graph,
            "property": graph.property_graph, "lex": graph.lex_graph,
            "distribution": graph.distr_graph}


def _layer_of(graph: SemanticGraph, edge) -> str:
    for name, sub in _layers(graph).items():
        if edge in sub.get_edges():
            return name
    return "role"


def _q(s: str) -> str:
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def to_dot(graph: SemanticGraph, view: str = "roles_ctx_props") -> str:
    sub = select(graph, view)
    ids = {n: f"n{i}" for i, n in enumerate(sub.get_nodes())}
    lines = ["digraph GKR {", "  rankdir=TB;", "  node [fontname=Helvetica, fontsize=10];",
             "  edge [fontname=Helvetica, fontsize=9];"]
    if graph.name:
        lines.append(f"  label={_q(graph.name)}; labelloc=t;")
    for n, i in ids.items():
        shape = "box" if n.label.startswith("ctx(") or n.label == "top" else "ellipse"
        lines.append(f"  {i} [label={_q(n.label)}, shape={shape}];")
    for e in sub.get_edges():
        color = LAYER_COLORS[_layer_of(graph, e)]
        s, t = ids[sub.get_start_node(e)], ids[sub.get_end_node(e)]
        lines.append(f"  {s} -> {t} [label={_q(e.label)}, color={color}, fontcolor={color}];")
    lines.append("}")
    return "\n".join(lines)


def draw(graph: SemanticGraph, path: str, view: str = "roles_ctx_props") -> str:
    """Writes ``path`` (format from its extension, e.g. ``.png``/``.svg``/``.dot``).
    Uses Graphviz if installed, otherwise networkx + matplotlib."""
    fmt = path.rsplit(".", 1)[-1].lower()
    dot = to_dot(graph, view)
    if fmt == "dot":
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(dot)
        return path
    if shutil.which("dot"):
        subprocess.run(["dot", f"-T{fmt}", "-o", path], input=dot, text=True, check=True)
        return path
    return _draw_matplotlib(graph, path, view)


def _draw_matplotlib(graph: SemanticGraph, path: str, view: str) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    sub = select(graph, view)
    g = nx.DiGraph()
    ids = {n: i for i, n in enumerate(sub.get_nodes())}
    node_labels = {i: n.label for n, i in ids.items()}
    g.add_nodes_from(ids.values())
    edges, colors, edge_labels = [], [], {}
    for e in sub.get_edges():
        u, v = ids[sub.get_start_node(e)], ids[sub.get_end_node(e)]
        g.add_edge(u, v)
        edges.append((u, v))
        colors.append(LAYER_COLORS[_layer_of(graph, e)])
        edge_labels[(u, v)] = (edge_labels[(u, v)] + ", " if (u, v) in edge_labels else "") + e.label
    plt.figure(figsize=(max(8, len(g) * 0.9), max(6, len(g) * 0.6)))
    pos = _layered_layout(g)
    nx.draw_networkx_nodes(g, pos, node_color="#dde8f5", node_size=1800)
    nx.draw_networkx_labels(g, pos, labels=node_labels, font_size=8)
    nx.draw_networkx_edges(g, pos, edgelist=edges, edge_color=colors, arrows=True, node_size=1800)
    nx.draw_networkx_edge_labels(g, pos, edge_labels=edge_labels, font_size=7)
    if graph.name:
        plt.title(graph.name)
    plt.axis("off")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


def _layered_layout(g):
    """Top-down layout: each node sits one level below its deepest parent (BFS from roots)."""
    depth = {}
    roots = [n for n in g.nodes if g.in_degree(n) == 0] or list(g.nodes)[:1]
    frontier = [(r, 0) for r in roots]
    while frontier:
        n, d = frontier.pop(0)
        if depth.get(n, -1) >= d or d > len(g):
            continue
        depth[n] = d
        frontier += [(c, d + 1) for c in g.successors(n)]
    for n in g.nodes:
        depth.setdefault(n, 0)
    levels = {}
    for n in sorted(g.nodes):
        levels.setdefault(depth[n], []).append(n)
    width = max(len(v) for v in levels.values())
    pos = {}
    for d, nodes in levels.items():
        for i, n in enumerate(nodes):
            pos[n] = ((i + 0.5) * width / len(nodes), -d)
    return pos
