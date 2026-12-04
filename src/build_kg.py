"""Step 1. Build the traffic safety knowledge graph G = (V, E, R) (Section 3.3.2, Eq. 1).

Inputs : COSAS chain table (accident factor -> situation -> violation -> countermeasure)
         case dictionary from Seoul improvement records (site problem -> countermeasure, road type)
Outputs: kg_nodes.csv, kg_edges.csv (subject, relation, object), kg.graphml

Usage: python src/build_kg.py
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import networkx as nx
import pandas as pd

from common import load_yaml, node_id, read_table, rename_columns, resolve


def build_graph(chain: pd.DataFrame, cases: pd.DataFrame, schema: dict) -> nx.MultiDiGraph:
    rel = {(r["source"], r["target"]): r["relation"] for r in schema["relations"]}
    G = nx.MultiDiGraph()

    def add_node(ntype: str, label: str) -> str | None:
        label = str(label).strip()
        if not label:
            return None
        nid = node_id(ntype, label)
        if nid not in G:
            G.add_node(nid, node_type=ntype, label=label)
        return nid

    def add_edge(u: str | None, v: str | None, src_t: str, dst_t: str, source: str) -> None:
        if u is None or v is None:
            return
        r = rel[(src_t, dst_t)]
        if not G.has_edge(u, v, key=r):
            G.add_edge(u, v, key=r, relation=r, source=source)

    # COSAS-derived subgraph
    violations_by_cm: dict[str, set[str]] = defaultdict(set)
    for row in chain.drop_duplicates().itertuples(index=False):
        f = add_node("accident_factor", row.accident_factor)
        s = add_node("accident_situation", row.accident_situation)
        v = add_node("law_violation", row.law_violation)
        c = add_node("countermeasure", row.countermeasure)
        add_edge(f, s, "accident_factor", "accident_situation", "COSAS")
        add_edge(s, v, "accident_situation", "law_violation", "COSAS")
        add_edge(v, c, "law_violation", "countermeasure", "COSAS")
        if v and c:
            violations_by_cm[c].add(v)

    # Site-improvement subgraph; countermeasure nodes are shared with the COSAS subgraph
    for row in cases.drop_duplicates().itertuples(index=False):
        p = add_node("site_problem", row.site_problem)
        c = add_node("countermeasure", row.countermeasure)
        r = add_node("road_type", row.road_type)
        add_edge(p, c, "site_problem", "countermeasure", "Seoul")
        add_edge(p, r, "site_problem", "road_type", "Seoul")
        # Link violations and site problems that motivate the same countermeasure
        for v in violations_by_cm.get(c, ()):
            add_edge(v, p, "law_violation", "site_problem", "COSAS+Seoul")
    return G


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    paths, schema = load_yaml("paths"), load_yaml("kg_schema")

    chain = rename_columns(read_table(paths["raw"]["cosas_chain"]), schema["columns"]["cosas_chain"])
    cases = rename_columns(read_table(paths["raw"]["case_dictionary"]), schema["columns"]["case_dictionary"])
    G = build_graph(chain, cases, schema)

    nodes = pd.DataFrame(
        [{"node_id": n, "node_type": d["node_type"], "label": d["label"]} for n, d in G.nodes(data=True)]
    )
    edges = pd.DataFrame(
        [
            {"subject": u, "relation": d["relation"], "object": v, "source": d["source"]}
            for u, v, d in G.edges(data=True)
        ]
    )
    out = paths["processed"]
    resolve(out["kg_nodes"]).parent.mkdir(parents=True, exist_ok=True)
    nodes.to_csv(resolve(out["kg_nodes"]), index=False, encoding="utf-8-sig")
    edges.to_csv(resolve(out["kg_edges"]), index=False, encoding="utf-8-sig")
    nx.write_graphml(G, resolve(out["kg_graphml"]))

    print(f"nodes: {G.number_of_nodes():,}  edges: {G.number_of_edges():,}")
    print(nodes["node_type"].value_counts().to_string())
    print(edges["relation"].value_counts().to_string())


if __name__ == "__main__":
    main()
