"""Step 2. Extract trajectories from the KG along domain-defined path types (Section 3.3.2, Eq. 2).

A trajectory tau = (v_0, r_1, v_1, ..., r_k, v_k) starts at an accident-factor node,
ends at a countermeasure node, and spans k >= min_hops edges. Two path patterns are used:

  site-linked : accident_factor -> accident_situation -> law_violation -> site_problem -> countermeasure
                (the site problem's road type is attached through OCCURS_ON)
  COSAS-only  : accident_factor -> accident_situation -> law_violation -> countermeasure

Only the site-linked pattern is used to build the QA pairs of the paper (Appendix Table D.2);
the COSAS-only pattern is extracted for inspection of the COSAS subgraph.

Trajectories that end at the same countermeasure but pass through different contextual
nodes are kept as separate samples.

Usage: python src/extract_trajectories.py
"""
from __future__ import annotations

import argparse
import random

import networkx as nx
import pandas as pd

from common import load_yaml, resolve, write_jsonl


def load_graph(nodes_csv, edges_csv) -> nx.MultiDiGraph:
    nodes = pd.read_csv(nodes_csv, dtype=str)
    edges = pd.read_csv(edges_csv, dtype=str)
    G = nx.MultiDiGraph()
    for r in nodes.itertuples(index=False):
        G.add_node(r.node_id, node_type=r.node_type, label=r.label)
    for r in edges.itertuples(index=False):
        G.add_edge(r.subject, r.object, key=r.relation, relation=r.relation)
    return G


def succ(G, n, ntype):
    """Successors of n of a given node type, with the relation name."""
    out = []
    for _, v, d in G.out_edges(n, data=True):
        if G.nodes[v]["node_type"] == ntype:
            out.append((d["relation"], v))
    return sorted(set(out))


def label(G, n):
    return G.nodes[n]["label"]


def chains_to_violation(G):
    """All (factor, r1, situation, r2, violation) prefixes."""
    for f in sorted(n for n, d in G.nodes(data=True) if d["node_type"] == "accident_factor"):
        for r1, s in succ(G, f, "accident_situation"):
            for r2, v in succ(G, s, "law_violation"):
                yield f, r1, s, r2, v


def extract(G, min_hops: int, cap: int | None, seed: int):
    rng = random.Random(seed)
    trajectories = []
    prefixes = list(chains_to_violation(G))

    # Site-linked trajectories: grouped by (problem, countermeasure) so the cap applies per pair
    by_pair: dict[tuple[str, str], list] = {}
    for f, r1, s, r2, v in prefixes:
        for r3, p in succ(G, v, "site_problem"):
            for r4, c in succ(G, p, "countermeasure"):
                by_pair.setdefault((p, c), []).append((f, r1, s, r2, v, r3, p, r4, c))
    for (p, c), paths in sorted(by_pair.items()):
        if cap is not None and len(paths) > cap:
            paths = rng.sample(paths, cap)
        roads = [label(G, rd) for _, rd in succ(G, p, "road_type")]
        for f, r1, s, r2, v, r3, p_, r4, c_ in paths:
            nodes = [f, s, v, p_, c_]
            trajectories.append(
                {
                    "pattern": "site_linked",
                    "nodes": [label(G, n) for n in nodes],
                    "node_types": [G.nodes[n]["node_type"] for n in nodes],
                    "relations": [r1, r2, r3, r4],
                    "hops": 4,
                    "road_types": roads,
                }
            )

    # COSAS-only trajectories
    for f, r1, s, r2, v in prefixes:
        for r3, c in succ(G, v, "countermeasure"):
            nodes = [f, s, v, c]
            trajectories.append(
                {
                    "pattern": "cosas_only",
                    "nodes": [label(G, n) for n in nodes],
                    "node_types": [G.nodes[n]["node_type"] for n in nodes],
                    "relations": [r1, r2, r3],
                    "hops": 3,
                    "road_types": [],
                }
            )

    trajectories = [t for t in trajectories if t["hops"] >= min_hops]
    for i, t in enumerate(trajectories):
        t["trajectory_id"] = i
    return trajectories


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    paths, schema, qa = load_yaml("paths"), load_yaml("kg_schema"), load_yaml("qa")
    G = load_graph(resolve(paths["processed"]["kg_nodes"]), resolve(paths["processed"]["kg_edges"]))
    tcfg = schema["trajectory"]
    trajs = extract(G, tcfg["min_hops"], tcfg.get("max_chains_per_problem_cm"), qa["seed"])
    n = write_jsonl(paths["processed"]["trajectories"], trajs)
    site = sum(t["pattern"] == "site_linked" for t in trajs)
    print(f"trajectories: {n:,} (site-linked {site:,}, COSAS-only {n - site:,})")


if __name__ == "__main__":
    main()
