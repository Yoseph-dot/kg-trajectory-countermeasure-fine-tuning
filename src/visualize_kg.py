"""Interactive 3D view of the KG around one or two countermeasures.

Left of each countermeasure: COSAS accident-pattern nodes (accident factor, situation,
law violation). Right: site-improvement nodes (site problem, road type). With two
countermeasures, nodes shared by both are placed between them.

Usage:
  python src/visualize_kg.py --cm "<countermeasure label>"
  python src/visualize_kg.py --cm "<label 1>" --cm2 "<label 2>" --output outputs/kg_view.html
"""
from __future__ import annotations

import argparse

import numpy as np
import plotly.graph_objects as go

from common import load_yaml, read_table, rename_columns, resolve

LEFT_TYPES = {"accident_factor", "accident_situation", "law_violation"}
RIGHT_TYPES = {"site_problem", "road_type"}
COLORS = {
    "accident_factor": "#FFDFBA",
    "accident_situation": "#FFFFBA",
    "law_violation": "#BAE1FF",
    "countermeasure": "#FFD34E",
    "site_problem": "#9BC6FF",
    "road_type": "#C4F5FF",
}


def nid(t, label):
    return f"{t}::{label}"


def collect(chain, cases, cms):
    """Nodes/edges linked to the given countermeasures, and the node set per countermeasure."""
    attr, edges, by_cm = {}, [], {c: set() for c in cms}

    def add(t, label):
        k = nid(t, label)
        attr.setdefault(k, {"label": str(label), "type": t})
        return k

    for c in cms:
        cm = add("countermeasure", c)
        for r in chain[chain["countermeasure"] == c].drop_duplicates().itertuples(index=False):
            f, s, v = add("accident_factor", r.accident_factor), add("accident_situation", r.accident_situation), add("law_violation", r.law_violation)
            edges += [(f, s), (s, v), (v, cm)]
            by_cm[c].update([f, s, v])
        for r in cases[cases["countermeasure"] == c].drop_duplicates().itertuples(index=False):
            p, rd = add("site_problem", r.site_problem), add("road_type", r.road_type)
            edges += [(cm, p), (p, rd)]
            by_cm[c].update([p, rd])
    return attr, edges, by_cm


def place_radial(pos, nodes, center, rng, base_r, step, phi0, phi_sd, r_sd):
    n = len(nodes)
    r0 = base_r + step * max(n - 1, 0)
    for i, k in enumerate(nodes):
        th = 2 * np.pi * i / max(n, 1)
        ph = phi0 + rng.normal(0, phi_sd)
        r = r0 + rng.normal(0, r_sd)
        pos[k] = center + np.array([r * np.cos(th) * np.sin(ph), r * np.sin(th) * np.sin(ph), r * np.cos(ph)])


def apply_repulsion(pos, min_dist=3.0, iterations=15, strength=0.12, fixed=()):
    fixed, keys = set(fixed), list(pos)
    for _ in range(iterations):
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                diff = pos[a] - pos[b]
                dist = np.linalg.norm(diff)
                if 1e-6 < dist < min_dist:
                    push = diff / dist * (min_dist - dist) * strength
                    if a in fixed and b in fixed:
                        continue
                    if a in fixed:
                        pos[b] = pos[b] - push * 2.0
                    elif b in fixed:
                        pos[a] = pos[a] + push * 2.0
                    else:
                        pos[a], pos[b] = pos[a] + push, pos[b] - push
    return pos


def clear_centers(pos, centers, radius=10.0):
    for k, p in pos.items():
        if k in centers:
            continue
        for c in centers:
            diff = p - pos[c]
            dist = np.linalg.norm(diff)
            if 1e-6 < dist < radius:
                pos[k] = pos[c] + diff / dist * radius
    return pos


def layout(attr, by_cm, cms, seed=42):
    rng, pos = np.random.default_rng(seed), {}
    cm_ids = [nid("countermeasure", c) for c in cms]
    side = lambda ks, types: [k for k in ks if attr[k]["type"] in types]  # noqa: E731

    if len(cms) == 1:
        pos[cm_ids[0]] = np.zeros(3)
        others = [k for k in attr if k not in cm_ids]
        place_radial(pos, side(others, LEFT_TYPES), np.array([-30.0, 0, 0]), rng, 8.0, 0.8, np.pi / 2, 0.6, 1.0)
        place_radial(pos, side(others, RIGHT_TYPES), np.array([30.0, 0, 0]), rng, 8.0, 0.8, np.pi / 2, 0.6, 1.0)
    else:
        gap = 18.0
        pos[cm_ids[0]], pos[cm_ids[1]] = np.array([-gap / 2, 0, 0]), np.array([gap / 2, 0, 0])
        s1, s2 = by_cm[cms[0]], by_cm[cms[1]]
        place_radial(pos, sorted(s1 & s2), np.zeros(3), rng, 6.0, 0.8, np.pi / 3, 0.25, 0.7)
        for cm_id, only in ((cm_ids[0], sorted(s1 - s2)), (cm_ids[1], sorted(s2 - s1))):
            base = pos[cm_id]
            place_radial(pos, side(only, LEFT_TYPES), base + np.array([-11.0, 0, 0]), rng, 5.0, 0.7, np.pi / 2, 0.4, 0.8)
            place_radial(pos, side(only, RIGHT_TYPES), base + np.array([11.0, 0, 0]), rng, 5.0, 0.7, np.pi / 2, 0.4, 0.8)

    for k in attr:  # anything left over
        if k not in pos:
            r, th, ph = 6.0 + rng.normal(0, 1.5), rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)
            pos[k] = np.array([r * np.cos(th) * np.sin(ph), r * np.sin(th) * np.sin(ph), r * np.cos(ph)])
    pos = apply_repulsion(pos, fixed=cm_ids)
    return clear_centers(pos, cm_ids), cm_ids


def figure(attr, edges, pos, title):
    ids = list(attr)
    xs, ys, zs = (np.array([pos[k][i] for k in ids]) for i in range(3))
    types = [attr[k]["type"] for k in ids]
    ex, ey, ez = [], [], []
    for a, b in edges:
        for arr, i in ((ex, 0), (ey, 1), (ez, 2)):
            arr += [pos[a][i], pos[b][i], None]

    short = lambda s: s if len(s) <= 6 else s[: max(3, len(s) // 2)] + "…"  # noqa: E731
    annotations = [
        dict(showarrow=False, x=x, y=y + 1.2, z=z, text=attr[k]["label"] if t == "countermeasure" else short(attr[k]["label"]),
             bgcolor="rgba(255,255,255,0.95)", bordercolor="rgba(0,0,0,0.35)", borderwidth=1.5 if t == "countermeasure" else 1,
             font=dict(size=11 if t == "countermeasure" else 10, color="black", family="Arial"), xanchor="center", yanchor="bottom")
        for k, x, y, z, t in zip(ids, xs, ys, zs, types)
    ]
    fig = go.Figure([
        go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", line=dict(width=1.5, color="rgba(150,150,150,0.9)"), hoverinfo="none"),
        go.Scatter3d(x=xs, y=ys, z=zs, mode="markers", hovertext=[attr[k]["label"] for k in ids], hoverinfo="text",
                     marker=dict(size=[20 if t == "countermeasure" else 12 for t in types],
                                 color=[COLORS.get(t, "#DDDDDD") for t in types], opacity=0.97)),
    ])
    fig.update_layout(title=title, title_x=0.5, showlegend=False, margin=dict(l=0, r=0, t=40, b=0),
                      scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                                 aspectmode="data", annotations=annotations))
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cm", required=True)
    ap.add_argument("--cm2", default=None)
    ap.add_argument("--output", default="outputs/kg_view.html")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    paths, schema = load_yaml("paths"), load_yaml("kg_schema")
    chain = rename_columns(read_table(paths["raw"]["cosas_chain"]), schema["columns"]["cosas_chain"])
    cases = rename_columns(read_table(paths["raw"]["case_dictionary"]), schema["columns"]["case_dictionary"])

    cms = [args.cm] + ([args.cm2] if args.cm2 else [])
    attr, edges, by_cm = collect(chain, cases, cms)
    if len(attr) <= len(cms):
        raise SystemExit(f"No KG nodes linked to {cms}")
    pos, _ = layout(attr, by_cm, cms)
    title = f"<b>{cms[0]}</b>" + (f" vs <b>{cms[1]}</b>" if len(cms) > 1 else "")
    fig = figure(attr, edges, pos, title)

    out = resolve(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out), include_plotlyjs="cdn")
    print(f"saved -> {out}")
    if args.show:
        fig.show()


if __name__ == "__main__":
    main()
