"""Analyze the text-reuse, LEGAL-BERT and LLM networks: compare them, find the nodes that send and
receive the most, and trace multi-hop diffusion paths.

Reads networks/{reuse,bert,llm}/scores_*.csv (every candidate pair) and edges_*.csv (the top-K
networks; all three have the same 53 nodes and the same earliest-author credit rule) and writes
analyze_networks/results/   (results/<name>/ for another LLM run)
  1. comparison
     edge_counts.csv     edges by sender/receiver type, per method
     credit_split.csv    per state law: share credited to ANRF, to earlier states, original (all pairs)
     shared_edges.csv    edges and which methods have them
  2. nodes
     graph_stats.csv     size, density, depth and type mix of each network
     nodes.csv           per node and method: the measures below
     authors.csv         nodes.csv with all ANRF model versions collapsed into one node "ANRF"
     rank_agreement.csv  Spearman correlation of node rankings between methods
  3. paths
     paths.csv           every diffusion path of >= 2 hops in any method
     mediated_anrf.csv   states reached by ANRF only through another state
and prints a summary of each.

Graphs. G is the top-K network. Its diffusion graph D keeps only edges into state laws, dropping
model->model edges (ANRF revising its own ordinance) and state->model edges; otherwise the longest
paths are just the chain of model versions. graph_stats uses G; nodes and paths use D, the graph
whose node sizes and shades networks/plot_networks.ipynb draws.

Node measures (nodes.csv, authors.csv)
  influence_direct     credit given to later state laws (out-strength; the plotted node size)
  out_to_states        out-degree (all edges in D go to state laws)
  later_states         state laws enacted after the node: its possible receivers
  reach, reach_norm    later state laws reachable by any path; / later_states (early laws have
                       more laws downstream)
  in_from_states/_models   number of credited earlier states / model versions. In-degree is
                       capped at TOP_K = 5; for how much of a law is credited, see credit_split.csv.
  role                 state laws, state->state edges: source (sends only), broker (both),
                       sink (receives only), isolate (neither)
  anrf_relay           ANRF credit in the law x credit it passes to later states

Usage: python analyze_networks/analyze.py [LLM_DIR]   (from policy-content/)
  LLM_DIR: another LLM run, e.g. networks/llm/robustness/adapted_0.5
"""

import csv
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx

HERE = Path(__file__).resolve().parent
NET = HERE.parent / "networks"
OUT = HERE / "results"
METHODS = ("reuse", "bert", "llm")
TOP = 8   # length of the printed top lists


# ---------------------------------------------------------------- helpers

def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(out, name, rows):
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def short(n):
    return n.replace("model_", "")


def fmt(path):
    return " -> ".join(short(n) for n in path)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy) if vx and vy else float("nan")


def print_top(title, tabs, key, keep):
    """Top nodes per method by tabs[m][node][key], and the nodes in every method's top list."""
    def best(m):
        sel = [r for r in tabs[m].values() if keep(r) and r[key] not in ("", 0, 0.0)]
        return sorted(sel, key=lambda r: (-float(r[key]), r["date"]))[:TOP]
    print(f"\n{title}")
    for m in METHODS:
        print(f"  {m:5s} " + ", ".join(f"{short(r['node'])} {r[key]}" for r in best(m)))
    common = set.intersection(*({r["node"] for r in best(m)} for m in METHODS))
    print(f"  in all three top-{TOP}: {', '.join(sorted(short(n) for n in common)) or 'none'}")


# ---------------------------------------------------------------- graphs

def load(d, m):
    scores = read(d / f"scores_{m}.csv")
    G = nx.DiGraph()
    for x in scores:   # every node, even those without edges
        G.add_node(x["sender"], type=x["sender_type"], date=x["sender_date"])
        G.add_node(x["receiver"], type=x["receiver_type"], date=x["receiver_date"])
    for e in read(d / f"edges_{m}.csv"):
        G.add_edge(e["sender"], e["receiver"], weight=float(e["weight"]))
    return scores, G


def diffusion_graph(G):
    D = nx.DiGraph()
    D.add_nodes_from(G.nodes(data=True))
    D.add_edges_from((s, r, d) for s, r, d in G.edges(data=True) if G.nodes[r]["type"] == "state")
    return D


def collapse(D):
    """All model versions -> one ANRF node; weights of parallel edges summed."""
    H = nx.DiGraph()
    name = lambda n: "ANRF" if D.nodes[n]["type"] == "model" else n
    for n, d in D.nodes(data=True):
        k = name(n)
        H.add_node(k, type=d["type"], date=min(d["date"], H.nodes[k]["date"]) if k in H else d["date"])
    for s, r, d in D.edges(data=True):
        s, r = name(s), name(r)
        if H.has_edge(s, r):
            H[s][r]["weight"] += d["weight"]
        else:
            H.add_edge(s, r, weight=d["weight"])
    return H


# ---------------------------------------------------------------- 1. comparison

def compare(scores, G, typ, date, out):
    E = {m: set(G[m].edges) for m in METHODS}
    states = sorted((n for n in typ if typ[n] == "state"), key=lambda n: (date[n], n))

    # edge counts by type
    kinds = [("model", "model"), ("model", "state"), ("state", "model"), ("state", "state")]
    count_rows = []
    print("EDGES BY TYPE")
    print(f"  {'':16s}" + "".join(f"{m:>8s}" for m in METHODS))
    for k in kinds + [None]:
        row = {"type": f"{k[0]}->{k[1]}" if k else "all"}
        for m in METHODS:
            row[m] = len(E[m]) if k is None else sum((typ[s], typ[r]) == k for s, r in E[m])
        count_rows.append(row)
        print(f"  {row['type']:16s}" + "".join(f"{row[m]:8d}" for m in METHODS))

    # credit split per state law (all pairs, not just top-K edges)
    split = defaultdict(dict)
    for m in METHODS:
        got = defaultdict(lambda: defaultdict(float))
        for x in scores[m]:
            if x["receiver_type"] == "state":
                got[x["receiver"]][x["sender_type"]] += float(x["weight"])
        for st in states:
            a, s = got[st]["model"], got[st]["state"]
            split[st][m] = (a, s, max(0.0, 1 - a - s))
    print("\nSTATE LAWS: MEAN SHARE CREDITED (ANRF / earlier states / original)")
    for m in METHODS:
        a = sum(split[s][m][0] for s in states) / len(states)
        b = sum(split[s][m][1] for s in states) / len(states)
        print(f"  {m:6s} {a:6.1%} {b:6.1%} {1 - a - b:6.1%}")
    split_rows = [{"state": s, "date": date[s],
                   **{f"{m}_{k}": round(split[s][m][i], 4) for m in METHODS
                      for i, k in enumerate(("anrf", "states", "original"))}} for s in states]
    print("\n  correlation across states (Spearman) of the ANRF share / earlier-state share:")
    for m1, m2 in combinations(METHODS, 2):
        ra = spearman([split[s][m1][0] for s in states], [split[s][m2][0] for s in states])
        rs = spearman([split[s][m1][1] for s in states], [split[s][m2][1] for s in states])
        print(f"    {m1:5s} vs {m2:5s}  ANRF {ra:5.2f}   states {rs:5.2f}")

    # edge overlap
    print("\nEDGE OVERLAP (Jaccard; shared edges)")
    for m1, m2 in combinations(METHODS, 2):
        inter = E[m1] & E[m2]
        print(f"  {m1:5s} & {m2:5s}  {len(inter) / len(E[m1] | E[m2]):.2f}  ({len(inter)} shared)")
    print(f"  in all three: {len(set.intersection(*E.values()))}")
    union = sorted(set().union(*E.values()), key=lambda p: (typ[p[0]], typ[p[1]], p))
    shared_rows = [{"sender": s, "receiver": r, "sender_type": typ[s], "receiver_type": typ[r],
                    "n_methods": sum((s, r) in E[m] for m in METHODS),
                    **{m: G[m][s][r]["weight"] if (s, r) in E[m] else "" for m in METHODS}} for s, r in union]
    ss = lambda x: x["sender_type"] == x["receiver_type"] == "state"
    print("  state->state edges in all three: " + (", ".join(
        f"{x['sender']}->{x['receiver']}" for x in shared_rows if x["n_methods"] == 3 and ss(x)) or "none"))
    print("  state->state edges in two: " + ", ".join(
        f"{x['sender']}->{x['receiver']} ({'+'.join(m for m in METHODS if x[m] != '')})"
        for x in shared_rows if x["n_methods"] == 2 and ss(x)))

    for name, rows in (("edge_counts", count_rows), ("credit_split", split_rows), ("shared_edges", shared_rows)):
        write(out, name, rows)
    return {m: {s: split[s][m][0] for s in states} for m in METHODS}   # ANRF share, for rank agreement


# ---------------------------------------------------------------- 2. nodes

def graph_stats(G, m):
    st = G.subgraph(n for n in G if G.nodes[n]["type"] == "state")
    return {
        "method": m, "nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
        "density": round(nx.density(G), 4),
        "longest_path_hops": nx.dag_longest_path_length(G, weight=None),
        "weak_components": nx.number_weakly_connected_components(G),
        "isolates": nx.number_of_isolates(G),
        "state_state_edges": st.number_of_edges(),
        "state_longest_path_hops": nx.dag_longest_path_length(st, weight=None),
        "states_sending_to_states": sum(st.out_degree(n) > 0 for n in st),
        "states_receiving_from_states": sum(st.in_degree(n) > 0 for n in st),
    }


def node_table(D):
    """Every node measure on a diffusion graph D (see the module docstring)."""
    typ = nx.get_node_attributes(D, "type")
    states = [n for n in D if typ[n] == "state"]
    rows = {}
    for n in D:
        st = typ[n] == "state"
        later = sum(D.nodes[s]["date"] > D.nodes[n]["date"] for s in states)
        preds = list(D.predecessors(n))
        in_st = [p for p in preds if typ[p] == "state"]
        in_md = [p for p in preds if typ[p] == "model"]
        reach = len(nx.descendants(D, n))
        direct = D.out_degree(n, weight="weight")
        row = {
            "node": n, "type": typ[n], "date": D.nodes[n]["date"],
            "influence_direct": round(direct, 4),
            "out_to_states": D.out_degree(n),
            "later_states": later,
            "reach": reach,
            "reach_norm": round(reach / later, 3) if later else "",
            "in_from_states": len(in_st),
            "in_from_models": len(in_md),
            "role": "model",
            "anrf_relay": round(sum(D[p][n]["weight"] for p in in_md) * direct, 4) if st else "",
        }
        if st:
            row["role"] = {(1, 0): "source", (1, 1): "broker", (0, 1): "sink", (0, 0): "isolate"}[
                (D.out_degree(n) > 0, bool(in_st))]
        rows[n] = row
    return rows


def nodes_section(G, D, anrf_share, out):
    A = {m: collapse(D[m]) for m in METHODS}
    tabs = {m: node_table(D[m]) for m in METHODS}
    atabs = {m: node_table(A[m]) for m in METHODS}

    stats = [graph_stats(G[m], m) for m in METHODS]
    print("\n\nGRAPH STATS (full top-K network; longest_path_hops is the chain of ANRF versions)")
    for k in stats[0]:
        if k != "method":
            print(f"  {k:30s}" + "".join(f"{str(s[k]):>8s}" for s in stats))

    state = lambda r: r["type"] == "state"
    sender = lambda r: state(r) and r["out_to_states"] >= 2
    anyn = lambda r: True
    for title, tb, key, keep in (
            ("TOP SENDERS: direct credit given (= plotted node size)", tabs, "influence_direct", anyn),
            ("TOP STATE SENDERS: out-degree to states", tabs, "out_to_states", state),
            ("REACH: later state laws reachable by any path (ANRF as one node)", atabs, "reach", anyn),
            ("REACH / later state laws", tabs, "reach_norm", sender),
            ("MOST STATE SOURCES (distinct earlier states credited)", tabs, "in_from_states", state),
            ("ANRF RELAY: ANRF credit in the law x credit passed to later states", tabs, "anrf_relay", state)):
        print_top(title, tb, key, keep)

    print("\nSTATE ROLES in the state->state network (source / broker / sink / isolate)")
    for m in METHODS:
        by = defaultdict(list)
        for r in sorted(tabs[m].values(), key=lambda r: r["date"]):
            by[r["role"]].append(r["node"])
        print(f"  {m:5s} " + "  ".join(f"{k} {len(by[k])}" for k in ("source", "broker", "sink", "isolate"))
              + f"   brokers: {', '.join(by['broker'])}")
    st_nodes = [n for n, r in tabs["reuse"].items() if state(r)]
    print("  broker in all three: " + (", ".join(
        n for n in st_nodes if all(tabs[m][n]["role"] == "broker" for m in METHODS)) or "none"))

    agree = []
    print("\nRANK AGREEMENT OF NODE MEASURES (Spearman across nodes)")
    col = lambda key, keep: {m: {n: float(r[key]) for n, r in tabs[m].items() if keep(r)} for m in METHODS}
    for key, label, vals in (("influence_direct", "direct credit given, all nodes", col("influence_direct", anyn)),
                             ("influence_direct", "direct credit given, states", col("influence_direct", state)),
                             ("out_to_states", "out-degree to states, states", col("out_to_states", state)),
                             ("reach", "reach, all nodes", col("reach", anyn)),
                             ("reach", "reach, states", col("reach", state)),
                             ("reach_norm", "reach / later states, states",   # CT (latest law) has none
                              col("reach_norm", lambda r: state(r) and r["reach_norm"] != "")),
                             ("anrf_share", "ANRF share (all pairs), states", anrf_share),
                             ("in_from_states", "state sources, states", col("in_from_states", state)),
                             ("anrf_relay", "ANRF relay, states", col("anrf_relay", state))):
        nodes = sorted(vals["reuse"])
        row = {"measure": key, "nodes": label}
        for m1, m2 in combinations(METHODS, 2):
            row[f"{m1}-{m2}"] = round(spearman([vals[m1][n] for n in nodes], [vals[m2][n] for n in nodes]), 3)
        agree.append(row)
        print(f"  {label:34s} " + "  ".join(f"{k} {v:5.2f}" for k, v in row.items() if "-" in k))

    def flat(tb):
        return [{"method": m, **r} for m in METHODS
                for r in sorted(tb[m].values(), key=lambda r: (r["type"], r["date"], r["node"]))]

    write(out, "graph_stats", stats)
    write(out, "nodes", flat(tabs))
    write(out, "authors", flat(atabs))
    write(out, "rank_agreement", agree)


# ---------------------------------------------------------------- 3. paths

def all_paths(D, min_hops=2):
    """Every path of >= min_hops edges (D is a DAG)."""
    found = []

    def dfs(path):
        if len(path) > min_hops:
            found.append(tuple(path))
        for nxt in D.successors(path[-1]):
            dfs(path + [nxt])

    for n in D:
        dfs([n])
    return found


def strength(D, p):
    return math.prod(D[a][b]["weight"] for a, b in zip(p, p[1:]))


def maximal(paths):
    """Drop paths contained in a longer path of the list."""
    keep = []
    for p in sorted(paths, key=len, reverse=True):
        if not any(len(q) > len(p) and any(q[i:i + len(p)] == p for i in range(len(q) - len(p) + 1))
                   for q in keep):
            keep.append(p)
    return keep


def paths_section(D, typ, date, out):
    states = [n for n in typ if typ[n] == "state"]
    is_model = lambda n: typ[n] == "model"
    P = {m: all_paths(D[m]) for m in METHODS}
    Pset = {m: set(P[m]) for m in METHODS}
    edge_methods = lambda a, b: [m for m in METHODS if D[m].has_edge(a, b)]

    print("\n\nLONGEST DIFFUSION CHAINS (hops)")
    for m in METHODS:
        L = max(map(len, P[m]))
        longest = sorted((p for p in P[m] if len(p) == L), key=lambda p: -strength(D[m], p))
        print(f"  {m:5s} {L - 1} hops, {len(longest)} chain(s): " + "\n                          ".join(
            fmt(p) for p in longest[:4]))

    for title, keep in (("STRONGEST 2+ HOP PATHS FROM ANRF (product of weights)", lambda p: is_model(p[0])),
                        ("STRONGEST 2+ HOP STATE-ONLY PATHS", lambda p: not is_model(p[0]))):
        print(f"\n{title}")
        for m in METHODS:
            best = sorted((p for p in P[m] if keep(p)), key=lambda p: -strength(D[m], p))[:5]
            print(f"  {m:5s} " + "\n        ".join(f"{fmt(p)}  {strength(D[m], p):.4f}" for p in best))

    union = set().union(*Pset.values())
    in_methods = {p: [m for m in METHODS if p in Pset[m]] for p in union}
    for k in (3, 2):
        sel = maximal([p for p in union if len(in_methods[p]) >= k])
        sel.sort(key=lambda p: (-len(p), not is_model(p[0]), date[p[-1]]))
        print(f"\nMAXIMAL PATHS IN >= {k} METHODS ({len(sel)})")
        for p in sel[:15]:
            print(f"  {fmt(p):60s} {'+'.join(in_methods[p])}")
    C = nx.DiGraph()   # (add_edges_from: the DiGraph(data) constructor imports pandas)
    C.add_edges_from((a, b) for m in METHODS for a, b in D[m].edges if len(edge_methods(a, b)) >= 2)
    st = C.subgraph(n for n in C if typ[n] == "state")
    print(f"\n  consensus graph (edges in >= 2 methods): {C.number_of_edges()} edges into states, "
          f"{st.number_of_edges()} state->state; longest state chain {fmt(nx.dag_longest_path(st, weight=None))}")

    med_rows = []
    print("\nSTATES REACHED BY ANRF ONLY THROUGH ANOTHER STATE (no direct ANRF edge, but an ANRF path)")
    for m in METHODS:
        anrf = [n for n in D[m] if is_model(n)]
        reach = set().union(*(nx.descendants(D[m], a) for a in anrf))
        direct = {r for a in anrf for r in D[m].successors(a)}
        med = sorted(reach - direct, key=lambda n: date[n])
        for s in med:
            med_rows.append({"method": m, "state": s, "date": date[s],
                             "via": " ".join(sorted(p for p in D[m].predecessors(s) if p in reach))})
        print(f"  {m:5s} {len(direct)} direct, {len(med)} only mediated, "
              f"{sum(s not in reach for s in states)} unreached")
        if med:
            print("        mediated: " + ", ".join(
                f"{r['state']} (via {r['via']})" for r in med_rows if r["method"] == m))
    med_all = set.intersection(*({r["state"] for r in med_rows if r["method"] == m} for m in METHODS))
    print(f"  only mediated in all three: {', '.join(sorted(med_all)) or 'none'}")

    write(out, "paths", [{
        "path": fmt(p), "hops": len(p) - 1, "origin_type": typ[p[0]], "n_methods": len(in_methods[p]),
        **{f"{m}_strength": round(strength(D[m], p), 6) if p in Pset[m] else "" for m in METHODS},
        "edge_methods": " | ".join("+".join(edge_methods(a, b)) for a, b in zip(p, p[1:])),
    } for p in sorted(union, key=lambda p: (-len(in_methods[p]), -len(p), fmt(p)))])
    write(out, "mediated_anrf", med_rows or [{"method": "", "state": "", "date": "", "via": ""}])


# ---------------------------------------------------------------- main

def main():
    dirs = {m: NET / m for m in METHODS}
    out = OUT
    if len(sys.argv) > 1:   # another LLM run, e.g. networks/llm/robustness/adapted_0.5
        dirs["llm"] = Path(sys.argv[1]).resolve()
        out = OUT / dirs["llm"].name
        print(f"LLM network from {dirs['llm']}\n")
    out.mkdir(parents=True, exist_ok=True)

    scores, G = {}, {}
    for m in METHODS:
        scores[m], G[m] = load(dirs[m], m)
    D = {m: diffusion_graph(G[m]) for m in METHODS}
    typ = nx.get_node_attributes(G["reuse"], "type")
    date = nx.get_node_attributes(G["reuse"], "date")

    anrf_share = compare(scores, G, typ, date, out)
    nodes_section(G, D, anrf_share, out)
    paths_section(D, typ, date, out)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
