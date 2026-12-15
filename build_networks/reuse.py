"""Text-reuse network: full texts, earliest-adopter credit, Linder et al. boilerplate weights.

Nodes are the 36 state workplace laws (data/states/state_texts.csv) and the 17 dated
versions of ANRF's main model ordinance line (data/models/model_ordinances.csv: 100ord
1996-2004, then MO-04 2005-; see MODEL_VARIANTS), 53 documents.

1. Alignment. Every pair of documents is aligned on its full text (no template or
   boilerplate masking) with word-level Smith-Waterman (reuse_align.py: +2/-1/-1, all
   non-overlapping alignments with >= 15 matched words).
2. Credit (pick_sources). For each document R and each matched word position in R,
   the documents dated strictly before R whose alignment with R covers that word are
   collected. Authors are the states and ANRF (all model versions are one author).
   - Predecessor first: a model version's word goes to its predecessor version
     whenever the predecessor has it, so the model versions form a chain.
   - Earliest author: the word goes to the author whose first matching document is
     earliest (split equally on a tie). A law that copied a passage also found in an
     earlier law or model is not credited with that passage.
   - Closest version: if that author is ANRF, the word goes to the model version whose
     wording around it matches R best (matched words within WINDOW words either side),
     ties to the latest version dated before R (the version published at the time).
     So states point to the version they copied, and model versions form a chain.
   Models are dated by revision month (YYYY-MM-01); laws by CDC enacted date. Same-day
   documents never credit each other.
3. Boilerplate (Linder, Desmarais, Burgess & Giraudy 2020). Each alignment gets
   factor = 1 - mean cosine similarity between its bag of stemmed matched words and the
   bags of 1,000 random alignments from Linder et al.'s general state-bill alignments
   (data/reference/linder_reference_alignments.csv, built by build_reference_sample.py).
   The mean of cosines equals the dot product with the mean unit reference vector, which
   is how it is computed. Credited words are multiplied by their alignment's factor.

Edge weight sender -> receiver = adjusted credited words / receiver words. Edges keep
the top TOP_K senders per receiver with >= MIN_EDGE_WORDS credited words or weight
>= MIN_EDGE_WEIGHT.

Outputs (networks/reuse/)
  alignments.jsonl     every alignment (positions, texts, score, Linder factor); reused on
                       later runs unless --realign is given (alignment is the slow step)
  node_stats.csv       per document: words, shares credited to earlier models / states,
                       best model (most credited words), unmatched (original) share
  scores_reuse.csv     every ordered pair (sender dated earlier, or same day flagged)
  edges_reuse.csv      the network

Usage: python build_networks/reuse.py [--realign]   (from policy-content/)
"""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from reuse_align import align_all, MIN_WORDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]   # policy-content/; data paths are relative to it
OUT = ROOT / "networks" / "reuse"
REFERENCE = ROOT / "data" / "reference" / "linder_reference_alignments.csv"
TOP_K = 5
# An edge needs >= 30 credited words or >= 2% of the receiver, so top-k does not keep
# single 15-word matches. scores_reuse.csv keeps every pair.
MIN_EDGE_WORDS = 30
MIN_EDGE_WEIGHT = 0.02
# ANRF's main line only: 100ord (1996-2004) then MO-04 (2005-), one version per date.
# The side variants (100ordmunicipal, 100ordnorestsbars, 100ordcomp) share most text with
# the 100ord version of the same date, so they mostly split credit by ties. Set to None
# to include all 25 versions (robustness check).
MODEL_VARIANTS = ("100ord", "MO-04")
WINDOW = 10   # words either side of a matched word used to pick the closest model version

_stemmer = None


def STEM(word):
    """Porter stem; nltk is imported only when needed (it pulls in sklearn and pandas)."""
    global _stemmer
    if _stemmer is None:
        from nltk.stem import PorterStemmer
        _stemmer = PorterStemmer()
    return _stemmer.stem(word)


def tokens(text):
    t = text.lower()
    t = re.sub(r"\(\s*[a-z0-9]{1,4}\s*\)", " ", t)   # subsection labels (a), (12), (iv)
    return re.findall(r"[a-z]+(?:'[a-z]+)?", t)


def load():
    laws = []
    for r in csv.DictReader(open(ROOT / "data" / "states" / "state_texts.csv", encoding="utf-8")):
        laws.append({"id": r["state"], "type": "state", "date": r["enacted_date"],
                     "effective": r["effective_date"],
                     "words": tokens((ROOT / r["text_file"]).read_text(encoding="utf-8"))})
    models = []
    for r in csv.DictReader(open(ROOT / "data" / "models" / "model_ordinances.csv", encoding="utf-8")):
        if MODEL_VARIANTS and r["variant"] not in MODEL_VARIANTS:
            continue
        models.append({"id": f"model_{r['variant']}_{r['date']}", "type": "model", "variant": r["variant"],
                       "date": r["date"] + "-01", "words": tokens(r["model_text"])})
    models.sort(key=lambda m: (m["date"], m["variant"] != "100ord", m["id"]))
    for m in models:
        m["pred"] = predecessor(models, m)
    return laws, models


def predecessor(models, m):
    """Previous version of the same variant; a variant's first version -> latest 100ord on/before it."""
    same = [x for x in models if x["variant"] == m["variant"] and x["date"] < m["date"]]
    if same:
        return same[-1]["id"]
    base = [x for x in models if x["variant"] == "100ord" and x["date"] <= m["date"] and x["id"] != m["id"]]
    return base[-1]["id"] if base else None


# --- Linder et al. boilerplate factor -------------------------------------------------

def unit_bag(words):
    c = Counter(STEM(w) for w in words)
    norm = np.sqrt(sum(v * v for v in c.values()))
    return {k: v / norm for k, v in c.items()} if norm else {}


def reference_centroid():
    """Mean unit bag of the reference alignments' matched words."""
    total, n = Counter(), 0
    for r in csv.DictReader(open(REFERENCE, encoding="utf-8")):
        left, right = r["left_alignment_text"].split(), r["right_alignment_text"].split()
        matched = [x for x, y in zip(left, right) if x == y and x != "-"]
        bag = unit_bag(tokens(" ".join(matched)))
        if bag:
            total.update(bag)
            n += 1
    return {k: v / n for k, v in total.items()}, n


def linder_factor(words, centroid):
    bag = unit_bag(words)
    return 1 - sum(v * centroid.get(k, 0.0) for k, v in bag.items())


# --- alignment (cached) ---------------------------------------------------------------

def align_pairs(docs, centroid, realign):
    path = OUT / "alignments.jsonl"
    if path.exists() and not realign:
        ids = {d["id"] for d in docs}
        als = [a for a in map(json.loads, open(path, encoding="utf-8")) if a["a"] in ids and a["b"] in ids]
        print(f"loaded {len(als)} alignments among these documents from {path.name} (use --realign to recompute)")
        return als
    vocab = {}
    ids = {d["id"]: np.array([vocab.setdefault(w, len(vocab)) for w in d["words"]], dtype=np.int64)
           for d in docs}
    pairs = list(combinations(docs, 2))
    als = []
    for k, (x, y) in enumerate(pairs, 1):
        for a in align_all(ids[x["id"]], ids[y["id"]]):
            matched = [x["words"][i] for i in a.a_matched]
            als.append({"a": x["id"], "b": y["id"], "score": a.score, "matched": a.matched,
                        "factor": round(linder_factor(matched, centroid), 5),
                        "a_matched": a.a_matched, "b_matched": a.b_matched,
                        "a_text": " ".join(x["words"][a.a_start:a.a_end]),
                        "b_text": " ".join(y["words"][a.b_start:a.b_end])})
        if k % 50 == 0:
            print(f"pairs {k}/{len(pairs)}, {len(als)} alignments", flush=True)
    with open(path, "w", encoding="utf-8") as f:
        for a in als:
            f.write(json.dumps(a) + "\n")
    return als


# --- credit: earliest author, closest model version -----------------------------------

def author(d):
    return "ANRF" if d["type"] == "model" else d["id"]


def pick_sources(cands, receiver, tol=0.0):
    """Hybrid credit rule, shared with bert.py.

    cands: [(doc, closeness, payload)] for documents matching one unit of the receiver.
    Returns [(doc_id, share, payload)]; shares sum to 1, or [] if nothing is earlier.
    A model version credits its predecessor version whenever the predecessor has the
    passage (it carried the text forward); otherwise, if an earlier ANRF version has it,
    the closest such version; only text new to ANRF can go to a state.
    """
    pred = receiver.get("pred")
    hit = [c for c in cands if c[0]["id"] == pred]
    if hit:
        return [(pred, 1.0, hit[0][2])]
    earlier = [c for c in cands if c[0]["date"] < receiver["date"]]
    own = [c for c in earlier if author(c[0]) == author(receiver)]
    if own:
        earlier = own
    if not earlier:
        return []
    first = {}
    for d, _, _ in earlier:
        a = author(d)
        first[a] = min(first.get(a, d["date"]), d["date"])
    t = min(first.values())
    winners = [a for a, dt in first.items() if dt == t]
    out = []
    for a in winners:
        group = [c for c in earlier if author(c[0]) == a]
        if a == "ANRF":                                  # closest version, then latest
            best = max(c[1] for c in group)
            group = [c for c in group if c[1] >= best - tol]
            latest = max(c[0]["date"] for c in group)
            group = [c for c in group if c[0]["date"] == latest]
        for d, _, p in group:
            out.append((d["id"], 1 / (len(winners) * len(group)), p))
    return out


def credit(docs, als):
    """credited[(sender, receiver)] = [words, adjusted words]."""
    by_id = {d["id"]: d for d in docs}
    hits = defaultdict(lambda: defaultdict(list))   # receiver -> position -> [(other, closeness, factor)]
    for a in als:
        for r, s, pos in ((a["a"], a["b"], a["a_matched"]), (a["b"], a["a"], a["b_matched"])):
            P = np.asarray(pos)
            near = np.searchsorted(P, P + WINDOW, "right") - np.searchsorted(P, P - WINDOW, "left")
            for p, q in zip(pos, near):
                hits[r][p].append((s, int(q), a["factor"]))
    credited = defaultdict(lambda: [0.0, 0.0])
    for r, positions in hits.items():
        for cands in positions.values():
            for s, share, f in pick_sources([(by_id[s], q, f) for s, q, f in cands], by_id[r]):
                credited[(s, r)][0] += share
                credited[(s, r)][1] += share * f
    return credited


def main():
    realign = "--realign" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    laws, models = load()
    docs = laws + models
    by_id = {d["id"]: d for d in docs}
    centroid, n_ref = reference_centroid()
    print(f"{len(laws)} laws + {len(models)} model versions; reference: {n_ref} Linder alignments")

    als = align_pairs(docs, centroid, realign)
    credited = credit(docs, als)

    # pair-level raw reuse (before crediting), keyed by unordered pair
    raw = defaultdict(lambda: {"n": 0, "words": 0, "score": 0.0, "adj_score": 0.0})
    for a in als:
        p = raw[frozenset((a["a"], a["b"]))]
        p["n"] += 1
        p["words"] += a["matched"]
        p["score"] += a["score"]
        p["adj_score"] += a["score"] * a["factor"]

    scores = []
    for x, y in combinations(docs, 2):
        s, r = sorted((x, y), key=lambda d: (d["date"], d["id"]))
        p = raw[frozenset((x["id"], y["id"]))]
        cw, aw = credited.get((s["id"], r["id"]), (0.0, 0.0))
        scores.append({"sender": s["id"], "receiver": r["id"], "sender_type": s["type"], "receiver_type": r["type"],
                       "sender_date": s["date"], "receiver_date": r["date"], "same_day": int(s["date"] == r["date"]),
                       "n_alignments": p["n"], "aligned_words": p["words"],
                       "alignment_score": round(p["score"], 1), "linder_adjusted_score": round(p["adj_score"], 1),
                       "credited_words": round(cw, 2), "adjusted_credited_words": round(aw, 2),
                       "receiver_words": len(r["words"]),
                       "weight": round(aw / len(r["words"]), 5) if r["words"] else 0})
    with open(OUT / "scores_reuse.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(sorted(scores, key=lambda r: -r["weight"]))

    # per-document stats
    stats = []
    for d in docs:
        incoming = {s: v for (s, r), v in credited.items() if r == d["id"]}
        n = len(d["words"]) or 1
        from_models = sum(v[0] for s, v in incoming.items() if by_id[s]["type"] == "model")
        from_states = sum(v[0] for s, v in incoming.items() if by_id[s]["type"] == "state")
        model_in = {s: v[0] for s, v in incoming.items() if by_id[s]["type"] == "model"}
        best = max(model_in, key=model_in.get) if model_in else ""
        stats.append({"id": d["id"], "type": d["type"], "date": d["date"], "words": len(d["words"]),
                      "template_share": round(from_models / n, 4), "state_share": round(from_states / n, 4),
                      "original_share": round(1 - (from_models + from_states) / n, 4),
                      "best_model": best, "best_model_date": by_id[best]["date"] if best else ""})
    with open(OUT / "node_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)

    # edges: top-k earlier senders per receiver
    edges = []
    for d in docs:
        cands = [s for s in scores if s["receiver"] == d["id"] and not s["same_day"] and s["credited_words"] > 0
                 and (s["credited_words"] >= MIN_EDGE_WORDS or s["weight"] >= MIN_EDGE_WEIGHT)]
        for s in sorted(cands, key=lambda s: -s["weight"])[:TOP_K]:
            edges.append({k: s[k] for k in ("sender", "receiver", "sender_type", "receiver_type", "sender_date",
                                            "receiver_date", "weight", "credited_words", "adjusted_credited_words")})
    with open(OUT / "edges_reuse.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(edges[0]))
        w.writeheader()
        w.writerows(edges)

    f = np.array([a["factor"] for a in als]) if als else np.array([0.0])
    kinds = Counter((e["sender_type"], e["receiver_type"]) for e in edges)
    print(f"{len(als)} alignments; Linder factor median {np.median(f):.3f} (min {f.min():.3f}, max {f.max():.3f})")
    print(f"{len(edges)} edges: " + ", ".join(f"{a}->{b} {n}" for (a, b), n in sorted(kinds.items())))
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
