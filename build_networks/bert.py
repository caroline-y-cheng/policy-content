"""LEGAL-BERT network: full texts, chunk-level matches against a shuffled baseline,
earliest-adopter credit. No fine-tuning.

Nodes are the same 53 documents as reuse.py: 36 state workplace laws and 17 dated
versions of ANRF's main model line (loaded with reuse.load, so tokens, dates and model
versions are identical).

1. Chunks. Each full text (no masking) is split into windows of CHUNK words with
   OVERLAP words of overlap; a final piece shorter than MIN_CHUNK words is dropped.
2. Embeddings. LEGAL-BERT (nlpaueb/legal-bert-base-uncased) last hidden layer,
   mean-pooled over word pieces, centred on the corpus mean and L2-normalised (raw
   embeddings of a masked-language model are anisotropic: all cosines ~0.9).
3. Baseline (shuffled chunks). For a receiver chunk c, its cosines with every chunk of
   every *other* document form c's null distribution: how similar c is to a random
   smoke-free text. A sender chunk x matches c if
       z(c, x) = (cos(c, x) - median_c) / (1.4826 * MAD_c)  >=  Z_MATCH
   The median/MAD are robust, so text copied into many documents (a few percent of
   the null) does not raise its own baseline the way a mean of maxima would. Using one
   chunk at a time means a long sender gets no larger score per match than a short one.
4. Credit, with the same rule as reuse.py (reuse.pick_sources). Among documents dated
   strictly before the receiver with a matching chunk, the earliest author (a state, or
   ANRF for all model versions) gets the chunk; if that is ANRF, it goes to the version
   whose chunk is most similar (highest cosine; within COS_TIE counts as equal), ties to
   the latest version before the receiver (see the COS_TIE note). A model version credits its predecessor
   version whenever the predecessor has a matching chunk. Same-day documents never
   credit each other.
5. Edge weight sender -> receiver = credited chunks / receiver chunks. Each receiver
   keeps its TOP_K senders with >= 1 credited chunk.

Outputs (networks/bert/)
  chunks.csv               chunk id, document, position, text
  embeddings.npz           centred, normalised chunk embeddings (reused if chunks unchanged)
  scores_bert.csv          every ordered pair: credited chunks, weight, plus the old
                           symmetric sim (mean of best-match cosines) for comparison
  edges_bert.csv           the network
  edges_bert_evidence.jsonl credited receiver chunks with their best sender chunk and z

Usage: python build_networks/bert.py   (from policy-content/; HF_HUB_OFFLINE=1 if cached)
"""

import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from reuse import load, pick_sources, TOP_K  # noqa: E402

MODEL = "nlpaueb/legal-bert-base-uncased"
OUT = Path(__file__).resolve().parents[1] / "networks" / "bert"
CHUNK, OVERLAP, MIN_CHUNK = 200, 50, 20
BATCH = 16
# Threshold on the robust z. A receiver chunk is tested against at most 52 earlier
# documents (best chunk of each), so z >= 3 already keeps chance matches rare, and adapted
# passages (often z 3-4) still count. Sweep (share of chunks credited / edges / states with
# no source): z 2: 92% / 184 / 0; z 3: 58% / 142 / 3; z 4: 33% / 62 / 15; z 5: 19% / 26 / 32.
# z 4 keeps only near-copies and is the sensitivity check. No cutoff separates sources from
# non-sources: chunks clear z against later documents (31% at z 4, 56% at z 3) almost as
# often as against earlier ones (33%, 58%), so similarity reflects shared topic and shared
# ANRF text, and the direction comes from the dates.
Z_MATCH = 3.0
# Model versions share most text, but 200-word windows shift between versions, so the
# same passage gets slightly different cosines. Versions within COS_TIE of the best count
# as equally close (then the latest wins). Check at z 3: each state's main model version
# vs reuse.py's best_model (24 states with both) and the LLM's strongest model sender (26):
#   tol 1e-4: 3/24, 5/26   0.01-0.02: 7/24, 9/26   0.05: 12/24, 14/26   0.1: 17/24, 19/26
#   tol 1 (always the latest matching version): 19/24, 21/26
# Agreement rises all the way to "latest", so cosine differences between versions carry
# little signal. (Reuse's best model is the latest version before the state for 25/31
# states; the LLM's is for 34/36, because the anrf stage only compares the latest 100ord
# and MO-04 versions.) So COS_TIE = 1.0: when ANRF wins a chunk, the latest version before
# the receiver with a matching chunk gets it; reuse.py is the method that tells versions apart.
COS_TIE = 1.0


def chunk_doc(words):
    chunks, start = [], 0
    while True:
        piece = words[start:start + CHUNK]
        if len(piece) >= MIN_CHUNK or start == 0:
            chunks.append(" ".join(piece))
        if start + CHUNK >= len(words):
            return chunks
        start += CHUNK - OVERLAP


def embed(texts):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            batch = tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state
            m = batch["attention_mask"].unsqueeze(-1).float()
            out.append(((hidden * m).sum(1) / m.sum(1)).cpu().numpy())
            print(f"embedded {min(i + BATCH, len(texts))}/{len(texts)}", flush=True)
    E = np.vstack(out)
    E = E - E.mean(axis=0, keepdims=True)              # remove the common direction
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def embeddings(rows):
    cache = OUT / "embeddings.npz"
    ids = np.array([r["chunk_id"] for r in rows])
    if cache.exists():
        saved = np.load(cache)
        if "texts_hash" in saved and saved["texts_hash"] == hash_texts(rows) and np.array_equal(saved["chunk_ids"], ids):
            print(f"embeddings loaded from {cache.name}")
            return saved["embeddings"]
    E = embed([r["text"] for r in rows])
    np.savez_compressed(cache, embeddings=E, chunk_ids=ids, texts_hash=hash_texts(rows))
    return E


def hash_texts(rows):
    import hashlib
    return np.array(hashlib.sha256("\n".join(r["text"] for r in rows).encode()).hexdigest())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    laws, models = load()
    docs = laws + models
    by_id = {d["id"]: d for d in docs}

    rows = []
    for d in docs:
        for k, text in enumerate(chunk_doc(d["words"])):
            rows.append({"chunk_id": f"{d['id']}_{k:03d}", "doc": d["id"], "position": k, "text": text})
    with open(OUT / "chunks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} chunks from {len(docs)} documents")

    E = embeddings(rows)
    S = E @ E.T
    doc_of = np.array([r["doc"] for r in rows])
    idx = defaultdict(list)
    for i, r in enumerate(rows):
        idx[r["doc"]].append(i)

    # robust z of every chunk pair, relative to the receiver chunk's null (other documents)
    Z = np.full_like(S, -np.inf)
    for i in range(len(rows)):
        other = doc_of != doc_of[i]
        null = S[i, other]
        med = np.median(null)
        mad = 1.4826 * np.median(np.abs(null - med))
        Z[i, other] = (S[i, other] - med) / mad

    def credit(z_match, cos_tie=COS_TIE):
        credited = defaultdict(float)
        best = {}
        for r in docs:
            for i in idx[r["id"]]:
                matches = []
                for s in docs:
                    if s["date"] >= r["date"]:
                        continue
                    j = idx[s["id"]][int(np.argmax(Z[i, idx[s["id"]]]))]
                    if Z[i, j] >= z_match:
                        matches.append((s, float(S[i, j]), j))
                for s, share, j in pick_sources(matches, r, tol=cos_tie):
                    credited[(s, r["id"])] += share
                    best.setdefault((s, r["id"]), []).append((i, j))
        return credited, best

    print("\nsensitivity: share of chunks credited to an earlier document")
    for zm in (2.0, 3.0, 4.0, 5.0, 6.0):
        c, _ = credit(zm)
        print(f"  z >= {zm:.0f}: {sum(c.values()) / len(rows):.1%}")
    credited, best = credit(Z_MATCH)

    scores = []
    for x, y in combinations(docs, 2):
        s, r = sorted((x, y), key=lambda d: (d["date"], d["id"]))
        C = S[np.ix_(idx[s["id"]], idx[r["id"]])]
        sim = 0.5 * (C.max(axis=1).mean() + C.max(axis=0).mean())
        cc = credited.get((s["id"], r["id"]), 0.0)
        scores.append({"sender": s["id"], "receiver": r["id"], "sender_type": s["type"], "receiver_type": r["type"],
                       "sender_date": s["date"], "receiver_date": r["date"], "same_day": int(s["date"] == r["date"]),
                       "credited_chunks": round(cc, 3), "receiver_chunks": len(idx[r["id"]]),
                       "weight": round(cc / len(idx[r["id"]]), 5), "sim": round(float(sim), 5)})
    with open(OUT / "scores_bert.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scores[0]))
        w.writeheader()
        w.writerows(sorted(scores, key=lambda r: (-r["weight"], -r["sim"])))

    edges = []
    for d in docs:
        cands = [s for s in scores if s["receiver"] == d["id"] and not s["same_day"] and s["credited_chunks"] > 0]
        for s in sorted(cands, key=lambda s: -s["weight"])[:TOP_K]:
            edges.append({k: s[k] for k in ("sender", "receiver", "sender_type", "receiver_type",
                                            "sender_date", "receiver_date", "weight", "credited_chunks")})
    with open(OUT / "edges_bert.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(edges[0]))
        w.writeheader()
        w.writerows(edges)
    with open(OUT / "edges_bert_evidence.jsonl", "w", encoding="utf-8") as f:
        for e in edges:
            pairs = best[(e["sender"], e["receiver"])]
            f.write(json.dumps({"sender": e["sender"], "receiver": e["receiver"], "weight": e["weight"],
                                "chunks": [{"z": round(float(Z[i, j]), 2), "cos": round(float(S[i, j]), 4),
                                            "receiver_chunk": rows[i]["chunk_id"], "sender_chunk": rows[j]["chunk_id"],
                                            "receiver_text": rows[i]["text"], "sender_text": rows[j]["text"]}
                                           for i, j in pairs]}) + "\n")

    kinds = defaultdict(int)
    for e in edges:
        kinds[(e["sender_type"], e["receiver_type"])] += 1
    print(f"\nz >= {Z_MATCH:.0f}: {len(edges)} edges: "
          + ", ".join(f"{a}->{b} {n}" for (a, b), n in sorted(kinds.items())) + f"; written to {OUT}")


if __name__ == "__main__":
    main()
