"""LLM provision network: provisions credited to the earliest author, closest model version.

Same 53 documents and credit rule as reuse.py / bert.py (36 state workplace laws and 17
versions of ANRF's main model line, per reuse.MODEL_VARIANTS; authors are the states
and ANRF). The unit is a
provision instead of a word or chunk, and "shared" means the LLM judged the sender to
have an *equivalent* or *adapted* provision (same rule and structure with changed
details; CREDIT sets the weights). "different" (same topic, different policy) and "none"
are recorded but not credited.

All calls go through headless Claude Code (`claude -p`) on the user's Claude
subscription (no API key). Every call is cached on disk, so a run can stop (e.g. at a
usage limit) and resume where it left off.

Stages
  provisions  one call per document (53): the LLM lists the document's substantive
              provisions (plain-language statement, verbatim quote).
  lineage     one call per model version (16): its provisions against its predecessor
              (previous version of the same variant; MO-04's first version against the
              latest 100ord version). A provision equivalent to (or adapted from) the
              predecessor's is
              inherited; the rest are new. This gives the date each model provision
              first appeared in ANRF's model.
  anrf        each state against the latest version of each model variant dated before
              it (66 calls; --versions all compares with every earlier version, 329).
  dropped     each state against the model provisions ANRF had dropped (not carried
              forward as equivalent or adapted) before its enactment, as one provision
              list with quotes (36 calls); and each model version's new provisions
              against those dropped before it (restored provisions). Closes the gap left
              by comparing states only with the latest versions.
  states      every state pair, receiver = later law (627 calls; same day skipped).
  model-new   each model version's *new* provisions (not inherited or restored) against
              every state dated before it (tells whether ANRF took them from a state).
  combine     tables + credit + network (no calls)
  plan        call counts and prompt sizes (no calls)

Match calls give the receiver's provision list and the sender's provision list and full
text; for each receiver provision the LLM answers equivalent / adapted / different / none, the
matching sender provision id and a verbatim sender quote.

Credit (per receiver provision, as reuse.pick_sources)
  A "match" below is an equivalent or adapted counterpart.
  State receiver: candidates are earlier states with a match and ANRF versions with
    one (compared versions, and for dropped provisions the version that last had
    them). ANRF's date for the provision is when it first appeared in the model
    (lineage), not the date of the version compared. The earliest author wins; if that
    is ANRF, the provision goes to the closest version (equivalent before adapted),
    ties to the latest (the version published at the time).
  Model receiver: an inherited provision goes to the predecessor version; a restored
    one to the older version that had it; a new one to the earliest state with a
    match, if any.
Edge weight sender -> receiver = credited provisions / receiver provisions; each
receiver keeps its TOP_K senders with >= MIN_EDGE_PROVISIONS credited provisions.

Outputs (networks/llm/)
  provisions/<DOC>.json, matches/<SENDER>__<RECEIVER>.json, raw/ (CLI output)
  provisions.csv, matches.csv, scores_llm.csv, edges_llm.csv

Usage (from policy-content/)
  python build_networks/llm.py plan
  python build_networks/llm.py provisions [--docs NY NJ model_100ord_1996-04 ...]
  python build_networks/llm.py lineage
  python build_networks/llm.py anrf [--docs NY NJ ...] [--versions latest|all]
  python build_networks/llm.py dropped [--docs NY NJ ...]
  python build_networks/llm.py states [--sample N] [--pairs NY:NJ ...]
  python build_networks/llm.py model-new
  python build_networks/llm.py combine
  common options: --model <full model name> (default claude-sonnet-5-5),
                  --effort low|medium|high|xhigh|max (default low)
  There is no temperature option in `claude -p`; the model and effort are pinned and
  recorded with every result, and cached results are never re-requested.
"""

import argparse
import csv
import json
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from reuse import pick_sources, MODEL_VARIANTS, TOP_K  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]   # policy-content/; data paths are relative to it
OUT = ROOT / "networks" / "llm"
PROMPT_VERSION = "v4-2026-12-10"   # v3: four match levels (adds "adapted"); v4: no categories
MATCH_LEVELS = ["equivalent", "adapted", "different", "none"]
DROPPED = "anrf-dropped"      # sender id of the dropped-provisions comparisons
DROPPED_DESC = ("provisions that earlier versions of the model smoke-free ordinance of Americans for Nonsmokers' "
                "Rights contained but later versions dropped or substantially changed (each notes the last version "
                "that contained it)")
CREDIT = {"equivalent": 1.0, "adapted": 1.0}   # weight of a credited provision; e.g. adapted 0.5 as robustness
CLOSENESS = {"equivalent": 2, "adapted": 1}
# Minimum evidence for an edge, like reuse.py's MIN_EDGE_WORDS: one provision can be a single
# generic clause (a definition, a signage rule). Pairs below it stay in scores_llm.csv.
MIN_EDGE_PROVISIONS = 2
CLAUDE = "claude"
# `claude -p` has no temperature setting. For consistency the model is pinned by full
# name (an alias like "sonnet" moves to newer models) and the effort level is fixed.
DEFAULT_MODEL = "claude-sonnet-5-5"
EFFORT = "low"

SYSTEM = ("You are a careful legal analyst comparing U.S. smoke-free air laws and model ordinances. "
          "Work only from the text given in the message. Quote text exactly as it appears. "
          "Answer only with the requested JSON.")

PROVISIONS_PROMPT = """Below is the full text of {desc}.

List its substantive provisions. A provision is one rule that a regulated party must follow, or one decision about scope: who or what places are covered, what is exempted, outdoor distances, which products count as smoking, duties of owners or employers, who enforces, penalties, and the relationship to other laws. Include definitions only when they change what the text covers (e.g. a definition of "place of employment" that sets a minimum number of employees).

Rules:
- One provision per distinct rule or scope decision. Do not merge different exemptions into one; do not split one rule into several.
- Leave out procedural boilerplate: short titles, severability, effective dates, appropriations, findings and purpose statements, purely technical cross-references and amendments of unrelated laws.
- "provision": one plain-language sentence stating what the provision does.
- "quote": the shortest verbatim passage from the text (at most 40 words) that establishes the provision.
- Number the provisions P1, P2, ... in the order they appear in the text.

=== TEXT ===
{text}
=== END ==="""

MATCH_PROMPT = """You are comparing two smoke-free air documents.

RECEIVER: {r_desc}. Its provisions, extracted earlier, are listed below.
SENDER: {s_desc}. Its provisions (extracted earlier, numbered S1, S2, ...) and its full text are given below.

For EVERY receiver provision listed, decide whether the sender contains a counterpart:
- "equivalent": the sender has a provision with the same substance (same rule and essentially the same scope, thresholds and exceptions), whatever the wording.
- "adapted": the sender has the same rule built the same way, but with changed details: a different number (threshold, distance, fine amount, percentage), date, or a small change in scope or conditions. The receiver's provision looks like the sender's with details edited (e.g. the same cigar-bar exemption structure with a 15% instead of 10% revenue threshold).
- "different": the sender addresses the same matter, but with a different approach or structure (e.g. a list of covered places instead of a general ban, enforcement by a different mechanism).
- "none": the sender has no provision on this matter.

For each receiver provision give:
- "id": the receiver provision id (P1, P2, ...), every listed id exactly once.
- "match": equivalent, adapted, different or none.
- "sender_provision": the id of the sender provision that is the counterpart (S1, S2, ...); empty string if none, or if the counterpart is in the text but not in the sender's list.
- "sender_quote": the shortest verbatim sender passage (at most 40 words) that is the counterpart; empty string if none.
- "explanation": one sentence; for adapted and different matches, state the difference.

=== RECEIVER PROVISIONS ===
{r_prov}
=== END ===

=== SENDER PROVISIONS ===
{s_prov}
=== END ===

=== SENDER FULL TEXT ===
{text}
=== END ==="""

PROVISIONS_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["provisions"],
    "properties": {"provisions": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["id", "provision", "quote"],
        "properties": {"id": {"type": "string"}, "provision": {"type": "string"},
                       "quote": {"type": "string"}}}}},
}
MATCH_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["matches"],
    "properties": {"matches": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["id", "match", "sender_provision", "sender_quote", "explanation"],
        "properties": {"id": {"type": "string"}, "match": {"type": "string", "enum": MATCH_LEVELS},
                       "sender_provision": {"type": "string"}, "sender_quote": {"type": "string"},
                       "explanation": {"type": "string"}}}}},
}


class UsageLimit(Exception):
    pass


# ---------------------------------------------------------------- documents
def documents():
    """Same ids and dates as reuse.load(), with the original text."""
    docs = {}
    for r in csv.DictReader(open(ROOT / "data" / "states" / "state_texts.csv", encoding="utf-8")):
        docs[r["state"]] = {"id": r["state"], "type": "state", "date": r["enacted_date"],
                            "text": (ROOT / r["text_file"]).read_text(encoding="utf-8"),
                            "desc": f"{r['state_name']}'s ({r['state']}) first law making workplaces 100% "
                                    f"smoke-free (enacted {r['enacted_date']})"}
    for r in csv.DictReader(open(ROOT / "data" / "models" / "model_ordinances.csv", encoding="utf-8")):
        if MODEL_VARIANTS and r["variant"] not in MODEL_VARIANTS:
            continue
        mid = f"model_{r['variant']}_{r['date']}"
        docs[mid] = {"id": mid, "type": "model", "variant": r["variant"], "date": r["date"] + "-01",
                     "text": r["model_text"],
                     "desc": f"the model smoke-free ordinance of Americans for Nonsmokers' Rights "
                             f"(variant {r['variant']}, revised {r['date']})"}
    return docs


def states(D):
    return sorted((d for d in D.values() if d["type"] == "state"), key=lambda d: (d["date"], d["id"]))


def models(D):
    return sorted((d for d in D.values() if d["type"] == "model"),
                  key=lambda d: (d["date"], d["variant"] != "100ord", d["id"]))


def predecessor(D, m):
    """Previous version of the same variant; a variant's first version -> latest 100ord on/before it."""
    same = [x for x in models(D) if x["variant"] == m["variant"] and x["date"] < m["date"]]
    if same:
        return same[-1]
    base = [x for x in models(D) if x["variant"] == "100ord" and x["date"] <= m["date"] and x["id"] != m["id"]]
    return base[-1] if base else None


# ---------------------------------------------------------------- helpers
def norm(s):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def quote_found(quote, text):
    """Verbatim up to case, punctuation and spacing (PDF line breaks can split a word)."""
    return bool(quote.strip()) and norm(quote).replace(" ", "") in norm(text).replace(" ", "")


def call_claude(prompt, schema, model, tag, tries=3):
    """Run one headless Claude Code call; return the parsed JSON object and metadata."""
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    cmd = [CLAUDE, "-p", "--output-format", "json", "--json-schema", json.dumps(schema),
           "--model", model, "--effort", EFFORT, "--system-prompt", SYSTEM, "--tools", "",
           "--no-session-persistence", "--disable-slash-commands", "--strict-mcp-config"]
    last = ""
    for attempt in range(1, tries + 1):
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=1800)
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        (OUT / "raw" / f"{tag}_{stamp}_{attempt}.json").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
        last = (p.stdout + p.stderr)[-500:]
        try:
            env = json.loads(p.stdout)
        except json.JSONDecodeError:
            # only a failed call is checked for a limit message (a law's text can contain
            # e.g. "corporate limits", which must not stop the run)
            if re.search(r"usage limit|rate limit|limit reached|out of extra usage", last, re.I):
                raise UsageLimit(last)
            time.sleep(10)
            continue
        if env.get("is_error"):
            if re.search(r"limit", str(env.get("result", "")), re.I):
                raise UsageLimit(env.get("result"))
            time.sleep(10)
            continue
        data = env.get("structured_output")
        if data is None:
            txt = re.sub(r"^```(json)?|```$", "", str(env.get("result", "")).strip(), flags=re.M).strip()
            try:
                data = json.loads(txt)
            except json.JSONDecodeError:
                continue
        used = sorted((env.get("modelUsage") or {}).keys())
        meta = {"model": ",".join(used) or env.get("model") or model, "requested_model": model,
                "effort": EFFORT, "prompt_version": PROMPT_VERSION,
                "called_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "cost_usd_reported": env.get("total_cost_usd"), "usage": env.get("usage")}
        return data, meta
    raise RuntimeError(f"{tag}: no valid JSON after {tries} tries; last output: {last}")


def load_provisions(doc_id):
    path = OUT / "provisions" / f"{doc_id}.json"
    return json.loads(path.read_text())["provisions"] if path.exists() else None


def provision_block(prov, prefix="P"):
    return "\n".join(f"{prefix}{p['id'][1:]} {p['provision']}\n    quote: \"{p['quote']}\"" for p in prov)


# ---------------------------------------------------------------- stages
def run_provisions(D, ids, model):
    (OUT / "provisions").mkdir(parents=True, exist_ok=True)
    for doc_id in ids:
        path = OUT / "provisions" / f"{doc_id}.json"
        if path.exists():
            continue
        d = D[doc_id]
        prompt = PROVISIONS_PROMPT.format(desc=d["desc"], text=d["text"])
        data, meta = call_claude(prompt, PROVISIONS_SCHEMA, model, f"prov_{doc_id}")
        prov = data["provisions"]
        for p in prov:
            p["quote_found"] = quote_found(p["quote"], d["text"])
        path.write_text(json.dumps({"doc": doc_id, "provisions": prov, **meta}, indent=1))
        miss = sum(not p["quote_found"] for p in prov)
        print(f"provisions {doc_id}: {len(prov)} provisions ({miss} quotes not found verbatim)", flush=True)


def run_match(D, s, r, model, only=None, stage="", sender_prov=None, sender_desc=None, sender_text=None,
              quote_text=None, extra=None):
    """One match call: receiver r's provisions (optionally only ids in `only`) against sender s.

    sender_prov / sender_desc / sender_text / quote_text replace the sender document's
    provisions, description, full text and quote-check text (used for the dropped-
    provisions sender, which is not a document); `extra` is saved with the result.
    """
    (OUT / "matches").mkdir(parents=True, exist_ok=True)
    path = OUT / "matches" / f"{s}__{r}.json"
    if path.exists():
        return
    r_prov = load_provisions(r)
    s_prov = sender_prov if sender_prov is not None else load_provisions(s)
    if r_prov is None or s_prov is None:
        print(f"skip {s}->{r}: run the provisions stage for {r if r_prov is None else s} first")
        return
    if only is not None:
        r_prov = [p for p in r_prov if p["id"] in only]
        if not r_prov:
            return
    s_text = sender_text if sender_text is not None else D[s]["text"]
    prompt = MATCH_PROMPT.format(r_desc=D[r]["desc"], s_desc=sender_desc or D[s]["desc"],
                                 r_prov=provision_block(r_prov), s_prov=provision_block(s_prov, "S"), text=s_text)
    want = {p["id"] for p in r_prov}
    for attempt in range(2):
        data, meta = call_claude(prompt, MATCH_SCHEMA, model, f"match_{s}__{r}")
        if {m["id"] for m in data["matches"]} == want:
            break
        print(f"  {s}->{r}: ids returned do not match the provision list; retrying")
    s_ids = {p["id"] for p in s_prov}
    for m in data["matches"]:
        sp = m["sender_provision"].strip()
        m["sender_provision"] = ("P" + sp[1:]) if sp[:1] in "SP" and ("P" + sp[1:]) in s_ids else ""
        m["sender_quote_found"] = (m["match"] == "none") or quote_found(m["sender_quote"], quote_text or s_text)
    path.write_text(json.dumps({"sender": s, "receiver": r, "stage": stage, "matches": data["matches"],
                                **(extra or {}), **meta}, indent=1))
    tally = {x: sum(m["match"] == x for m in data["matches"]) for x in MATCH_LEVELS}
    print(f"{stage} {s}->{r}: {tally}", flush=True)


def lineage_pairs(D):
    return [(predecessor(D, m)["id"], m["id"]) for m in models(D) if predecessor(D, m)]


def anrf_pairs(D, versions="latest"):
    pairs = []
    for st in states(D):
        earlier = [m for m in models(D) if m["date"] < st["date"]]
        if versions == "latest":
            latest = {}
            for m in earlier:
                latest[m["variant"]] = m
            earlier = list(latest.values())
        pairs += [(m["id"], st["id"]) for m in earlier]
    return pairs


def state_pairs(D):
    pairs = []
    for a, b in combinations(states(D), 2):
        if a["date"] != b["date"]:
            pairs.append((a["id"], b["id"]))           # states() is date-sorted
    return pairs


def dropped_matches(path):
    """{receiver pid: (model version, its pid, level)} from a dropped-provisions match file."""
    if not path.exists():
        return {}
    d = json.loads(path.read_text())
    return {x["id"]: (*d["sender_map"][x["sender_provision"]], x["match"]) for x in d["matches"]
            if x["match"] in CREDIT and x["sender_provision"] in d["sender_map"]}


def lineage(D):
    """Model provision history from the lineage (and dropped) match files.

    inherited[(model, pid)] = (predecessor pid, level): carried over from the predecessor.
    restored[(model, pid)] = (older version, its pid, level): absent from the predecessor
        but matching a provision an older version had (dropped, then restored).
    first[(model, pid)] = date the provision first appeared in ANRF's model.
    """
    inherited, restored, first = {}, {}, {}
    for m in models(D):
        prov = load_provisions(m["id"]) or []
        pred = predecessor(D, m)
        res = {}
        if pred:
            path = OUT / "matches" / f"{pred['id']}__{m['id']}.json"
            if path.exists():
                res = {x["id"]: x for x in json.loads(path.read_text())["matches"]}
        back = dropped_matches(OUT / "matches" / f"{DROPPED}__{m['id']}.json")
        for p in prov:
            x = res.get(p["id"])
            if x and x["match"] in CREDIT:          # id may be empty if the LLM gave no list id
                inherited[(m["id"], p["id"])] = (x["sender_provision"], x["match"])
                first[(m["id"], p["id"])] = first.get((pred["id"], x["sender_provision"]), pred["date"])
            elif p["id"] in back:
                v, vp, level = back[p["id"]]
                restored[(m["id"], p["id"])] = (v, vp, level)
                first[(m["id"], p["id"])] = first.get((v, vp), D[v]["date"])
            else:
                first[(m["id"], p["id"])] = m["date"]
    return inherited, restored, first


def new_provisions(D, m_id, inherited, restored=None):
    prov = load_provisions(m_id) or []
    return {p["id"] for p in prov if (m_id, p["id"]) not in inherited and (m_id, p["id"]) not in (restored or {})}


def dropped_provisions(D, before):
    """[(version, provision)]: model provisions not carried forward (as equivalent or
    adapted) into the next version, in revisions dated before `before`."""
    out = []
    for s, r in lineage_pairs(D):
        path = OUT / "matches" / f"{s}__{r}.json"
        if D[r]["date"] >= before or not path.exists():
            continue
        used = {x["sender_provision"] for x in json.loads(path.read_text())["matches"] if x["match"] in CREDIT}
        out += [(s, p) for p in load_provisions(s) or [] if p["id"] not in used]
    return out


def run_dropped(D, r, model, only=None):
    """Receiver r against every model provision ANRF had dropped before r's date."""
    items = dropped_provisions(D, D[r]["date"])
    if not items:
        return
    s_prov = [{"id": f"P{k}", "provision": f"{p['provision']} (last in {D[v]['variant']} {D[v]['date'][:7]})",
               "quote": p["quote"]} for k, (v, p) in enumerate(items, 1)]
    smap = {f"P{k}": [v, p["id"]] for k, (v, p) in enumerate(items, 1)}
    run_match(D, DROPPED, r, model, only=only, stage="dropped", sender_prov=s_prov, sender_desc=DROPPED_DESC,
              sender_text="(No full text: the sender is the provision list above, with verbatim quotes.)",
              quote_text="\n".join(D[v]["text"] for v in {v for v, _ in items}), extra={"sender_map": smap})


def lineage_done(D):
    return all((OUT / "matches" / f"{s}__{r}.json").exists() for s, r in lineage_pairs(D))


# ---------------------------------------------------------------- combine + credit
def combine(D, out=OUT):
    """Tables, credit and edges; CSVs go to `out`."""
    out.mkdir(parents=True, exist_ok=True)
    prov_rows = []
    for f in sorted((OUT / "provisions").glob("*.json")):
        d = json.loads(f.read_text())
        for p in d["provisions"]:
            prov_rows.append({"doc": d["doc"], "doc_type": D[d["doc"]]["type"], **p,
                              "model": d["model"], "prompt_version": d["prompt_version"]})
    write_csv(out / "provisions.csv", prov_rows)
    files = [json.loads(f.read_text()) for f in sorted((OUT / "matches").glob("*.json"))]
    match_rows = [{"sender": d["sender"], "receiver": d["receiver"], "stage": d.get("stage", ""), **m,
                   "model": d["model"], "prompt_version": d["prompt_version"]}
                  for d in files for m in d["matches"]]
    write_csv(out / "matches.csv", match_rows)

    inherited, restored, first = lineage(D)
    matched = defaultdict(list)        # (receiver, pid) -> [(sender, sender pid, level)]
    for d in files:
        for m in d["matches"]:
            if m["match"] not in CREDIT:
                continue
            if d["sender"] == DROPPED:     # a dropped model provision: the version that last had it
                if m["sender_provision"] in d["sender_map"]:
                    v, vp = d["sender_map"][m["sender_provision"]]
                    matched[(d["receiver"], m["id"])].append((v, vp, m["match"]))
            else:
                matched[(d["receiver"], m["id"])].append((d["sender"], m["sender_provision"], m["match"]))

    credited = defaultdict(float)
    n_prov = {}
    for doc_id, d in D.items():
        prov = load_provisions(doc_id)
        if prov is None:
            continue
        n_prov[doc_id] = len(prov)
        for p in prov:
            key = (doc_id, p["id"])
            if d["type"] == "model" and key in inherited:
                credited[(predecessor(D, d)["id"], doc_id)] += CREDIT[inherited[key][1]]
                continue
            if d["type"] == "model" and key in restored:   # back from an older version
                v, _, level = restored[key]
                credited[(v, doc_id)] += CREDIT[level]
                continue
            cands = []
            for s, sp, level in matched.get(key, []):
                if D[s]["type"] == "state":
                    cands.append((D[s], CLOSENESS[level], level))
                elif d["type"] == "state":
                    cands.append((D[s], CLOSENESS[level], level))
                    f = first.get((s, sp), D[s]["date"])
                    origin = min((m for m in models(D) if m["date"] == f), key=lambda m: m["id"], default=None)
                    if origin and origin["id"] != s:  # sets ANRF's date; closeness 0 so it never takes the credit
                        cands.append((origin, 0, level))
            for s, share, level in pick_sources(cands, d):
                credited[(s, doc_id)] += share * CREDIT[level]

    scores = []
    pair_tally = defaultdict(lambda: {x: 0 for x in MATCH_LEVELS})
    for d in files:
        if d["sender"] == DROPPED:         # not a document pair; its credit is in `credited`
            continue
        for m in d["matches"]:
            pair_tally[(d["sender"], d["receiver"])][m["match"]] += 1
    for (s, r) in sorted(set(pair_tally) | set(credited)):
        t = pair_tally[(s, r)]
        c = credited.get((s, r), 0.0)
        scores.append({"sender": s, "receiver": r, "sender_type": D[s]["type"], "receiver_type": D[r]["type"],
                       "sender_date": D[s]["date"], "receiver_date": D[r]["date"], **t,
                       "credited_provisions": round(c, 3), "receiver_provisions": n_prov.get(r, 0),
                       "weight": round(c / n_prov[r], 5) if n_prov.get(r) else 0})
    write_csv(out / "scores_llm.csv", sorted(scores, key=lambda x: -x["weight"]))

    edges = []
    for r in D:
        cands = [x for x in scores if x["receiver"] == r and x["credited_provisions"] >= MIN_EDGE_PROVISIONS]
        edges += [{k: x[k] for k in ("sender", "receiver", "sender_type", "receiver_type", "sender_date",
                                     "receiver_date", "weight", "credited_provisions")}
                  for x in sorted(cands, key=lambda x: -x["weight"])[:TOP_K]]
    write_csv(out / "edges_llm.csv", edges)
    print(f"combined: {len(prov_rows)} provisions from {len(n_prov)} documents, {len(match_rows)} provision "
          f"matches in {len(files)} calls; {len(edges)} edges; written to {out}")


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- main
def main():
    global EFFORT
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "provisions", "lineage", "anrf", "dropped", "states", "model-new",
                                      "combine"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default=EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--docs", nargs="*", help="document ids (states or model_<variant>_<date>)")
    ap.add_argument("--versions", choices=["latest", "all"], default="latest")
    ap.add_argument("--pairs", nargs="*", help="SENDER:RECEIVER")
    ap.add_argument("--sample", type=int, help="random sample of N state pairs (seed 6850)")
    a = ap.parse_args()
    EFFORT = a.effort
    D = documents()
    OUT.mkdir(parents=True, exist_ok=True)

    if a.stage == "plan":
        words = {k: len(d["text"].split()) for k, d in D.items()}
        n_st, n_md = len(states(D)), len(models(D))
        print(f"provisions: {len(D)} calls ({n_st} states, {n_md} model versions), {sum(words.values()):,} words")
        for name, pairs in (("lineage", lineage_pairs(D)), ("anrf (latest)", anrf_pairs(D)),
                            ("anrf (all)", anrf_pairs(D, "all")), ("states", state_pairs(D))):
            w = sum(words[s] for s, _ in pairs)
            print(f"{name}: {len(pairs)} calls, ~{w:,} words of sender text (~{int(w * 1.4):,} tokens)")
        if lineage_done(D):
            inherited, restored, _ = lineage(D)
            n_drop = sum(bool(dropped_provisions(D, st["date"])) for st in states(D))
            m_drop = sum(bool(new_provisions(D, m["id"], inherited) and dropped_provisions(D, m["date"]))
                         for m in models(D))
            print(f"dropped: {n_drop + m_drop} calls ({n_drop} states, {m_drop} model versions with new provisions)")
            n_new = sum(1 for m in models(D) if new_provisions(D, m["id"], inherited, restored)
                        for st in states(D) if st["date"] < m["date"])
            print(f"model-new: {n_new} calls (model versions with new provisions, vs earlier states; "
                  f"fewer once `dropped` finds restored provisions)")
        else:
            ub = sum(1 for m in models(D) for st in states(D) if st["date"] < m["date"])
            print(f"dropped: up to {len(states(D)) + len(models(D))} calls; model-new: at most {ub} (run lineage first)")
        return
    if a.stage == "combine":
        combine(D)
        return
    try:
        if a.stage == "provisions":
            run_provisions(D, a.docs or [d["id"] for d in states(D) + models(D)], a.model)
        elif a.stage == "lineage":
            for s, r in lineage_pairs(D):
                run_match(D, s, r, a.model, stage="lineage")
        elif a.stage == "anrf":
            for s, r in anrf_pairs(D, a.versions):
                if not a.docs or r in a.docs:
                    run_match(D, s, r, a.model, stage="anrf")
        elif a.stage == "states":
            pairs = state_pairs(D)
            if a.pairs:
                want = {tuple(p.split(":")) for p in a.pairs}
                pairs = [p for p in pairs if p in want]
            elif a.sample:
                pairs = random.Random(6850).sample(pairs, a.sample)
            for s, r in pairs:
                run_match(D, s, r, a.model, stage="states")
        elif a.stage == "dropped":
            if not lineage_done(D):
                print("run the lineage stage first (dropped provisions are defined by it)")
                return
            inherited, _, _ = lineage(D)
            for st in states(D):
                if not a.docs or st["id"] in a.docs:
                    run_dropped(D, st["id"], a.model)
            for m in models(D):                    # new model provisions: restored from an older version?
                new = new_provisions(D, m["id"], inherited)
                if new and (not a.docs or m["id"] in a.docs):
                    run_dropped(D, m["id"], a.model, only=new)
        elif a.stage == "model-new":
            if not lineage_done(D):
                print("run the lineage stage first (new provisions are defined by it)")
                return
            inherited, restored, _ = lineage(D)
            missing = [m["id"] for m in models(D) if new_provisions(D, m["id"], inherited)
                       and dropped_provisions(D, m["date"])
                       and not (OUT / "matches" / f"{DROPPED}__{m['id']}.json").exists()]
            if missing:
                print(f"run the dropped stage first (restored provisions are not new): {missing}")
                return
            for m in models(D):
                new = new_provisions(D, m["id"], inherited, restored)
                for st in states(D):
                    if st["date"] < m["date"] and new:
                        run_match(D, st["id"], m["id"], a.model, only=new, stage="model-new")
    except UsageLimit as e:
        print(f"\nStopped at a usage limit; finished calls are saved. Re-run the same command later to resume.\n{e}")
    combine(D)


if __name__ == "__main__":
    main()
