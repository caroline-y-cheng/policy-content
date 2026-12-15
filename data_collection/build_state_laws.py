"""Collapse the CDC STATE System Smokefree Indoor Air export to one row per law change.

The export (data/states/CDC_STATE_System_Tobacco_Legislation_-_Smokefree_Indoor_Air_*.csv)
is a quarterly panel: every state x quarter (1995 Q1 on) x setting x provision. This keeps
the summary restriction provision for the three ANRF domains:

  workplace   Private Worksites  'Type of Restriction in Private Worksite'
  restaurant  Restaurants        'Type of Restriction in Restaurant (Summary)'
  bar         Bars               'Type of Restriction in Bar (Summary)'

and collapses consecutive quarters with the same (value, citation, enacted, effective)
into one spell. Values: Banned, Designated Areas, Separate Ventilated Areas, None,
No Provision. The first spell valued 'Banned' is the state's 100% smokefree law for that
domain; its citation is the section whose enacted text to collect.

Outputs
  data/states/state_law_changes.csv  every spell
  data/states/state_laws.csv         one row per state x domain: first 'Banned' spell,
                                      with ANRF's date for comparison (data/anrf/jurisdictions.csv,
                                      left blank when that file is absent)
  data/states/state_acts.csv         one row per act that first banned smoking in private
                                      worksites (states + DC, no territories): the texts to collect

Usage: python content/data_collection/build_state_laws.py   (from any directory)
"""

import csv
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # content/; data paths are relative to it
STATES = ROOT / "data" / "states"
ANRF = ROOT / "data" / "anrf" / "jurisdictions.csv"
SRC = sorted(STATES.glob("CDC_STATE_System_Tobacco_Legislation_-_Smokefree_Indoor_Air_*.csv"))[-1]
DOMAINS = {
    ("Private Worksites", "Type of Restriction in Private Worksite"): "workplace",
    ("Restaurants", "Type of Restriction in Restaurant (Summary)"): "restaurant",
    ("Bars", "Type of Restriction in Bar (Summary)"): "bar",
}


def iso(mdy):
    return datetime.strptime(mdy, "%m/%d/%Y").date().isoformat() if mdy else ""


def main():
    panel = {}
    names = {}
    with open(SRC, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            dom = DOMAINS.get((r["MeasureDesc"], r["ProvisionDesc"]))
            if not dom:
                continue
            names[r["LocationAbbr"]] = r["LocationDesc"]
            q = (int(r["Year"]), int(r["Quarter"]))
            panel.setdefault((r["LocationAbbr"], dom), {})[q] = (
                r["ProvisionValue"], r["Citation"].strip(), iso(r["Enacted_Date"]), iso(r["Effective_Date"]))

    spells = []
    for (st, dom), byq in sorted(panel.items()):
        prev = None
        for q in sorted(byq):
            if byq[q] != prev:
                value, cit, enacted, effective = byq[q]
                spells.append({"state": st, "state_name": names[st], "domain": dom, "value": value,
                               "enacted_date": enacted, "effective_date": effective, "citation": cit,
                               "first_quarter": f"{q[0]}Q{q[1]}", "last_quarter": f"{q[0]}Q{q[1]}"})
                prev = byq[q]
            else:
                spells[-1]["last_quarter"] = f"{q[0]}Q{q[1]}"

    with open(STATES / "state_law_changes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(spells[0]))
        w.writeheader()
        w.writerows(spells)

    # ANRF dates for state and DC rows, keyed by state abbreviation.
    anrf = {}
    if ANRF.exists():
        anrf = {r["state"]: r for r in csv.DictReader(open(ANRF, encoding="utf-8"))
                if r["level"] in ("state", "district")}
    else:
        print(f"note: {ANRF} not found; anrf_date left blank")

    out = []
    for st in sorted(names):
        for dom in ("workplace", "restaurant", "bar"):
            first = next((s for s in spells if s["state"] == st and s["domain"] == dom and s["value"] == "Banned"), None)
            a = anrf.get(st)
            out.append({
                "state": st, "state_name": names[st], "domain": dom,
                "cdc_banned": int(bool(first)),
                "cdc_enacted_date": first["enacted_date"] if first else "",
                "cdc_effective_date": first["effective_date"] if first else "",
                "citation": first["citation"] if first else "",
                "anrf_date": a[f"{dom}_date"] if a else "",
                "in_anrf": int(bool(a)),
            })
    with open(STATES / "state_laws.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    # One row per enacting act: the first 'Banned' laws grouped by (state, enacted date),
    # territories excluded. Text-collection columns are filled in later.
    territories = {"AS", "GU", "MH", "MP", "PR", "PW", "VI", "FM"}
    initiatives = {("WA", "2005-11-08"), ("AZ", "2006-11-07"), ("NV", "2006-11-07"),
                   ("OH", "2006-11-07"), ("SD", "2010-11-02"), ("ND", "2012-11-05")}
    acts = {}
    for r in sorted(out, key=lambda r: (r["cdc_enacted_date"], r["state"])):
        if not r["cdc_banned"] or r["state"] in territories:
            continue
        k = (r["state"], r["cdc_enacted_date"])
        a = acts.setdefault(k, {"state": r["state"], "state_name": r["state_name"],
                                "enacted_date": r["cdc_enacted_date"], "effective_date": r["cdc_effective_date"],
                                "domains": [], "citations": [],
                                "ballot_measure": int(k in initiatives),
                                "enacting_act": "", "source_url": "", "text_file": "", "version_note": ""})
        a["domains"].append(r["domain"])
        if r["citation"] not in a["citations"]:
            a["citations"].append(r["citation"])
    # Workplace only: keep the acts that first banned smoking in private worksites
    # ('domains' still lists any other domain the same act covered).
    acts = {k: a for k, a in acts.items() if "workplace" in a["domains"]}
    for a in acts.values():
        a["domains"] = ";".join(a["domains"])
        a["citations"] = " | ".join(a["citations"])
    with open(STATES / "state_acts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(acts.values()))))
        w.writeheader()
        w.writerows(acts.values())

    print(f"source: {SRC}")
    print(f"{len(acts)} acts in {len({a['state'] for a in acts.values()})} states/DC -> {STATES / 'state_acts.csv'}")
    print(f"{len(spells)} spells for {len(names)} locations")
    for dom in ("workplace", "restaurant", "bar"):
        rows = [r for r in out if r["domain"] == dom]
        both = [r for r in rows if r["cdc_banned"] and r["anrf_date"][:1].isdigit()]
        same = sum(r["cdc_effective_date"] == r["anrf_date"] for r in both)
        cdc_only = [r["state"] for r in rows if r["cdc_banned"] and not r["anrf_date"][:1].isdigit()]
        anrf_only = [r["state"] for r in rows if not r["cdc_banned"] and r["anrf_date"][:1].isdigit()]
        print(f"{dom}: CDC banned {sum(r['cdc_banned'] for r in rows)}, ANRF dated "
              f"{sum(r['anrf_date'][:1].isdigit() for r in rows)}, both {len(both)} "
              f"(same effective date {same}); CDC only {cdc_only}; ANRF only {anrf_only}")


if __name__ == "__main__":
    main()
