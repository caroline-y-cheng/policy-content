"""Build data/features/features.csv: a state x year panel of legislature features.

One row per state (50 states + DC) and year in YEARS (1993-2022, the Shor-McCarty span;
the state laws were enacted 2002-2021). Join a law on (state, year of enacted_date).

Columns:
  state, year
  squire_index, squire_year  Squire legislative professionalism score from the most
                     recent index year at or before `year` (index years 1979, 1986,
                     1996, 2003, 2009, 2015, 2021). Blank for DC.
  sm_house_median, sm_senate_median, sm_house_year, sm_senate_year
                     legislature ideology: Shor-McCarty whole-chamber median (NPAT
                     common space; higher = more conservative) from the most recent
                     year at or before `year` with a score for that chamber (the data
                     are ragged: some state-years are missing; the _year columns say
                     which year was used). Blank for DC and before a state's first
                     scored year; Nebraska (unicameral) has only the senate columns.

Reference files (data/features/):
  squire_index_1979_2021.xlsx
      Squire (2023), SPPQ replication data, doi:10.15139/S3/2VORBN
  shor_mccarty_1993_2022_jan2025.tab   (codebook: shor_mccarty_codebook_jan2025.pdf)
      Shor & McCarty, State Legislative Aggregate Ideology Data, January 2025
      release, https://dataverse.harvard.edu/dataverse/bshor

Usage: python content/data_collection/build_features.py   (from any directory)
"""

import csv
import re
from collections import defaultdict
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]   # content/; data paths are relative to it
REF = ROOT / "data" / "features"
YEARS = range(1993, 2023)


def squire_scores():
    """state -> {index year: score}."""
    ws = openpyxl.load_workbook(REF / "squire_index_1979_2021.xlsx", data_only=True)["Sheet1"]
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    years = {int(h.split()[1]): i for i, h in enumerate(header)
             if h and re.fullmatch(r"Prof \d{4}", str(h).strip())}
    scores = {}
    for r in rows:
        if r[0] and re.fullmatch(r"[A-Z]{2}", str(r[0]).strip()):
            scores[r[0].strip()] = {y: r[i] for y, i in years.items() if r[i] is not None}
    return scores


def shor_mccarty():
    """state -> {'house'|'senate': {year: chamber median}}, non-missing years only."""
    out = defaultdict(lambda: {"house": {}, "senate": {}})
    with open(REF / "shor_mccarty_1993_2022_jan2025.tab", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            year = int(float(r["year"]))
            for chamber, col in (("house", "hou_chamber"), ("senate", "sen_chamber")):
                if r[col] not in ("", "NA"):
                    out[r["st"]][chamber][year] = float(r[col])
    return out


def latest(scores, year):
    """(year, score) for the most recent year <= `year`, or None."""
    avail = [y for y in scores if y <= year]
    return (max(avail), scores[max(avail)]) if avail else None


def main():
    squire = squire_scores()
    sm = shor_mccarty()
    states = sorted(set(squire) | set(sm) | {"DC"})

    out = []
    for state in states:
        for year in YEARS:
            row = {"state": state, "year": year, "squire_index": "", "squire_year": "",
                   "sm_house_median": "", "sm_senate_median": "", "sm_house_year": "", "sm_senate_year": ""}
            hit = latest(squire.get(state, {}), year)
            if hit:
                row["squire_year"], row["squire_index"] = hit[0], round(hit[1], 3)
            for chamber, scores in sm.get(state, {}).items():
                hit = latest(scores, year)
                if hit:
                    row[f"sm_{chamber}_year"], row[f"sm_{chamber}_median"] = hit
            out.append(row)

    with open(REF / "features.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    print(f"{len(out)} rows ({len(states)} states x {len(YEARS)} years) -> {REF / 'features.csv'}")
    for col in ("squire_index", "sm_house_median", "sm_senate_median"):
        print(f"  {col}: {sum(r[col] != '' for r in out)} filled")


if __name__ == "__main__":
    main()
