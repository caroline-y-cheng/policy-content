"""Find and download every revision of ANRF's model smokefree ordinance from the
Wayback Machine, and list them in data/models/model_sources.csv.

Variants (PAGES below)
  MO-04  "Model Ordinance Prohibiting Smoking in All Workplaces and Public Places
         (100% Smokefree)": no-smoke.org/pdf/modelordinance.pdf (2005-2015), then PDFs
         under nonsmokersrights.org/sites/default/files/<yyyy-mm>/ (2017-). A new
         revision is posted at a new URL: add it to PAGES["MO-04"].
  100ord, 100ordcomp, 100ordmunicipal, 100ordnorestsbars: ANRF's pre-2005 HTML pages
         and PDFs on no-smoke.org (general model back to April 1996, plus comprehensive,
         municipal-only and no-restaurants/bars variants from 2002-2004).

For each page, every distinct Wayback capture (CDX listing, status 200, deduplicated
by digest) is downloaded once to data/models/raw/<page>_<timestamp>.<ext> (nsr_<yyyy-mm>_
<timestamp>.pdf for nonsmokersrights.org) and dated by its printed revision:
  MO-04    footer code before "[MO-04]" ("1405 [MO-04]" = May 2014), or "Revised <Month> <Year>"
  pre-2005 "Revised April 29, 1996" / "Updated June 2000"; else the first capture month
Per (variant, revision) the earliest capture among the full texts (>= 300 words and
>= 80% of the longest) is kept; later captures of a revision differ only in layout,
letterhead, footnote numbering or a sentence in the findings. Raw files not kept are
deleted (skipped if any capture listing failed).

Output
  data/models/raw/<file>            the kept captures
  data/models/model_sources.csv     variant, date, title, date_source, captured_at,
                                    source_url, wayback_url, raw_file
Next: build_model_texts.py extracts the text.

Usage: python content/data_collection/scrape_models.py   (from any directory)
"""

import csv
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_model_texts import RAW, SOURCES, clean, page_text, rel  # noqa: E402

PAGES = {
    "MO-04": [
        "no-smoke.org/pdf/modelordinance.pdf",
        "nonsmokersrights.org/sites/default/files/2018-06/modelordinance.pdf",
        "nonsmokersrights.org/sites/default/files/2019-09/modelordinance.pdf",
        "nonsmokersrights.org/sites/default/files/2022-11/modelordinance.pdf",
        "nonsmokersrights.org/sites/default/files/2026-09/MO-04%20-%20CIA%20WRB%20%28MO-04%29%202026-09-14_0.pdf",
    ],
    "100ord": ["www.no-smoke.org/100ord.html", "no-smoke.org/images/100ord.pdf"],
    "100ordcomp": ["no-smoke.org/100ordcomptext.html", "www.no-smoke.org/100ordcomp.html",
                   "www.no-smoke.org/images/100ordcomp.pdf"],
    "100ordmunicipal": ["www.no-smoke.org/100ordmunicipal.html", "no-smoke.org/images/100ordmunicipal.pdf"],
    "100ordnorestsbars": ["www.no-smoke.org/100ordnorestsbars.html", "no-smoke.org/images/100ordnorestsbars.pdf"],
}
VARIANT_TITLES = {
    "MO-04": "Model Ordinance Prohibiting/Eliminating Smoking in All Workplaces and Public Places (100% Smokefree)",
    "100ord": "Model Ordinance Eliminating Smoking in Workplaces and Public Places (100% Smokefree); from 2003 'except freestanding bars'",
    "100ordcomp": "Comprehensive model (all workplaces and public places, including bars)",
    "100ordmunicipal": "Model ordinance for municipal workplaces only",
    "100ordnorestsbars": "Model ordinance for workplaces and public places excluding restaurants and bars",
}
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], 1)}
REV_EARLY = re.compile(r"(?:Revised|Updated)\s*:?\s*(" + "|".join(MONTHS) + r")\.?\s*(\d{1,2},?)?,?\s*((?:19|20)\d\d)")


def curl(url, tries=4, min_len=500):
    for k in range(tries):
        body = subprocess.run(["curl", "-sL", "-m", "150", url], capture_output=True).stdout
        time.sleep(3)
        if len(body) >= min_len and b"Temporarily Offline" not in body:
            return body
        time.sleep(20 * (k + 1))
    return b""


def listing(page):
    """[(timestamp, original URL)] for each distinct 200 capture of a page."""
    body = curl(f"https://web.archive.org/cdx/search/cdx?url={page}&fl=timestamp,original,digest"
                f"&filter=statuscode:200", min_len=20)
    out, seen = [], set()
    for line in body.decode().splitlines():
        ts, original, digest = line.split()
        if digest not in seen:
            seen.add(digest)
            out.append((ts, original))
    return out


def local_file(page, ts):
    m = re.search(r"nonsmokersrights\.org/sites/default/files/(\d{4}-\d{2})/", page)
    if m:
        return RAW / f"nsr_{m.group(1)}_{ts}.pdf"
    return RAW / f"{page.split('/')[-1].split('.')[0]}_{ts}.{'pdf' if page.endswith('.pdf') else 'html'}"


def revision(variant, text, ts):
    """(YYYY-MM, how it was found); None if an MO-04 capture carries no date."""
    flat = " ".join(text.split())
    if variant == "MO-04":
        m = re.search(r"\b(\d{2})(\d{2}) \[MO-04\]", flat)
        if m:
            return f"20{m.group(1)}-{m.group(2)}", f"footer code {m.group(0)}"
        m = re.search(r"Revised (" + "|".join(MONTHS) + r") (\d{4})", flat)
        if m:
            return f"{m.group(2)}-{MONTHS[m.group(1)]:02d}", f"printed '{m.group(0)}'"
        return None
    m = REV_EARLY.search(flat)
    if m:
        return f"{m.group(3)}-{MONTHS[m.group(1)]:02d}", f"printed '{m.group(0)}'"
    return f"{ts[:4]}-{ts[4:6]}", "first capture (no revision line)"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    complete = True
    cands = {}
    for variant, pages in PAGES.items():
        for page in pages:
            caps = listing(page)
            if not caps:
                print(f"  no capture listing for {page}")
                complete = False
            for ts, original in caps:
                path = local_file(page, ts)
                if not path.exists():
                    body = curl(f"https://web.archive.org/web/{ts}id_/{original}")
                    if not body:
                        print(f"  could not fetch {page} {ts}")
                        continue
                    path.write_bytes(body)
                body = path.read_bytes()
                if page.endswith(".pdf") and body[:4] != b"%PDF":
                    continue  # redirect page saved by the Wayback Machine
                raw = page_text(body)
                words = len(clean(raw).split())
                rev = revision(variant, raw, ts)
                if words < 300 or not rev:
                    continue  # error / stub page, or undated
                cands.setdefault((variant, rev[0]), []).append({
                    "variant": variant, "date": rev[0], "title": VARIANT_TITLES[variant], "date_source": rev[1],
                    "captured_at": datetime.strptime(ts, "%Y%m%d%H%M%S").date().isoformat(),
                    "source_url": original, "wayback_url": f"https://web.archive.org/web/{ts}/{original}",
                    "raw_file": rel(path), "words": words})

    rows = []
    for group in cands.values():
        longest = max(r["words"] for r in group)
        full = [r for r in group if r["words"] >= 0.8 * longest]
        rows.append(min(full, key=lambda r: r["captured_at"]))
    rows.sort(key=lambda r: (r["date"], r["variant"]))

    cols = ["variant", "date", "title", "date_source", "captured_at", "source_url", "wayback_url", "raw_file"]
    with open(SOURCES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({c: r[c] for c in cols} for r in rows)
    for r in rows:
        print(f"{r['date']}  {r['variant']:18s} {r['words']:5d} words  {r['date_source']}  (captured {r['captured_at']})")

    if complete:  # keep only the captures whose text is used
        used = {r["raw_file"] for r in rows}
        for p in RAW.iterdir():
            if p.is_file() and p.suffix in (".pdf", ".html") and rel(p) not in used:
                p.unlink()
    else:
        print("some capture listings failed: raw/ not pruned")


if __name__ == "__main__":
    main()
