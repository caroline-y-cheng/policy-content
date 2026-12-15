"""Extract and clean the text of each ANRF model ordinance version.

Inputs
  data/models/model_sources.csv   one row per (variant, revision): dates, URLs and the
                                  raw capture to read (scrape_models.py)
  data/models/raw/<file>          the captures themselves

Cleaning: PDF text via pypdf, HTML with tags stripped; letterhead and page furniture
lines (DROP) are removed, and the text starts at the "Model Ordinance Eliminating /
Prohibiting ..." heading. No downloads.

Outputs
  data/models/text/modelordinance_<variant>_<date>.txt
  data/models/model_ordinances.csv   model_sources.csv + model_text

Paths are relative to content/ (raw_file too).

Usage: python content/data_collection/build_model_texts.py   (from any directory)
"""

import csv
import html
import io
import re
from pathlib import Path

import pypdf

ROOT = Path(__file__).resolve().parents[1]   # content/; data paths are relative to it
MODELS = ROOT / "data" / "models"
RAW = MODELS / "raw"
TEXT = MODELS / "text"
SOURCES = MODELS / "model_sources.csv"

# Letterhead and page furniture, not part of the ordinance.
DROP = re.compile(
    r"^(\d{4} )?\[MO-04\]$|^\(MO-04\)$|^\d{1,2}$|^Page \d+ of \d+$|"
    r"San Pablo Avenue|P\.O\. Box 2941|510[.\s-]?841|www\.no-smoke\.org|nonsmokersrights\.org$|"
    r"Defending your right to breathe|ANR is a 501|Tax ID"
)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def page_text(body):
    """Raw text of a saved capture (PDF or HTML bytes)."""
    if body[:4] == b"%PDF":
        return "\n".join((p.extract_text() or "") for p in pypdf.PdfReader(io.BytesIO(body)).pages)
    h = body.decode("latin-1")
    h = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", h)
    h = re.sub(r"(?i)<br\s*/?>|</p>|</h\d>|</li>|</tr>", "\n", h)
    return html.unescape(re.sub(r"<[^>]+>", " ", h))


def clean(text):
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not DROP.search(ln)]
    body = "\n".join(lines)
    # Start at the ordinance heading.
    m = re.search(r"Model Ordinance (Eliminating|Prohibiting)", body, re.I)
    return body[m.start():] if m else body


def main():
    rows = list(csv.DictReader(open(SOURCES, encoding="utf-8")))
    TEXT.mkdir(parents=True, exist_ok=True)
    for old in TEXT.glob("*.txt"):
        old.unlink()
    for r in rows:
        r["model_text"] = clean(page_text((ROOT / r["raw_file"]).read_bytes()))
        (TEXT / f"modelordinance_{r['variant']}_{r['date']}.txt").write_text(r["model_text"], encoding="utf-8")

    cols = ["variant", "date", "model_text", "title", "date_source", "captured_at", "source_url", "wayback_url", "raw_file"]
    with open(MODELS / "model_ordinances.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({c: r[c] for c in cols} for r in rows)

    for r in rows:
        print(f"{r['date']}  {r['variant']:18s} {len(r['model_text'].split()):5d} words  {r['date_source']}")


if __name__ == "__main__":
    main()
