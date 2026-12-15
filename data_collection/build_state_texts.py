"""Download and clean the enacted text of each state's first 100% smokefree workplace law.

Inputs
  data/states/state_acts.csv     one row per act (build_state_laws.py)
  data/states/state_sources.csv  hand-curated: official source for each act and
                                         how to clean it

For every act the text is the law as enacted: the enrolled bill / session law / ballot
measure with deleted language removed, so an amended section reads as it stood after
enactment ("option 1": the whole section as amended). Cleaning:
  * HTML: drop <s>, <strike>, <del>, line-through spans, Minnesota's
    "deleted text begin ... end" blocks and "new text begin/end" markers.
  * PDF: extract with pdfplumber, dropping characters crossed by a strike line
    (a horizontal rule through the middle of the glyph; underlines are kept).
  * brackets_deleted=1: drop [bracketed] text (states that mark deletions that way).
  * margin_numbers=1: drop bill line numbers printed in the page margins.
  * trim_start / trim_end (regexes): keep only the act text (drops page chrome,
    ballot-pamphlet arguments, unrelated sections of an omnibus act). With several
    fetch URLs (one page per statute section) each page is trimmed separately.
  * drop_lines (regex): drop matching lines (running page headers).
  * strip (regex): delete matches inside lines (line numbers at line starts, headers
    printed mid-sentence).
  * columns=2: two-column PDF pages are read left column, then right column (split at
    the emptiest vertical strip in the middle of the page).
  Sources that are statute compilations rather than the act (NY, WI, ME, SD) are the
  codified sections as they read right after the act took effect.

Outputs
  data/states/raw/<ST>[_n].(pdf|html)
  data/states/text/<ST>.txt
  data/states/state_texts.csv    state_acts.csv + source and text columns

Paths are relative to content/; text_file and raw_files in state_texts.csv are too.

Usage: python content/data_collection/build_state_texts.py [ST ...]   (from any directory)
"""

import csv
import html
import io
import logging
import re
import subprocess
import sys
from pathlib import Path

import pdfplumber

logging.getLogger("pdfminer").setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parents[1]   # content/; data paths are relative to it
STATES = ROOT / "data" / "states"
RAW, TEXT = STATES / "raw", STATES / "text"
UA = "academic-research-text-collection"


def fetch(url, stem):
    """Return (path, bytes), downloading once to RAW/<stem>.pdf or .html."""
    for ext in ("pdf", "html"):
        path = RAW / f"{stem}.{ext}"
        if path.exists():
            return path, path.read_bytes()
    p = subprocess.run(["curl", "-sL", "-m", "120", "-A", UA, "-w", "\n%{http_code}", url], capture_output=True)
    body, code = p.stdout.rsplit(b"\n", 1)
    if code.strip() != b"200" or len(body) < 2000:
        raise RuntimeError(f"HTTP {code.decode().strip()} ({len(body)} bytes) for {url}")
    path = RAW / f"{stem}.{'pdf' if body[:4] == b'%PDF' else 'html'}"
    path.write_bytes(body)
    return path, body


def html_text(raw):
    h = raw.decode("utf-8", "replace")
    h = re.sub(r"(?is)<(script|style|s|strike|del)\b[^>]*>.*?</\1>", " ", h)
    h = re.sub(r"(?is)<(span|font)[^>]*(line-through|class=\"?delete)[^>]*>.*?</\1>", " ", h)
    h = re.sub(r"(?is)deleted text begin.*?deleted text end", " ", h)
    h = re.sub(r"(?i)new text (begin|end)", " ", h)
    h = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</h\d>|</tr>", "\n", h)
    return html.unescape(re.sub(r"<[^>]+>", " ", h))


def struck(char, rules):
    mid, height = (char["top"] + char["bottom"]) / 2, char["bottom"] - char["top"]
    for r in rules:
        if r["x0"] - 0.5 <= char["x0"] and char["x1"] <= r["x1"] + 0.5 and abs(r["top"] - mid) < height * 0.25:
            return True
    return False


def gutter(page):
    """x of the emptiest vertical strip in the middle of a two-column page."""
    w = page.width
    xs = range(int(w * 0.35), int(w * 0.65))
    words = page.extract_words(x_tolerance=1.5)
    return min(xs, key=lambda x: sum(wd["x0"] <= x <= wd["x1"] for wd in words))


def pdf_text(raw, margin_numbers, columns=1):
    pages = []
    with pdfplumber.open(io.BytesIO(raw)) as pdf:
        for page in pdf.pages:
            rules = [o for o in page.lines + page.rects
                     if abs(o["bottom"] - o["top"]) < 1.5 and o["x1"] - o["x0"] > 3]
            w = page.width

            def keep(obj):
                if obj.get("object_type") != "char":
                    return True
                if rules and struck(obj, rules):
                    return False
                if margin_numbers and obj["text"].isdigit() and (obj["x1"] < w * 0.13 or obj["x0"] > w * 0.90):
                    return False
                return True

            if columns == 2:  # read the left column, then the right one
                g = gutter(page)
                parts = [page.crop((0, 0, g, page.height)), page.crop((g, 0, w, page.height))]
            else:
                parts = [page]
            # x_tolerance 1.5: the default (3) merges words in PDFs without explicit spaces.
            pages += [p.filter(keep).extract_text(x_tolerance=1.5) or "" for p in parts]
    return "\n".join(pages)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def flex(pat):
    """A space in a trim pattern matches any whitespace."""
    return pat.replace(" ", r"\s+")


def trim(text, src):
    if src["trim_start"]:
        m = re.search(flex(src["trim_start"]), text)
        if not m:
            raise RuntimeError(f"trim_start not found: {src['trim_start']}")
        text = text[m.start():]
    if src["trim_end"]:
        m = re.search(flex(src["trim_end"]), text[200:])
        if not m:
            raise RuntimeError(f"trim_end not found: {src['trim_end']}")
        text = text[:200 + m.start()]
    return text


def clean(text, src):
    if src["brackets_deleted"] == "1":
        for _ in range(3):  # nested / double brackets
            text = re.sub(r"\[[^\[\]]*\]", " ", text)
    if src.get("drop_lines"):
        text = "\n".join(ln for ln in text.splitlines() if not re.search(src["drop_lines"], ln.strip()))
    text = text.replace("­", "").replace("�", "'")
    text = re.sub(r"(\w)-[ \t]*\n[ \t]*(\w)", r"\1\2", text)  # rejoin hyphenated line breaks
    lines = [" ".join(ln.split()) for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln) + "\n"


def main():
    only = set(sys.argv[1:])
    RAW.mkdir(parents=True, exist_ok=True)
    TEXT.mkdir(parents=True, exist_ok=True)
    acts = {r["state"]: r for r in csv.DictReader(open(STATES / "state_acts.csv", encoding="utf-8"))}
    sources = {r["state"]: r for r in csv.DictReader(open(STATES / "state_sources.csv", encoding="utf-8"))}
    missing = set(acts) - set(sources)
    if missing:
        print(f"no source yet for: {sorted(missing)}")

    rows = []
    for st, act in acts.items():
        src = sources.get(st)
        row = {**act, "enacting_act": "", "source_type": "", "source_url": "", "raw_files": "",
               "text_file": "", "words": "", "version_note": ""}
        if src:
            row.update(enacting_act=src["enacting_act"], source_type=src["source_type"],
                       source_url=src["url"], version_note=src["version_note"])
            if not only or st in only:
                urls = (src["fetch_url"] or src["url"]).split()
                parts, files = [], []
                try:
                    for i, u in enumerate(urls):
                        stem = st if len(urls) == 1 else f"{st}_{i + 1}"
                        path, raw = fetch(u, stem)
                        files.append(rel(path))
                        if path.suffix == ".pdf":
                            part = pdf_text(raw, src["margin_numbers"] == "1", int(src.get("columns") or 1))
                        else:
                            part = html_text(raw)
                            if src["margin_numbers"] == "1":  # bill line numbers at line starts
                                part = re.sub(r"(?m)^[ \t]*\d{1,2}[ \t]+", "", part)
                        if src.get("strip"):  # e.g. line numbers at line starts, running headers
                            part = re.sub(src["strip"], "", part)
                        # several pages (e.g. one per statute section): trim each page
                        parts.append(trim(part, src) if len(urls) > 1 else part)
                    text = "\n".join(parts)
                    if len(urls) == 1:
                        text = trim(text, src)
                    text = clean(text, src)
                    (TEXT / f"{st}.txt").write_text(text, encoding="utf-8")
                    print(f"{st}: {len(text.split()):6d} words  {src['enacting_act']}")
                except Exception as e:  # noqa: BLE001
                    print(f"{st}: FAILED {e}")
                row["raw_files"] = " ".join(files)
            tf = TEXT / f"{st}.txt"
            if tf.exists():
                row["text_file"] = rel(tf)
                row["words"] = len(tf.read_text(encoding="utf-8").split())
                if not row["raw_files"]:
                    row["raw_files"] = " ".join(rel(p) for p in sorted(RAW.glob(f"{st}.*")) + sorted(RAW.glob(f"{st}_*.*")))
        rows.append(row)

    with open(STATES / "state_texts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
