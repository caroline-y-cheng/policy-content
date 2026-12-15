"""Reference sample for Linder et al. (2020) boilerplate adjustment.

Reads Linder/Burgess's published alignments (Harvard Dataverse
doi:10.7910/DVN/CZ25GF, file alignments.csv.gz_00, CC0) from
data/reference/alignments.csv.gz_00 if present, else streams it, and draws a uniform random sample of 1,000 alignments (reservoir sampling,
seed 6850). Alignments mentioning tobacco/smoking are excluded first, so
smoke-free policy language is not treated as generic.

Adjusted score (Linder et al.): raw * (1 - mean cosine similarity between the
alignment's stemmed matched-word bag and the bags of these 1,000 alignments).

Output: data/reference/linder_reference_alignments.csv
"""
import csv
import gzip
import random
import re
import sys
import urllib.request
from pathlib import Path

URL = "https://dataverse.harvard.edu/api/access/datafile/3154369"  # alignments.csv.gz_00
ROOT = Path(__file__).resolve().parents[1]   # policy-content/
LOCAL = ROOT / "data" / "reference" / "alignments.csv.gz_00"   # kept copy of the Dataverse file
OUT = ROOT / "data" / "reference" / "linder_reference_alignments.csv"
N, SEED = 1000, 6850
TOBACCO = re.compile(r"smok|tobacco|nicotine|cigar|vap(?:or|ing|e)\b|e-cig", re.I)

csv.field_size_limit(sys.maxsize)


def main():
    rng = random.Random(SEED)
    sample, seen, dropped = [], 0, 0
    local = Path(sys.argv[1]) if len(sys.argv) > 1 else LOCAL
    if local.exists():      # local copy, e.g. curl -L -C - --retry 20 -o data/reference/alignments.csv.gz_00 URL
        src = open(local, "rb")
    else:                   # stream (cannot resume if the connection drops)
        req = urllib.request.Request(URL, headers={"User-Agent": "research-script"})
        src = urllib.request.urlopen(req, timeout=120)
    with src as resp:
        text = gzip.GzipFile(fileobj=resp)
        lines = (b.decode("utf-8", "replace") for b in text)
        reader = csv.DictReader(lines)
        try:
            for row in reader:
                if TOBACCO.search(row["left_alignment_text"]) or TOBACCO.search(row["right_alignment_text"]):
                    dropped += 1
                    continue
                seen += 1
                if len(sample) < N:
                    sample.append(row)
                else:
                    j = rng.randrange(seen)
                    if j < N:
                        sample[j] = row
                if seen % 1_000_000 == 0:
                    print(f"{seen:,} rows kept, {dropped:,} tobacco dropped", file=sys.stderr, flush=True)
        except (EOFError, gzip.BadGzipFile, csv.Error) as e:
            # _00 is the first chunk of a split gzip; it ends mid-stream.
            print(f"stream ended: {type(e).__name__}", file=sys.stderr)

    cols = ["left_id", "right_id", "score", "left_alignment_text", "right_alignment_text"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sample)
    print(f"{seen:,} eligible alignments, {dropped:,} tobacco excluded; wrote {len(sample)} to {OUT}")


if __name__ == "__main__":
    main()
