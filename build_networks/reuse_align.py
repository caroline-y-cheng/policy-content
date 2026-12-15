"""Word-level Smith-Waterman local alignment (linear gap), NumPy only.

Follows Linder, Desmarais, Burgess & Giraudy (2020, PSJ) and their replication code
(github.com/desmarais-lab/text_reuse, generate_alignments/local_aligner.py), with two
changes needed by our design:

1. All local alignments, not just the best one. After the best alignment is found,
   its words are masked in both texts and the matrix is recomputed (repeated until no
   alignment reaches `min_words` matched words). Alignments therefore never overlap.
2. No numba (it does not support NumPy 2.x). Each row of the score matrix is computed
   with vectorised NumPy: for linear gap penalty g < 0,
       H[i, j] = max_k<=j ( D[i, k] + g * (j - k) ),  D[i, k] = max(0, diag, up)
   which is g*j + cumulative max of (D[i, k] - g*k).

Tokens are integers; masked positions are negative and never match anything.
"""

from dataclasses import dataclass

import numpy as np

MATCH, MISMATCH, GAP = 2, -1, -1      # design doc: +2 / -1 / -1
MIN_WORDS = 15                        # keep alignments with >= 15 matched words


@dataclass
class Alignment:
    score: float
    a_start: int      # token index range in A (end exclusive)
    a_end: int
    b_start: int
    b_end: int
    a_matched: list   # token positions in A that are exact matches
    b_matched: list

    @property
    def matched(self):
        return len(self.a_matched)


def score_matrix(a, b, match=MATCH, mismatch=MISMATCH, gap=GAP):
    m, n = len(a), len(b)
    H = np.zeros((m + 1, n + 1), dtype=np.float32)
    js = np.arange(n + 1, dtype=np.float32)
    bb = np.asarray(b)
    for i in range(1, m + 1):
        ai = a[i - 1]
        s = np.where((bb == ai) & (bb >= 0) & (ai >= 0), match, mismatch).astype(np.float32)
        D = np.zeros(n + 1, dtype=np.float32)
        D[1:] = np.maximum(H[i - 1, :-1] + s, H[i - 1, 1:] + gap)
        np.maximum(D, 0, out=D)
        H[i] = np.maximum.accumulate(D - gap * js) + gap * js
    return H


def backtrace(H, a, b, i, j, match=MATCH, mismatch=MISMATCH, gap=GAP):
    a_m, b_m = [], []
    end_i, end_j = i, j
    while i > 0 and j > 0 and H[i, j] > 0:
        same = a[i - 1] == b[j - 1] and a[i - 1] >= 0
        diag = H[i - 1, j - 1] + (match if same else mismatch)
        if np.isclose(H[i, j], diag):
            if same:
                a_m.append(i - 1)
                b_m.append(j - 1)
            i, j = i - 1, j - 1
        elif np.isclose(H[i, j], H[i - 1, j] + gap):
            i -= 1
        else:
            j -= 1
    return i, end_i, j, end_j, a_m[::-1], b_m[::-1]


def align_all(a, b, min_words=MIN_WORDS, max_alignments=200, **kw):
    """All non-overlapping local alignments of token arrays a and b, best first."""
    a = np.array(a, dtype=np.int64)
    b = np.array(b, dtype=np.int64)
    out = []
    for _ in range(max_alignments):
        H = score_matrix(a, b, **kw)
        i, j = np.unravel_index(int(H.argmax()), H.shape)
        if H[i, j] <= 0:
            break
        a0, a1, b0, b1, am, bm = backtrace(H, a, b, i, j, **kw)
        if len(am) < min_words:
            break
        out.append(Alignment(float(H[i, j]), int(a0), int(a1), int(b0), int(b1),
                             [int(x) for x in am], [int(x) for x in bm]))
        a[a0:a1] = -1 - np.arange(a1 - a0)            # mask (distinct negatives never match)
        b[b0:b1] = -10**9 - np.arange(b1 - b0)
    return out
