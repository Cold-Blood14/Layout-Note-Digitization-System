"""
scripts/eval_metrics.py
Pure metric primitives for the evaluation harness.

No I/O, no pipeline imports, no heavy dependencies — just text
normalization, edit-distance-based CER/WER, and IoU-based region matching.
Kept dependency-free (an optional rapidfuzz fast path is used only if it
happens to be installed) so it runs in any environment and is trivial to
unit-test.

CER/WER use the standard definition:
        rate = edit_distance(ref, hyp) / len(ref)
and are aggregated across pages by the MICRO average — sum of distances
over sum of reference lengths — which is the corpus-level rate and the
correct way to combine pages of different sizes.

IoU/precision/recall follow the usual detection-evaluation convention with
greedy one-to-one matching at a fixed IoU threshold.
"""

from __future__ import annotations
from typing import List, Sequence, Tuple, Dict, Any
import unicodedata
import re

# Optional fast edit distance for the char-level (expensive) case. Falls
# back to a pure-Python DP if rapidfuzz is not installed.
try:
    from rapidfuzz.distance import Levenshtein as _RF_LEV

    def _str_distance(a: str, b: str) -> int:
        return _RF_LEV.distance(a, b)

    HAVE_RAPIDFUZZ = True
except Exception:
    HAVE_RAPIDFUZZ = False

    def _str_distance(a: str, b: str) -> int:
        return _seq_distance(a, b)


def _seq_distance(a: Sequence, b: Sequence) -> int:
    """Levenshtein distance between two sequences (two-row DP, O(min) space).

    Works on strings (character-level) or token lists (word-level).
    """
    if a == b:
        return 0
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    if m > n:  # keep the inner row the shorter one
        a, b = b, a
        n, m = m, n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


# ─────────────────────────── normalization ─────────────────────────────

_WS = re.compile(r"\s+")
_MATH_DELIM = re.compile(r"\${1,2}")
_MD_BULLET = re.compile(r"^\s*[-*\u2022]\s+", re.MULTILINE)


def normalize_text(s: str,
                   nfc: bool = True,
                   collapse_ws: bool = True,
                   lower: bool = False,
                   strip_math: bool = False,
                   strip_md_bullets: bool = False) -> str:
    """Normalize a string. Apply the SAME options to reference and hypothesis.

    nfc:              Unicode NFC normalization. ESSENTIAL for Bangla —
                      without it, visually identical text with different
                      byte representations counts as errors and inflates CER.
    collapse_ws:      collapse whitespace runs to one space and strip, so
                      layout-induced spacing is not penalized.
    lower:            case-fold (off by default; CER is conventionally
                      case-sensitive).
    strip_math:       remove $ and $$ delimiters so math is compared on
                      content, not delimiter noise.
    strip_md_bullets: drop leading markdown list markers.
    """
    if not s:
        return ""
    if nfc:
        s = unicodedata.normalize("NFC", s)
    if strip_md_bullets:
        s = _MD_BULLET.sub("", s)
    if strip_math:
        s = _MATH_DELIM.sub("", s)
    if lower:
        s = s.lower()
    if collapse_ws:
        s = _WS.sub(" ", s).strip()
    return s


# ─────────────────────────── CER / WER ─────────────────────────────────

def cer_counts(ref: str, hyp: str) -> Tuple[int, int]:
    """Return (char edit distance, len(ref_chars)) for micro-averaging."""
    return _str_distance(ref, hyp), len(ref)


def wer_counts(ref: str, hyp: str) -> Tuple[int, int]:
    """Return (word edit distance, n_ref_words) on whitespace tokens.

    Whitespace tokenization is the pragmatic word definition for mixed
    Bangla/English. WER is noisier than CER on this content (segmentation
    ambiguity), so treat CER as primary.
    """
    rt = ref.split()
    ht = hyp.split()
    return _seq_distance(rt, ht), len(rt)


def rate(distance: int, length: int) -> float:
    """edits / length, with a sane value when the reference is empty."""
    if length > 0:
        return distance / length
    return 0.0 if distance == 0 else 1.0


# ─────────────────────────── region IoU / matching ─────────────────────

def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_boxes(gt: List[Sequence[float]],
                pred: List[Sequence[float]],
                iou_thr: float = 0.5) -> Dict[str, Any]:
    """Greedy one-to-one matching of pred to gt by descending IoU.

    Returns tp, fp, fn and the IoUs of the matched pairs.
    """
    candidates = []
    for gi, g in enumerate(gt):
        for pi, p in enumerate(pred):
            v = iou(g, p)
            if v >= iou_thr:
                candidates.append((v, gi, pi))
    candidates.sort(reverse=True)

    used_g: set = set()
    used_p: set = set()
    matched_ious: List[float] = []
    for v, gi, pi in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched_ious.append(v)

    tp = len(matched_ious)
    return {
        "tp": tp,
        "fp": len(pred) - tp,
        "fn": len(gt) - tp,
        "matched_ious": matched_ious,
    }


def precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f
