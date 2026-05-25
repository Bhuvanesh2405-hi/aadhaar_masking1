"""
aadhaar_patterns.py — Aadhaar detection engine (v5 — production ready).

FIXES IN v5 (over v4)
──────────────────────

BUG 1 — FALSE POSITIVE: 1947/years detected as UNMASKED Aadhaar
  Step 4 lone-4 detector had no first-digit or value guard.
  Fix: reject lone-4 tokens whose first digit is 0/1 OR value <= 1999.

BUG 2 — FALSE NEGATIVE: masked last-4 on card back missed (label too far)
  ±5 token label window was too narrow for back-of-card scans.
  Fix (a): widen to ±15 tokens.
  Fix (b): fallback — if ANY Aadhaar label exists anywhere on the page,
           a qualifying lone-4 is accepted.

BUG 3 — FALSE POSITIVE: 1947 as last group in full-text 4-4-4 match
  _A444_RE matched "XXXX YYYY 1947" as a valid 12-digit unmasked Aadhaar.
  Fix: skip any _A444_RE match whose group3 == "1947" (UIDAI helpline year).
  Surgical — only blocks 1947 as last group; 1956, 1972, 1988 etc. unaffected.

BUG 4 — MULTI-ROW UNMASKED MISSED
  Step 3 requires all three groups on same Y-line; tilted card scans fail.
  Fix: PRE-STEP 4 checks consecutive lone-4 tokens across different Y-lines.

ROOT CAUSE FIXED IN v4 (still applies)
───────────────────────────────────────
Per-token Y-line check replaced the old coarse page-level VID flag.

DETECTION ORDER
───────────────
  1. VID rows — poison their digit subsets
  2. Explicit mask tokens (XXXX XXXX 1234 / XXXXXXXX 1234 / 0000 0000 1234)
  3. Unmasked 4-4-4 (same Y-line)
 3b. Unmasked 4-4-4 across multiple Y-lines (consecutive word indices)
  4. Black-mask lone-4 (value > 1999, first digit >= 2, label within ±15
                        tokens or anywhere on page, NOT on VID Y-line)

Y-COORDINATE TOLERANCE
───────────────────────
  Tolerance = max(20px, 60% of average word height).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AadhaarHit:
    status:     str    # "UNMASKED" | "MASKED"
    raw:        str    # exactly as seen in OCR
    digits:     str    # 12-digit string, or "XXXX XXXX NNNN" if masked
    source:     str    # which pattern fired (for debugging)
    page:       int    # 1-based page number
    confidence: float = 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Basic validity — no Verhoeff (VID substrings can pass it by coincidence)
# ─────────────────────────────────────────────────────────────────────────────

_BAD_FIRST   = {'0', '1'}
_BAD_NUMBERS = {'123456789012', '000000000000', '999999999999'}

def _basic_valid(digits: str) -> bool:
    if len(digits) != 12 or not digits.isdigit():
        return False
    if digits[0] in _BAD_FIRST:
        return False
    if len(set(digits)) == 1:
        return False
    if digits in _BAD_NUMBERS:
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Year / date guard
# ─────────────────────────────────────────────────────────────────────────────

# Calendar years that appear on Aadhaar cards as OCR tokens (issue date,
# download date, DOB year).  When such a token is the FIRST group of a
# candidate 4-4-4 match it is almost certainly a date fragment, not a real
# Aadhaar group.  Range 1900-2099 covers all plausible card years.
_YEAR_RE = re.compile(r'^(?:19|20)\d{2}$')

# Date-fragment context: text in the 60 chars before the candidate match
# contains a date separator or date-label keyword.
_DATE_CTX_RE = re.compile(
    r'(?:'
    r'\d{1,2}[/\-\.]\d{1,2}[/\-\.]'
    r'|(?:date|dob|d\.o\.b|issue|download|issued|valid)\s*:?\s*\d'
    r')',
    re.IGNORECASE,
)

def _first_group_is_date_year(group1: str, full_text: str, match_start: int) -> bool:
    """
    True when group1 looks like a calendar year (1900-2099) AND the
    surrounding context contains a date-like fragment.  Both conditions
    must hold to avoid incorrectly rejecting a real Aadhaar whose first
    group happens to be e.g. 2034.
    """
    if not _YEAR_RE.match(group1):
        return False
    ctx = full_text[max(0, match_start - 60): match_start + 10]
    return bool(_DATE_CTX_RE.search(ctx))


def _last_group_is_date_year(group3: str, full_text: str, match_end: int) -> bool:
    """
    True when group3 looks like a calendar year (1900-2099) AND the
    surrounding context contains a date-like fragment.
    Catches DOB/issue years appearing as the final group of a 4-4-4 match
    e.g. '2789 2528 1983' where 1983 is the DOB year split from '15/08/1983'.
    """
    if not _YEAR_RE.match(group3):
        return False
    ctx = full_text[max(0, match_end - 30): min(len(full_text), match_end + 60)]
    return bool(_DATE_CTX_RE.search(ctx))


# Address-number context: nearby text contains address/location keywords.
# Used to reject 4-digit groups that are address numbers (flat, plot, road)
# rather than Aadhaar digit groups.
_ADDR_CTX_RE = re.compile(
    r'\b(?:'
    r'flat|floor|plot|door|house|room|shop|survey|khasra|gat|sector'
    r'|road|street|lane|nagar|colony|society|apartments?|heritage'
    r'|village|taluk[ae]?|tehsil|mandal|district|dist'
    r'|maharashtra|rajasthan|gujarat|karnataka|tamilnadu|delhi'
    r'|panvel|raigarh|panvel|mumbai|bangalore|chennai|hyderabad'
    r')\b',
    re.IGNORECASE,
)

def _group_is_address_num(group: str, full_text: str, match_start: int, match_end: int) -> bool:
    """
    True when a 4-digit group is surrounded by address/location keywords,
    indicating it is a flat/plot/road number rather than an Aadhaar group.
    Checks a ±80 char window for address context.
    """
    ctx = full_text[max(0, match_start - 80): min(len(full_text), match_end + 80)]
    return bool(_ADDR_CTX_RE.search(ctx))

# ─────────────────────────────────────────────────────────────────────────────
# Y-coordinate helpers
# ─────────────────────────────────────────────────────────────────────────────

def _y_centre(word: dict) -> float | None:
    poly = word.get("polygon")
    if not poly or len(poly) < 2:
        return None
    try:
        ys = [float(pt[1]) for pt in poly]
        return (min(ys) + max(ys)) / 2.0
    except (TypeError, IndexError):
        return None


def _word_height(word: dict) -> float:
    poly = word.get("polygon")
    if not poly or len(poly) < 2:
        return 30.0
    try:
        ys = [float(pt[1]) for pt in poly]
        h = max(ys) - min(ys)
        return h if h > 5 else 30.0
    except (TypeError, IndexError):
        return 30.0


def _same_line(w1: dict, w2: dict) -> bool:
    """
    True when two words share the same horizontal text line.
    Tolerance = max(20px, 60% of average word height).
    Falls back to True when polygon info is absent — safe default means
    we prefer to over-detect VID rather than under-detect it.
    """
    y1 = _y_centre(w1)
    y2 = _y_centre(w2)
    if y1 is None or y2 is None:
        return True
    tol = max(20.0, 0.6 * (_word_height(w1) + _word_height(w2)) / 2.0)
    return abs(y1 - y2) <= tol


def _same_line_strict(w1: dict, w2: dict) -> bool:
    """
    Stricter Y-line check used only for fused token pairs (8+4, 4+8).

    Differences from _same_line:
      • NO fallback to True when polygon is absent — missing bbox means
        we cannot confirm adjacency, so we conservatively return False.
      • Tighter tolerance: 40% of avg word height (vs 60%) with a lower
        floor of 12px (vs 20px), so tokens on adjacent OCR lines that
        happen to sit close vertically no longer slip through.
    """
    y1 = _y_centre(w1)
    y2 = _y_centre(w2)
    if y1 is None or y2 is None:
        return False                          # no polygon → cannot confirm
    tol = max(12.0, 0.4 * (_word_height(w1) + _word_height(w2)) / 2.0)
    return abs(y1 - y2) <= tol


def _x_adjacent(w1: dict, w2: dict) -> bool:
    """
    True when w2 immediately follows w1 horizontally with no large gap.

    For fused patterns (8+4, 4+8) the two tokens must sit next to each
    other on the same text run — they should not be far apart on the
    same line (e.g. a stray 4-digit code in a footer matching an 8-digit
    number in a header that happens to share a Y-centre).

    Gap limit: the horizontal gap between the right edge of w1 and the
    left edge of w2 must be ≤ 2× the width of the wider token.
    If polygon data is absent for either word, returns True (permissive
    fallback — we already gate on _same_line_strict, which returns False
    when polygon is missing, so this path is never reached blind).
    """
    def _x_range(w: dict):
        poly = w.get("polygon")
        if not poly or len(poly) < 2:
            return None, None
        try:
            xs = [float(pt[0]) for pt in poly]
            return min(xs), max(xs)
        except (TypeError, IndexError):
            return None, None

    x1_min, x1_max = _x_range(w1)
    x2_min, x2_max = _x_range(w2)
    if x1_max is None or x2_min is None:
        return True                           # no data → permissive
    w1_width = (x1_max - x1_min) if x1_min is not None else 60.0
    w2_width = (x2_max - x2_min) if x2_min is not None else 60.0
    max_gap = 2.0 * max(w1_width, w2_width)
    gap = x2_min - x1_max
    return gap <= max_gap                     # negative gap = overlapping, still OK


def _all_same_line(ws: list[dict]) -> bool:
    if len(ws) <= 1:
        return True
    ys = [_y_centre(w) for w in ws]
    known = [y for y in ys if y is not None]
    if len(known) < 2:
        return True
    tol = max(20.0, 0.6 * _word_height(ws[0]))
    return (max(known) - min(known)) <= tol


# ─────────────────────────────────────────────────────────────────────────────
# Mask-token helpers
# ─────────────────────────────────────────────────────────────────────────────

_MASK_CHARS = set('Xx*#\u2588\u25A0\u25A1\u25AA\u25AB')

def _is_mask_token(tok: str) -> bool:
    s = re.sub(r'[\s\-]', '', tok)
    return bool(s) and all(c in _MASK_CHARS for c in s)

def _is_zero_mask_token(tok: str) -> bool:
    s = re.sub(r'[\s\-]', '', tok)
    return bool(s) and bool(re.fullmatch(r'0{4,8}', s))


# ─────────────────────────────────────────────────────────────────────────────
# Label regexes
# ─────────────────────────────────────────────────────────────────────────────

_AADHAAR_LABEL_RE = re.compile(
    r'\b(?:aadhaar|aadhar|adhaar|adhar'
    r'|uid(?:ai)?'
    r'|unique\s*id(?:entif\w*)?'
    r'|enro(?:l|ll)ment\s*(?:no|number|id)'
    r'|\u0906\u0927\u093e\u0930'           # आधार
    r'|aadhaar\s*(?:no\.?|card|number|num)'
    r'|aadhar\s*(?:no\.?|card|number|num)'
    r'|uid\s*no\.?|resident\s*id)\b',
    re.IGNORECASE,
)

_NOT_AADHAAR_LABEL_RE = re.compile(
    r'\b(?:account|acc\.?|a/c|ifsc|cin|gstin|gst\s*no'
    r'|pan(?:\s*(?:no|card|number))?'
    r'|phone|mobile|mob\.?|tel\.?|fax'
    r'|pincode|pin\s*(?:no)?|zip'
    r'|policy(?:\s*no)?|invoice(?:\s*no)?|order(?:\s*no)?'
    r'|ref(?:erence)?(?:\s*no)?|tin|tan'
    r'|driving\s*licen[sc]e|dl\s*no|passport(?:\s*no)?'
    r'|voter(?:\s*id)?|epic(?:\s*no)?|ration(?:\s*card)?'
    r'|serial\s*no|sr\.?\s*no'
    r'|emp(?:loyee)?\s*(?:id|no)|customer\s*(?:id|no)'
    r'|bank\s*(?:ac(?:count)?|no)|loan\s*(?:no|id)'
    r'|(?:flat|plot|floor|door|house|room|shop|survey|khasra|gat)\s*no\.?'
    r'|road\s*(?:plot|no)|street\s*no|sector\s*no'
    r'|(?:ward|village|taluk[ae]?|tehsil|mandal)\s*no\.?'
    r')\b',
    re.IGNORECASE,
)

def _label_conf(full_text: str, start: int, end: int, window: int = 80) -> float:
    ctx = full_text[max(0, start - window): min(len(full_text), end + window)]
    if _AADHAAR_LABEL_RE.search(ctx):       return 1.0
    if _NOT_AADHAAR_LABEL_RE.search(ctx):   return 0.0
    return 0.90


# ─────────────────────────────────────────────────────────────────────────────
# Full-text regexes
# ─────────────────────────────────────────────────────────────────────────────

_VID_RE = re.compile(
    r'(?<!\d)'
    r'([2-9]\d{3})[\s\-\.\u2013\u2014]'
    r'(\d{4})[\s\-\.\u2013\u2014]'
    r'(\d{4})[\s\-\.\u2013\u2014]'
    r'(\d{4})'
    r'(?!\d)'
)

# Catches malformed OCR where "VID:" is fused directly to digits with
# non-standard grouping, e.g. "VID9161 879120901120" or "VID:916187912090 1120".
# Extracts the raw 16-digit sequence from any VID-prefixed number block.
_VID_PREFIX_RE = re.compile(
    r'\bVID\s*:?\s*([2-9]\d{3}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4})\b',
    re.IGNORECASE,
)


_A444_RE = re.compile(
    r'(?<!\d)'
    r'([2-9]\d{3})[\s\-\.\u2013\u2014]'
    r'(\d{4})[\s\-\.\u2013\u2014]'
    r'(\d{4})'
    r'(?!\d)'
)

_FOURTH_GROUP_RE = re.compile(r'^[\s\-\.\u2013\u2014]{1,3}(\d{4})(?!\d)')

_MASKED_RE = re.compile(
    r'(?<!\w)'
    r'(?:'
    r'[Xx*#\u2588]{4}[\s\-]?[Xx*#\u2588]{4}[\s\-]?\d{4}'   # XXXX XXXX 1234
    r'|[Xx*#\u2588]{8}[\s\-]?\d{4}'                          # XXXXXXXX 1234
    r'|0{4}[\s\-]?0{4}[\s\-]?\d{4}'                          # 0000 0000 1234
    r'|[*]{4}[\s\-]?[*]{4}[\s\-]?\d{4}'                      # **** **** 1234
    r')'
    r'(?!\w)',
    re.IGNORECASE,
)

def _has_fourth_group(full_text: str, end: int) -> bool:
    m = _FOURTH_GROUP_RE.match(full_text[end: end + 10])
    if not m:
        return False
    if m.group(1) == "1947":  # UIDAI helpline year — not a real 4th group
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Full-text scan
# ─────────────────────────────────────────────────────────────────────────────

def _scan_full_text(
    full_text: str,
    page: int,
    seen: set,
    words: list[dict] | None = None,
) -> list[AadhaarHit]:
    hits: list[AadhaarHit] = []

    # ── Spatial validator for text_444 matches ────────────────────────────
    # Looks up the three 4-digit tokens in the word list and checks:
    #   1. All three found in words
    #   2. All three on the same Y-line (_all_same_line)
    #   3. They appear in left-to-right order (X-ascending)
    # If words is None or tokens not found, returns True (permissive fallback
    # — text_ sources are still valid without spatial confirmation).
    def _text444_spatial_ok(g1: str, g2: str, g3: str) -> bool:
        if not words:
            return True

        def _xc(w: dict) -> float:
            poly = w.get("polygon")
            if not poly:
                return 0.0
            try:
                return sum(float(pt[0]) for pt in poly) / len(poly)
            except Exception:
                return 0.0

        # Build text→ALL occurrences lookup (a digit group may appear
        # on both front and back of the card — e.g. last-4 "4725").
        import re as _re2
        _wmap: dict[str, list] = {}
        for w in words:
            t = _re2.sub(r'\D', '', w.get("text", ""))
            if t:
                _wmap.setdefault(t, []).append(w)

        cands1 = _wmap.get(g1, [])
        cands2 = _wmap.get(g2, [])
        cands3 = _wmap.get(g3, [])

        # If any token has no candidates at all, fall back permissively
        if not cands1 or not cands2 or not cands3:
            return True

        # Try every combination — accept the first triplet that passes
        # Y-line and left-to-right X checks.
        for w1 in cands1:
            for w2 in cands2:
                for w3 in cands3:
                    if not _all_same_line([w1, w2, w3]):
                        continue
                    x1, x2, x3 = _xc(w1), _xc(w2), _xc(w3)
                    if x1 < x2 < x3:
                        return True  # found a valid spatial arrangement
        logger.debug(
            f"    [PAGE {page}] text_444 spatial REJECT: "
            f"no valid same-line left-to-right triplet for {g1} {g2} {g3}"
        )
        return False

    # 1. Explicit masked patterns
    for m in _MASKED_RE.finditer(full_text):
        last4 = re.sub(r'\D', '', m.group(0))[-4:]
        if len(last4) != 4:
            continue
        key = ('MASKED', last4)
        if key in seen:
            continue
        seen.add(key)
        hits.append(AadhaarHit(
            status='MASKED', raw=m.group(0),
            digits=f"XXXX XXXX {last4}",
            source='text_masked', page=page, confidence=0.97,
        ))

    # 2. VID — any 4-4-4-4 sequence is silently rejected.
    #    Poison all 12-digit sub-sequences so they never fire as Aadhaar.
    #    No hit is recorded — VID details are not needed.
    #    Two passes: standard 4-4-4-4 format AND VID-prefixed malformed OCR.
    vid_ranges: list[tuple[int, int]] = []
    _vid_tail_8: set[str] = set()   # 8-digit tail (groups 3+4) of each VID
    _vid_tail_4: set[str] = set()   # 4-digit tail (group 4) of each VID

    def _poison_vid(d: str, start: int, end: int):
        """Poison all 12-digit sub-sequences of a 16-digit VID string."""
        if d[0] in _BAD_FIRST or len(set(d)) == 1:
            return
        vid_ranges.append((start, end))
        seen.add(('UNMASKED', d[0:12]))   # groups 1-2-3
        seen.add(('UNMASKED', d[4:16]))   # groups 2-3-4
        seen.add(('UNMASKED', d[2:14]))   # mid-overlap edge case
        # Store tail prefixes so _A444_RE / _COMPACT12_RE cross-boundary
        # matches (e.g. groups 3+4 of VID + next token) are also blocked.
        _vid_tail_8.add(d[8:16])          # groups 3-4 (8 digits)
        _vid_tail_4.add(d[12:16])         # group 4 (4 digits)

    # Pass A — standard well-formed 4-4-4-4
    # Spatial validation: all 4 groups must exist as consecutive word tokens
    # on the same strict Y-line (tol = max(8px, 0.25×h)).
    # The joined full_text string has no line breaks — tokens from different
    # lines are joined with spaces, causing cross-line sequences like
    # '4551 7031 6832 9115' (Aadhaar line + VID line) to match _VID_RE.
    # Spatial check rejects cross-line matches so the real Aadhaar is not poisoned.
    def _vid_words_same_line(g1, g2, g3, g4) -> bool:
        """True only when all 4 digit groups map to consecutive words on same Y-line."""
        groups = [g1, g2, g3, g4]
        matched = []
        j = 0
        for w in words:
            if j == 4:
                break
            if re.sub(r'\D', '', w.get('text', '')) == groups[j]:
                matched.append(w)
                j += 1
            elif matched:  # gap — reset
                matched = []
                j = 0
                if re.sub(r'\D', '', w.get('text', '')) == groups[0]:
                    matched.append(w)
                    j = 1
        if len(matched) < 4:
            return True  # can't verify spatially — allow (safe fallback)
        ys = [_y_centre(w) for w in matched]
        known = [y for y in ys if y is not None]
        if len(known) < 2:
            return True
        tol = max(8.0, 0.25 * _word_height(matched[0]))
        return (max(known) - min(known)) <= tol

    for m in _VID_RE.finditer(full_text):
        if m.group(4) == "1947":  # UIDAI helpline year — not a genuine VID 4th group
            continue
        # Masked-last4 guard: if group1 is a known MASKED last-4, this 4-4-4-4
        # sequence starts with the visible last-4 of a masked Aadhaar card
        # (e.g. front shows "████████ 4725", back shows "5287 2466 4725" →
        # OCR produces "4725 5287 2466 4725" which _VID_RE matches as VID).
        # Real VIDs never start with a MASKED last-4 digit group.
        if ('MASKED', m.group(1)) in seen:
            logger.debug(
                f"    [PAGE {page}] VID rejected: group1 {m.group(1)!r} "
                f"is a known MASKED last-4 — not a real VID"
            )
            continue
        # Repeated-group guard: a real VID never has group4 == group1.
        # 'X Y Z X' is two copies of an Aadhaar number side-by-side,
        # not a VID. Rejecting it prevents poisoning the Aadhaar number.
        if m.group(4) == m.group(1):
            logger.debug(
                f"    [PAGE {page}] VID rejected: group4==group1 ({m.group(1)}) "
                f"— two Aadhaar copies side-by-side, not a VID"
            )
            continue
        # Spatial guard: all 4 groups must be on the same tight Y-line.
        # Cross-line sequences (Aadhaar line + VID line concatenated by
        # joining full_text) are rejected here.
        if not _vid_words_same_line(m.group(1), m.group(2), m.group(3), m.group(4)):
            logger.debug(
                f"    [PAGE {page}] VID rejected: groups span different Y-lines: "
                f"{m.group(1)} {m.group(2)} {m.group(3)} {m.group(4)}"
            )
            continue
        d = m.group(1) + m.group(2) + m.group(3) + m.group(4)
        _poison_vid(d, m.start(), m.end())

    # Pass B — VID-prefixed malformed OCR (e.g. "VID9161 879120901120")
    for m in _VID_PREFIX_RE.finditer(full_text):
        d = re.sub(r'\D', '', m.group(1))
        if len(d) == 16:
            _poison_vid(d, m.start(), m.end())

    def _in_vid(s: int, e: int) -> bool:
        return any(s < ve and e > vs for vs, ve in vid_ranges)

    # Collect the first 4-digit group of every detected VID so that
    # _has_fourth_group doesn't wrongly reject a genuine Aadhaar whose
    # last group is immediately followed by the start of the VID line.
    # Example: full text '... 4551 7031 6832 9115 5816 7843 7842 ...'
    #   _A444_RE matches '4551 7031 6832', then _has_fourth_group sees
    #   ' 9115' as a 4th group and suppresses the Aadhaar hit.
    #   But 9115 is the start of the real VID — it is NOT an Aadhaar
    #   4th group.  If the would-be 4th group is a known VID first group,
    #   we skip the suppression and keep the Aadhaar detection.
    _vid_first_groups: set[str] = set()
    for _vr_start, _vr_end in vid_ranges:
        # Extract the first 4-digit group from the VID span in full_text
        _vr_text = re.sub(r'\D', '', full_text[_vr_start:_vr_end])
        if len(_vr_text) >= 4:
            _vid_first_groups.add(_vr_text[:4])

    def _has_fourth_group_not_vid(text: str, end: int) -> bool:
        """True when a genuine non-VID 4th group follows the match."""
        fm = _FOURTH_GROUP_RE.match(text[end: end + 10])
        if not fm:
            return False
        g4 = fm.group(1)
        if g4 == '1947':
            return False   # UIDAI helpline — not a real 4th group
        if g4 in _vid_first_groups:
            return False   # this is the START of the VID, not an Aadhaar group
        return True

    # 3. Unmasked 4-4-4
    _a444_pos = 0
    while _a444_pos < len(full_text):
        m = _A444_RE.search(full_text, _a444_pos)
        if not m:
            break
        _a444_pos = m.start() + 1
        if _in_vid(m.start(), m.end()):
            continue
        if _has_fourth_group_not_vid(full_text, m.end()):
            continue
        if m.group(3) == "1947":
            continue
        # Reject when the last group is a calendar year in a date context
        # e.g. '15/08/1983' OCR-split gives '1983' as group3 → '2789 2528 1983'
        if _last_group_is_date_year(m.group(3), full_text, m.end()):
            logger.debug(
                f"    [PAGE {page}] text_444 rejected: "
                f"group3={m.group(3)!r} looks like a date year in context"
            )
            continue
        # Reject when the first group is a calendar year in a date context
        if _first_group_is_date_year(m.group(1), full_text, m.start()):
            logger.debug(
                f"    [PAGE {page}] text_444 rejected: "
                f"group1={m.group(1)!r} looks like a date year in context"
            )
            continue
        d = m.group(1) + m.group(2) + m.group(3)
        if not _basic_valid(d):
            continue
        # Duplicate-group guard: real Aadhaar groups are always distinct
        if m.group(1) == m.group(2) or m.group(2) == m.group(3) or m.group(1) == m.group(3):
            logger.debug(f"    [PAGE {page}] text_444 rejected: duplicate groups {m.group(1)} {m.group(2)} {m.group(3)}")
            continue
        # Masked-last4 guard: if group1 or group2 is a known MASKED last-4,
        # it is the visible last-4 of a masked card — not an Aadhaar prefix.
        # e.g. masked card shows "7005", then "7005 5746 4039" must be rejected.
        if ('MASKED', m.group(1)) in seen or ('MASKED', m.group(2)) in seen:
            logger.debug(
                f"    [PAGE {page}] text_444 rejected: "
                f"group1/2 is a known MASKED last-4: {m.group(1)} {m.group(2)}"
            )
            continue
        # Spatial validation: all three groups must be on the same Y-line,
        # left-to-right. Catches cross-card, cross-region false matches.
        if not _text444_spatial_ok(m.group(1), m.group(2), m.group(3)):
            continue
        # Cross-boundary VID guard: first 8 digits are VID groups 3+4
        if d[:8] in _vid_tail_8:
            continue
        # Address-fragment guard: reject when ALL three groups are surrounded
        # by address/location keywords AND no Aadhaar label is in a tight window.
        # Catches: flat/plot numbers like '3013', road numbers like '2789'
        # combining with masked last-4 to build fake 12-digit numbers.
        narrow_ctx = full_text[max(0, m.start()-40): min(len(full_text), m.end()+40)]
        if (_group_is_address_num(d, full_text, m.start(), m.end())
                and not _AADHAAR_LABEL_RE.search(narrow_ctx)
                and not _AADHAAR_LABEL_RE.search(full_text)):
            logger.debug(
                f"    [PAGE {page}] text_444 rejected: "
                f"address context near {m.group(0)!r}"
            )
            continue
        conf = _label_conf(full_text, m.start(), m.end())
        if conf <= 0:
            continue
        key = ('UNMASKED', d)
        if key in seen:
            continue
        seen.add(key)
        hits.append(AadhaarHit(
            status='UNMASKED', raw=m.group(0),
            digits=d, source='text_444',
            page=page, confidence=conf,
        ))

    # 4. Compact 12-digit — OCR fully fused all three groups into one token.
    _COMPACT12_RE = re.compile(r'(?<!\d)([2-9]\d{11})(?!\d)')
    for m in _COMPACT12_RE.finditer(full_text):
        if _in_vid(m.start(), m.end()):
            continue
        d = m.group(1)
        if not _basic_valid(d):
            continue
        # Cross-boundary VID guard
        if d[:8] in _vid_tail_8:
            continue
        conf = _label_conf(full_text, m.start(), m.end())
        if conf <= 0:
            continue
        key = ('UNMASKED', d)
        if key in seen:
            continue
        seen.add(key)
        hits.append(AadhaarHit(
            status='UNMASKED', raw=m.group(0),
            digits=d, source='text_12_compact',
            page=page, confidence=conf,
        ))

    return hits


# ─────────────────────────────────────────────────────────────────────────────
# Word-token scan
# ─────────────────────────────────────────────────────────────────────────────

def _scan_words(
    words:     list[dict],
    page:      int,
    seen:      set,
    full_text: str = "",
) -> list[AadhaarHit]:
    hits: list[AadhaarHit] = []
    n = len(words)

    def tok(w: dict) -> str:
        return w.get("text", "").strip()

    def dig(s: str, length: int) -> str | None:
        d = re.sub(r'\D', '', s)
        return d if len(d) == length else None

    def commit_masked(last4: str, raw_parts: list[str], src: str):
        if not last4.isdigit() or len(last4) != 4:
            return
        key = ('MASKED', last4)
        if key in seen:
            return
        seen.add(key)
        hits.append(AadhaarHit(
            status='MASKED', raw=' '.join(raw_parts),
            digits=f"XXXX XXXX {last4}",
            source=src, page=page, confidence=0.97,
        ))

    def commit_unmasked(digits: str, raw_parts: list[str], src: str):
        if not _basic_valid(digits):
            return
        key = ('UNMASKED', digits)
        if key in seen:
            return
        # Cross-boundary VID guard: reject any 12-digit number whose leading
        # 8 digits are the last two groups of a known VID (e.g. 9601+9393 from
        # VID 9108 6120 9601 9393 combined with a trailing token like 5579).
        if digits[:8] in _vid_d2d3_prefixes:
            logger.debug(
                f"    [PAGE {page}] commit_unmasked {digits!r} rejected: "
                f"starts with VID tail-8 {digits[:8]!r}"
            )
            return
        # Also reject if the leading 4 digits are the last group of a VID
        # and the number otherwise passes (catches 4+8 fused cross-boundary).
        if digits[:4] in _vid_d3_prefixes and digits[4:8] in _vid_d2d3_prefixes:
            logger.debug(
                f"    [PAGE {page}] commit_unmasked {digits!r} rejected: "
                f"starts with VID tail-4 {digits[:4]!r}"
            )
            return
        seen.add(key)
        hits.append(AadhaarHit(
            status='UNMASKED', raw=' '.join(raw_parts),
            digits=digits, source=src,
            page=page, confidence=0.95,
        ))

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1 — Find all 4-4-4-4 rows and reject them entirely.
    #          Poison all 12-digit sub-sequences. No VID hit is recorded.
    #          Must run before everything else.
    # ══════════════════════════════════════════════════════════════════════════
    vid_word_indices: set[int] = set()
    vid_words: list[dict] = []
    _vid_d2d3_prefixes: set[str] = set()   # 8-digit tail of each VID (groups 3+4)
    _vid_d3_prefixes:   set[str] = set()   # 4-digit tail of each VID (group 4)

    for i in range(n - 3):
        t0 = tok(words[i]);   t1 = tok(words[i+1])
        t2 = tok(words[i+2]); t3 = tok(words[i+3])
        d0 = dig(t0, 4); d1 = dig(t1, 4)
        d2 = dig(t2, 4); d3 = dig(t3, 4)
        if not (d0 and d1 and d2 and d3):
            continue
        if d3 == "1947":  # UIDAI helpline year — not a genuine VID 4th group
            continue
        if d0[0] in _BAD_FIRST:
            continue
        # STEP 1 VID guard — stricter Y-tolerance than _all_same_line.
        # The Aadhaar number line and VID line are printed ~20px apart on
        # Aadhaar cards at 2× render scale. _all_same_line uses tol=24px
        # (0.6 × 40px digits), pulling the last Aadhaar group '4551' into
        # the VID window '4551 7031 6832 9115' and poisoning 455170316832.
        # Strict tol = max(8px, 0.25 × height) = ~10px for 40px digits.
        # Real VID tokens sit on a single tight line (~4px Y-spread) — OK.
        _vid_ys = [
            _y_centre(words[i]), _y_centre(words[i+1]),
            _y_centre(words[i+2]), _y_centre(words[i+3]),
        ]
        _vid_known = [y for y in _vid_ys if y is not None]
        if len(_vid_known) >= 2:
            _vid_tol = max(8.0, 0.25 * _word_height(words[i]))
            if (max(_vid_known) - min(_vid_known)) > _vid_tol:
                continue
        vid = d0 + d1 + d2 + d3
        if len(set(vid)) == 1:
            continue
        # Poison all 12-digit sub-sequences so nothing downstream fires.
        # d0+d1+d2 and d1+d2+d3 cover combinations within the VID.
        # d2+d3+???? and d3+????+???? cover cross-boundary combinations where
        # VID tail groups combine with the next token on the page (e.g. the
        # masked Aadhaar last-4 printed below the VID line), which would
        # otherwise build a valid-looking 12-digit UNMASKED hit.
        seen.add(('UNMASKED', d0+d1+d2))          # groups 1-2-3
        seen.add(('UNMASKED', d1+d2+d3))          # groups 2-3-4
        _vid_d2d3_prefixes.add(d2+d3)             # groups 3-4 prefix (8 digits)
        _vid_d3_prefixes.add(d3)                   # group 4 prefix (4 digits)
        # Mark all four word indices so later steps skip them
        for idx in [i, i+1, i+2, i+3]:
            vid_word_indices.add(idx)
        for w in [words[i], words[i+1], words[i+2], words[i+3]]:
            if w not in vid_words:
                vid_words.append(w)

    def _on_vid_line(w: dict) -> bool:
        """
        True if word w shares a Y-line with ANY word in a detected VID row.
        This per-token check replaces the old coarse page-level VID flag.
        A word can be on the same page as a VID but on a different row —
        that is exactly the masked Aadhaar case we must not suppress.
        """
        for vw in vid_words:
            if _same_line(w, vw):
                return True
        return False

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1B — Word-level VID prefix scanner.
    # Catches malformed OCR VID tokens that STEP 1 (4+4+4+4) misses:
    #   • Fully fused:  "VID9108612096019393"  (one 16-digit word)
    #   • Prefix split: "VID9108" + "612096019393" (4-digit prefix + 12-digit)
    #   • Prefix fused: "VID91086120" + "96019393"  (12-digit + 8-digit)
    # Any word starting with VID (case-insensitive) triggers a digit extraction.
    # ══════════════════════════════════════════════════════════════════════════
    _VID_WORD_PREFIX_RE = re.compile(r'^VID\s*:?', re.IGNORECASE)

    for i in range(n):
        t0 = tok(words[i])
        if not _VID_WORD_PREFIX_RE.match(t0):
            continue
        # Collect digits starting from this word
        raw_digits = re.sub(r'\D', '', t0)
        j = i + 1
        # Absorb the next word too if we don't yet have 16 digits
        while len(raw_digits) < 16 and j < n:
            raw_digits += re.sub(r'\D', '', tok(words[j]))
            j += 1
        if len(raw_digits) < 16:
            continue
        d = raw_digits[:16]
        if d[0] in _BAD_FIRST or len(set(d)) == 1:
            continue
        # Poison all 12-digit sub-sequences
        seen.add(('UNMASKED', d[0:12]))
        seen.add(('UNMASKED', d[4:16]))
        seen.add(('UNMASKED', d[2:14]))
        # Mark all consumed word indices so later steps skip them
        for idx in range(i, j):
            vid_word_indices.add(idx)
        logger.debug(
            f"    [PAGE {page}] word VID prefix at idx={i}: "
            f"poisoned {d[0:12]}, {d[4:16]}, {d[2:14]}"
        )


    for i in range(n):
        if i in vid_word_indices:
            continue
        t0 = tok(words[i])

        # 3-token: XXXX XXXX 1234 / 0000 0000 1234
        if (i + 2 < n
                and i+1 not in vid_word_indices
                and i+2 not in vid_word_indices):
            t1, t2 = tok(words[i+1]), tok(words[i+2])
            if _is_mask_token(t0) and (_is_mask_token(t1) or _is_zero_mask_token(t1)):
                d2 = dig(t2, 4)
                if d2:
                    commit_masked(d2, [t0, t1, t2], 'word_X_X_4')
                    continue
            if _is_zero_mask_token(t0) and _is_zero_mask_token(t1):
                d2 = dig(t2, 4)
                if d2 and d2 != '0000':
                    commit_masked(d2, [t0, t1, t2], 'word_zero_X_4')
                    continue

        # 2-token: XXXXXXXX 1234 / 00000000 1234
        if i + 1 < n and i+1 not in vid_word_indices:
            t1 = tok(words[i+1])
            if _is_mask_token(t0):
                d1 = dig(t1, 4)
                if d1:
                    commit_masked(d1, [t0, t1], 'word_XX_4')
                    continue
            if _is_zero_mask_token(t0):
                d1 = dig(t1, 4)
                if d1 and d1 != '0000':
                    commit_masked(d1, [t0, t1], 'word_zero8_4')
                    continue

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3 — Unmasked 4-4-4
    # ══════════════════════════════════════════════════════════════════════════
    for i in range(n - 2):
        if i in vid_word_indices or i+1 in vid_word_indices or i+2 in vid_word_indices:
            continue
        t0 = tok(words[i]); t1 = tok(words[i+1]); t2 = tok(words[i+2])
        d0 = dig(t0, 4);    d1 = dig(t1, 4);      d2 = dig(t2, 4)
        if not (d0 and d1 and d2):
            continue
        # Require every token to be PURELY numeric — reject OCR noise like
        # "3-333", "X-XXX" that strip to 4 digits but are not clean tokens.
        if not (re.fullmatch(r'\d{4}', t0) and
                re.fullmatch(r'\d{4}', t1) and
                re.fullmatch(r'\d{4}', t2)):
            continue
        if d0[0] in _BAD_FIRST:
            continue
        # Date-year guard: first group is a calendar year in a date context
        if _first_group_is_date_year(d0, full_text, full_text.find(t0)):
            logger.debug(
                f"    [PAGE {page}] word_444 idx={i} rejected: "
                f"d0={d0!r} looks like a date year"
            )
            continue
        # Date-year guard: last group is a calendar year in a date context
        # e.g. triplet ending in '1983' from DOB '15/08/1983'
        if _last_group_is_date_year(d2, full_text, full_text.find(t2) + len(t2)):
            logger.debug(
                f"    [PAGE {page}] word_444 idx={i} rejected: "
                f"d2={d2!r} looks like a date year"
            )
            continue
        if not _all_same_line([words[i], words[i+1], words[i+2]]):
            continue
        # VID guard: 4th digit group on same TIGHT line → VID fragment.
        # Uses strict Y-tolerance (max 8px, 0.25×h) — same as STEP 1 fix.
        # Also skips suppression when the 4th group is a known VID first
        # group (vid_word_indices already marks those tokens, so this is
        # a belt-and-suspenders check for the cross-line edge case).
        if i + 3 < n:
            d3_next = dig(tok(words[i+3]), 4)
            if d3_next and d3_next != "1947" and i+3 not in vid_word_indices:
                # Strict same-line check
                _w2, _w3 = words[i+2], words[i+3]
                _y2, _y3 = _y_centre(_w2), _y_centre(_w3)
                _tol3 = max(8.0, 0.25 * (_word_height(_w2) + _word_height(_w3)) / 2.0)
                _strict_row = (_y2 is not None and _y3 is not None
                               and abs(_y2 - _y3) <= _tol3)
                if _strict_row:
                    logger.debug(
                        f"    [PAGE {page}] word 4-4-4 idx={i} vetoed: "
                        f"4th group {d3_next!r} on same tight line"
                    )
                    continue
        # Address-fragment guard: if the match area is surrounded by address
        # keywords and no Aadhaar label is immediately nearby, reject.
        combined = d0 + d1 + d2
        # Reject if any two groups are identical — impossible in a real Aadhaar
        if d0 == d1 or d1 == d2 or d0 == d2:
            logger.debug(
                f"    [PAGE {page}] word_444 idx={i} rejected: "
                f"duplicate groups d0={d0} d1={d1} d2={d2}"
            )
            continue
        t0_pos = full_text.find(t0)
        t2_end = full_text.find(t2) + len(t2) if t2 in full_text else t0_pos + 20
        narrow_ctx = full_text[max(0, t0_pos - 40): min(len(full_text), t2_end + 40)]
        if (_group_is_address_num(combined, full_text, t0_pos, t2_end)
                and not _AADHAAR_LABEL_RE.search(narrow_ctx)
                and not _AADHAAR_LABEL_RE.search(full_text)):
            logger.debug(
                f"    [PAGE {page}] word_444 idx={i} rejected: "
                f"address context near {t0!r} {t1!r} {t2!r}"
            )
            continue
        commit_unmasked(combined, [t0, t1, t2], 'word_444')

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3b — Fully-fused 12-digit unmasked token
    # OCR sometimes merges all three 4-digit groups into one 12-digit token
    # e.g. "256863869957" instead of "2568" "6386" "9957".
    #
    # NOTE (v6): the 8+4 and 4+8 fused patterns were REMOVED. They caused
    # false positives — OCR fusing unrelated numbers into a fake 8+4 pair —
    # and the partial masking they required risked covering the visible
    # last-4. Only the clean fully-fused 12-digit case is kept here.
    # ══════════════════════════════════════════════════════════════════════════
    for i in range(n):
        if i in vid_word_indices:
            continue
        t0 = tok(words[i])

        # Fully fused 12-digit token — must be PURELY 12 digits.
        if re.fullmatch(r'\d{12}', t0):
            d12 = dig(t0, 12)
            if d12 and _basic_valid(d12):
                commit_unmasked(d12, [t0], 'word_12_fused')
                continue

    # ══════════════════════════════════════════════════════════════════════════
    # PRE-STEP 4 — Multi-row unmasked sequence guard
    # Tilted card scans cause PaddleOCR to put each 4-digit group on its own
    # Y-line, so Step 3 (_all_same_line) misses them.  Check consecutive
    # lone-4 word indices that span different Y-lines.
    #
    # CONSTRAINTS (v5 fix — prevents false positives from two separate cards):
    #   1. Tokens must be PURE 4-digit strings (no dashes, letters, separators).
    #      e.g. "3-333" is rejected — it is not a clean Aadhaar group token.
    #   2. Max Y-spread: the vertical distance between the topmost and bottommost
    #      token must not exceed 3× the average word height.  This allows
    #      genuinely tilted single-card scans but rejects tokens from completely
    #      separate card sides / separate physical rows.
    # ══════════════════════════════════════════════════════════════════════════
    _lone4_indices: list[int] = []
    for i in range(n):
        if i in vid_word_indices:
            continue
        t = tok(words[i])
        # CONSTRAINT 1: token must be purely numeric (no dashes/letters)
        if not re.fullmatch(r'\d{4}', t):
            continue
        d = dig(t, 4)
        if d and d[0] not in _BAD_FIRST and int(d) > 1999:
            _lone4_indices.append(i)

    for _w in range(len(_lone4_indices) - 2):
        ia, ib, ic = _lone4_indices[_w], _lone4_indices[_w+1], _lone4_indices[_w+2]
        if ib != ia + 1 or ic != ib + 1:
            continue
        if _all_same_line([words[ia], words[ib], words[ic]]):
            continue  # Step 3 already handles same-line case
        if ic + 1 < n and dig(tok(words[ic+1]), 4) and _same_line(words[ic], words[ic+1]):
            continue  # 4th group present → VID fragment

        # CONSTRAINT 2: max Y-spread ≤ 3× average word height
        # Tilted card: groups shift slightly per row but stay close.
        # Two separate card sides: Y-distance is very large.
        ya = _y_centre(words[ia])
        yb = _y_centre(words[ib])
        yc = _y_centre(words[ic])
        if ya is not None and yb is not None and yc is not None:
            avg_h = (
                _word_height(words[ia]) +
                _word_height(words[ib]) +
                _word_height(words[ic])
            ) / 3.0
            y_spread = max(ya, yb, yc) - min(ya, yb, yc)
            max_spread = max(60.0, avg_h * 3.0)
            if y_spread > max_spread:
                logger.debug(
                    f"    [PAGE {page}] word_444_multirow rejected: "
                    f"y_spread={y_spread:.1f} > max_spread={max_spread:.1f} "
                    f"(tokens on separate rows/cards)"
                )
                continue

        da = dig(tok(words[ia]), 4)
        db = dig(tok(words[ib]), 4)
        dc = dig(tok(words[ic]), 4)

        # Reject if any two groups are identical — real Aadhaar groups
        # are always distinct.  e.g. [2592][3333][2592] where first == last
        # is a sure sign of two separate card last-4 values being joined.
        if da == db or db == dc or da == dc:
            logger.debug(
                f"    [PAGE {page}] word_444_multirow rejected: "
                f"duplicate groups da={da} db={db} dc={dc}"
            )
            continue

        combined = da + db + dc
        if not _basic_valid(combined):
            continue
        commit_unmasked(combined, [tok(words[ia]), tok(words[ib]), tok(words[ic])],
                        'word_444_multirow')
        for d_part in [da, db, dc]:
            seen.add(('MASKED', d_part))

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4 — Black-mask lone-4 detection
    # Per-token Y-line check (v4 fix) still applies.
    # v5 adds: year/bad-first guard + wider label window + page fallback.
    # ══════════════════════════════════════════════════════════════════════════
    for i in range(n):
        if i in vid_word_indices:
            continue

        t0 = tok(words[i])
        d4 = dig(t0, 4)
        if not d4:
            continue

        # FIX 1 — reject years and phone suffixes (1947, 1964, 2021 …)
        # Aadhaar numbers never start with 0 or 1; helpline years are ≤ 1999.
        if d4[0] in _BAD_FIRST or int(d4) <= 1999:
            logger.debug(
                f"    [PAGE {page}] lone-4 '{t0}' rejected: "
                f"starts with 0/1 or value ≤ 1999"
            )
            continue

        key = ('MASKED', d4)
        if key in seen:
            continue

        # Per-token VID-line check (v4)
        if _on_vid_line(words[i]):
            logger.debug(
                f"    [PAGE {page}] lone-4 '{t0}' skipped: "
                f"shares Y-line with VID token"
            )
            continue

        # FIX 2 — widen label window from ±5 to ±15; fallback to full page
        ctx_toks = [
            words[j].get("text", "")
            for j in range(max(0, i - 15), min(n, i + 16))
        ]
        ctx_str = " ".join(ctx_toks)
        if not _AADHAAR_LABEL_RE.search(ctx_str):
            if not _AADHAAR_LABEL_RE.search(full_text):
                continue

        # No OTHER 4-digit token on the same Y-line immediately before or after.
        # We check only 4-digit neighbours — an 8-digit neighbour means the first
        # two groups were fused by OCR (e.g. "25686386" + "9957") which is still
        # a masked Aadhaar pattern, not a reason to skip this lone-4.
        prev_ok = True
        if i > 0 and _same_line(words[i-1], words[i]):
            pt = tok(words[i-1])
            if dig(pt, 4):
                prev_ok = False

        next_ok = True
        if i + 1 < n and _same_line(words[i], words[i+1]):
            nt = tok(words[i+1])
            if dig(nt, 4):
                next_ok = False

        if not prev_ok or not next_ok:
            continue

        seen.add(key)
        hits.append(AadhaarHit(
            status='MASKED',
            raw=t0,
            digits=f"XXXX XXXX {d4}",
            source='word_black_mask_lone4',
            page=page, confidence=0.80,
        ))

    return hits


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def detect_aadhaar_on_page(
    words:     list[dict],
    full_text: str,
    page_num:  int,
    seen:      set | None = None,
) -> list[AadhaarHit]:
    """
    Detect Aadhaar numbers on a single OCR page.

    Parameters
    ----------
    words : list[dict]
        Each dict must have:
          "text":    str          — OCR text of the token
          "conf":    float        — OCR confidence (0-1)
          "polygon": list[tuple]  — 4 corner points [(x,y), ...]
    full_text : str
        All OCR word texts joined with spaces.
    page_num : int
        1-based page number.
    seen : set | None
        Optional external deduplication set.  Pass the same set across
        multiple rotation calls for the same page so that VID poison
        found at one rotation is carried into subsequent rotations.
        If None (default) a fresh set is created — backward-compatible.

    Returns
    -------
    list[AadhaarHit]
        UNMASKED → full 12-digit Aadhaar visible  → compliance VIOLATION
        MASKED   → only last-4 digits visible      → compliant
    """
    if seen is None:
        seen = set()

    # Full-text scan first — fast regex, catches clean explicit patterns
    hits = _scan_full_text(full_text, page_num, seen, words=words)

    # Word-token scan — spatial, catches split-token and black-mask cases
    hits += _scan_words(words, page_num, seen, full_text=full_text)

    # ── UNMASKED wins over MASKED for the same last-4 ────────────────────
    # A single-page scan containing both card sides (front + back) can
    # produce a MASKED hit from the front black-box AND an UNMASKED hit
    # from the back full number for the same last-4 digits.
    # Rule: if the full 12-digit number is visible anywhere on this page,
    # drop the MASKED hit for that last-4 — the card is UNMASKED.
    unmasked_last4s = {h.digits[-4:] for h in hits if h.status == "UNMASKED"}
    if unmasked_last4s:
        before = len(hits)
        hits = [
            h for h in hits
            if not (h.status == "MASKED" and h.digits[-4:] in unmasked_last4s)
        ]
        dropped = before - len(hits)
        if dropped:
            logger.debug(
                f"    [PAGE {page_num}] dropped {dropped} MASKED hit(s) "
                f"superseded by UNMASKED detection for last-4: {unmasked_last4s}"
            )

    for h in hits:
        if h.status == "UNMASKED":
            logger.warning(
                f"    [PAGE {page_num}] UNMASKED Aadhaar "
                f"digits={h.digits!r} raw={h.raw!r} "
                f"src={h.source} conf={h.confidence:.2f}"
            )
        elif h.status == "MASKED":
            logger.info(
                f"    [PAGE {page_num}] MASKED "
                f"digits={h.digits!r} src={h.source}"
            )

    return hits