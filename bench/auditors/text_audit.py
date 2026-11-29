"""
bench/auditors/text_audit.py
============================
Text-level accuracy, scale-number (万/億), Japanese era-date, truncation,
negation polarity, and placeholder/wrapper leak checks for ja2en outputs.
"""

import re
import unicodedata
from collections import Counter
from typing import Any

from engine.core import contains_japanese

# Multiplier keywords supported in English or mixed JA-EN output
_EN_SCALE_FACTORS = {
    "trillion": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "million": 1e6,
    "mn": 1e6,
    "thousand": 1e3,
    "oku": 1e8,
    "man": 1e4,
}

_MONTH_WORDS: dict[int, tuple[str, ...]] = {
    1: ("january", "jan"),
    2: ("february", "feb"),
    3: ("march", "mar"),
    4: ("april", "apr"),
    5: ("may",),
    6: ("june", "jun"),
    7: ("july", "jul"),
    8: ("august", "aug"),
    9: ("september", "sep", "sept"),
    10: ("october", "oct"),
    11: ("november", "nov"),
    12: ("december", "dec"),
}

_ORDINAL_WORDS: dict[str, tuple[str, ...]] = {
    "1": ("1", "first", "1st", "q1"),
    "2": ("2", "second", "2nd", "q2"),
    "3": ("3", "third", "3rd", "q3"),
    "4": ("4", "fourth", "4th", "q4"),
    "5": ("5", "fifth", "5th"),
    "6": ("6", "sixth", "6th"),
    "7": ("7", "seventh", "7th"),
    "8": ("8", "eighth", "8th"),
    "9": ("9", "ninth", "9th"),
    "10": ("10", "tenth", "10th"),
    "11": ("11", "eleventh", "11th"),
    "12": ("12", "twelfth", "12th"),
}

_COMPOUND_OKU_MAN_RE = re.compile(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*億\s*(\d+(?:,\d{3})*(?:\.\d+)?)?\s*万?")
_JA_MAN_RE = re.compile(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*万")
_EN_NUM_SCALE_RE = re.compile(
    r"(?:[$¥€£]\s*)?(\d+(?:,\d{3})*(?:\.\d+)?)\s*(trillion|billion|million|thousand|bn|mn|oku|man|[bm](?=\s*(?:yen|jpy|usd|\b)))?",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Applies NFKC Unicode normalization (converting full-width digits/punctuation cleanly)."""
    return unicodedata.normalize("NFKC", text or "")


def parse_scaled_numeric_values(text: str) -> list[float]:
    """
    Extracts numeric values normalized to scalar units, accounting for
    billion/million/thousand, 億/万 compound expressions, and currency formats.
    """
    norm = normalize_text(text)
    values: list[float] = []

    # 1. Compound X億Y万 expressions (if any Japanese scale remained inside output)
    for m in _COMPOUND_OKU_MAN_RE.finditer(norm):
        oku_val = float(m.group(1).replace(",", "")) * 1e8
        man_val = float(m.group(2).replace(",", "")) * 1e4 if m.group(2) else 0.0
        values.append(oku_val + man_val)

    values.extend(float(m.group(1).replace(",", "")) * 1e4 for m in _JA_MAN_RE.finditer(norm))

    # 2. English numeric phrases + optional scale word
    for m in _EN_NUM_SCALE_RE.finditer(norm):
        raw_num = m.group(1).replace(",", "")
        try:
            base = float(raw_num)
        except ValueError:
            continue
        suffix = (m.group(2) or "").strip().lower()
        if suffix in _EN_SCALE_FACTORS:
            values.append(base * _EN_SCALE_FACTORS[suffix])
        elif suffix == "b":
            values.append(base * 1e9)
        elif suffix == "m":
            values.append(base * 1e6)
        else:
            values.append(base)

    return values


def _value_present(expected: float, observed: list[float], rel_tol: float = 0.015) -> bool:
    """Returns True if expected value appears within relative tolerance in observed values."""
    for val in observed:
        if expected == 0:
            if abs(val) < 1e-6:
                return True
        elif abs(val - expected) / abs(expected) <= rel_tol:
            return True
    return False


def check_era_date(text: str, spec: dict[str, Any]) -> bool:
    """Validates preservation of a Japanese era date (either converted Western year or Era+Year)."""
    norm = normalize_text(text).lower()
    era = str(spec["era"]).lower()
    era_year = int(spec["era_year"])
    western_year = int(spec["western_year"])

    western_hit = bool(re.search(rf"(?<!\d){western_year}(?!\d)", norm))
    era_hit = bool(re.search(rf"\b{re.escape(era)}\s*{era_year}\b", norm))
    ja_era_kanji = {"reiwa": "令和", "heisei": "平成", "showa": "昭和"}.get(era, "")
    kanji_hit = bool(ja_era_kanji and f"{ja_era_kanji}{era_year}" in norm)

    if not (western_hit or era_hit or kanji_hit):
        return False

    month = spec.get("month")
    if month is not None:
        month_num = int(month)
        words = _MONTH_WORDS.get(month_num, ())
        month_word_hit = any(re.search(rf"\b{re.escape(w)}\b", norm) for w in words)
        month_num_hit = bool(re.search(rf"(?<!\d)0?{month_num}(?!\d)", norm))
        if not (month_word_hit or month_num_hit):
            return False

    day = spec.get("day")
    if day is not None:
        day_num = int(day)
        day_hit = bool(re.search(rf"(?<!\d)0?{day_num}(?:st|nd|rd|th)?(?!\d)", norm))
        if not day_hit:
            return False

    return True


def check_scalar_tokens(text: str, expected_tokens: list[str]) -> list[str]:
    """Checks that each expected digit/scalar token survives NFKC normalization."""
    norm = normalize_text(text)
    norm_lower = norm.lower()
    compact = norm.replace(",", "")
    missing: list[str] = []

    for tok in expected_tokens:
        clean_tok = normalize_text(tok).replace(",", "")
        # Allow ordinal/quarter English equivalents for single-digit chapter/quarter labels when clear
        if clean_tok in _ORDINAL_WORDS and len(clean_tok) == 1:
            alts = _ORDINAL_WORDS[clean_tok]
            if any(re.search(rf"\b{re.escape(a)}\b", norm_lower) for a in alts):
                continue
        if re.search(rf"(?<!\d){re.escape(clean_tok)}(?!\d)", compact):
            continue
        missing.append(tok)

    return missing


def evaluate_numeric_check(out_text: str, spec: dict[str, Any]) -> bool:
    """Returns True if numeric expectation holds, False on wrong/missing number value."""
    kind = spec.get("kind")
    if kind == "scale_jpy":
        observed = parse_scaled_numeric_values(out_text)
        expected_vals = [float(v) for v in spec.get("expected_values", [])]
        return all(_value_present(ev, observed) for ev in expected_vals)
    if kind == "era_date":
        return check_era_date(out_text, spec)
    if kind == "scalars":
        missing = check_scalar_tokens(out_text, list(spec.get("expected_tokens", [])))
        return len(missing) == 0
    return True


def check_cut_off_output(
    src_text: str,
    out_text: str,
    long_spec: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """
    Detects cut-off or looping translations on non-verbatim English output.
    Returns (is_cut_off, reason_code).
    """
    if not out_text or not out_text.strip():
        return True, "empty_output"

    # Untranslated Japanese chunks are counted under untranslated_text, not cut_off_output
    if out_text.strip() == src_text.strip():
        return False, None

    norm_src = normalize_text(src_text).strip()
    norm_out = normalize_text(out_text).strip()

    if long_spec is not None:
        min_chars = int(long_spec.get("min_output_chars", 160))
        if len(norm_out) < min_chars:
            return True, "below_min_length"
        tail_kw = [k.lower() for k in long_spec.get("tail_keywords_any", [])]
        ends_cleanly = bool(re.search(r"[.!?)'\"”]$", norm_out))
        tail_hit = any(k in norm_out.lower() for k in tail_kw) if tail_kw else True
        if not ends_cleanly and not tail_hit:
            return True, "truncated_tail_clause"

    # Generic check on long paragraphs even without explicit long_spec
    if len(norm_src) >= 220 and not contains_japanese(norm_out):
        if len(norm_out) < int(0.42 * len(norm_src)):
            return True, "severe_length_collapse"

    # Detect repetition loops (3+ identical consecutive 3-word phrases)
    words = norm_out.lower().split()
    if len(words) >= 12:
        trigrams = Counter(" ".join(words[i : i + 3]) for i in range(len(words) - 2))
        most_common_count = trigrams.most_common(1)[0][1]
        if most_common_count >= 4:
            return True, "repetition_loop"

    # Unclosed parentheses/brackets on sentence ending cleanly in source
    if norm_src.endswith(("。", "．", ".", "）", ")")) and len(norm_out) >= 60:
        if norm_out.count("(") > norm_out.count(")") + 1:
            return True, "unclosed_parenthesis"

    return False, None


def check_prohibition_polarity(out_text: str, expected_negation_any: list[str]) -> bool:
    """Returns True if warning/prohibition polarity words survived translation."""
    low = normalize_text(out_text).lower()
    return any(tok.lower() in low for tok in expected_negation_any)


_LEAK_PATTERNS = (
    re.compile(r"\[\[N\d+\]\]"),
    re.compile(r"\[\[GLOSSARY_[A-Z]+\]\]"),
    re.compile(r"</?target>", re.IGNORECASE),
    re.compile(r'\{\s*"text"\s*:'),
    re.compile(r"```"),
    re.compile(r"\uFFFD"),
)


def count_wrapper_or_placeholder_leaks(out_text: str) -> int:
    """Counts leaked placeholder tokens, markdown/JSON wrappers, replacement chars, or stray CJK punct."""
    leaks = 0
    for pat in _LEAK_PATTERNS:
        if pat.search(out_text):
            leaks += 1
    if not contains_japanese(out_text) and any(ch in out_text for ch in ("、", "。", "\u3000")):
        leaks += 1
    return leaks
