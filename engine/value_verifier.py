"""
engine/value_verifier.py
========================
Semantic value-based verifier for Japanese <-> English translations.

Parses structured values (compound Japanese/Arabic/full-width/kanji numerals,
Japanese era dates, calendar dates, quarters, signs, accounting markers,
currencies, percentages, and SI/digital units) using exact Decimal arithmetic,
then compares meanings rather than raw digit strings.

Produces a 3-tier verdict to avoid the false-positive revert trap of 63cf8bf..1dafbfe:
  - VERIFIED_OK:        All values match semantically.
  - NEEDS_CHECK:        Non-blocking warning (keep translation, warn user, do not cache as verified).
  - DEFINITE_MISMATCH:  Provably wrong value/date/sign/currency/unit (revert, block cache, report reason).

Privacy guarantee: Issue fields (`expected`, `found`, `message`) emit canonical
ASCII representations only (never raw Japanese source prose).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum


class Verdict(str, Enum):
    VERIFIED_OK = "VERIFIED_OK"
    NEEDS_CHECK = "NEEDS_CHECK"
    DEFINITE_MISMATCH = "DEFINITE_MISMATCH"


@dataclass(frozen=True)
class VerificationIssue:
    code: str
    severity: Verdict
    expected: str = ""
    found: str = ""
    message: str = ""
    location: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "expected": self.expected,
            "found": self.found,
            "message": self.message,
            "location": self.location,
        }


@dataclass(frozen=True)
class ParsedValue:
    kind: str  # money | percent | unit | date | quarter | quantity
    canonical: str
    amount: Decimal | None = None
    currency: str = ""
    dimension: str = ""
    base_amount: Decimal | None = None
    year: int | None = None
    month: int | None = None
    day: int | None = None
    quarter: int | None = None
    sign_explicit: bool = False
    ambiguous_sign: bool = False
    raw_digits: str = ""
    span: tuple[int, int] = (0, 0)


@dataclass
class VerificationReport:
    verdict: Verdict
    issues: list[VerificationIssue] = field(default_factory=list)
    source_values: list[ParsedValue] = field(default_factory=list)
    target_values: list[ParsedValue] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True unless there is a definite mismatch (NEEDS_CHECK keeps fluent prose)."""
        return self.verdict != Verdict.DEFINITE_MISMATCH

    def summary(self) -> str:
        if not self.issues:
            return "VERIFIED_OK"
        parts = [f"{i.code}({i.severity.value}): {i.message}" for i in self.issues]
        return "; ".join(parts)

    def __iter__(self):
        # Backwards compatibility for callers unpacking: valid, missing = report
        yield self.passed
        yield self.missing

    def __getitem__(self, index: int):
        return (self.passed, self.missing)[index]


# ── Normalization ──────────────────────────────────────────────────────────

_ERA_LIGATURES = str.maketrans(
    {
        "\u32ff": "令和",
        "\u337b": "平成",
        "\u337c": "昭和",
        "\u337d": "大正",
        "\u337e": "明治",
    }
)

_WIDTH_AND_SIGN_MAP = str.maketrans(
    {
        "０": "0",
        "１": "1",
        "２": "2",
        "３": "3",
        "４": "4",
        "５": "5",
        "６": "6",
        "７": "7",
        "８": "8",
        "９": "9",
        "．": ".",
        "，": ",",
        "％": "%",
        "－": "-",
        "−": "-",
        "﹣": "-",
        "‐": "-",
        "＋": "+",
        "／": "/",
        "￥": "¥",
        "＄": "$",
        "　": " ",
        "Ａ": "A",
        "Ｂ": "B",
        "Ｃ": "C",
        "Ｄ": "D",
        "Ｅ": "E",
        "Ｆ": "F",
        "Ｇ": "G",
        "Ｈ": "H",
        "Ｉ": "I",
        "Ｊ": "J",
        "Ｋ": "K",
        "Ｌ": "L",
        "Ｍ": "M",
        "Ｎ": "N",
        "Ｏ": "O",
        "Ｐ": "P",
        "Ｑ": "Q",
        "Ｒ": "R",
        "Ｓ": "S",
        "Ｔ": "T",
        "Ｕ": "U",
        "Ｖ": "V",
        "Ｗ": "W",
        "Ｘ": "X",
        "Ｙ": "Y",
        "Ｚ": "Z",
        "ａ": "a",
        "ｂ": "b",
        "ｃ": "c",
        "ｄ": "d",
        "ｅ": "e",
        "ｆ": "f",
        "ｇ": "g",
        "ｈ": "h",
        "ｉ": "i",
        "ｊ": "j",
        "ｋ": "k",
        "ｌ": "l",
        "ｍ": "m",
        "ｎ": "n",
        "ｏ": "o",
        "ｐ": "p",
        "ｑ": "q",
        "ｒ": "r",
        "ｓ": "s",
        "ｔ": "t",
        "ｕ": "u",
        "ｖ": "v",
        "ｗ": "w",
        "ｘ": "x",
        "ｙ": "y",
        "ｚ": "z",
    }
)

_JP_ERA_BASE: dict[str, int] = {
    "令和": 2018,
    "reiwa": 2018,
    "平成": 1988,
    "heisei": 1988,
    "昭和": 1925,
    "showa": 1925,
    "大正": 1911,
    "taisho": 1911,
    "明治": 1867,
    "meiji": 1867,
}

_KANJI_DIGITS: dict[str, int] = {
    "〇": 0,
    "零": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

_KANJI_SMALL_UNITS: dict[str, int] = {"十": 10, "百": 100, "千": 1000}
_KANJI_LARGE_UNITS: dict[str, Decimal] = {
    "万": Decimal("10000"),
    "億": Decimal("100000000"),
    "兆": Decimal("1000000000000"),
}

_EN_SCALES: dict[str, Decimal] = {
    "hundred": Decimal("100"),
    "thousand": Decimal("1000"),
    "k": Decimal("1000"),
    "million": Decimal("1000000"),
    "m": Decimal("1000000"),
    "billion": Decimal("1000000000"),
    "b": Decimal("1000000000"),
    "trillion": Decimal("1000000000000"),
    "t": Decimal("1000000000000"),
}

_MONTH_MAP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_AMBIGUOUS_MONTH_WORDS = {"may", "march", "june", "april", "august"}

_ORDINAL_WORDS: dict[str, int] = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}

_CURRENCY_PREFIX_MAP = {
    "$": "USD",
    "USD": "USD",
    "¥": "JPY",
    "JPY": "JPY",
    "€": "EUR",
    "EUR": "EUR",
    "£": "GBP",
    "GBP": "GBP",
}
_CURRENCY_SUFFIX_MAP = {
    "円": "JPY",
    "yen": "JPY",
    "jpy": "JPY",
    "dollars": "USD",
    "dollar": "USD",
    "usd": "USD",
    "euros": "EUR",
    "euro": "EUR",
    "eur": "EUR",
    "pounds": "GBP",
    "pound": "GBP",
    "gbp": "GBP",
}

# Case-sensitive unit definitions: (dimension, multiplier_to_base)
_UNIT_DEFS: dict[str, tuple[str, Decimal]] = {
    "mm": ("length", Decimal("0.001")),
    "cm": ("length", Decimal("0.01")),
    "m": ("length", Decimal("1")),
    "km": ("length", Decimal("1000")),
    "mg": ("mass", Decimal("0.001")),
    "g": ("mass", Decimal("1")),
    "kg": ("mass", Decimal("1000")),
    "t": ("mass", Decimal("1000000")),
    "ton": ("mass", Decimal("1000000")),
    "tons": ("mass", Decimal("1000000")),
    "tonne": ("mass", Decimal("1000000")),
    "tonnes": ("mass", Decimal("1000000")),
    "mL": ("volume", Decimal("0.001")),
    "ml": ("volume", Decimal("0.001")),
    "L": ("volume", Decimal("1")),
    "l": ("volume", Decimal("1")),
    "TB": ("data_byte", Decimal("1000000000000")),
    "GB": ("data_byte", Decimal("1000000000")),
    "MB": ("data_byte", Decimal("1000000")),
    "KB": ("data_byte", Decimal("1000")),
    "kB": ("data_byte", Decimal("1000")),
    "B": ("data_byte", Decimal("1")),
    "Tb": ("data_bit", Decimal("1000000000000")),
    "Gb": ("data_bit", Decimal("1000000000")),
    "Mb": ("data_bit", Decimal("1000000")),
    "Kb": ("data_bit", Decimal("1000")),
    "kb": ("data_bit", Decimal("1000")),
    "b": ("data_bit", Decimal("1")),
    "Tbps": ("bitrate", Decimal("1000000000000")),
    "Gbps": ("bitrate", Decimal("1000000000")),
    "Mbps": ("bitrate", Decimal("1000000")),
    "Kbps": ("bitrate", Decimal("1000")),
    "kbps": ("bitrate", Decimal("1000")),
    "bps": ("bitrate", Decimal("1")),
    "pt": ("points", Decimal("1")),
    "ポイント": ("points", Decimal("1")),
}

_JP_QUANTIFIER_CONTEXT = set("円万億兆年月日時分秒社名人件回台個倍割点歳階ページ本枚社")
_IDENTIFIER_RE = re.compile(r"https?://\S+|\b[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+\b|\[\[N\d+\]\]|\[\[GLOSSARY_[A-Z]+\]\]")

_MONTH_NAMES_ALT = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_ORD_WORDS_ALT = "|".join(_ORDINAL_WORDS.keys())

_JP_ERA_RE = re.compile(
    r"(令和|平成|昭和|大正|明治)\s*(元|\d{1,2}|[〇一二三四五六七八九十]+)\s*年"
    r"(?:\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*日)?)?"
)
_EN_ERA_RE = re.compile(
    r"\b(Reiwa|Heisei|Showa|Taisho|Meiji)\s+(元|\d{1,2})(?:\s*\(\s*(\d{4})\s*\))?\b",
    re.IGNORECASE,
)
_JP_FULL_DATE_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_JP_YM_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月")
_JP_MD_RE = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_JP_Y_RE = re.compile(r"(?<!\d)(\d{4})\s*年")
_ISO_DATE_RE = re.compile(r"(?<![A-Za-z0-9])(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?![A-Za-z0-9])")
_EN_MDY_RE = re.compile(
    rf"\b({_MONTH_NAMES_ALT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,\s*(\d{{4}}))?\b",
    re.IGNORECASE,
)
_EN_DMY_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAMES_ALT})\.?(?:\s*,?\s*(\d{{4}}))?\b",
    re.IGNORECASE,
)
_EN_MY_RE = re.compile(rf"\b({_MONTH_NAMES_ALT})\.?\s+(\d{{4}})\b", re.IGNORECASE)
_EN_M_ONLY_RE = re.compile(rf"\b({_MONTH_NAMES_ALT})\b", re.IGNORECASE)
_DATE_PREP_RE = re.compile(r"\b(?:in|by|on|of|from|since|until|during|early|mid|late)\s+$")
_JP_M_RE = re.compile(r"(?<!\d)(\d{1,2})\s*月")
_JP_Q_RE = re.compile(r"第\s*([1-4一二三四])\s*四半期")
_EN_Q_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:Q([1-4])|([1-4])Q)(?![A-Za-z0-9])"
    r"|\b(first|second|third|fourth|1st|2nd|3rd|4th)\s+quarter\b",
    re.IGNORECASE,
)
_CURR_PRE_RE = re.compile(
    r"(?<![A-Za-z0-9])(USD|JPY|EUR|GBP|\$|¥|€|£)\s*"
    r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
    r"(?:\s*(trillion|billion|million|thousand|hundred|T|B|M|k)(?![A-Za-z0-9]))?",
    re.IGNORECASE,
)
_EN_SCALE_TAIL_RE = re.compile(
    r"^\s*(trillion|billion|million|thousand|hundred|T|B|M|k)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_UNIT_TAIL_RE = re.compile(
    r"^\s*(Tbps|Gbps|Mbps|Kbps|kbps|bps|tonnes|tonne|tons|ton|TB|GB|MB|KB|kB|Tb|Gb|Mb|Kb|kb|km|cm|mm|kg|mg|mL|ml|pt|m|g|t|L|l|B|b|ポイント)(?![A-Za-z0-9])"
)
_PCT_TAIL_RE = re.compile(r"^\s*(?:%|percent\b|パーセント)", re.IGNORECASE)
_CURR_TAIL_RE = re.compile(
    r"^\s*(円|yen\b|JPY\b|dollars?\b|USD\b|euros?\b|EUR\b|pounds?\b|GBP\b)",
    re.IGNORECASE,
)
_ORD_SUFFIX_RE = re.compile(r"^(?:st|nd|rd|th)\b", re.IGNORECASE)
_FOUR_DIGIT_RE = re.compile(r"\d{4}")
_ORD_WORD_RE = re.compile(rf"\b({_ORD_WORDS_ALT})\b", re.IGNORECASE)


def _normalize_text(text: str) -> str:
    return text.translate(_ERA_LIGATURES).translate(_WIDTH_AND_SIGN_MAP)


def _fmt_decimal(val: Decimal | None) -> str:
    if val is None:
        return ""
    norm = val.normalize()
    s = format(norm, "f")
    return s if s != "-0" else "0"


def _mask_identifiers(text: str) -> str:
    return _IDENTIFIER_RE.sub(lambda m: " " * (m.end() - m.start()), text)


def _is_consumed(used: list[bool], start: int, end: int) -> bool:
    return any(used[start:end])


def _mark_consumed(used: list[bool], start: int, end: int) -> None:
    for idx in range(start, end):
        used[idx] = True


def _parse_sign_prefix(text: str, start: int) -> tuple[int, bool, bool, int]:
    """
    Checks immediately preceding sign marker before `start`.
    Returns (sign_multiplier, sign_explicit, ambiguous_sign, span_start).
    """
    idx = start
    while idx > 0 and text[idx - 1] == " ":
        idx -= 1
    if idx == 0:
        return 1, False, False, start
    ch = text[idx - 1]
    if ch == "-" or ch == "▲":
        return -1, True, False, idx - 1
    if ch == "+":
        return 1, True, False, idx - 1
    if ch == "△":
        return -1, True, True, idx - 1
    return 1, False, False, start


def _to_decimal(num_str: str) -> Decimal | None:
    try:
        return Decimal(num_str.replace(",", ""))
    except InvalidOperation:
        return None


def _parse_jp_numeral_at(text: str, pos: int) -> tuple[Decimal, int, str, bool] | None:
    """
    Compositional parser for a Japanese/mixed numeral starting at `pos`.
    Handles Arabic digits with commas/decimals, Kanji digits (zero through nine),
    small units (十百千), and compound large units (万億兆), e.g.:
      3億5,000万 -> 350000000
      三億五千万 -> 350000000
      1万2千     -> 12000
      20.5億     -> 2050000000
    Returns (value, end_pos, ascii_digits_sample, has_kanji_or_large).
    """
    n = len(text)
    i = pos
    total = Decimal(0)
    section = Decimal(0)
    current_str = ""
    current_val: Decimal | None = None
    saw_any = False
    has_kanji = False
    has_large = False
    ascii_digits = ""
    token_count = 0

    def _flush_current() -> Decimal:
        nonlocal current_str, current_val
        if current_val is not None:
            v = current_val
        elif current_str:
            v = Decimal(current_str.replace(",", ""))
        else:
            v = Decimal(0)
        current_str = ""
        current_val = None
        return v

    while i < n:
        ch = text[i]
        if ch.isdigit():
            if not current_str and current_val is None:
                pass
            if current_val is not None:
                # e.g. shouldn't happen in normal text, stop cleanly
                break
            current_str += ch
            if not ascii_digits:
                ascii_digits = ch
            else:
                # capture leading contiguous digits only
                if i > 0 and text[i - 1].isdigit():
                    ascii_digits += ch
            saw_any = True
            token_count += 1
            i += 1
        elif ch == "," and current_str and i + 1 < n and text[i + 1].isdigit():
            current_str += ","
            i += 1
        elif ch == "." and current_str and "." not in current_str and i + 1 < n and text[i + 1].isdigit():
            current_str += "."
            i += 1
        elif ch in _KANJI_DIGITS:
            if current_str:
                break
            digit = _KANJI_DIGITS[ch]
            current_val = Decimal(digit) if current_val is None else current_val * 10 + digit
            has_kanji = True
            saw_any = True
            token_count += 1
            i += 1
        elif ch in _KANJI_SMALL_UNITS:
            unit = Decimal(_KANJI_SMALL_UNITS[ch])
            v = _flush_current()
            if v == 0:
                v = Decimal(1)
            section += v * unit
            has_kanji = True
            saw_any = True
            token_count += 1
            i += 1
        elif ch in _KANJI_LARGE_UNITS:
            unit = _KANJI_LARGE_UNITS[ch]
            v = _flush_current()
            section += v
            if section == 0:
                break
            total += section * unit
            section = Decimal(0)
            has_large = True
            saw_any = True
            token_count += 1
            i += 1
        else:
            break

    if not saw_any:
        return None

    total += section + _flush_current()
    # Guard against bare single kanji digits inside prose words like 一般/一部/十分
    if has_kanji and not has_large and token_count == 1:
        next_ch = text[i] if i < n else ""
        if next_ch not in _JP_QUANTIFIER_CONTEXT and next_ch != "%":
            return None
    if has_kanji and not has_large:
        # e.g. 十分 ("enough") must not parse as 10
        end_slice = text[pos:i]
        if end_slice == "十" and i < n and text[i] == "分":
            return None
        if end_slice == "一" and i < n and text[i] in "定般部旦緒斉方":
            return None

    return total, i, ascii_digits or _fmt_decimal(total), (has_kanji or has_large)


def _parse_era_number(raw: str) -> int | None:
    if raw == "元":
        return 1
    if raw.isdigit():
        return int(raw)
    res = _parse_jp_numeral_at(raw, 0)
    if res and res[1] == len(raw):
        return int(res[0])
    return None


def extract_values(text: str) -> list[ParsedValue]:
    """Extracts typed, normalized semantic values from Japanese or English text."""
    norm = _normalize_text(text)
    masked = _mask_identifiers(norm)
    n = len(masked)
    used = [False] * n
    values: list[ParsedValue] = []

    def _add(val: ParsedValue) -> None:
        values.append(val)
        _mark_consumed(used, val.span[0], val.span[1])

    # 1. Japanese era dates: 令和6年4月1日, 令和元年5月1日, 平成30年, Reiwa 6 (2024)
    for m in _JP_ERA_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        era_num = _parse_era_number(m.group(2))
        if era_num is None:
            continue
        year = _JP_ERA_BASE[m.group(1)] + era_num
        month = int(m.group(3)) if m.group(3) else None
        day = int(m.group(4)) if m.group(4) else None
        canon = f"{year:04d}"
        if month is not None:
            canon += f"-{month:02d}"
        if day is not None:
            canon += f"-{day:02d}"
        _add(
            ParsedValue(
                kind="date",
                canonical=canon,
                year=year,
                month=month,
                day=day,
                raw_digits=str(era_num),
                span=(m.start(), m.end()),
            )
        )

    for m in _EN_ERA_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        era_num = _parse_era_number(m.group(2))
        if era_num is None:
            continue
        year = _JP_ERA_BASE[m.group(1).lower()] + era_num
        # If parenthetical matches the resolved Gregorian year, consume both as one date.
        _add(
            ParsedValue(
                kind="date",
                canonical=f"{year:04d}",
                year=year,
                raw_digits=str(year),
                span=(m.start(), m.end()),
            )
        )

    # 2. Numeric calendar dates (Japanese 年/月/日 and ISO/slash dates)
    for m in _JP_FULL_DATE_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            _add(
                ParsedValue(
                    kind="date",
                    canonical=f"{y:04d}-{mo:02d}-{d:02d}",
                    year=y,
                    month=mo,
                    day=d,
                    raw_digits=f"{y}-{mo}-{d}",
                    span=(m.start(), m.end()),
                )
            )

    for m in _JP_YM_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            _add(
                ParsedValue(
                    kind="date",
                    canonical=f"{y:04d}-{mo:02d}",
                    year=y,
                    month=mo,
                    raw_digits=f"{y}-{mo}",
                    span=(m.start(), m.end()),
                )
            )

    for m in _JP_MD_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        mo, d = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            _add(
                ParsedValue(
                    kind="date",
                    canonical=f"{mo:02d}-{d:02d}",
                    month=mo,
                    day=d,
                    raw_digits=f"{mo}/{d}",
                    span=(m.start(), m.end()),
                )
            )

    for m in _JP_Y_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        y = int(m.group(1))
        _add(ParsedValue(kind="date", canonical=f"{y:04d}", year=y, raw_digits=str(y), span=(m.start(), m.end())))

    for m in _ISO_DATE_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            _add(
                ParsedValue(
                    kind="date",
                    canonical=f"{y:04d}-{mo:02d}-{d:02d}",
                    year=y,
                    month=mo,
                    day=d,
                    raw_digits=f"{y}-{mo}-{d}",
                    span=(m.start(), m.end()),
                )
            )

    # 3. English month-based dates (strict boundaries + context anchoring for ambiguous words)
    for m in _EN_MDY_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        mo = _MONTH_MAP[m.group(1).lower()]
        d = int(m.group(2))
        y = int(m.group(3)) if m.group(3) else None
        if 1 <= d <= 31:
            canon = f"{y:04d}-{mo:02d}-{d:02d}" if y is not None else f"{mo:02d}-{d:02d}"
            _add(
                ParsedValue(
                    kind="date",
                    canonical=canon,
                    year=y,
                    month=mo,
                    day=d,
                    raw_digits=str(d),
                    span=(m.start(), m.end()),
                )
            )

    for m in _EN_DMY_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        d = int(m.group(1))
        mo = _MONTH_MAP[m.group(2).lower()]
        y = int(m.group(3)) if m.group(3) else None
        if 1 <= d <= 31:
            canon = f"{y:04d}-{mo:02d}-{d:02d}" if y is not None else f"{mo:02d}-{d:02d}"
            _add(
                ParsedValue(
                    kind="date",
                    canonical=canon,
                    year=y,
                    month=mo,
                    day=d,
                    raw_digits=str(d),
                    span=(m.start(), m.end()),
                )
            )

    for m in _EN_MY_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        mo = _MONTH_MAP[m.group(1).lower()]
        y = int(m.group(2))
        _add(
            ParsedValue(
                kind="date",
                canonical=f"{y:04d}-{mo:02d}",
                year=y,
                month=mo,
                raw_digits=f"{y}-{mo}",
                span=(m.start(), m.end()),
            )
        )

    # Standalone month names (strict word boundary; ambiguous words require date preposition)
    for m in _EN_M_ONLY_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        raw_word = m.group(1)
        lower_word = raw_word.lower()
        if lower_word in _AMBIGUOUS_MONTH_WORDS:
            prefix = masked[max(0, m.start() - 16) : m.start()].lower()
            if not _DATE_PREP_RE.search(prefix):
                continue
        mo = _MONTH_MAP[lower_word]
        _add(ParsedValue(kind="date", canonical=f"M{mo:02d}", month=mo, raw_digits=str(mo), span=(m.start(), m.end())))

    # Standalone Japanese month N月
    for m in _JP_M_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        mo = int(m.group(1))
        if 1 <= mo <= 12:
            _add(
                ParsedValue(
                    kind="date", canonical=f"M{mo:02d}", month=mo, raw_digits=str(mo), span=(m.start(), m.end())
                )
            )

    # 4. Quarters: 第1四半期, Q1, 1Q, first quarter, 1st quarter
    for m in _JP_Q_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        q_raw = m.group(1)
        q = int(q_raw) if q_raw.isdigit() else _KANJI_DIGITS[q_raw]
        _add(ParsedValue(kind="quarter", canonical=f"Q{q}", quarter=q, raw_digits=str(q), span=(m.start(), m.end())))

    for m in _EN_Q_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        q_str = m.group(1) or m.group(2)
        if q_str:
            q = int(q_str)
        else:
            w = m.group(3).lower()
            q = int(w[0]) if w[0].isdigit() else _ORDINAL_WORDS[w]
        _add(ParsedValue(kind="quarter", canonical=f"Q{q}", quarter=q, raw_digits=str(q), span=(m.start(), m.end())))

    # 5. Currency-prefixed English/symbol values: $1,000, ¥350,000,000, USD 50 million
    for m in _CURR_PRE_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        currency = _CURRENCY_PREFIX_MAP.get(m.group(1).upper(), _CURRENCY_PREFIX_MAP.get(m.group(1), ""))
        num_s = m.group(2) + (f".{m.group(3)}" if m.group(3) else "")
        amt = _to_decimal(num_s)
        if amt is None:
            continue
        if m.group(4):
            amt *= _EN_SCALES[m.group(4).lower()]
        sign_mult, sign_exp, amb_sign, s_start = _parse_sign_prefix(masked, m.start())
        amt *= sign_mult
        _add(
            ParsedValue(
                kind="money",
                canonical=f"{currency} {_fmt_decimal(amt)}",
                amount=amt,
                currency=currency,
                sign_explicit=sign_exp,
                ambiguous_sign=amb_sign,
                raw_digits=m.group(2).replace(",", ""),
                span=(s_start, m.end()),
            )
        )

    # 6. Compound Japanese / mixed numerals followed by currency, percent, points, or units
    i = 0
    while i < n:
        if used[i]:
            i += 1
            continue
        ch = masked[i]
        if not (ch.isdigit() or ch in _KANJI_DIGITS or ch in _KANJI_SMALL_UNITS):
            i += 1
            continue
        # Ensure not mid-identifier alphanumeric word
        if i > 0 and masked[i - 1].isascii() and masked[i - 1].isalpha():
            i += 1
            continue

        parsed = _parse_jp_numeral_at(masked, i)
        if parsed is None:
            i += 1
            continue
        amt, end_pos, ascii_raw, has_jp_scale = parsed
        if _is_consumed(used, i, end_pos):
            i = end_pos
            continue

        # Check English scale suffix if no Japanese large unit was consumed (e.g. "350 million", "42M", "500k")
        tail = masked[end_pos:]
        consumed_end = end_pos
        en_scale_m = _EN_SCALE_TAIL_RE.match(tail)
        # Disambiguate "500 MB" / "32 GB" / "100 km" / "500 kg" (unit takes precedence over single-letter k/M/B/T!)
        unit_m = _UNIT_TAIL_RE.match(tail)
        if unit_m:
            unit_key = unit_m.group(1)
            dim, mult = _UNIT_DEFS[unit_key]
            sign_mult, sign_exp, amb_sign, s_start = _parse_sign_prefix(masked, i)
            signed_amt = amt * sign_mult
            base_amt = signed_amt * mult
            _add(
                ParsedValue(
                    kind="unit",
                    canonical=f"{_fmt_decimal(base_amt)} [{dim}]",
                    amount=signed_amt,
                    dimension=dim,
                    base_amount=base_amt,
                    sign_explicit=sign_exp,
                    ambiguous_sign=amb_sign,
                    raw_digits=ascii_raw,
                    span=(s_start, end_pos + unit_m.end()),
                )
            )
            i = consumed_end + unit_m.end()
            continue

        if en_scale_m and not has_jp_scale:
            scale_word = en_scale_m.group(1).lower()
            amt *= _EN_SCALES[scale_word]
            consumed_end = end_pos + en_scale_m.end()
            tail = masked[consumed_end:]

        sign_mult, sign_exp, amb_sign, s_start = _parse_sign_prefix(masked, i)
        amt *= sign_mult

        # Percent suffix
        pct_m = _PCT_TAIL_RE.match(tail)
        if pct_m:
            _add(
                ParsedValue(
                    kind="percent",
                    canonical=f"{_fmt_decimal(amt)}%",
                    amount=amt,
                    sign_explicit=sign_exp,
                    ambiguous_sign=amb_sign,
                    raw_digits=ascii_raw,
                    span=(s_start, consumed_end + pct_m.end()),
                )
            )
            i = consumed_end + pct_m.end()
            continue

        # Currency suffix (円, yen, JPY, USD, dollars, EUR, euros, GBP, pounds)
        curr_m = _CURR_TAIL_RE.match(tail)
        if curr_m:
            currency = _CURRENCY_SUFFIX_MAP[curr_m.group(1).lower()]
            _add(
                ParsedValue(
                    kind="money",
                    canonical=f"{currency} {_fmt_decimal(amt)}",
                    amount=amt,
                    currency=currency,
                    sign_explicit=sign_exp,
                    ambiguous_sign=amb_sign,
                    raw_digits=ascii_raw,
                    span=(s_start, consumed_end + curr_m.end()),
                )
            )
            i = consumed_end + curr_m.end()
            continue

        # Skip trailing ordinal suffix on English numbers (1st, 2nd, 3rd, 4th)
        ord_m = _ORD_SUFFIX_RE.match(tail)
        if ord_m:
            consumed_end += ord_m.end()

        # Check if bare 4-digit year (1900-2099) -> keep as date(year) so it matches 令和N年 / 2024年
        if not sign_exp and not has_jp_scale and not ord_m and _FOUR_DIGIT_RE.fullmatch(masked[i:consumed_end]):
            yr = int(masked[i:consumed_end])
            if 1900 <= yr <= 2099:
                _add(
                    ParsedValue(
                        kind="date",
                        canonical=f"{yr:04d}",
                        year=yr,
                        raw_digits=str(yr),
                        span=(i, consumed_end),
                    )
                )
                i = consumed_end
                continue

        _add(
            ParsedValue(
                kind="quantity",
                canonical=_fmt_decimal(amt),
                amount=amt,
                sign_explicit=sign_exp,
                ambiguous_sign=amb_sign,
                raw_digits=ascii_raw,
                span=(s_start, consumed_end),
            )
        )
        i = consumed_end

    # 7. Spelled-out English ordinals (excluding sentence-opener discourse markers like "First, ...")
    for m in _ORD_WORD_RE.finditer(masked):
        if _is_consumed(used, m.start(), m.end()):
            continue
        before = masked[: m.start()].rstrip()
        after = masked[m.end() :]
        # Discourse opener at start of text/sentence followed by comma: "First, ..."
        is_sentence_start = (not before) or before.endswith((".", "!", "?"))
        if is_sentence_start and after.startswith(","):
            continue
        val_num = Decimal(_ORDINAL_WORDS[m.group(1).lower()])
        _add(
            ParsedValue(
                kind="quantity",
                canonical=_fmt_decimal(val_num),
                amount=val_num,
                raw_digits=str(int(val_num)),
                span=(m.start(), m.end()),
            )
        )

    values.sort(key=lambda v: v.span[0])
    return values


# ── Comparison & 3-Tier Verdict ────────────────────────────────────────────


def _dates_match(s: ParsedValue, t: ParsedValue) -> bool:
    if s.year is not None and t.year is not None and s.year != t.year:
        return False
    if s.month is not None and t.month is not None and s.month != t.month:
        return False
    if s.day is not None and t.day is not None and s.day != t.day:
        return False
    return (
        (s.year is not None) == (t.year is not None)
        and (s.month is not None) == (t.month is not None)
        and (s.day is not None) == (t.day is not None)
    )


def _exact_match(s: ParsedValue, t: ParsedValue) -> bool:
    if s.kind != t.kind:
        return False
    if s.kind == "date":
        return _dates_match(s, t)
    if s.kind == "quarter":
        return s.quarter == t.quarter
    if s.kind == "money":
        return s.currency == t.currency and s.amount == t.amount
    if s.kind == "percent":
        return s.amount == t.amount
    if s.kind == "unit":
        return s.dimension == t.dimension and s.base_amount == t.base_amount
    if s.kind == "quantity":
        return s.amount == t.amount
    return False


def _classify_near_mismatch(s: ParsedValue, t: ParsedValue) -> tuple[str, Verdict, str] | None:
    """Identifies specific semantic error when source `s` fails exact match against candidate `t`."""
    if s.kind == "money" and t.kind == "money":
        if s.amount is not None and t.amount is not None:
            if s.currency != t.currency and abs(s.amount) == abs(t.amount):
                return (
                    "CURRENCY_MISMATCH",
                    Verdict.DEFINITE_MISMATCH,
                    f"Currency changed from {s.currency} to {t.currency}",
                )
            if s.currency == t.currency and abs(s.amount) == abs(t.amount) and s.amount != t.amount:
                if s.ambiguous_sign:
                    return (
                        "AMBIGUOUS_SIGN",
                        Verdict.NEEDS_CHECK,
                        f"Ambiguous accounting sign changed: {s.canonical} -> {t.canonical}",
                    )
                return ("SIGN_MISMATCH", Verdict.DEFINITE_MISMATCH, f"Sign flipped: {s.canonical} -> {t.canonical}")
            if s.currency == t.currency:
                return (
                    "SCALE_MISMATCH",
                    Verdict.DEFINITE_MISMATCH,
                    f"Amount/scale mismatch: {s.canonical} vs {t.canonical}",
                )
    if s.kind == "percent" and t.kind == "percent":
        if s.amount is not None and t.amount is not None and abs(s.amount) == abs(t.amount) and s.amount != t.amount:
            if s.ambiguous_sign:
                return (
                    "AMBIGUOUS_SIGN",
                    Verdict.NEEDS_CHECK,
                    f"Ambiguous accounting sign changed: {s.canonical} -> {t.canonical}",
                )
            return ("SIGN_MISMATCH", Verdict.DEFINITE_MISMATCH, f"Percent sign flipped: {s.canonical} -> {t.canonical}")
    if s.kind == "percent" and t.kind == "quantity" and s.amount == t.amount:
        return ("PERCENT_MISMATCH", Verdict.DEFINITE_MISMATCH, f"Percent unit dropped: {s.canonical} -> {t.canonical}")
    if s.kind == "unit" and t.kind == "unit":
        if (
            s.amount is not None
            and t.amount is not None
            and abs(s.amount) == abs(t.amount)
            and (s.dimension != t.dimension or s.base_amount != t.base_amount)
        ):
            return ("UNIT_MISMATCH", Verdict.DEFINITE_MISMATCH, f"Unit mismatch: {s.canonical} vs {t.canonical}")
    if s.kind == "date" and t.kind == "date":
        if (s.month is not None and s.day is not None) and (t.month is not None and t.day is not None):
            if s.month == t.day and s.day == t.month and s.month != s.day:
                return ("DATE_SWAP", Verdict.DEFINITE_MISMATCH, f"Month/day swapped: {s.canonical} vs {t.canonical}")
        if (
            (s.month is not None and s.month == t.month)
            or (s.day is not None and s.day == t.day)
            or (s.year is not None and s.year != t.year)
        ):
            return ("DATE_MISMATCH", Verdict.DEFINITE_MISMATCH, f"Date mismatch: {s.canonical} vs {t.canonical}")
    if s.kind == "quarter" and t.kind == "quarter" and s.quarter != t.quarter:
        return ("QUARTER_MISMATCH", Verdict.DEFINITE_MISMATCH, f"Quarter mismatch: {s.canonical} vs {t.canonical}")
    if s.kind == "quantity" and t.kind == "quantity":
        if s.amount is not None and t.amount is not None and abs(s.amount) == abs(t.amount) and s.amount != t.amount:
            if s.ambiguous_sign:
                return (
                    "AMBIGUOUS_SIGN",
                    Verdict.NEEDS_CHECK,
                    f"Ambiguous accounting sign changed: {s.canonical} -> {t.canonical}",
                )
            return ("SIGN_MISMATCH", Verdict.DEFINITE_MISMATCH, f"Sign flipped: {s.canonical} -> {t.canonical}")
    return None


def verify_translation_values(
    source_text: str,
    target_text: str,
    direction: str = "ja2en",
) -> VerificationReport:
    """
    Compares semantic values extracted from `source_text` and `target_text`.
    Returns a VerificationReport with 3-tier verdict (VERIFIED_OK, NEEDS_CHECK, DEFINITE_MISMATCH).
    """
    src_vals = extract_values(source_text)
    tgt_vals = extract_values(target_text)

    if not src_vals and not tgt_vals:
        return VerificationReport(verdict=Verdict.VERIFIED_OK, source_values=[], target_values=[])

    src_matched = [False] * len(src_vals)
    tgt_matched = [False] * len(tgt_vals)

    # Pass 1: Exact semantic matches
    for si, sv in enumerate(src_vals):
        for ti, tv in enumerate(tgt_vals):
            if not tgt_matched[ti] and _exact_match(sv, tv):
                src_matched[si] = True
                tgt_matched[ti] = True
                break

    issues: list[VerificationIssue] = []
    missing_legacy: list[str] = []
    added_legacy: list[str] = []

    # Pass 2: Pair unmatched source values with nearest unmatched target candidate for crisp diagnostics
    for si, sv in enumerate(src_vals):
        if src_matched[si]:
            continue
        best_ti = None
        best_info = None
        for ti, tv in enumerate(tgt_vals):
            if tgt_matched[ti]:
                continue
            info = _classify_near_mismatch(sv, tv)
            if info is not None:
                best_ti = ti
                best_info = info
                break
        if best_ti is not None and best_info is not None:
            tv = tgt_vals[best_ti]
            code, sev, msg = best_info
            src_matched[si] = True
            tgt_matched[best_ti] = True
            issues.append(
                VerificationIssue(code=code, severity=sev, expected=sv.canonical, found=tv.canonical, message=msg)
            )
            if sev == Verdict.DEFINITE_MISMATCH:
                missing_legacy.append(sv.raw_digits or sv.canonical)
                added_legacy.append(tv.raw_digits or tv.canonical)
            continue

        # Check if money value matched bare quantity without currency word (NEEDS_CHECK instead of hard fail)
        if sv.kind == "money":
            bare_idx = next(
                (
                    ti
                    for ti, tv in enumerate(tgt_vals)
                    if not tgt_matched[ti] and tv.kind == "quantity" and tv.amount == sv.amount
                ),
                None,
            )
            if bare_idx is not None:
                tv = tgt_vals[bare_idx]
                src_matched[si] = True
                tgt_matched[bare_idx] = True
                issues.append(
                    VerificationIssue(
                        code="MISSING_CURRENCY",
                        severity=Verdict.NEEDS_CHECK,
                        expected=sv.canonical,
                        found=tv.canonical,
                        message=f"Value matched but currency omitted: {sv.canonical} -> {tv.canonical}",
                    )
                )
                continue

        # Totally missing value from target
        issues.append(
            VerificationIssue(
                code="MISSING_VALUE",
                severity=Verdict.DEFINITE_MISMATCH,
                expected=sv.canonical,
                found="(missing)",
                message=f"Expected value not found in translation: {sv.canonical}",
            )
        )
        missing_legacy.append(sv.raw_digits or sv.canonical)

    # Pass 3: Unmatched target-only values (allow duplicate year inside e.g. "Reiwa 6 (2024)")
    matched_years = {sv.year for si, sv in enumerate(src_vals) if src_matched[si] and sv.kind == "date" and sv.year}
    for ti, tv in enumerate(tgt_vals):
        if tgt_matched[ti]:
            continue
        if tv.kind == "date" and tv.month is None and tv.day is None and tv.year in matched_years:
            continue
        issues.append(
            VerificationIssue(
                code="EXTRA_VALUE",
                severity=Verdict.NEEDS_CHECK,
                expected="(none)",
                found=tv.canonical,
                message=f"Extra numeric value appeared in translation: {tv.canonical}",
            )
        )
        added_legacy.append(tv.raw_digits or tv.canonical)

    if any(i.severity == Verdict.DEFINITE_MISMATCH for i in issues):
        verdict = Verdict.DEFINITE_MISMATCH
    elif any(i.severity == Verdict.NEEDS_CHECK for i in issues):
        verdict = Verdict.NEEDS_CHECK
    else:
        verdict = Verdict.VERIFIED_OK

    return VerificationReport(
        verdict=verdict,
        issues=issues,
        source_values=src_vals,
        target_values=tgt_vals,
        missing=missing_legacy,
        added=added_legacy,
    )
