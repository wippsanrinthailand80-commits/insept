"""QRaMola translation for the insept model: plain text <-> QRaMola V2 wire.

Why this exists
---------------
- **V1** (existing insept format, ``src/qramola_kv.py``): ``k1=1^2(1)|k2=4^3(2)``.
  The numbers are random corpus codes with **no word mapping**, so a V1 line
  cannot be translated back into meaning by anyone. It is a format exercise,
  not a language.
- **V2** (this module, ported from the lossless codec in ``qramola-1b``):
  the text itself travels inside the wire, percent-escaped, with a
  superscript byte-length tag::

      V=2|L=th|T=(<len_sup><escaped text>)

  That is genuinely translatable in both directions, byte-for-byte:
  ``decode(encode(text)) == text`` for Thai, emoji, newlines and the wire
  characters ``| = ( ) %`` themselves.

What the model gets
-------------------
1. A deterministic translator (`translate_to_qramola` / `translate_from_qramola`
   / `translate`) that needs no weights at all.
2. Chat-format training pairs (`make_translation_pair`) in both directions,
   consumable directly by `scripts/train_v4.py` / `train_qa_from_scratch.py`
   (build them with `scripts/build_qramola_translation_pairs.py`).

**Not for insept V5:** V5 (see `configs/insept_v5.json`) trains on QRaMola
**V1** lines only (`data/qramola_corpus.txt` mixed as plain-LM, same as V3/V4).
This V2 translator exists for `qramola-1b` compatibility work; do not mix its
pairs into insept training data. Until a model is trained on such pairs it will
only *continue* QRaMola text, not translate it -- same limitation as every
other skill in this repo.
"""
from __future__ import annotations

import re

_VERSION = 2
_HEX = b"0123456789ABCDEF"
_SPECIAL = frozenset(b"%|=()")
_SUP_TO_DIGIT = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
}
_DIGIT_TO_SUP = {v: k for k, v in _SUP_TO_DIGIT.items()}
_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_V1_DETECT_RE = re.compile(
    r"^[A-Za-z0-9_.-]+=\d(?:\^\d+)?(?:\(\d*\))?"
    r"(\|[A-Za-z0-9_.-]+=\d(?:\^\d+)?(?:\(\d*\))?)*$"
)


# --------------------------------------------------------------------------- #
# escaping + superscript length tags (same scheme as qramola-1b V2)
# --------------------------------------------------------------------------- #
def escape(text: str) -> str:
    """Percent-escape every byte outside printable ASCII except %|=()."""
    out = bytearray()
    for byte in text.encode("utf-8"):
        if 0x20 <= byte <= 0x7E and byte not in _SPECIAL:
            out.append(byte)
        else:
            out.extend(b"%" + bytes((_HEX[byte >> 4], _HEX[byte & 0x0F])))
    return out.decode("ascii")


def unescape(value: str) -> str:
    """Inverse of escape(); strict about malformed escapes / UTF-8."""
    data = value.encode("ascii")  # raises if a non-ASCII char slipped through
    out = bytearray()
    i = 0
    while i < len(data):
        if data[i] == 0x25:  # '%'
            if i + 2 >= len(data):
                raise ValueError("truncated percent escape")
            hi, lo = data[i + 1], data[i + 2]
            if hi not in _HEX or lo not in _HEX:
                raise ValueError("invalid percent escape")
            out.append((_HEX.index(hi) << 4) | _HEX.index(lo))
            i += 3
        else:
            out.append(data[i])
            i += 1
    return out.decode("utf-8")


def _superscript(number: int) -> str:
    if number < 0:
        raise ValueError("length marker must be non-negative")
    return "".join(_DIGIT_TO_SUP[d] for d in str(number))


def _from_superscript(text: str) -> int:
    if not text or any(ch not in _SUP_TO_DIGIT for ch in text):
        raise ValueError(f"not a superscript number: {text!r}")
    return int("".join(_SUP_TO_DIGIT[ch] for ch in text))


def _group(payload: str) -> str:
    literal = escape(payload)
    return "(" + _superscript(len(literal)) + literal + ")"


def _parse_group(value: str) -> str:
    if len(value) < 3 or value[0] != "(" or value[-1] != ")":
        raise ValueError(f"expected a QRaMola group, got {value[:40]!r}")
    inner = value[1:-1]
    i = 0
    while i < len(inner) and inner[i] in _SUP_TO_DIGIT:
        i += 1
    if i == 0:
        raise ValueError("group is missing its superscript length marker")
    expected = _from_superscript(inner[:i])
    literal = inner[i:]
    if len(literal) != expected:
        raise ValueError(f"group length mismatch: {len(literal)} != {expected}")
    return unescape(literal)


# --------------------------------------------------------------------------- #
# language tag + detection
# --------------------------------------------------------------------------- #
def detect_lang(text: str) -> str:
    """Coarse th/en/mixed tag for the `L=` field (overridable by callers)."""
    has_thai = any("ก" <= ch <= "๙" for ch in text)
    has_en = any(("a" <= ch.lower() <= "z") for ch in text)
    if has_thai and has_en:
        return "mixed"
    return "th" if has_thai else "en"


def is_qramola_v2(text: str) -> bool:
    return text.strip().startswith("V=2|")


def is_qramola(text: str) -> bool:
    """True for a V2 wire line or a pure V1 line (``k1=1^2(1)|...``)."""
    stripped = text.strip()
    return is_qramola_v2(stripped) or bool(_V1_DETECT_RE.match(stripped))


# --------------------------------------------------------------------------- #
# plain text <-> V2 wire
# --------------------------------------------------------------------------- #
def translate_to_qramola(text: str, *, lang: str | None = None) -> str:
    """Encode plain text as one lossless QRaMola V2 line."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tag = (lang or detect_lang(text)).lower()
    if not _KEY_RE.match(tag):
        raise ValueError(f"lang tag must be an identifier like 'th' or 'en', got {tag!r}")
    return f"V={_VERSION}|L={escape(tag)}|T={_group(text)}"


def decode_qramola(wire: str) -> dict:
    """Decode a V2 wire line to ``{version, lang, text, think, legacy}``.

    Legacy V1 fields appended to a V2 line are returned under ``legacy``
    as raw dicts (they carry no text). A *pure* V1 line has no payload to
    recover and raises ValueError -- use `decode_legacy` to inspect it.
    """
    if not isinstance(wire, str) or not wire.strip():
        raise ValueError("wire must be a non-empty string")
    line = wire.strip()
    if not is_qramola_v2(line):
        raise ValueError(
            "not a QRaMola V2 line (missing 'V=2|'); V1 lines like "
            "'k1=1^2(1)' carry codes only and have no meaning to recover "
            "-- see decode_legacy()"
        )
    result: dict = {"version": None, "lang": None, "text": None, "think": None, "legacy": []}
    seen: set[str] = set()
    for part in line.split("|"):
        key, sep, value = part.partition("=")
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"invalid field: {part[:60]!r}")
        if key in seen:
            raise ValueError(f"duplicate field {key}")
        seen.add(key)
        if key == "V":
            result["version"] = int(value)
        elif key == "L":
            result["lang"] = unescape(value)
        elif key == "T":
            result["text"] = _parse_group(value)
        elif key == "R":
            result["think"] = _parse_group(value)
        elif key in ("C", "B", "M", "H1"):
            # Accepted on the wire but not part of plain-text translation;
            # keep the raw group so callers can see nothing was dropped.
            result[key.lower()] = value
        else:
            result["legacy"].append({"key": key, "raw": value})
    if result["version"] != _VERSION:
        raise ValueError(f"unsupported QRaMola version {result['version']!r}")
    if result["text"] is None or result["lang"] is None:
        raise ValueError("missing mandatory V/L/T fields")
    return result


def translate_from_qramola(wire: str) -> str:
    """Decode a V2 wire line back to the plain text (``<think>`` kept if present)."""
    decoded = decode_qramola(wire)
    out = decoded["text"]
    if decoded.get("think"):
        out += "\n<think>\n" + decoded["think"] + "\n</think>"
    return out


def translate(text: str, *, lang: str | None = None) -> str:
    """Auto-direction translation: QRaMola (V2) -> plain, plain -> QRaMola V2."""
    if is_qramola_v2(text):
        return translate_from_qramola(text)
    return translate_to_qramola(text, lang=lang)


def decode_legacy(wire: str, *, tone_max: int = 99) -> list:
    """Parse a pure V1 line into QRaMolaPair objects (codes only, no meaning)."""
    try:
        from src.qramola_kv import parse_qramola_line
    except ImportError:  # when src/ is on sys.path instead of the repo root
        from qramola_kv import parse_qramola_line  # type: ignore
    return parse_qramola_line(wire.strip(), tone_max=tone_max)


# --------------------------------------------------------------------------- #
# chat training pairs for the model (insept chat format)
# --------------------------------------------------------------------------- #
TRANSLATE_SYSTEM = (
    "You are a QRaMola translator. Translate exactly between plain text "
    "(Thai/English) and QRaMola V2 wire format. Output only the translation, "
    "nothing else. | คุณคือผู้แปล QRaMola แปลตรงไปมาระหว่างข้อความปกติกับ QRaMola V2 เท่านั้น"
)
DIRECTIONS = ("to_qramola", "from_qramola")


def make_translation_pair(text: str, direction: str) -> dict:
    """One chat-format training row: plain text <-> QRaMola V2, both ways."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    if not text or not text.strip():
        raise ValueError("text must be non-empty")
    wire = translate_to_qramola(text)
    # Losslessness is the whole point; refuse to emit a pair that breaks it.
    if translate_from_qramola(wire) != text:
        raise AssertionError("QRaMola round-trip failed; refusing to emit pair")
    source, target = (text, wire) if direction == "to_qramola" else (wire, text)
    return {
        "messages": [
            {"role": "system", "content": TRANSLATE_SYSTEM},
            {"role": "user", "content": source},
            {"role": "assistant", "content": target},
        ],
        "direction": direction,
        "lang": detect_lang(text),
        "source": source,
        "target": target,
    }
