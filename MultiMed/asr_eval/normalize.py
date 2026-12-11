"""Language-aware text normalization and tokenization for ASR scoring.

MultiMed covers five languages. Four of them (English, German, French,
Vietnamese) separate words with spaces; Mandarin Chinese does not. A single
"space out every character" rule therefore turns WER into a character-level
metric for the space-delimited languages, while ASCII-only punctuation
stripping leaves full-width CJK punctuation (，。？) in the Chinese text.

This module keeps the two cases apart:

* ``normalize`` applies Unicode NFKC, lower-casing and removal of every
  Unicode punctuation character (category ``P*``), then collapses whitespace.
* ``tokenize`` returns word tokens for space-delimited languages and
  "mixed" tokens for Chinese: one token per CJK character, while runs of
  Latin letters / digits (e.g. ``CT``, ``HbA1c``) stay a single token. This is the usual Mixed Error Rate convention for
  Mandarin–English code-switched speech, which is common in clinics.

Only the standard library is used.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable, List, Optional

# Languages whose words are not separated by spaces.
CJK_LANGUAGES = {"chinese", "mandarin", "zh", "zh-cn", "zh-tw", "zh-hk", "cmn"}

_CJK_RANGES = (
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0x20000, 0x2FA1F),  # Extensions B-F and supplement
    (0x3040, 0x30FF),  # Hiragana / Katakana (kept as single-char tokens)
)

_WS_RE = re.compile(r"\s+")


def is_cjk_language(language: str) -> bool:
    return language.strip().lower() in CJK_LANGUAGES


def is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def _strip_punctuation(text: str) -> str:
    # Replace punctuation with a space so "word,word" does not merge
    # (hyphens too: "follow-up" -> "follow up", as in Whisper's
    # BasicTextNormalizer). Apostrophes inside a word are removed without a
    # space so that "don't" -> "dont" and "Alzheimer's" -> "alzheimers".
    out = []
    for i, ch in enumerate(text):
        if unicodedata.category(ch).startswith("P"):
            prev_alnum = i > 0 and text[i - 1].isalnum()
            next_alnum = i + 1 < len(text) and text[i + 1].isalnum()
            if ch in "'’" and prev_alnum and next_alnum:
                continue
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def normalize(
    text: Optional[str],
    lowercase: bool = True,
    script_converter: Optional[Callable[[str], str]] = None,
) -> str:
    """Normalize a transcript for scoring.

    ``script_converter`` is an optional callable applied after NFKC, e.g. an
    OpenCC Traditional->Simplified converter, so that a Traditional-Chinese
    reference (Taiwan) and a Simplified-Chinese hypothesis are not scored as
    character substitutions. It is never applied implicitly.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize("NFKC", text)
    if script_converter is not None:
        text = script_converter(text)
    if lowercase:
        text = text.lower()
    text = _strip_punctuation(text)
    return _WS_RE.sub(" ", text).strip()


def tokenize(normalized_text: str, language: str) -> List[str]:
    """Split already-normalized text into scoring tokens."""
    if not normalized_text:
        return []
    if not is_cjk_language(language):
        return normalized_text.split(" ")
    tokens: List[str] = []
    buf: List[str] = []
    for ch in normalized_text:
        if ch.isspace():
            if buf:
                tokens.append("".join(buf))
                buf = []
        elif is_cjk_char(ch):
            if buf:
                tokens.append("".join(buf))
                buf = []
            tokens.append(ch)
        else:
            buf.append(ch)
    if buf:
        tokens.append("".join(buf))
    return tokens


def characters(normalized_text: str, language: str) -> List[str]:
    """Characters used for CER.

    Spaces are dropped for CJK languages (they carry no information there)
    and kept as single separators for space-delimited languages, matching the
    common ``jiwer``/``evaluate`` CER convention.
    """
    if is_cjk_language(language):
        return [ch for ch in normalized_text if not ch.isspace()]
    return list(normalized_text)


def opencc_converter(config: str = "t2s") -> Callable[[str], str]:
    """Return an OpenCC converter if the optional ``opencc`` package exists."""
    try:
        import opencc  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "Script conversion needs the optional 'opencc' package: "
            "pip install opencc-python-reimplemented"
        ) from exc
    return opencc.OpenCC(config).convert
