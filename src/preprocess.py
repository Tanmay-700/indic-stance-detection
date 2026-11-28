"""Multilingual & social-media preprocessing for Indic and English comments.

Designed for noisy YouTube/social text in Hindi (Devanagari + Hinglish),
Bengali (Bengali script + Banglish), and English.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
import unicodedata

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate


URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.-]+")
BENCHMARK_TAG_RE = re.compile(r"(?<!\w)#semst\b", flags=re.IGNORECASE)
HASHTAG_RE = re.compile(r"#(\w+)", flags=re.UNICODE)
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
REPEAT_CHAR_RE = re.compile(r"([^\W\d_]|[!?.।])\1{2,}", flags=re.UNICODE)
MULTISPACE_RE = re.compile(r"\s+")

# Exclude shared Indic danda punctuation (\u0964-\u0965) used by both Hindi and Bengali.
DEVANAGARI_RE = re.compile(r"[\u0900-\u0963\u0966-\u097F]")
BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
LATIN_RE = re.compile(r"[A-Za-z]")

# Lightweight romanized cues for code-mixed Hinglish / Banglish detection
HINGLISH_CUES = frozenset({
    "hai", "hain", "nahi", "nhi", "kya", "kyu", "kyun", "bahut", "bohot",
    "bhi", "aur", "par", "lekin", "karo", "karna", "hoga", "gaya", "garmi",
    "barish", "dharti", "prithvi", "sarkar", "desh", "logo", "sab", "yeh", "woh",
})
BANGLISH_CUES = frozenset({
    "ami", "tumi", "amra", "koro", "korbo", "hobe", "hocche", "ache", "nei",
    "keno", "kintu", "ebong", "onek", "bhalo", "kharap", "manush", "desh",
    "gorom", "brishti", "prithibi", "poribesh", "jolobayu",
})


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration flags for reproducible text normalization ablations."""

    unicode_form: str = "NFKC"
    replace_urls: bool = True
    replace_mentions: bool = True
    strip_benchmark_tags: bool = True
    split_hashtags: bool = True
    collapse_elongations: bool = True
    lowercase_latin: bool = False
    strip_zero_width: bool = True
    transliterate_romanized: bool = False


def detect_script(text: str) -> str:
    """Classify dominant script/language family (`hi`, `bn`, `hi-latn`, `bn-latn`, `en`, `mixed`)."""
    if not text:
        return "unknown"
    dev_cnt = len(DEVANAGARI_RE.findall(text))
    ben_cnt = len(BENGALI_RE.findall(text))
    lat_cnt = len(LATIN_RE.findall(text))

    if dev_cnt > 0 and ben_cnt == 0:
        return "hi-mixed" if lat_cnt > dev_cnt else "hi"
    if ben_cnt > 0 and dev_cnt == 0:
        return "bn-mixed" if lat_cnt > ben_cnt else "bn"
    if dev_cnt > 0 and ben_cnt > 0:
        return "mixed"

    tokens = set(re.findall(r"[a-z]+", text.lower()))
    if tokens & HINGLISH_CUES:
        return "hi-latn"
    if tokens & BANGLISH_CUES:
        return "bn-latn"
    return "en" if lat_cnt > 0 else "other"


def maybe_transliterate_romanized(text: str, script_tag: str) -> str:
    """Optionally transliterate detected Hinglish/Banglish Roman tokens to native script."""
    if script_tag == "hi-latn":
        return transliterate(text, sanscript.ITRANS, sanscript.DEVANAGARI)
    if script_tag == "bn-latn":
        return transliterate(text, sanscript.ITRANS, sanscript.BENGALI)
    return text


def _split_hashtag(match: re.Match[str]) -> str:
    tag = match.group(1).replace("_", " ")
    return CAMEL_RE.sub(" ", tag)


def normalize_text(text: str, config: PreprocessConfig | None = None) -> str:
    """Clean and normalize social media / YouTube comment text while preserving stance cues."""
    if config is None:
        config = PreprocessConfig()
    if text is None:
        return ""

    out = html.unescape(str(text))
    if config.strip_zero_width:
        out = out.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "").replace("\ufeff", "")
    if config.unicode_form:
        out = unicodedata.normalize(config.unicode_form, out)
    if config.replace_urls:
        out = URL_RE.sub(" <URL> ", out)
    if config.replace_mentions:
        out = MENTION_RE.sub(" <USER> ", out)
    if config.strip_benchmark_tags:
        out = BENCHMARK_TAG_RE.sub(" ", out)
    if config.split_hashtags:
        out = HASHTAG_RE.sub(_split_hashtag, out)
    if config.collapse_elongations:
        # Collapse 3+ repeated characters down to 2 so emphasis remains without vocabulary explosion.
        out = REPEAT_CHAR_RE.sub(r"\1\1", out)
    if config.transliterate_romanized:
        tag = detect_script(out)
        if tag in {"hi-latn", "bn-latn"}:
            out = maybe_transliterate_romanized(out, tag)
    if config.lowercase_latin:
        out = out.lower()

    return MULTISPACE_RE.sub(" ", out).strip()
