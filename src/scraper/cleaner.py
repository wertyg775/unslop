"""HTML extraction, boilerplate cleanup, smart chunking, and Stage-2 quality filtering."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import trafilatura
from bs4 import BeautifulSoup

# Stage-2 target window for prose chunks
MIN_WORDS = 200
MAX_WORDS = 700
TARGET_WORDS = 430

def _c(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


A = "['’]"  # straight or curly apostrophe

# Strong AI-slop / corporate cliché detector (case-insensitive, curly-apostrophe aware)
SLOP_PATTERNS: list[re.Pattern[str]] = [
    _c(p)
    for p in [
        r"\bdelv(?:e|es|ed|ing)\b",
        r"\btapestry\b",
        r"\b(?:a |stands? as a )?testament to\b",
        r"\b(?:pivotal|crucial|vital) role\b",
        rf"\bin today{A}s (?:fast[- ]paced|digital|modern)\b",
        r"\bever[- ](?:evolving|changing) (?:landscape|world)\b",
        r"\bgame[- ]changer\b",
        r"\bgentle reminder\b",
        r"\bunlock(?:s|ing)? (?:the |your )?(?:full |true )?potential\b",
        r"\bnavigat(?:e|es|ing) the (?:complexities|intricacies|landscape|world|realm)\b",
        r"\bembark(?:s|ing)? on a (?:journey|quest|adventure)\b",
        r"\bserves as a (?:beacon|reminder|catalyst|cornerstone|testament)\b",
        r"\bunderscores? the (?:importance|need|significance|value)\b",
        r"\bfoster(?:s|ing)? a (?:sense|culture|environment) of\b",
        r"\bshivers? (?:ran|run|running|went) down\b",
        rf"\bbreath (?:i|you|he|she|they|we) (?:didn{A}t|hadn{A}t) (?:know|realize)\b",
        rf"\bit{A}s not just [^\n]{{2,55}}?(?:—|--|,|;)\s*it{A}s\b",
        rf"\b(?:isn{A}t|aren{A}t|wasn{A}t) (?:just|merely|only) [^\n]{{2,55}}?(?:—|--|,|;)\s*(?:it|they){A}",
        rf"\bit{A}s not (?:about )?[^.\n]{{2,55}}\.\s+it{A}s\b",
        r"\bas an ai(?: language model)?\b",
        r"\bi hope this (?:email |message )?finds you well\b",
        r"\bi hope this helps\b",
        rf"\byou{A}re absolutely right\b",
        rf"\blet{A}s (?:dive|jump|delve) (?:right )?in(?:to)?\b",
        r"\b(?:harness|leverag)(?:e|es|ing)? the power\b",
        r"\bindelible mark\b",
        r"\b(?:rich|vibrant) (?:cultural )?(?:heritage|history|tapestry)\b",
        rf"\bwhether you{A}re a (?:seasoned|beginner|novice)\b",
        r"\bthe (?:dance|symphony|interplay|kaleidoscope) of\b",
        r"\bseamless(?:ly)? integrat\w*\b",
    ]
]

# Dangling references to visuals/external embeds that don't exist in plain text
DANGLING_REF_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(?:as )?shown (?:below|above|in the (?:diagram|chart|graph|image|figure|screenshot|picture|table))\b", re.I),
    re.compile(r"\bin the (?:diagram|chart|graph|image|figure|screenshot|picture|comic|video) (?:below|above)\b", re.I),
    re.compile(r"\b(?:see|check out|look at|watch) (?:the |this )?(?:diagram|screenshot|video|comic|chart|graph|figure \d+)\b", re.I),
    re.compile(r"\bclick here\b", re.I),
    re.compile(r"\b(?:below|above) is a (?:diagram|chart|graph|screenshot|comic|picture|video)\b", re.I),
]

# Boilerplate paragraphs to strip before chunking
BOILERPLATE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bsubscribe to (?:my |the )?(?:newsletter|substack|blog|rss|feed|mailing list)\b", re.I),
    re.compile(r"\bsign up for (?:my |the )?(?:newsletter|updates|mailing list)\b", re.I),
    re.compile(r"\bthanks to .* for reading drafts of this\b", re.I),
    re.compile(r"\bdiscuss(?:ion)? on hacker news\b", re.I),
    re.compile(r"\bcomments? on (?:hn|hacker news|reddit|twitter|lobste\.rs)\b", re.I),
    re.compile(r"\ball rights reserved\b", re.I),
    re.compile(r"\bcopyright ©?\s*\d{4}\b", re.I),
    re.compile(r"\bprevious post\b.*\bnext post\b", re.I),
    re.compile(r"\bshare this (?:post|article)\b", re.I),
    re.compile(r"\bfollow me on (?:twitter|x|bluesky|mastodon)\b", re.I),
]


@dataclass
class ExtractedArticle:
    title: str
    date: str | None
    paragraphs: list[str]
    code_char_ratio: float


@dataclass
class ChunkEvaluation:
    passed: bool
    reject_reason: str | None
    word_count: int
    char_count: int
    sentence_count: int
    slop_hits: int
    slop_matched: list[str]
    bullet_ratio: float
    url_ratio: float
    lexical_ttr: float


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _extract_paulgraham(raw_html: str) -> tuple[str | None, list[str]]:
    """Dedicated extractor for Paul Graham's 1990s table-based essay HTML."""
    soup = BeautifulSoup(raw_html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else None

    # PG essays put the main body inside the largest <font> block (usually inside a 435px table)
    fonts = soup.find_all("font")
    best_font = max(fonts, key=lambda f: len(f.get_text(" ", strip=True)), default=None)
    if best_font is None:
        return title, []

    # Strip inline footnote superscripts and replace <br><br> with paragraph breaks
    for sup in best_font.find_all("sup"):
        sup.decompose()
    html_str = str(best_font)
    html_str = re.sub(r"<br\s*/?>\s*<br\s*/?>", "\n\n", html_str, flags=re.I)
    html_str = re.sub(r"</p\s*>", "\n\n", html_str, flags=re.I)
    inner_soup = BeautifulSoup(html_str, "html.parser")
    raw_text = inner_soup.get_text(" ")
    # Collapse hard line-wraps inside paragraphs while preserving double-newline breaks
    paras = []
    for block in re.split(r"\n\s*\n", raw_text):
        p = re.sub(r"\s+", " ", block).strip()
        if p:
            paras.append(p)

    # Drop leading month/year date line (e.g. "July 2023") and trailing Notes/Thanks section
    cleaned: list[str] = []
    for p in paras:
        if re.match(r"^(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}$", p):
            continue
        if re.match(r"^Notes?\s*$", p) or re.match(r"^\[\d+\]\s", p):
            break
        cleaned.append(p)
    return title, cleaned


def _extract_danluu(raw_html: str) -> tuple[str | None, list[str]]:
    """Dedicated extractor for Dan Luu's plain HTML essays."""
    soup = BeautifulSoup(raw_html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else None
    for tag in soup(["script", "style", "nav", "header", "footer", "sup"]):
        tag.decompose()
    paras = []
    for el in soup.find_all(["p", "li", "blockquote"]):
        txt = _normalize_whitespace(el.get_text(" ", strip=True))
        # Fix minor space before punctuation from removed inline tags
        txt = re.sub(r"\s+([.,;:!?])", r"\1", txt)
        if txt:
            paras.append(txt)
    return title, paras


def extract_article(source_id: str, raw_html: str, fallback_title: str | None = None, fallback_date: str | None = None) -> ExtractedArticle:
    """Extract clean title, date, prose paragraphs, and code ratio from raw HTML."""
    # Compute rough code-block character ratio from original HTML before stripping
    soup_measure = BeautifulSoup(raw_html, "html.parser" if source_id == "paulgraham" else "lxml")
    for tag in soup_measure(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    code_chars = sum(len(el.get_text()) for el in soup_measure.find_all("pre"))
    body_chars = max(len(soup_measure.get_text()), 1)
    code_ratio = code_chars / body_chars

    title = fallback_title
    date = fallback_date
    paragraphs: list[str] = []

    if source_id == "paulgraham":
        t, paragraphs = _extract_paulgraham(raw_html)
        title = t or title
    elif source_id == "danluu":
        t, paragraphs = _extract_danluu(raw_html)
        title = t or title
    elif source_id in ("antirez", "poteto_blog", "poteto_x"):
        # RSS description / X article HTML is already clean article content
        for tag in soup_measure.find_all("pre"):
            tag.decompose()
        paragraphs = [
            _normalize_whitespace(p.get_text(" ", strip=True))
            for p in soup_measure.find_all(["p", "blockquote"])
            if p.get_text(strip=True)
        ]
        if not paragraphs:
            text = _normalize_whitespace(soup_measure.get_text("\n"))
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    else:
        meta = trafilatura.extract_metadata(raw_html)
        if meta:
            title = meta.title or title
            date = meta.date or date

        # Remove <pre> code blocks before trafilatura prose extraction so prose chunks stay clean
        cleaned_html = re.sub(r"<pre\b[^>]*>.*?</pre>", "\n", raw_html, flags=re.S | re.I)
        extracted = trafilatura.extract(
            cleaned_html,
            include_comments=False,
            include_tables=False,
            include_links=False,
            include_images=False,
            favor_precision=True,
            deduplicate=True,
        )
        if extracted:
            paragraphs = [_normalize_whitespace(p) for p in extracted.split("\n") if p.strip()]

    # Strip boilerplate paragraphs & repeated leading title
    clean_title = (title or "Untitled").strip()
    filtered_paras: list[str] = []
    for idx, p in enumerate(paragraphs):
        p = re.sub(r"\s+", " ", p).strip()
        if idx == 0 and p.lower() == clean_title.lower():
            continue
        if len(p) < 20 and not p.endswith((".", "?", "!", '"', "'")):
            continue
        if re.match(r"^\(?\s*this (?:blog )?post was adapted from", p, re.I):
            continue
        if any(pat.search(p) for pat in BOILERPLATE_PATTERNS):
            continue
        # Remove inline footnote markers like [1], [2] and collapse stray spaces before punctuation
        p = re.sub(r"\[\d+\]", "", p)
        p = re.sub(r"\s+([.,;:!?])", r"\1", p)
        p = _normalize_whitespace(p)
        if p:
            filtered_paras.append(p)

    return ExtractedArticle(
        title=clean_title,
        date=date,
        paragraphs=filtered_paras,
        code_char_ratio=round(code_ratio, 4),
    )


def chunk_paragraphs(paragraphs: list[str]) -> list[str]:
    """Group paragraphs into coherent 200-700 word chunks without splitting mid-sentence."""
    if not paragraphs:
        return []

    chunks: list[str] = []
    buf: list[str] = []
    buf_words = 0

    for p in paragraphs:
        w = len(p.split())
        if w == 0:
            continue

        # If a single huge paragraph exceeds MAX_WORDS, split at sentence boundaries
        if w > MAX_WORDS:
            if buf:
                chunks.append("\n\n".join(buf))
                buf, buf_words = [], 0
            sentences = re.split(r"(?<=[.!?])\s+", p)
            s_buf: list[str] = []
            s_words = 0
            for s in sentences:
                sw = len(s.split())
                if s_words + sw > TARGET_WORDS and s_words >= MIN_WORDS:
                    chunks.append(" ".join(s_buf))
                    s_buf, s_words = [s], sw
                else:
                    s_buf.append(s)
                    s_words += sw
            if s_buf:
                chunks.append(" ".join(s_buf))
            continue

        # Flush if adding this paragraph would overshoot MAX_WORDS (or if we already hit TARGET_WORDS)
        if buf and (buf_words + w > MAX_WORDS or (buf_words >= TARGET_WORDS and buf_words + w > 550)):
            chunks.append("\n\n".join(buf))
            buf, buf_words = [p], w
        else:
            buf.append(p)
            buf_words += w

    if buf:
        # If final trailing chunk is too short, merge into previous chunk if it stays <= MAX_WORDS
        if buf_words < MIN_WORDS and chunks:
            prev_words = len(chunks[-1].split())
            if prev_words + buf_words <= MAX_WORDS:
                chunks[-1] = chunks[-1] + "\n\n" + "\n\n".join(buf)
                return chunks
        chunks.append("\n\n".join(buf))

    return chunks


def evaluate_chunk(text: str, article_code_ratio: float) -> ChunkEvaluation:
    """Run all Stage-2 quality gates on a candidate prose chunk."""
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    low = text.lower()

    # Sentence count
    sentences = [s for s in re.split(r"[.!?]+(?:\s|$)", text) if len(s.split()) >= 3]
    sentence_count = len(sentences)

    # Slop hits (regexes are case-insensitive & curly-apostrophe aware)
    slop_matched: list[str] = []
    for pat in SLOP_PATTERNS:
        if pat.search(text):
            slop_matched.append(pat.pattern)
    slop_hits = len(slop_matched)

    # Bullet ratio
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    bullet_lines = sum(1 for ln in lines if re.match(r"^(?:[-*•+]|\d+[.)])\s+", ln))
    bullet_ratio = bullet_lines / max(len(lines), 1)

    # URL ratio
    url_tokens = sum(1 for tok in words if "http://" in tok or "https://" in tok or "www." in tok)
    url_ratio = url_tokens / max(word_count, 1)

    # Lexical diversity (simple type-token ratio on alpha words)
    alpha_words = re.findall(r"[a-zA-Z]{2,}", low)
    lexical_ttr = len(set(alpha_words)) / max(len(alpha_words), 1)

    # Alpha character ratio (filters out garbled tables/code/math dumps)
    alpha_chars = sum(c.isalpha() for c in text)
    alpha_char_ratio = alpha_chars / max(char_count, 1)

    reject_reason: str | None = None
    if word_count < MIN_WORDS:
        reject_reason = "too_short"
    elif word_count > MAX_WORDS:
        reject_reason = "too_long"
    elif article_code_ratio > 0.35:
        reject_reason = "code_heavy_article"
    elif alpha_char_ratio < 0.72:
        reject_reason = "low_alpha_ratio"
    elif sentence_count < 4:
        reject_reason = "too_few_sentences"
    elif bullet_ratio > 0.35:
        reject_reason = "bullet_heavy"
    elif url_ratio > 0.03:
        reject_reason = "url_heavy"
    elif any(pat.search(text) for pat in DANGLING_REF_PATTERNS):
        reject_reason = "dangling_visual_ref"
    elif slop_hits > 1:
        reject_reason = "slop_detected"

    return ChunkEvaluation(
        passed=(reject_reason is None),
        reject_reason=reject_reason,
        word_count=word_count,
        char_count=char_count,
        sentence_count=sentence_count,
        slop_hits=slop_hits,
        slop_matched=slop_matched,
        bullet_ratio=round(bullet_ratio, 4),
        url_ratio=round(url_ratio, 4),
        lexical_ttr=round(lexical_ttr, 4),
    )


class ShingleDeduplicator:
    """Fast exact + near-duplicate detector using 5-word shingles."""

    def __init__(self, jaccard_threshold: float = 0.80) -> None:
        self.threshold = jaccard_threshold
        self._exact_hashes: set[str] = set()
        self._shingle_index: dict[str, list[int]] = {}
        self._doc_shingles: list[set[str]] = []

    def is_duplicate(self, text: str) -> bool:
        norm = re.sub(r"\W+", " ", text.lower()).strip()
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in self._exact_hashes:
            return True

        toks = norm.split()
        if len(toks) < 10:
            self._exact_hashes.add(h)
            return False

        shingles = {" ".join(toks[i : i + 5]) for i in range(0, len(toks) - 4, 2)}
        # Candidate lookup via inverted index on sampled shingles
        cand_counts: dict[int, int] = {}
        sample = list(shingles)[::3]
        for sh in sample:
            for doc_idx in self._shingle_index.get(sh, ()):
                cand_counts[doc_idx] = cand_counts.get(doc_idx, 0) + 1

        for doc_idx, hits in cand_counts.items():
            if hits < 3:
                continue
            other = self._doc_shingles[doc_idx]
            inter = len(shingles & other)
            union = len(shingles | other)
            if union > 0 and (inter / union) >= self.threshold:
                return True

        doc_id = len(self._doc_shingles)
        self._exact_hashes.add(h)
        self._doc_shingles.append(shingles)
        for sh in sample:
            self._shingle_index.setdefault(sh, []).append(doc_id)
        return False
