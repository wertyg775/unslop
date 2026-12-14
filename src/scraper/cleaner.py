"""HTML extraction, boilerplate cleanup, smart chunking, and Stage-2 quality filtering."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import trafilatura
from bs4 import BeautifulSoup

from data.prose_metrics import score_prose

# Stage-2 target window for prose chunks
MIN_WORDS = 200
MAX_WORDS = 700
TARGET_WORDS = 430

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
    strong_slop_hits: int
    weak_slop_hits: int
    slop_hits: int
    slop_per_1k: float
    weighted_slop_per_1k: float
    slop_matched: list[str]
    weak_matched: list[str]
    bullet_ratio: float
    bold_lead_bullets: int
    header_count: int
    em_dash_per_1k: float
    tricolon_per_1k: float
    has_sycophantic_opener: bool
    has_wrapup_ending: bool
    url_ratio: float
    lexical_ttr: float
    distinct_2: float

    def to_quality_dict(self) -> dict:
        return {
            "sentence_count": self.sentence_count,
            "strong_slop_hits": self.strong_slop_hits,
            "weak_slop_hits": self.weak_slop_hits,
            "slop_hits": self.slop_hits,
            "slop_per_1k": self.slop_per_1k,
            "weighted_slop_per_1k": self.weighted_slop_per_1k,
            "slop_matched": self.slop_matched,
            "weak_matched": self.weak_matched,
            "bullet_ratio": self.bullet_ratio,
            "bold_lead_bullets": self.bold_lead_bullets,
            "header_count": self.header_count,
            "em_dash_per_1k": self.em_dash_per_1k,
            "tricolon_per_1k": self.tricolon_per_1k,
            "has_sycophantic_opener": self.has_sycophantic_opener,
            "has_wrapup_ending": self.has_wrapup_ending,
            "url_ratio": self.url_ratio,
            "lexical_ttr": self.lexical_ttr,
            "distinct_2": self.distinct_2,
        }


# Section-heading sentinel used internally between extraction and chunking
_SEC_PREFIX = "@@SEC@@ "

_LIST_ITEM_RE = re.compile(r"^(?:[-*•+]|\d+[.)]|[a-zA-Z]\))\s+")

_DANGLING_OPENER_RE = re.compile(
    r"^(?:"
    r"But\b|Then\b|Anyway\b|However\b|Yet\b|Still\b|Because\b|Therefore\b|Thus\b|Hence\b|"
    r"So[,—–\s]|Also[,—–\s]|"
    r"That(?:'s|\s+is|\s+was|\s+means)\b|"
    r"This\s+(?:is\s+why|again|means|makes|was\s+also|also)\b|"
    r"It\s+(?:also|too)\b|"
    r"Those\s+\w+\s+then\b"
    r")",
)

_ROUNDUP_TITLE_RE = re.compile(
    r"\b(?:shorts\s+for|links\s+for|link\s+dump|roundup|digest)\b",
    re.I,
)

# Lowercase identifiers / technical nouns that legitimately begin a sentence
_VALID_LOWERCASE_START_RE = re.compile(
    r"^(?:age|iOS|iPadOS|macOS|tvOS|watchOS|eBPF|k8s|npm|git|ssh|curl|grep|awk|sed|"
    r"strace|tcpdump|perf|dstat|netstat|netcat|ngrep|wireshark|govulncheck|io-ts|pstack|"
    r"comptime|x509|crypto/|http|https|systemd|tmux|vim|nvim|fzf|jq|rg|fd|bat|uv|pip|"
    r"docker|nix|rustc|cargo|go\b|python|ruby|node|zig|awk|bash|zsh|fish|sql|sqlite|redis)\b"
)


def _is_list_item(p: str) -> bool:
    return bool(_LIST_ITEM_RE.match(p.strip()))


def _is_section_header(p: str) -> bool:
    return p.startswith(_SEC_PREFIX)


def _strip_sec(p: str) -> str:
    return p[len(_SEC_PREFIX) :].strip() if p.startswith(_SEC_PREFIX) else p


def _unwrap_html_for_extraction(raw_html: str) -> str:
    """Remove <pre>, tag h2/h3 headings, and collapse hard line-wraps inside prose tags."""
    soup = BeautifulSoup(raw_html, "lxml")
    for pre in soup.find_all("pre"):
        pre.decompose()
    for h in soup.find_all(["h2", "h3"]):
        txt = re.sub(r"\s+", " ", h.get_text(" ", strip=True)).strip()
        if txt:
            h.string = f"{_SEC_PREFIX}{txt}"
    for tag in soup.find_all(["p", "li", "blockquote"]):
        for node in tag.find_all(string=True):
            s = str(node)
            if "\n" in s or "\r" in s:
                node.replace_with(re.sub(r"[\r\n]+", " ", s))
    return str(soup)


def merge_wrapped_paragraphs(paragraphs: list[str], source_id: str = "") -> list[str]:
    """Join lines split mid-sentence by hard-wrapped HTML/RSS/markdown sources."""
    if not paragraphs or source_id == "poteto_x":
        return list(paragraphs)

    merged: list[str] = []
    for raw_p in paragraphs:
        p = raw_p.strip()
        if not p:
            continue
        if not merged:
            merged.append(p)
            continue

        prev = merged[-1]
        if _is_section_header(prev) or _is_section_header(p) or _is_list_item(p):
            merged.append(p)
            continue

        # Check if `prev` looks like an unfinished sentence (no terminal punctuation / colon)
        prev_stripped = prev.rstrip()
        ends_terminal = bool(re.search(r'[.!?…:"\'”’)\]]$', prev_stripped))
        # Short standalone subheading without commas/semicolons shouldn't merge into next paragraph
        looks_like_heading = (
            len(prev_stripped) < 75
            and "," not in prev_stripped
            and ";" not in prev_stripped
            and not prev_stripped.endswith(("-", "–", "—"))
            and bool(re.match(r"^[A-Z0-9]", prev_stripped))
            and bool(re.match(r"^[A-Z]", p))
        )
        ends_continuation_punct = prev_stripped.endswith((",", ";"))
        next_starts_lower = bool(re.match(r"^[a-z]", p))

        if (not ends_terminal and not looks_like_heading and next_starts_lower) or (
            ends_continuation_punct and not _is_list_item(prev)
        ):
            merged[-1] = f"{prev_stripped} {p}"
        else:
            merged.append(p)
    return merged


# Scrape boilerplate that must not be learned as "voice": dynomight's related-post footer
# ("Title · tag tag" lines) and Bits about Money's newsletter sign-off.
_FOOTER_LINKS_RE = re.compile(r"(?:\n\n[^\n]{3,140} · [A-Za-z][^\n]{0,80})+\s*$")
_BAM_SIGNOFF_RE = re.compile(
    r"\n*Want more essays in your inbox\?\s*\n+\s*I write about the intersection of tech and finance, "
    r"approximately monthly\. It[’']s free\.\s*$"
)


def strip_trailing_boilerplate(text: str) -> str:
    """Remove trailing scrape boilerplate (related-post footers, newsletter sign-offs) from a chunk."""
    text = _FOOTER_LINKS_RE.sub("", text)
    text = _BAM_SIGNOFF_RE.sub("", text)
    return text.rstrip()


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

        # Unwrap hard-wrapped <p>/<li>/<blockquote> lines, tag h2/h3 headers, and strip <pre>
        cleaned_html = _unwrap_html_for_extraction(raw_html)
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

    # Merge any residual mid-sentence wrapped lines before filtering
    paragraphs = merge_wrapped_paragraphs(paragraphs, source_id=source_id)

    # Strip boilerplate paragraphs & repeated leading title
    clean_title = (title or "Untitled").strip()
    filtered_paras: list[str] = []
    for idx, p in enumerate(paragraphs):
        is_sec = _is_section_header(p)
        body = _strip_sec(p)
        body = re.sub(r"\s+", " ", body).strip()
        if idx == 0 and body.lower() == clean_title.lower():
            continue
        if not is_sec and len(body) < 20 and not body.endswith((".", "?", "!", '"', "'")):
            continue
        if re.match(r"^\(?\s*this (?:blog )?post was adapted from", body, re.I):
            continue
        if any(pat.search(body) for pat in BOILERPLATE_PATTERNS):
            continue
        # Remove inline footnote markers like [1], [2] and collapse stray spaces before punctuation
        body = re.sub(r"\[\d+\]", "", body)
        body = re.sub(r"\s+([.,;:!?])", r"\1", body)
        body = _normalize_whitespace(body)
        if body:
            filtered_paras.append(f"{_SEC_PREFIX}{body}" if is_sec else body)

    # Final merge pass in case boilerplate stripping exposed nothing broken
    filtered_paras = merge_wrapped_paragraphs(filtered_paras, source_id=source_id)

    return ExtractedArticle(
        title=clean_title,
        date=date,
        paragraphs=filtered_paras,
        code_char_ratio=round(code_ratio, 4),
    )


def _chunk_single_section(paragraphs: list[str]) -> list[str]:
    """Chunk one coherent section into 200-700 word blocks, respecting headings & lists."""
    if not paragraphs:
        return []

    # 1. Group consecutive list items with their preceding lead-in paragraph into atomic units
    #    Each unit is (is_section_header, is_list_block, list_of_plain_paragraphs, word_count)
    units: list[tuple[bool, bool, list[str], int]] = []
    i = 0
    n = len(paragraphs)
    while i < n:
        p = paragraphs[i]
        if _is_section_header(p):
            plain = _strip_sec(p)
            units.append((True, False, [plain], len(plain.split())))
            i += 1
            continue

        if _is_list_item(p):
            items: list[str] = []
            while i < n and _is_list_item(paragraphs[i]):
                items.append(_strip_sec(paragraphs[i]))
                i += 1
            # Pull preceding short lead-in paragraph into this list unit if present
            if units and not units[-1][0] and not units[-1][1]:
                prev_ps = units[-1][2]
                prev_w = units[-1][3]
                if len(prev_ps) == 1 and (prev_ps[0].endswith(":") or prev_w <= 45):
                    lead_in = units.pop()[2]
                    combined = lead_in + items
                    units.append((False, False, combined, sum(len(x.split()) for x in combined)))
                    continue
            units.append((False, True, items, sum(len(x.split()) for x in items)))
            continue

        plain = _strip_sec(p)
        units.append((False, False, [plain], len(plain.split())))
        i += 1

    # 2. Pack units into 200-700 word chunks
    chunks: list[str] = []
    buf: list[str] = []
    buf_words = 0

    for is_sec, is_orphan_list, ps, w in units:
        if w == 0:
            continue

        # Handle an oversized single paragraph (> MAX_WORDS) at sentence boundaries
        if len(ps) == 1 and w > MAX_WORDS:
            if buf:
                chunks.append("\n\n".join(buf))
                buf, buf_words = [], 0
            sentences = re.split(r"(?<=[.!?])\s+", ps[0])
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

        # Prefer flushing right BEFORE a section heading once buf is a solid chunk
        if buf and is_sec and buf_words >= 280:
            chunks.append("\n\n".join(buf))
            buf, buf_words = list(ps), w
            continue

        # Never start a new chunk on an orphan list block: attach to buf if it fits, else drop
        if is_orphan_list:
            if buf and buf_words + w <= MAX_WORDS:
                buf.extend(ps)
                buf_words += w
            elif buf:
                # Attach as many list items as fit if buf has room, otherwise skip orphan tail
                for item in ps:
                    iw = len(item.split())
                    if buf_words + iw <= MAX_WORDS:
                        buf.append(item)
                        buf_words += iw
                    else:
                        break
            continue

        # Standard flush decision, with anaphora lookahead to avoid dangling-opener starts
        would_flush = bool(
            buf and (buf_words + w > MAX_WORDS or (buf_words >= TARGET_WORDS and buf_words + w > 550))
        )
        if would_flush:
            # If the incoming paragraph starts with a dangling connector and still fits <= MAX_WORDS,
            # absorb it into the current chunk so the next chunk starts cleanly.
            first_para = ps[0]
            if _DANGLING_OPENER_RE.match(first_para) and buf_words + w <= MAX_WORDS:
                buf.extend(ps)
                buf_words += w
            else:
                chunks.append("\n\n".join(buf))
                buf, buf_words = list(ps), w
        else:
            buf.extend(ps)
            buf_words += w

    if buf:
        if buf_words < MIN_WORDS and chunks:
            prev_words = len(chunks[-1].split())
            if prev_words + buf_words <= MAX_WORDS:
                chunks[-1] = chunks[-1] + "\n\n" + "\n\n".join(buf)
                return chunks
        chunks.append("\n\n".join(buf))

    return chunks


def chunk_paragraphs(paragraphs: list[str], title: str = "") -> list[str]:
    """Group paragraphs into coherent 200-700 word chunks without mid-sentence or mid-list splits."""
    if not paragraphs:
        return []

    # Split anthology / roundup posts (e.g., Dynomight "Shorts for August") on section headers
    # so unrelated mini-essays are never glued into a single chunk.
    if title and _ROUNDUP_TITLE_RE.search(title):
        sections: list[list[str]] = []
        cur: list[str] = []
        for p in paragraphs:
            if _is_section_header(p) and cur:
                sections.append(cur)
                cur = [p]
            else:
                cur.append(p)
        if cur:
            sections.append(cur)
        out: list[str] = []
        for sec in sections:
            out.extend(_chunk_single_section(sec))
        return out

    return _chunk_single_section(paragraphs)


def evaluate_chunk(text: str, article_code_ratio: float, source_id: str = "") -> ChunkEvaluation:
    """Run all Stage-2 quality gates on a candidate prose chunk using unified data.prose_metrics."""
    pm = score_prose(text)
    words = text.split()
    word_count = pm.word_count
    char_count = pm.char_count

    # Sentence count
    sentences = [s for s in re.split(r"[.!?]+(?:\s|$)", text) if len(s.split()) >= 3]
    sentence_count = len(sentences)

    # URL ratio
    url_tokens = sum(1 for tok in words if "http://" in tok or "https://" in tok or "www." in tok)
    url_ratio = url_tokens / max(word_count, 1)

    # Alpha character ratio (filters out garbled tables/code/math dumps)
    alpha_chars = sum(c.isalpha() for c in text)
    alpha_char_ratio = alpha_chars / max(char_count, 1)

    stripped_start = text.lstrip()
    first_para = stripped_start.split("\n\n", 1)[0].strip()
    is_lowercase_subheading = (
        source_id == "jvns"
        and "\n\n" in stripped_start
        and len(first_para) <= 110
        and not first_para.endswith((".", ","))
    )
    starts_mid_list = _is_list_item(stripped_start)
    starts_mid_sentence = (
        source_id != "poteto_x"
        and not is_lowercase_subheading
        and bool(re.match(r"^[a-z]", stripped_start))
        and not bool(_VALID_LOWERCASE_START_RE.match(stripped_start))
    )

    reject_reason: str | None = None
    if word_count < MIN_WORDS:
        reject_reason = "too_short"
    elif word_count > MAX_WORDS:
        reject_reason = "too_long"
    elif starts_mid_list:
        reject_reason = "starts_mid_list"
    elif starts_mid_sentence:
        reject_reason = "starts_mid_sentence"
    elif article_code_ratio > 0.35:
        reject_reason = "code_heavy_article"
    elif alpha_char_ratio < 0.72:
        reject_reason = "low_alpha_ratio"
    elif sentence_count < 4:
        reject_reason = "too_few_sentences"
    elif pm.bullet_line_ratio > 0.35:
        reject_reason = "bullet_heavy"
    elif url_ratio > 0.03:
        reject_reason = "url_heavy"
    elif any(pat.search(text) for pat in DANGLING_REF_PATTERNS):
        reject_reason = "dangling_visual_ref"
    elif pm.strong_slop_hits > 1:
        reject_reason = "slop_detected"

    return ChunkEvaluation(
        passed=(reject_reason is None),
        reject_reason=reject_reason,
        word_count=word_count,
        char_count=char_count,
        sentence_count=sentence_count,
        strong_slop_hits=pm.strong_slop_hits,
        weak_slop_hits=pm.weak_slop_hits,
        slop_hits=pm.slop_hits,
        slop_per_1k=pm.slop_per_1k,
        weighted_slop_per_1k=pm.weighted_slop_per_1k,
        slop_matched=pm.slop_matched,
        weak_matched=pm.weak_matched,
        bullet_ratio=pm.bullet_line_ratio,
        bold_lead_bullets=pm.bold_lead_bullets,
        header_count=pm.header_count,
        em_dash_per_1k=pm.em_dash_per_1k,
        tricolon_per_1k=pm.tricolon_per_1k,
        has_sycophantic_opener=pm.has_sycophantic_opener,
        has_wrapup_ending=pm.has_wrapup_ending,
        url_ratio=round(url_ratio, 4),
        lexical_ttr=pm.ttr,
        distinct_2=pm.distinct_2,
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
