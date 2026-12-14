"""Per-prompt quality checks: leaks, first person, specifics recall, shared n-grams with the source chunk."""

from __future__ import annotations

import re
from typing import Any

from data.prompt_synthesis.spec import (
    MAX_SHARED_NGRAM,
    MIN_SPECIFICS_RECALL,
    max_prompt_words_for_chunk,
    ratio_cap_for_style,
)

# ---------------------------------------------------------------------------
# Constants: leak terms, domains, stopwords, forbidden style/meta/pronoun patterns
# ---------------------------------------------------------------------------

LEAK_TERMS: tuple[str, ...] = (
    "will larson", "larson", "lethain",
    "dan luu", "danluu",
    "salvatore sanfilippo", "sanfilippo", "antirez",
    "mitchell hashimoto", "hashimoto", "mitchellh",
    "julia evans", "jvns",
    "filippo valsorda", "valsorda", "filippo",
    "paul graham", "paulgraham",
    "dynomight",
    "patrick mckenzie", "mckenzie", "patio11", "kalzumeus",
    "bits about money", "bitsaboutmoney",
    "lauren tan", "poteto",
)

LEAK_DOMAINS: tuple[str, ...] = (
    "lethain.com",
    "danluu.com",
    "antirez.com",
    "mitchellh.com",
    "jvns.ca",
    "filippo.io",
    "paulgraham.com",
    "dynomight.net",
    "kalzumeus.com",
    "bitsaboutmoney.com",
    "poteto.dev",
    "no.lol",
)

_LEAK_STRIP_RE = re.compile(
    r"(?:" + "|".join(re.escape(t) for t in sorted(LEAK_TERMS, key=len, reverse=True)) + r")",
    re.I,
)

SHORT_URL_RE = re.compile(
    r"(?:https?://)?(?:t\.co|pic\.twitter\.com|bit\.ly|tinyurl\.com|youtu\.be)/\S+",
    re.I,
)
FULL_URL_RE = re.compile(r"https?://\S+", re.I)

META_RE = re.compile(
    r"\b(?:rewrite this|rephrase this|this passage|the passage|this excerpt|the excerpt|"
    r"original author|original post|in the style of|user prompt:|prompt:)\b",
    re.I,
)

STYLE_INSTR_RE = re.compile(
    r"\b(?:witty|punchy|conversational|blog voice|casual tone|casual voice|humorous|"
    r"sarcastic|snarky|dry humor|engaging tone|informal tone|accessible tone|"
    r"approachable tone|personal voice|opinionated tone|storytelling style|"
    r"engaging style|lively tone|chatty|colloquial|candid tone|candid voice|"
    r"conversational tone|conversational style|in a [a-z-]+\s+(?:voice|tone|style)|"
    r"with a [a-z-]+\s+(?:voice|tone|style)|write like a blogger|blog-style)\b",
    re.I,
)

AWKWARD_WORDCOUNT_RE = re.compile(
    r"(?:about\s+~|around\s+~|approximately\s+~|roughly\s+~|"
    r"~\d+\s+words\s+(?:technical|analytical|personal|essay|post|blog|piece|explanation|guide|reflection))",
    re.I,
)

# First-person / "the narrator" detection (run after stripping backticked code spans)
_BACKTICK_RE = re.compile(r"`[^`\n]+`")
_NARRATOR_RE = re.compile(r"\b(?:the\s+)?narrator(?:['’]s)?\b", re.I)
_FIRST_PERSON_WORDS_RE = re.compile(
    r"(?<![A-Za-z0-9_./'-])(?:I['’](?:m|ve|d|ll)|[Mm]y|[Mm]yself|[Mm]e)(?![A-Za-z0-9_./'-])"
)
_ROMAN_PREFIX_RE = re.compile(
    r"(?:Part|Phase|Stage|Level|Type|Tier|Section|Chapter|World War|System|Model|Act|Book|"
    r"Vol\.?|Volume|Series|Class|Grade|Title|Article|Rule|Amendment|Apple|Charles|Henry|"
    r"Elizabeth|George|James|Edward|Louis|Richard|William|John|Paul|Pius|Pope|King|Queen)\s+$",
    re.I,
)
_BARE_I_RE = re.compile(r"(?<![A-Za-z0-9_./'-])I(?![A-Za-z0-9_./'-])")

STOP_CAP: set[str] = {
    "i", "me", "my", "we", "our", "us", "you", "your", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their",
    "a", "an", "the", "this", "that", "these", "those", "some", "any", "no",
    "none", "all", "both", "each", "every", "either", "neither", "many", "much",
    "more", "most", "few", "several", "other", "another", "such", "own", "same",
    "only", "just", "even", "still", "also",
    "and", "but", "or", "nor", "so", "yet", "for", "if", "unless", "until",
    "while", "whereas", "although", "though", "because", "since",
    "as", "at", "by", "from", "in", "into", "of", "off", "on", "onto", "out",
    "over", "per", "through", "to", "under", "up", "upon", "with", "within",
    "without", "about", "above", "across", "after", "against", "along", "among",
    "around", "before", "behind", "below", "beneath", "beside", "between",
    "beyond", "despite", "during", "except", "inside", "near", "outside",
    "toward", "towards", "via",
    "be", "am", "is", "are", "was", "were", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "done",
    "can", "could", "may", "might", "must", "shall", "should", "will", "would",
    "not", "never", "always", "often", "sometimes", "usually", "rarely",
    "seldom", "already", "again", "once", "twice", "soon", "now", "then",
    "here", "there", "where", "when", "why", "how", "what", "which", "who",
    "whom", "whose", "whether",
    "however", "therefore", "moreover", "furthermore", "meanwhile", "otherwise",
    "instead", "likewise", "nonetheless", "nevertheless", "consequently",
    "accordingly", "incidentally", "fortunately", "unfortunately", "surprisingly",
    "interestingly", "importantly", "basically", "essentially", "actually",
    "literally", "really", "truly", "simply", "merely", "mainly", "mostly",
    "partly", "partially", "largely", "nearly", "almost", "roughly",
    "approximately", "exactly", "specifically", "especially", "particularly",
    "generally", "typically", "normally", "originally", "initially", "eventually",
    "finally", "ultimately", "suddenly", "quickly", "slowly", "easily", "hardly",
    "barely", "clearly", "obviously", "apparently", "presumably", "probably",
    "possibly", "perhaps", "maybe", "hopefully", "ideally", "naturally",
    "personally", "historically", "theoretically", "practically", "technically",
    "fundamentally", "similarly", "conversely", "alternatively", "additionally",
    "subsequently", "previously", "recently", "lately", "currently", "presently",
    "shortly", "immediately", "directly", "indirectly",
    "first", "second", "third", "fourth", "fifth", "last", "next", "final",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "hundred", "hundreds", "thousand", "thousands", "million", "millions",
    "billion", "billions", "half", "quarter", "double", "triple",
    "today", "yesterday", "tomorrow", "tonight", "nowadays", "later", "earlier",
    "yes", "yeah", "nope", "ok", "okay", "well", "sure", "hey", "hi", "hello",
    "oh", "ah", "hmm", "huh", "anyway", "anyways", "vs", "footnotes", "footnote",
    "please", "given", "whenever", "wherever", "whoever", "whatever",
    "btw", "fyi", "tldr", "ps", "pps", "edit", "update",
    "note", "notes", "plus", "minus", "bonus", "aside", "caveat", "warning",
    "example", "examples", "summary", "conclusion", "introduction", "overview",
    "background", "context", "details", "results", "result", "answer", "question",
    "problem", "solution", "step", "steps", "part", "section", "chapter",
    "figure", "table", "list", "tip", "tips", "trick", "rule", "rules", "fact",
    "facts", "point", "points", "reason", "reasons", "way", "ways", "thing",
    "things", "stuff", "people", "person", "someone", "somebody", "something",
    "anyone", "anybody", "anything", "everyone", "everybody", "everything",
    "nobody", "nothing", "somewhere", "anywhere", "everywhere", "nowhere", "others",
    "write", "explain", "give", "walk", "compare", "contrast", "describe",
    "discuss", "outline", "break", "analyze", "argue", "draft", "share", "show",
    "cover", "aim", "keep", "make", "use", "using", "used", "let", "lets", "get",
    "gets", "got", "getting", "go", "goes", "going", "gone", "went", "take",
    "takes", "took", "taking", "see", "sees", "saw", "seeing", "look", "looks",
    "looking", "know", "knows", "knew", "think", "thinks", "thought", "thinking",
    "want", "wants", "wanted", "need", "needs", "needed", "try", "tries", "tried",
    "trying", "start", "starts", "started", "starting", "stop", "stops", "stopped",
    "build", "building", "design", "run", "running", "read", "reading", "watch",
    "watching", "ask", "asking", "tell", "telling", "say", "says", "said",
    "saying", "work", "works", "working", "play", "playing", "become", "becoming",
    "assume", "assuming", "consider", "considering", "suppose", "supposing",
    "imagine", "remember", "forget", "notice", "check", "add", "remove", "change",
    "create", "find", "put", "set", "call", "turn", "move", "live", "believe",
    "hold", "bring", "happen", "provide", "sit", "sat", "stand", "lose", "pay",
    "meet", "include", "continue", "learn", "lead", "understand", "follow",
    "speak", "allow", "spend", "grow", "open", "seem", "talk", "leave", "feel",
    "come", "comes", "came", "coming", "giving", "making", "doing", "having",
    "putting", "showing", "keeping", "leaving", "meaning",
    "good", "bad", "great", "best", "better", "worse", "worst", "big", "small",
    "large", "little", "long", "short", "high", "low", "old", "new", "young",
    "early", "late", "hard", "easy", "simple", "complex", "real", "true", "false",
    "right", "wrong", "full", "empty", "free", "closed", "clear", "main", "major",
    "minor", "common", "rare", "normal", "weird", "strange", "crazy", "super",
    "very", "quite", "pretty", "rather", "too", "enough", "less", "least", "whole",
    "entire", "total", "single", "multiple", "various", "different", "similar",
    "certain", "particular", "general", "specific", "exact", "rough", "basic",
    "advanced", "modern", "classic", "standard", "default", "custom", "local",
    "global", "public", "private", "personal", "social", "technical", "practical",
    "actual", "possible", "likely", "unlikely", "important", "useful", "helpful",
    "interesting", "obvious", "happy", "sad", "sorry", "glad", "fine", "nice",
    "cool", "fun", "funny",
    "wouldn", "couldn", "shouldn", "didn", "doesn", "don", "isn", "aren",
    "wasn", "weren", "won", "ain", "that", "here", "there",
}

ALLCAPS_STOP: set[str] = {
    "EDIT", "UPDATE", "NOTE", "NOTES", "BTW", "FYI", "TLDR", "PS", "PPS",
    "THE", "AND", "FOR", "NOT", "BUT", "ALL", "ANY", "ARE", "WAS", "HAS",
    "HAD", "YOU", "OUR", "ITS", "HIS", "HER", "WHO", "WHY", "HOW", "YES",
    "NO", "OK", "OR", "IF", "IN", "ON", "AT", "TO", "OF", "AS", "BY", "SO",
    "UP", "DO", "GO", "BE", "IS", "IT", "WE", "HE", "ME", "MY", "US", "AM",
    "VERY", "MUCH", "MORE", "MOST", "ONLY", "JUST", "EVEN", "ALSO", "REAL",
    "TRUE", "FAKE", "FREE", "OPEN", "FULL", "NEW", "OLD", "BIG", "BAD",
    "GOOD", "BEST", "NEVER", "ALWAYS", "EVERY", "HERE", "THERE",
    "THIS", "THAT", "WHAT", "WHEN", "WHERE", "WILL", "CAN", "MAY", "MUST",
}

TECH_HYPHEN_ALLOW: set[str] = {
    "io-ts", "fiat-crypto", "utf-8", "x-ray", "b-tree", "k-means", "n-gram",
    "c-like", "z-score", "p-value", "t-test",
}
TECH_SLASH_ALLOW: set[str] = {
    "i/o", "tcp/ip", "ci/cd", "ui/ux", "a/b", "pl/sql", "os/2", "http/2", "http/3",
}
# Lowercase words after a missing-space period (e.g. "picked.for", "call.write") that are NOT file extensions/TLDs
_GLUED_DOT_WORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "do",
    "for", "from", "get", "had", "has", "have", "he", "her", "his", "if", "in",
    "is", "it", "its", "make", "not", "of", "on", "or", "our", "read", "run",
    "see", "set", "she", "should", "so", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "to", "use", "was", "we", "were", "what",
    "when", "where", "which", "who", "will", "with", "would", "write", "you", "your",
}


# ---------------------------------------------------------------------------
# Leak & first-person / narrator detection
# ---------------------------------------------------------------------------


def _is_leak_term(term: str) -> bool:
    tl = term.lower().strip()
    if not tl:
        return False
    if tl in LEAK_TERMS:
        return True
    for d in LEAK_DOMAINS:
        if d in tl:
            return True
    for lt in LEAK_TERMS:
        if len(lt) >= 5 and re.search(r"(?<![a-z0-9])" + re.escape(lt) + r"(?![a-z0-9])", tl):
            return True
    return False


def find_leaks(prompt: str) -> list[str]:
    """Return any forbidden author, blog, or site names found in prompt."""
    pl = prompt.lower()
    hits: list[str] = []
    for term in LEAK_TERMS:
        if re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", pl):
            hits.append(term)
    for dom in LEAK_DOMAINS:
        if dom in pl:
            hits.append(dom)
    return sorted(set(hits))


def find_first_person_or_narrator(prompt: str) -> list[str]:
    """Return any forbidden first-person pronouns (I/me/my/myself) or 'the narrator' references."""
    cleaned = _BACKTICK_RE.sub(" ", prompt)
    hits: list[str] = []
    for m in _NARRATOR_RE.finditer(cleaned):
        hits.append(m.group(0))
    for m in _FIRST_PERSON_WORDS_RE.finditer(cleaned):
        hits.append(m.group(0))
    for m in _BARE_I_RE.finditer(cleaned):
        prefix = cleaned[max(0, m.start() - 20) : m.start()]
        if _ROMAN_PREFIX_RE.search(prefix):
            continue
        hits.append("I")
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Specific-term extraction & recall
# ---------------------------------------------------------------------------


def _at_sentence_start(text: str, pos: int) -> bool:
    if pos == 0:
        return True
    prefix = text[max(0, pos - 8) : pos]
    return bool(
        re.search(
            r"(?:^|\n|[.!?][\"')\]\u201d\u2019]*|:\s*)\s*[\"'\(\[\u201c\u2018\u2022\-*]*$",
            prefix,
        )
    )


def extract_chunk_specifics(text: str) -> set[str]:
    """Extract concrete specific terms from a chunk (proper nouns, numbers, code/path identifiers)."""
    terms: set[str] = set()

    cleaned = SHORT_URL_RE.sub(" ", text)

    def _drop_leak_url(m: re.Match[str]) -> str:
        u = m.group(0).lower()
        if any(d in u for d in LEAK_DOMAINS) or any(
            lt in u for lt in LEAK_TERMS if len(lt) >= 5
        ):
            return " "
        return m.group(0)

    cleaned = FULL_URL_RE.sub(_drop_leak_url, cleaned)
    cleaned = _LEAK_STRIP_RE.sub(" ", cleaned)

    lower_words = set(re.findall(r"\b[a-z][a-z']+\b", cleaned))

    # 1. Backticked code / identifiers (up to 3 words)
    for m in re.findall(r"`([^`\n]{2,40})`", cleaned):
        s = m.strip().lower()
        if 1 <= len(s.split()) <= 3 and not _is_leak_term(s):
            terms.add(s)

    # 2. Path / code / flag / dotted / underscore / slash identifiers
    for m in re.findall(r"\b[A-Za-z][A-Za-z0-9]*(?:[/_.:-][A-Za-z0-9]+)+\b", cleaned):
        low = m.lower()
        if low in {"e.g", "i.e", "etc", "u.s", "u.k", "a.m", "p.m", "ph.d", "vs"}:
            continue
        # Skip footnote markers glued to words (e.g. "confused.1", "sentence.12")
        if re.match(r"^[A-Za-z]+\.\d{1,2}$", m):
            continue
        # Skip sentence-period missing-space prose typos (e.g. "picked.for", "call.write")
        if re.match(r"^[A-Za-z]+\.[a-z]+$", m):
            rhs = low.split(".", 1)[1]
            if rhs in _GLUED_DOT_WORDS:
                continue
        # Skip ordinary hyphenated English compounds (even if capitalized, e.g. "Client-side")
        if re.match(r"^[a-z]+-[a-z]+(?:-[a-z]+)?$", low) and low not in TECH_HYPHEN_ALLOW:
            # Keep if uppercase acronym/CamelCase appears (e.g. "X-Amz-Date", "HTTP-only")
            if not re.search(r"[A-Z]{2,}|[a-z][A-Z]", m):
                continue
        if re.match(r"^[a-z]+/[a-z]+(?:/[a-z]+)?$", low) and low not in TECH_SLASH_ALLOW:
            if not re.search(r"[A-Z]{2,}|[a-z][A-Z]", m):
                continue
        if low.endswith(
            ("-word", "-year", "-minute", "-day", "-month", "-week", "-hour", "-second")
        ):
            continue
        if _is_leak_term(low):
            continue
        terms.add(low)

    # 3. Numbers / percentages / dollar amounts / years (not embedded inside identifiers)
    for m in re.findall(
        r"(?<![A-Za-z0-9_.])\$?\d[\d,]*(?:\.\d+)?%?(?![A-Za-z0-9_])", cleaned
    ):
        clean = m.replace(",", "").lstrip("$").rstrip("%")
        if not clean or clean in {"0", "1", "2", "3", "4", "5"}:
            continue
        terms.add(clean)

    # 4. Capitalized proper nouns / acronyms / CamelCase (spaces ONLY, never newlines)
    # Identify short standalone heading/TOC lines (<= 10 words, no sentence-ending punctuation)
    # so Title-Case heading words aren't misclassified as proper nouns.
    heading_spans: list[tuple[int, int]] = []
    pos_cursor = 0
    for ln in cleaned.splitlines(keepends=True):
        stripped = ln.strip()
        words_in_ln = stripped.split()
        if (
            stripped
            and len(words_in_ln) <= 10
            and not stripped.endswith((".", "!", "?"))
        ):
            heading_spans.append((pos_cursor, pos_cursor + len(ln)))
        pos_cursor += len(ln)

    def _in_heading(idx: int) -> bool:
        return any(s <= idx < e for s, e in heading_spans)

    mid_sentence_caps: set[str] = set()
    for m in re.finditer(r"\b([A-Z][a-zA-Z0-9]+)\b", cleaned):
        if not _at_sentence_start(cleaned, m.start()) and not _in_heading(m.start()):
            mid_sentence_caps.add(m.group(1).lower())

    cap_pattern = re.compile(
        r"\b(?:[A-Z](?=[ ]+[A-Z][a-zA-Z0-9]+)|[A-Z][a-zA-Z0-9]+)(?:[ ]+[A-Z][a-zA-Z0-9]+){0,3}\b"
    )
    for m in cap_pattern.finditer(cleaned):
        tok = m.group(0)
        at_start = _at_sentence_start(cleaned, m.start()) or _in_heading(m.start())
        parts = tok.split(" ")

        if at_start and len(parts) > 1 and parts[0].lower() in STOP_CAP:
            parts = parts[1:]
            tok = " ".join(parts)
            at_start = False

        low = tok.lower()
        if len(low) < 2 or _is_leak_term(low):
            continue

        if len(parts) == 1:
            is_allcaps = tok.isupper() and len(tok) >= 2
            is_camel_or_digit = bool(re.search(r"[a-z][A-Z]|[A-Z].*\d", tok))
            if is_allcaps and tok in ALLCAPS_STOP:
                continue
            if low in STOP_CAP and not (is_allcaps or is_camel_or_digit):
                continue
            if at_start and not (is_allcaps or is_camel_or_digit):
                if low not in mid_sentence_caps and low in lower_words:
                    continue
                if low not in mid_sentence_caps and re.search(
                    r"(?:ing|ly|ness|ment|tion|sion)$", low
                ):
                    continue
            terms.add(low)
        else:
            if all(p.lower() in STOP_CAP for p in parts):
                continue
            terms.add(low)

    return terms


def _term_present(term: str, norm_text: str) -> bool:
    pat = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
    if re.search(pat, norm_text):
        return True
    if term.endswith("s") and len(term) >= 4:
        stem = term[:-1]
        if re.search(r"(?<![a-z0-9])" + re.escape(stem) + r"(?![a-z0-9])", norm_text):
            return True
    return False


def compute_specifics_recall(prompt: str, chosen: str) -> tuple[float, list[str], list[str]]:
    """Compute share of the chunk's specific terms that appear in the prompt."""
    chunk_terms = sorted(extract_chunk_specifics(chosen))
    if not chunk_terms:
        return 1.0, [], []
    p_norm = prompt.lower().replace(",", "")
    found: list[str] = []
    missed: list[str] = []
    for t in chunk_terms:
        if _term_present(t, p_norm):
            found.append(t)
        else:
            missed.append(t)
    recall = len(found) / len(chunk_terms)
    return round(recall, 4), found, missed


# ---------------------------------------------------------------------------
# Max shared word n-gram (ignoring proper nouns, numbers, and code identifiers)
# ---------------------------------------------------------------------------

_RAW_TOKEN_RE = re.compile(r"`[^`\n]+`|[A-Za-z0-9][A-Za-z0-9_./:'’\-]*")


def _build_proper_noun_vocab(chosen: str) -> set[str]:
    vocab: set[str] = set()
    for term in extract_chunk_specifics(chosen):
        for part in re.split(r"[\s/_.:-]+", term):
            if part:
                vocab.add(part.lower())
    for m in re.finditer(r"\b([A-Z][a-zA-Z0-9]+)\b", chosen):
        tok = m.group(1)
        if not _at_sentence_start(chosen, m.start()):
            low = tok.lower()
            if low not in {"i", "i'm", "i've", "i'd", "i'll"}:
                vocab.add(low)
    return vocab


def _find_title_or_heading_spans(text: str) -> list[tuple[int, int]]:
    """Locate character spans of short standalone headings/TOC lines and quoted/Title-Case titles.

    Tokens inside these spans in the chunk are excluded from prose n-gram counting so
    referencing a book title or section heading doesn't trigger a false n-gram failure.
    """
    spans: list[tuple[int, int]] = []
    # 1. Short standalone heading / TOC / bullet-title lines (<= 10 words, no terminal .!?)
    cursor = 0
    for ln in text.splitlines(keepends=True):
        stripped = ln.strip()
        words = stripped.split()
        if (
            stripped
            and len(words) <= 10
            and not stripped.endswith((".", "!", "?"))
        ):
            spans.append((cursor, cursor + len(ln)))
        cursor += len(ln)

    # 2. Quoted titles / short quoted labels (<= 6 words, or <= 10 words with >= 2 capitalized words)
    for m in re.finditer(r'["“]([^"\n“”]{3,90})["”]', text):
        inner = m.group(1)
        words = inner.split()
        caps = sum(1 for w in words if w and w[0].isupper())
        if (2 <= len(words) <= 6) or (2 <= len(words) <= 10 and caps >= 2):
            spans.append((m.start(), m.end()))

    # 3. Unquoted Title-Case titles with small connectors (e.g. "Why's Poignant Guide to Ruby", "Pride and Prejudice")
    title_re = re.compile(
        r"\b(?:[A-Z][a-zA-Z0-9'’]*|why's|Why's)"
        r"(?:\s+(?:(?:of|the|and|to|for|in|on|at|by|a|an|with|from)\s+)?[A-Z][a-zA-Z0-9'’]+){2,7}\b"
    )
    for m in title_re.finditer(text):
        spans.append((m.start(), m.end()))

    return spans


def _tokenize_for_ngram(
    text: str,
    proper_vocab: set[str],
    excluded_spans: list[tuple[int, int]] | None = None,
) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []
    for m in _RAW_TOKEN_RE.finditer(text):
        raw = m.group(0)
        in_excl_span = bool(
            excluded_spans and any(s <= m.start() < e for s, e in excluded_spans)
        )
        in_backticks = raw.startswith("`") and raw.endswith("`")
        inner = raw.strip("`").strip(".:-'’")
        if not inner:
            continue

        subtoks = inner.split() if in_backticks else [inner]
        for st in subtoks:
            st = st.strip(".,;:!?()[]{}'\"’”")
            if not st:
                continue
            norm = st.lower().replace("’", "'")
            has_digit = bool(re.search(r"\d", st))
            is_code = (
                in_backticks
                or ("_" in st)
                or ("/" in st)
                or ("." in st)
                or (":" in st)
                or bool(re.search(r"[a-z][A-Z]", st))
                or (st.isupper() and len(st) >= 2 and st not in ALLCAPS_STOP)
            )
            is_proper = norm in proper_vocab
            excluded = has_digit or is_code or is_proper or in_excl_span
            out.append((norm, excluded, st))
    return out


def compute_max_shared_ngram(prompt: str, chosen: str) -> tuple[int, str]:
    """Longest contiguous word n-gram shared between prompt and chunk,
    counting only non-excluded prose words (ignoring proper nouns, numbers, code identifiers,
    book/article titles, and short standalone section headings).
    """
    proper_vocab = _build_proper_noun_vocab(chosen)
    title_heading_spans = _find_title_or_heading_spans(chosen)
    p_toks = _tokenize_for_ngram(prompt, proper_vocab)
    c_toks = _tokenize_for_ngram(chosen, proper_vocab, excluded_spans=title_heading_spans)

    if not p_toks or not c_toks:
        return 0, ""

    n = len(p_toks)
    m = len(c_toks)
    prev_prose = [0] * (m + 1)
    prev_raw = [0] * (m + 1)
    best_prose = 0
    best_raw = 0
    best_end_p = 0

    for i in range(1, n + 1):
        p_norm, p_excl, _ = p_toks[i - 1]
        curr_prose = [0] * (m + 1)
        curr_raw = [0] * (m + 1)
        for j in range(1, m + 1):
            c_norm, c_excl, _ = c_toks[j - 1]
            if p_norm == c_norm:
                is_prose = not (p_excl or c_excl)
                pr = prev_prose[j - 1] + (1 if is_prose else 0)
                rw = prev_raw[j - 1] + 1
                curr_prose[j] = pr
                curr_raw[j] = rw
                if pr > best_prose or (pr == best_prose and rw > best_raw):
                    best_prose = pr
                    best_raw = rw
                    best_end_p = i
        prev_prose = curr_prose
        prev_raw = curr_raw

    if best_prose == 0:
        return 0, ""

    span_tokens = [tok[2] for tok in p_toks[best_end_p - best_raw : best_end_p]]
    return best_prose, " ".join(span_tokens)


# ---------------------------------------------------------------------------
# Full row quality check
# ---------------------------------------------------------------------------


def check_prompt_quality(
    prompt: str,
    chunk: dict[str, Any],
    style: str,
    position: str,
    target_words: int,
) -> dict[str, Any]:
    """Evaluate all acceptance metrics and hard contract rules on a generated prompt."""
    chosen = chunk["text"]
    recall, found, missed = compute_specifics_recall(prompt, chosen)
    max_ng, ng_text = compute_max_shared_ngram(prompt, chosen)
    pwc = len(prompt.split())
    cwc = max(len(chosen.split()), 1)
    ratio = round(pwc / cwc, 4)
    cap = ratio_cap_for_style(style)
    max_w = max_prompt_words_for_chunk(cwc, style)

    failures: list[str] = []
    if pwc < 15:
        failures.append(f"too_short({pwc}w)")
    if pwc / cwc > cap:
        failures.append(
            f"over_length_cap({pwc}w/{cwc}w={ratio:.2f}>{cap:.2f}; max={max_w}w)"
        )
    if str(target_words) not in prompt:
        failures.append(f"missing_target_words({target_words})")
    m_awk = AWKWARD_WORDCOUNT_RE.search(prompt)
    if m_awk:
        failures.append(f"awkward_wordcount({m_awk.group(0)})")

    leaks = find_leaks(prompt)
    if leaks:
        failures.append(f"author_or_site_leak({', '.join(leaks)})")

    fp_hits = find_first_person_or_narrator(prompt)
    if fp_hits:
        failures.append(f"first_person_or_narrator({', '.join(fp_hits)})")

    m_meta = META_RE.search(prompt)
    if m_meta:
        failures.append(f"meta_phrase({m_meta.group(0)})")

    m_style = STYLE_INSTR_RE.search(prompt)
    if m_style:
        failures.append(f"style_instruction({m_style.group(0)})")

    lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    bullet_count = sum(1 for ln in lines if re.match(r"^(?:[-*•+]|\d+[.)])\s+", ln))
    if style in ("conversational_qa", "minimal_direct") and bullet_count > 0:
        failures.append(f"unexpected_bullets({bullet_count}_for_{style})")
    if style == "concise_brief" and bullet_count < 2:
        failures.append(f"missing_bullets({bullet_count}_for_concise_brief)")

    if recall < MIN_SPECIFICS_RECALL:
        failures.append(
            f"low_specifics_recall({recall:.2f}<{MIN_SPECIFICS_RECALL:.2f}; missed={missed[:12]})"
        )
    if max_ng > MAX_SHARED_NGRAM:
        failures.append(
            f"high_shared_ngram({max_ng}>{MAX_SHARED_NGRAM}; span={ng_text!r})"
        )

    return {
        "specifics_recall": recall,
        "specifics_total": len(found) + len(missed),
        "specifics_found": len(found),
        "specifics_missed": missed,
        "max_shared_ngram": max_ng,
        "max_shared_ngram_text": ng_text,
        "prompt_words": pwc,
        "chunk_words": cwc,
        "prompt_chunk_ratio": ratio,
        "ratio_cap": cap,
        "max_allowed_words": max_w,
        "bullet_count": bullet_count,
        "leaks": leaks,
        "first_person_hits": fp_hits,
        "failures": failures,
        "passed": len(failures) == 0,
    }


def format_retry_feedback(prev_prompt: str, q: dict[str, Any]) -> str:
    """Build targeted feedback explaining the exact misses for a single retry."""
    lines = ["PREVIOUS DRAFT FAILED CHECKS — FIX EVERY ISSUE BELOW:"]
    if q["prompt_words"] / max(q["chunk_words"], 1) > q["ratio_cap"]:
        lines.append(
            f"- TOO LONG: {q['prompt_words']} words = {q['prompt_chunk_ratio']:.1%} of the "
            f"{q['chunk_words']}-word passage (hard cap <= {q['ratio_cap']:.0%}, i.e. STRICTLY "
            f"<= {q['max_allowed_words']} words). Cut filler and paragraph-by-paragraph narration; "
            f"keep all concrete specifics and core claims compactly in <= {int(q['max_allowed_words'] * 0.9)} words."
        )
    if q["first_person_hits"]:
        lines.append(
            f"- FORBIDDEN FIRST-PERSON / NARRATOR PHRASING: found {q['first_person_hits']}. "
            "Remove ALL I/me/my/myself and 'the narrator'; refer to the writer strictly as 'you'/'your' "
            "(e.g. 'mention that you...', 'your family...')."
        )
    if q["specifics_recall"] < MIN_SPECIFICS_RECALL:
        missed_str = ", ".join(q["specifics_missed"])
        lines.append(
            f"- Specifics recall was {q['specifics_recall']:.2f} (need >= {MIN_SPECIFICS_RECALL:.2f}). "
            f"You missed these concrete specifics — include them compactly: {missed_str}"
        )
    if q["max_shared_ngram"] > MAX_SHARED_NGRAM:
        lines.append(
            f"- Shared prose n-gram was {q['max_shared_ngram']} words (need <= {MAX_SHARED_NGRAM}). "
            f"Copied wording: {q['max_shared_ngram_text']!r}. "
            "Reword that idea in completely fresh, compact, neutral phrasing (keep exact proper nouns/numbers/code)."
        )
    for f in q["failures"]:
        if f.startswith(
            ("low_specifics_recall", "high_shared_ngram", "over_length_cap", "first_person_or_narrator")
        ):
            continue
        lines.append(f"- Contract violation: {f}. Fix it completely.")
    lines.append(f"Previous draft for reference:\n{prev_prompt}")
    return "\n".join(lines)
