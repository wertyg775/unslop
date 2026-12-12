"""End-to-end polite scraping, Stage-2 filtering, balanced capping, and dataset indexing."""

from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests

from scraper.cleaner import (
    ShingleDeduplicator,
    chunk_paragraphs,
    evaluate_chunk,
    extract_article,
)
from scraper.sources import SOURCES, DiscoveredItem, SourceConfig, discover_source

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "dataset"
USER_AGENT = "Mozilla/5.0 (compatible; AntiSlopCorpusBuilder/1.0; research)"


def _cache_path(cache_dir: Path, source_id: str, url: str) -> Path:
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    return cache_dir / source_id / f"{h}.html"


def _fetch_poteto_x_item(session: requests.Session, item: DiscoveredItem) -> tuple[str | None, str | None, str | None]:
    """Fetch a @poteto X article or long post via api.fxtwitter.com and convert to clean HTML."""
    m = re.search(r"/status/(\d+)", item.url)
    if not m:
        return None, item.title, item.date
    sid = m.group(1)
    r = session.get(f"https://api.fxtwitter.com/poteto/status/{sid}", timeout=12)
    r.raise_for_status()
    tweet = r.json().get("tweet") or {}
    date = tweet.get("created_at") or item.date
    article = tweet.get("article")
    if article:
        title = article.get("title") or item.title
        blocks = article.get("content", {}).get("blocks", [])
        paras: list[str] = []
        for b in blocks:
            btype = b.get("type", "unstyled")
            txt = (b.get("text") or "").strip()
            if not txt or btype in ("atomic", "code-block"):
                continue
            paras.append(f"<p>{html_lib.escape(txt)}</p>")
        return "\n".join(paras), title, date

    txt = (tweet.get("text") or "").strip()
    if not txt:
        return None, item.title, date
    # Remove t.co trailing links
    txt = re.sub(r"https?://t\.co/\S+", "", txt).strip()
    first_line = txt.splitlines()[0].strip()[:90] if txt.splitlines() else "X Post"
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", txt) if p.strip()]
    if len(raw_paras) == 1:
        raw_paras = [p.strip() for p in txt.splitlines() if p.strip()]
    html_out = "\n".join(f"<p>{html_lib.escape(p)}</p>" for p in raw_paras)
    return html_out, first_line, date


def _fetch_source(
    source: SourceConfig,
    cache_dir: Path,
    delay_sec: float,
    max_posts_override: int | None = None,
) -> dict:
    """Discover and fetch all candidate posts for a single blog (sequential per host)."""
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    stats: dict = {
        "source_id": source.source_id,
        "author": source.author,
        "category": source.category,
        "domain": source.domain,
        "status": "ok",
        "discovered": 0,
        "fetched_ok": 0,
        "fetch_errors": 0,
        "cache_hits": 0,
        "articles": [],
    }

    try:
        items = discover_source(source, session)
    except Exception as exc:
        stats["status"] = f"unreachable: {type(exc).__name__}"
        print(f"[{source.source_id}] SKIPPED ({stats['status']})", flush=True)
        return stats

    if max_posts_override is not None:
        items = items[:max_posts_override]

    stats["discovered"] = len(items)
    print(f"[{source.source_id}] Discovered {len(items)} candidate posts", flush=True)

    (cache_dir / source.source_id).mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(items, 1):
        raw_html: str | None = None
        if item.inline_html is not None:
            raw_html = item.inline_html
        else:
            cp = _cache_path(cache_dir, source.source_id, item.url)
            meta_cp = cp.with_suffix(".meta.json")
            if cp.exists():
                raw_html = cp.read_text(encoding="utf-8", errors="ignore")
                if meta_cp.exists():
                    meta_j = json.loads(meta_cp.read_text(encoding="utf-8"))
                    item.title = meta_j.get("title") or item.title
                    item.date = meta_j.get("date") or item.date
                stats["cache_hits"] += 1
            else:
                try:
                    if source.kind == "poteto_x":
                        raw_html, new_title, new_date = _fetch_poteto_x_item(session, item)
                        item.title = new_title or item.title
                        item.date = new_date or item.date
                        if raw_html:
                            cp.write_text(raw_html, encoding="utf-8")
                            meta_cp.write_text(
                                json.dumps({"title": item.title, "date": item.date}),
                                encoding="utf-8",
                            )
                    else:
                        r = session.get(item.url, timeout=12)
                        r.raise_for_status()
                        raw_html = r.text
                        cp.write_text(raw_html, encoding="utf-8")
                    if delay_sec > 0:
                        time.sleep(delay_sec)
                except Exception:
                    stats["fetch_errors"] += 1
                    continue

        if raw_html:
            stats["fetched_ok"] += 1
            stats["articles"].append(
                {
                    "url": item.url,
                    "title": item.title,
                    "date": item.date,
                    "raw_html": raw_html,
                }
            )

        if idx % 40 == 0:
            print(f"[{source.source_id}] progress {idx}/{len(items)}", flush=True)

    print(
        f"[{source.source_id}] Done fetching: {stats['fetched_ok']}/{stats['discovered']} ok "
        f"(cache={stats['cache_hits']}, errs={stats['fetch_errors']})",
        flush=True,
    )
    return stats


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_pipeline(
    out_dir: Path = DEFAULT_OUT_DIR,
    delay_sec: float = 0.25,
    eval_ratio: float = 0.12,
    max_chunks_per_author: int = 250,
    max_posts_override: int | None = None,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "raw_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch across distinct hosts concurrently (polite sequential per host)
    source_map = {s.source_id: s for s in SOURCES}
    fetched_by_source: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        futs = {
            pool.submit(_fetch_source, src, cache_dir, delay_sec, max_posts_override): src.source_id
            for src in SOURCES
        }
        for fut in as_completed(futs):
            sid = futs[fut]
            fetched_by_source[sid] = fut.result()

    # 2. Extract, chunk, run Stage-2 quality filters, and deduplicate
    deduper = ShingleDeduplicator(jaccard_threshold=0.80)
    rng = random.Random(seed)

    source_reports: dict[str, dict] = {}
    author_chunk_counts: Counter[str] = Counter()

    all_articles: list[dict] = []
    all_chunks: list[dict] = []

    for src in SOURCES:
        raw_res = fetched_by_source[src.source_id]
        rejects: Counter[str] = Counter()
        total_raw_chunks = 0
        passed_chunks_for_source: list[dict] = []
        articles_with_chunks: list[dict] = []

        if raw_res["status"] != "ok":
            source_reports[src.source_id] = {
                "source_id": src.source_id,
                "author": src.author,
                "category": src.category,
                "status": raw_res["status"],
                "discovered": 0,
                "fetched_ok": 0,
                "articles_kept": 0,
                "raw_chunks": 0,
                "passed_chunks": 0,
                "final_chunks": 0,
                "rejections": {},
            }
            continue

        # Deterministically shuffle articles before capping so we sample evenly across each blog
        art_list = list(raw_res["articles"])
        rng.shuffle(art_list)

        doc_seq = 0
        for art_raw in art_list:
            # Enforce both source cap and author cap
            if len(passed_chunks_for_source) >= src.max_chunks:
                break
            if author_chunk_counts[src.author] >= max_chunks_per_author:
                break

            extracted = extract_article(
                source_id=src.source_id,
                raw_html=art_raw["raw_html"],
                fallback_title=art_raw["title"],
                fallback_date=art_raw["date"],
            )
            raw_chunks = chunk_paragraphs(extracted.paragraphs)
            total_raw_chunks += len(raw_chunks)

            kept_for_article: list[dict] = []
            for c_text in raw_chunks:
                ev = evaluate_chunk(c_text, extracted.code_char_ratio)
                if not ev.passed:
                    rejects[ev.reject_reason or "unknown"] += 1
                    continue
                if deduper.is_duplicate(c_text):
                    rejects["duplicate"] += 1
                    continue
                kept_for_article.append((c_text, ev))

            if not kept_for_article:
                continue

            doc_seq += 1
            doc_id = f"{src.source_id}_{doc_seq:04d}"

            # Cap chunks from a single very long article to 8 so one giant essay doesn't dominate
            if len(kept_for_article) > 8:
                step = len(kept_for_article) / 8
                kept_for_article = [kept_for_article[int(i * step)] for i in range(8)]

            # Trim if close to source/author cap
            remaining_source = src.max_chunks - len(passed_chunks_for_source)
            remaining_author = max_chunks_per_author - author_chunk_counts[src.author]
            allow = min(remaining_source, remaining_author)
            if allow <= 0:
                break
            kept_for_article = kept_for_article[:allow]

            total_c = len(kept_for_article)
            article_words = sum(ev.word_count for _, ev in kept_for_article)

            art_record = {
                "doc_id": doc_id,
                "source_id": src.source_id,
                "author": src.author,
                "category": src.category,
                "title": extracted.title,
                "url": art_raw["url"],
                "date": extracted.date,
                "article_code_ratio": extracted.code_char_ratio,
                "word_count": article_words,
                "num_chunks": total_c,
                "split": "train",  # assigned below at article level
            }
            articles_with_chunks.append(art_record)

            for c_idx, (c_text, ev) in enumerate(kept_for_article, 1):
                chunk_rec = {
                    "chunk_id": f"{doc_id}_c{c_idx:02d}",
                    "doc_id": doc_id,
                    "source_id": src.source_id,
                    "author": src.author,
                    "category": src.category,
                    "title": extracted.title,
                    "url": art_raw["url"],
                    "date": extracted.date,
                    "chunk_index": c_idx,
                    "total_chunks": total_c,
                    "word_count": ev.word_count,
                    "char_count": ev.char_count,
                    "est_tokens": int(round(ev.word_count * 1.33)),
                    "quality": {
                        "sentence_count": ev.sentence_count,
                        "slop_hits": ev.slop_hits,
                        "bullet_ratio": ev.bullet_ratio,
                        "url_ratio": ev.url_ratio,
                        "lexical_ttr": ev.lexical_ttr,
                    },
                    "split": "train",  # updated from article split below
                    "text": c_text,
                }
                passed_chunks_for_source.append(chunk_rec)
                author_chunk_counts[src.author] += 1

        # 3. Leak-free article-level train/eval split per source
        n_arts = len(articles_with_chunks)
        n_eval = max(1, int(round(n_arts * eval_ratio))) if n_arts >= 5 else 0
        eval_doc_ids = {a["doc_id"] for a in articles_with_chunks[:n_eval]}

        for a in articles_with_chunks:
            a["split"] = "eval" if a["doc_id"] in eval_doc_ids else "train"
        for c in passed_chunks_for_source:
            c["split"] = "eval" if c["doc_id"] in eval_doc_ids else "train"

        all_articles.extend(articles_with_chunks)
        all_chunks.extend(passed_chunks_for_source)

        source_reports[src.source_id] = {
            "source_id": src.source_id,
            "author": src.author,
            "category": src.category,
            "status": "ok",
            "discovered": raw_res["discovered"],
            "fetched_ok": raw_res["fetched_ok"],
            "fetch_errors": raw_res["fetch_errors"],
            "articles_kept": len(articles_with_chunks),
            "raw_chunks": total_raw_chunks,
            "final_chunks": len(passed_chunks_for_source),
            "train_chunks": sum(1 for c in passed_chunks_for_source if c["split"] == "train"),
            "eval_chunks": sum(1 for c in passed_chunks_for_source if c["split"] == "eval"),
            "total_words": sum(c["word_count"] for c in passed_chunks_for_source),
            "rejections": dict(rejects),
        }

    # 4. Write indexed dataset files
    train_chunks = [c for c in all_chunks if c["split"] == "train"]
    eval_chunks = [c for c in all_chunks if c["split"] == "eval"]

    _write_jsonl(out_dir / "articles.jsonl", all_articles)
    _write_jsonl(out_dir / "chunks.jsonl", all_chunks)
    _write_jsonl(out_dir / "train.jsonl", train_chunks)
    _write_jsonl(out_dir / "eval.jsonl", eval_chunks)

    by_source_dir = out_dir / "by_source"
    by_source_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for c in all_chunks:
        grouped[c["source_id"]].append(c)
    for sid, rows in grouped.items():
        _write_jsonl(by_source_dir / f"{sid}.jsonl", rows)

    cat_counts = Counter(c["category"] for c in all_chunks)
    author_counts = Counter(c["author"] for c in all_chunks)
    total_words = sum(c["word_count"] for c in all_chunks)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "eval_ratio": eval_ratio,
            "max_chunks_per_author": max_chunks_per_author,
            "seed": seed,
            "word_window": [200, 700],
            "split_unit": "article (leak-free)",
        },
        "summary": {
            "total_articles": len(all_articles),
            "total_chunks": len(all_chunks),
            "train_chunks": len(train_chunks),
            "eval_chunks": len(eval_chunks),
            "total_words": total_words,
            "est_total_tokens": int(round(total_words * 1.33)),
            "avg_words_per_chunk": round(total_words / max(len(all_chunks), 1), 1),
            "by_category": dict(cat_counts),
            "by_author": dict(author_counts),
        },
        "files": {
            "index": "src/dataset/index.json",
            "articles": "src/dataset/articles.jsonl",
            "chunks": "src/dataset/chunks.jsonl",
            "train": "src/dataset/train.jsonl",
            "eval": "src/dataset/eval.jsonl",
            "by_source_dir": "src/dataset/by_source/",
        },
        "sources": source_reports,
    }
    (out_dir / "index.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Write concise dataset README
    lines = [
        "# Anti-Slop Human Prose Dataset",
        "",
        f"Generated: `{manifest['created_at_utc']}`",
        "",
        "## Summary",
        f"- **Total articles:** {manifest['summary']['total_articles']}",
        f"- **Total chunks:** {manifest['summary']['total_chunks']} "
        f"(**train:** {manifest['summary']['train_chunks']} / **eval:** {manifest['summary']['eval_chunks']})",
        f"- **Total words:** {total_words:,} (~{manifest['summary']['est_total_tokens']:,} tokens)",
        f"- **Avg chunk length:** {manifest['summary']['avg_words_per_chunk']} words",
        f"- **Category split:** {dict(cat_counts)}",
        "",
        "## Indexing & Labels",
        "- `doc_id`: `<source_id>_<4-digit-index>` (e.g. `danluu_0012`)",
        "- `chunk_id`: `<doc_id>_c<2-digit-chunk>` (e.g. `danluu_0012_c03`)",
        "- `category`: `engineering` or `essays`",
        "- `split`: `train` or `eval` (assigned at whole-article granularity — zero leakage)",
        "",
        "## Files",
        "- `index.json` — full manifest, per-source pass/fail funnel, and balance stats",
        "- `articles.jsonl` — article-level index",
        "- `chunks.jsonl` — all cleaned prose chunks with metadata & quality scores",
        "- `train.jsonl` / `eval.jsonl` — leak-free splits",
        "- `by_source/<source_id>.jsonl` — chunks grouped per blog",
        "",
        "## Per-Source Breakdown",
        "",
        "| Source | Author | Category | Status | Articles | Final Chunks | Train / Eval | Words |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for sid, rep in source_reports.items():
        if rep["status"] != "ok":
            lines.append(f"| `{sid}` | {rep['author']} | {rep['category']} | {rep['status']} | 0 | 0 | 0 / 0 | 0 |")
        else:
            lines.append(
                f"| `{sid}` | {rep['author']} | {rep['category']} | ok | "
                f"{rep['articles_kept']} | {rep['final_chunks']} | "
                f"{rep['train_chunks']} / {rep['eval_chunks']} | {rep['total_words']:,} |"
            )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape, clean, chunk, and index anti-slop blog dataset.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--delay", type=float, default=0.25, help="Per-host polite delay in seconds")
    parser.add_argument("--eval-ratio", type=float, default=0.12)
    parser.add_argument("--max-chunks-per-author", type=int, default=250)
    parser.add_argument("--max-posts", type=int, default=None, help="Optional cap on posts per source for smoke tests")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = run_pipeline(
        out_dir=args.out_dir,
        delay_sec=args.delay,
        eval_ratio=args.eval_ratio,
        max_chunks_per_author=args.max_chunks_per_author,
        max_posts_override=args.max_posts,
        seed=args.seed,
    )
    print("\n=== DATASET BUILD COMPLETE ===")
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
