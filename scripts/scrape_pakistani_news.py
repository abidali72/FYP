"""Scrape all configured Pakistani news channels and cluster cross-channel verified stories."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for path in (REPO_ROOT, BACKEND_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.core.dependencies import get_settings  # noqa: E402
from app.dependencies.services import (  # noqa: E402
    get_sentence_embedder,
    get_urdu_translator,
    get_verification_service,
)
from app.services.event_clustering import cluster_events, extract_primary_event_date  # noqa: E402
from app.services.news_scraper import (  # noqa: E402
    PAKISTANI_NEWS_CHANNELS,
    PublisherNewsScraper,
    news_story_key,
)
from app.services.rag_retrieval import tokenize_terms  # noqa: E402

from shared.contracts.verification import NewsCoverageArticle  # noqa: E402


@dataclass(frozen=True, slots=True)
class ClusteredStoryReport:
    """One verified multi-channel news cluster corroborated across Pakistani outlets."""

    cluster_id: int
    headline: str
    event_date: str | None
    source_count: int
    publishers: list[str]
    coherence_score: float | None
    articles: list[dict[str, str | None]]


def _embed_documents(docs: list[str], embedder: object | None) -> tuple[list[list[float]], bool]:
    embed_fn = getattr(embedder, "embed_texts", None)
    is_avail = getattr(embedder, "is_available", None)
    if callable(embed_fn) and (not callable(is_avail) or is_avail()):
        vectors = embed_fn(docs)
        if len(vectors) == len(docs):
            return [list(map(float, row)) for row in vectors], bool(
                getattr(embedder, "embedding_centering", False)
            )
    from sklearn.feature_extraction.text import TfidfVectorizer

    matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(docs)
    return matrix.toarray().tolist(), False


def scrape_and_cluster_pakistani_channels(
    *,
    timeout_seconds: float = 5.0,
    min_sources: int = 2,
    max_per_channel: int = 20,
    include_urdu: bool = True,
    embedder: object | None = None,
    urdu_translator: object | None = None,
    scraper: PublisherNewsScraper | None = None,
) -> dict[str, Any]:
    """Fetch feeds across all Pakistani channels and cluster cross-verified events."""
    active_scraper = scraper or PublisherNewsScraper(
        timeout_seconds=timeout_seconds,
        sentence_embedder=embedder,
        urdu_translator=urdu_translator,  # type: ignore[arg-type]
    )
    translator_ready = active_scraper._translator_available()
    active_channels = [
        ch
        for ch in PAKISTANI_NEWS_CHANNELS
        if ch.listing_urls and (ch.language == "en" or (include_urdu and translator_ready))
    ]
    with ThreadPoolExecutor(max_workers=min(16, len(active_channels) or 1)) as pool:
        batches = list(
            pool.map(lambda ch: active_scraper._feed_articles(ch.domain), active_channels)
        )

    per_channel_counts: dict[str, int] = {}
    deduped: dict[str, NewsCoverageArticle] = {}
    for ch, items in zip(active_channels, batches, strict=True):
        limited_items = items[:max_per_channel] if max_per_channel > 0 else items
        per_channel_counts[ch.name] = len(limited_items)
        for art in limited_items:
            deduped.setdefault(news_story_key(art.url), art)

    articles = list(deduped.values())
    if len(articles) < 2:
        return {
            "channels_polled": len(active_channels),
            "channel_article_counts": per_channel_counts,
            "total_articles": len(articles),
            "clusters": [],
        }

    docs = [f"{art.title}. {art.description or ''}".strip() for art in articles]
    terms = [set(tokenize_terms(doc)) for doc in docs]
    story_keys = [news_story_key(art.url) for art in articles]
    vectors, center = _embed_documents(docs, embedder)
    features = cluster_events(
        [vectors[0]],
        vectors,
        docs,
        story_keys,
        terms,
        center_embeddings=center,
    )

    grouped: dict[int, list[NewsCoverageArticle]] = defaultdict(list)
    for art, cid in zip(articles, features.groups, strict=True):
        if cid is not None:
            grouped[cid].append(art)

    clusters: list[ClusteredStoryReport] = []
    for cid, members in grouped.items():
        publishers = list(
            dict.fromkeys((m.source_name or "").strip() for m in members if m.source_name)
        )
        if len(publishers) < min_sources:
            continue
        anchor = max(members, key=lambda m: len(m.description or ""))
        combined = " ".join(f"{m.title} {m.description or ''}" for m in members)
        explicit_date = extract_primary_event_date(combined)
        pub_dates = sorted(m.published_at[:10] for m in members if m.published_at)
        event_date = (
            explicit_date
            if explicit_date and "-" in explicit_date
            else (pub_dates[0] if pub_dates else explicit_date)
        )
        clusters.append(
            ClusteredStoryReport(
                cluster_id=cid,
                headline=anchor.title,
                event_date=event_date,
                source_count=len(publishers),
                publishers=publishers,
                coherence_score=features.cluster_coherence.get(cid),
                articles=[
                    {
                        "source_name": m.source_name,
                        "title": m.title,
                        "url": m.url,
                        "published_at": m.published_at,
                    }
                    for m in members
                ],
            )
        )

    clusters.sort(
        key=lambda c: (c.source_count, c.coherence_score or 0.0),
        reverse=True,
    )
    return {
        "channels_polled": len(active_channels),
        "channel_article_counts": per_channel_counts,
        "total_articles": len(articles),
        "clusters": [asdict(c) for c in clusters],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim", help="Verify and cluster a specific claim across channels.")
    parser.add_argument("--min-sources", type=int, default=2, help="Minimum channels per cluster.")
    parser.add_argument(
        "--max-per-channel",
        type=int,
        default=20,
        help="Maximum recent articles per channel to cluster (0 = unlimited).",
    )
    parser.add_argument(
        "--no-urdu",
        action="store_true",
        help="Exclude Urdu-language Pakistani news channels even when translator weights exist.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--output", type=Path, help="Optional file path to write JSON output.")
    args = parser.parse_args()

    settings = get_settings()
    embedder = get_sentence_embedder(settings)
    urdu_translator = None if args.no_urdu else get_urdu_translator(settings)

    if args.claim:
        service = get_verification_service(settings)
        verification = service.verify(text=args.claim, include_title_as_claim=False)
        payload: dict[str, Any] = verification.model_dump(mode="json")
    else:
        payload = scrape_and_cluster_pakistani_channels(
            timeout_seconds=min(settings.verification_timeout_seconds, 5.0),
            min_sources=max(2, args.min_sources),
            max_per_channel=max(0, args.max_per_channel),
            include_urdu=not args.no_urdu,
            embedder=embedder,
            urdu_translator=urdu_translator,
        )

    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(serialized, encoding="utf-8")

    if args.json:
        print(serialized)
        return

    if args.claim:
        print(f"Verdict: {payload.get('overall_verdict')} ({payload.get('status')})")
        if payload.get("grounded_summary"):
            print(f"Summary: {payload['grounded_summary']}")
        for cluster in payload.get("event_clusters", []):
            pubs = ", ".join(cluster.get("publishers", []))
            print(
                f"  [Cluster #{cluster['cluster_id']}] {cluster['label']} "
                f"(sources={cluster['source_count']}: {pubs})"
            )
        for art in payload.get("news_coverage", {}).get("articles", []):
            print(f"  - [{art.get('source_name')}] {art.get('title')} -> {art.get('url')}")
    else:
        print(
            f"Polled {payload['channels_polled']} Pakistani news channels; "
            f"collected {payload['total_articles']} unique articles; "
            f"formed {len(payload['clusters'])} cross-channel verified cluster(s)."
        )
        for cluster in payload["clusters"][:15]:
            pubs = ", ".join(cluster["publishers"])
            print(
                f"\n[Cluster #{cluster['cluster_id']}] ({cluster['source_count']} channels: {pubs})"
                f"\n  Headline: {cluster['headline']}"
            )
            for art in cluster["articles"]:
                print(f"  - [{art['source_name']}] {art['title']} ({art['url']})")


if __name__ == "__main__":
    main()
