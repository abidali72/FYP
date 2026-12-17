"""Evaluate stance, verdict, and event clustering accuracy on Pakistani news claims."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for path in (REPO_ROOT, BACKEND_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.core.config import Settings  # noqa: E402
from app.dependencies.services import (  # noqa: E402
    get_cross_encoder_reranker,
    get_nli_stance_classifier,
    get_sentence_embedder,
)
from app.services.rag_retrieval import (  # noqa: E402
    RawCandidatePassage,
    build_event_clusters,
    evaluate_claims_and_synthesize,
    rerank_evidence_passages,
)

DEFAULT_DATASET = REPO_ROOT / "datasets" / "benchmarks" / "pakistan_news_eval.json"


def _evaluate_case(
    case: dict[str, Any],
    *,
    nli_classifier: object | None,
    sentence_embedder: object | None,
    cross_encoder_reranker: object | None,
) -> dict[str, Any]:
    candidates = [
        RawCandidatePassage(
            source_type="news",
            provider="Publisher article",
            title=item["title"],
            snippet=item["snippet"],
            url=item["url"],
            publisher=item["publisher"],
            published_at=item.get("published_at"),
        )
        for item in case["candidate_passages"]
    ]
    claims = [(case["claim"], 0.9)]
    passages = rerank_evidence_passages(
        claims,
        candidates,
        limit=12,
        nli_classifier=nli_classifier,  # type: ignore[arg-type]
        sentence_embedder=sentence_embedder,  # type: ignore[arg-type]
        cross_encoder_reranker=cross_encoder_reranker,  # type: ignore[arg-type]
    )
    clusters = build_event_clusters(claims, passages)
    _, verdict, _, summary = evaluate_claims_and_synthesize(
        claims,
        passages,
        event_clusters=clusters,
        enable_decisive_verdicts=True,
    )

    gold_by_url = {item["url"]: item for item in case["candidate_passages"]}
    stance_matches = 0
    stance_total = 0
    cluster_by_event_group: dict[str, set[int | None]] = defaultdict(set)
    event_groups_by_cluster: dict[int, set[str]] = defaultdict(set)
    passage_details = []
    for p in passages:
        gold_item = gold_by_url.get(p.url or "")
        gold_stance = gold_item["gold_stance"] if gold_item else None
        event_group = gold_item["event_group"] if gold_item else None
        if gold_stance is not None:
            stance_total += 1
            if p.stance == gold_stance:
                stance_matches += 1
        if event_group is not None:
            cluster_by_event_group[event_group].add(p.event_cluster)
            if p.event_cluster is not None:
                event_groups_by_cluster[p.event_cluster].add(event_group)
        passage_details.append(
            {
                "publisher": p.publisher,
                "stance": p.stance,
                "gold_stance": gold_stance,
                "event_cluster": p.event_cluster,
                "event_group": event_group,
                "relevance": p.relevance_score,
                "semantic": p.semantic_score,
            }
        )

    max_cluster_sources = max((c.source_count for c in clusters), default=0)
    min_expected = int(case.get("expected_cluster_min_sources", 2))
    cluster_purity_ok = all(len(groups) == 1 for groups in event_groups_by_cluster.values())
    separated_ok = True
    if case.get("expected_separated_groups"):
        assigned = [
            next(iter(cids - {None})) for cids in cluster_by_event_group.values() if (cids - {None})
        ]
        separated_ok = (
            len(cluster_by_event_group) >= 2
            and len(assigned) == len(cluster_by_event_group)
            and len(set(assigned)) == len(assigned)
        )

    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "gold_verdict": case["gold_verdict"],
        "pred_verdict": verdict,
        "verdict_correct": verdict == case["gold_verdict"],
        "stance_matches": stance_matches,
        "stance_total": stance_total,
        "max_cluster_sources": max_cluster_sources,
        "cluster_size_ok": max_cluster_sources >= min_expected,
        "cluster_purity_ok": cluster_purity_ok,
        "separated_ok": separated_ok,
        "clusters": [c.model_dump(mode="json") for c in clusters],
        "passages": passage_details,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, help="Optional JSON report output path.")
    args = parser.parse_args()

    settings = Settings(_env_file=None)
    nli = get_nli_stance_classifier(settings)
    embedder = get_sentence_embedder(settings)
    reranker = get_cross_encoder_reranker(settings)

    cases = json.loads(args.dataset.read_text(encoding="utf-8"))
    results = [
        _evaluate_case(
            case,
            nli_classifier=nli,
            sentence_embedder=embedder,
            cross_encoder_reranker=reranker,
        )
        for case in cases
    ]

    by_category: dict[str, Counter[str]] = defaultdict(Counter)
    total_stance_ok = 0
    total_stance = 0
    cluster_ok = 0
    for r in results:
        cat = r["category"]
        by_category[cat]["total"] += 1
        by_category[cat]["verdict_ok"] += int(r["verdict_correct"])
        if cat == "old_event_recycled" and r["pred_verdict"] in {
            "supported",
            "refuted",
        }:
            by_category[cat]["false_decisive"] += 1
        total_stance_ok += r["stance_matches"]
        total_stance += r["stance_total"]
        if r["cluster_size_ok"] and r["cluster_purity_ok"] and r["separated_ok"]:
            cluster_ok += 1

    summary = {
        "total_cases": len(results),
        "verdict_accuracy": sum(r["verdict_correct"] for r in results) / max(1, len(results)),
        "stance_accuracy": total_stance_ok / max(1, total_stance),
        "clustering_pass_rate": cluster_ok / max(1, len(results)),
        "old_event_false_decisive": by_category["old_event_recycled"]["false_decisive"],
        "by_category": {k: dict(v) for k, v in sorted(by_category.items())},
        "models": {
            "nli": bool(nli and getattr(nli, "is_available", lambda: False)()),
            "embedder": bool(embedder and getattr(embedder, "is_available", lambda: False)()),
            "reranker": bool(reranker and getattr(reranker, "is_available", lambda: False)()),
        },
        "cases": results,
    }

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Pakistani News Eval ({summary['total_cases']} cases) | "
        f"Verdict Acc: {summary['verdict_accuracy']:.1%} | "
        f"Stance Acc: {summary['stance_accuracy']:.1%} | "
        f"Clustering Pass: {summary['clustering_pass_rate']:.1%} | "
        f"Old-Event False Decisive: {summary['old_event_false_decisive']}"
    )
    for cat, counts in summary["by_category"].items():
        print(f"  - {cat}: {counts}")
    for r in results:
        ok = (
            r["verdict_correct"]
            and r["cluster_size_ok"]
            and r["cluster_purity_ok"]
            and r["separated_ok"]
        )
        if not ok:
            print(
                f"  [MISS] {r['case_id']} ({r['category']}): "
                f"gold={r['gold_verdict']} pred={r['pred_verdict']} "
                f"cluster_sources={r['max_cluster_sources']} purity={r['cluster_purity_ok']} "
                f"sep={r['separated_ok']}"
            )
            for p in r["passages"]:
                print(
                    f"      {p['publisher']}: pred={p['stance']} gold={p['gold_stance']} "
                    f"cluster={p['event_cluster']} rel={p['relevance']} sem={p['semantic']}"
                )


if __name__ == "__main__":
    main()
