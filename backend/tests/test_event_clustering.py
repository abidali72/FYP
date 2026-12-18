"""Exercise dated event separation and passage selection."""

from itertools import permutations
from types import SimpleNamespace

import numpy as np
from app.services.event_clustering import (
    cluster_events,
    different_event_date,
    extract_primary_event_date,
)
from app.services.rag_retrieval import (
    RawCandidatePassage,
    build_event_clusters,
    chunk_extract_passages,
    rerank_evidence_passages,
    tokenize_terms,
)


def test_hdbscan_groups_same_event_reports_and_separates_different_years() -> None:
    docs = [
        "Zurich downtown bridge reopened after repairs in 2020",
        "Zurich bridge reopened after downtown repairs in 2020",
        "Zurich downtown bridge reopened after repairs in 2024",
        "Zurich bridge reopened after downtown repairs in 2024",
        "Mountain snowstorm forced schools to close",
    ]
    vectors = [[1, 0, 0], [1, 0.02, 0], [1, 0.03, 0], [1, 0.05, 0], [0, 0, 1]]
    result = cluster_events(
        [vectors[0]],
        vectors,
        docs,
        [f"story-{i}" for i in range(len(docs))],
        [set(tokenize_terms(doc)) for doc in docs],
    )
    first, second, third, fourth, noise = result.groups
    assert first is not None and first == second
    assert third is not None and third == fourth
    assert first != third
    assert noise is None


def test_undated_report_joins_closest_compatible_event_in_every_input_order() -> None:
    docs = [
        "Zurich downtown bridge reopened after repairs in 2020",
        "Zurich downtown bridge reopened after repairs in 2024",
        "Zurich downtown bridge reopened after repairs",
    ]
    vectors = [[0.7, 0.7], [0.99, 0.01], [1, 0]]
    for order in permutations(range(3)):
        result = cluster_events(
            [[1, 0]],
            [vectors[i] for i in order],
            [docs[i] for i in order],
            [f"story-{i}" for i in order],
            [set(tokenize_terms(docs[i])) for i in order],
        )
        assert dict(zip(order, result.groups, strict=True)) == {0: None, 1: 1, 2: 1}


def test_repeated_excerpts_cannot_move_the_center_or_create_density() -> None:
    docs = [
        "Zurich downtown bridge reopened after repairs",
        "Zurich bridge reopened after repairs downtown",
        "Davos storm closed schools",
    ]
    vectors = [[1, 0.2], [1, -0.3], [-1, 0.1]]

    def group(indices: list[int]):
        return cluster_events(
            [[1, 0]],
            [vectors[i] for i in indices],
            [docs[i] for i in indices],
            [f"story-{i}" for i in indices],
            [set(tokenize_terms(docs[i])) for i in indices],
            center_embeddings=True,
        )

    baseline = group([0, 1, 2])
    repeated = group([0, 1, 2] + [0] * 10)
    assert baseline.groups == (1, 1, None)
    assert repeated.groups == baseline.groups + (1,) * 10
    assert repeated.cluster_coherence == baseline.cluster_coherence
    np.testing.assert_allclose(repeated.claim_similarity[:, :3], baseline.claim_similarity)
    assert group([0, 0]).groups == (None, None)


def test_noise_cannot_bridge_distinct_hdbscan_labels(monkeypatch) -> None:
    from sklearn.cluster import HDBSCAN

    # Isolate the post-processing from sklearn's cluster selection on tiny inputs.
    monkeypatch.setattr(HDBSCAN, "fit_predict", lambda self, x: np.array([0, 0, 1, 1, -1, -1]))
    docs = [
        "Zurich bridge reopened after repairs",
        "Zurich bridge open following repairs",
        "Zurich bridge resumed traffic after repairs",
        "Zurich bridge repairs completed",
        "Zurich bridge traffic resumed following repairs",
        "Davos storm closed schools",
    ]
    vectors = [[1, 0.6], [1, 0.5], [1, 0.1], [1, 0], [1, 0.05], [0, -1]]
    result = cluster_events(
        [[1, 0]],
        vectors,
        docs,
        [f"story-{i}" for i in range(len(docs))],
        [set(tokenize_terms(doc)) for doc in docs],
    )
    assert result.groups == (1, 1, 2, 2, 2, None)


def test_event_dates_recognize_same_day_in_english_and_iso_formats() -> None:
    claim = "The bridge reopened on April 12, 2024."
    assert not different_event_date(claim, "The bridge reopened on 2024-04-12.")
    assert different_event_date(claim, "The bridge reopened on April 19, 2024.")


def test_chunking_preserves_a_long_sentence_tail_and_a_short_fact() -> None:
    text = (
        "Officials provided a long account of the inspection "
        + "and reviewed the bridge alongside engineers " * 9
        + "before confirming the north crossing remained open. No one was hurt."
    )
    chunks = chunk_extract_passages(text, max_chars=250, max_chunks=5)
    joined = " ".join(chunks)
    assert all(len(chunk) <= 250 for chunk in chunks)
    assert "the north crossing remained open" in joined
    assert "No one was hurt." in joined


def test_reranker_keeps_distinct_years_and_never_counts_wrong_year_as_support() -> None:
    class AgreeingModel:
        def is_available(self):
            return True

        def predict_stance_batch(self, pairs):
            return [SimpleNamespace(stance="corroborating") for _ in pairs]

    claim = "Zurich engineers reopened the downtown bridge after safety repairs in 2020."
    match = RawCandidatePassage(
        source_type="news",
        provider="City News",
        title="Zurich bridge reopened in 2020",
        snippet="In 2020 Zurich engineers reopened the downtown bridge after safety repairs.",
        url="https://example.org/2020",
        publisher="City News",
        published_at="2026-11-10",
    )
    other_year = RawCandidatePassage(
        source_type="news",
        provider="City News",
        title="Zurich bridge reopened in 2024",
        snippet="In 2024 Zurich engineers reopened the downtown bridge after safety repairs.",
        url="https://example.org/2024",
        publisher="City News",
        published_at="2024-06-01",
    )
    same_story = RawCandidatePassage(
        source_type="news",
        provider="City News",
        title="Other part of the same article",
        snippet=(
            "The downtown Zurich bridge resumed service after workers completed repairs in 2020."
        ),
        url=match.url,
        publisher="City News",
        published_at="2026-11-10",
    )
    ranked = rerank_evidence_passages(
        [(claim, 0.9)], [match, other_year, same_story], nli_classifier=AgreeingModel()
    )
    assert [(item.url, item.stance) for item in ranked] == [
        (match.url, "corroborating"),
        (other_year.url, "related"),
    ]


def test_event_dates_and_extract_primary_event_date_support_intl_and_month_year() -> None:
    assert not different_event_date("Reported on 12 April 2024.", "Updated April 12, 2024.")
    assert different_event_date("Ended in May 2023.", "Updated in October 2023.")
    assert extract_primary_event_date("Declared on 5 May 2023 after review.") == "2023-05-05"
    assert extract_primary_event_date("Policy took effect in May 2023.") == "2023-05"


def test_centered_anisotropic_and_asymmetric_passage_clustering_plus_summary() -> None:
    # Anisotropic base bias [10, 0, 0] collapses uncentered cosine similarities;
    # center_embeddings=True recovers clean cluster separation.
    docs = [
        (
            "Zurich inspectors reopened the central railway bridge on 12 April 2024 after "
            "structural tests and safety checks across all commuter platforms."
        ),
        "Zurich bridge reopened April 12, 2024",
        "Mountain snowstorm closed schools in Davos in December 2024",
    ]
    claim = "Zurich central bridge reopened in April 2024"
    vecs_claims = [[10.0, 1.0, 0.0]]
    vecs_docs = [[10.0, 0.95, 0.0], [10.0, 0.92, 0.0], [10.0, -1.0, 1.2]]
    centered = cluster_events(
        vecs_claims,
        vecs_docs,
        docs,
        ["s1", "s2", "s3"],
        [set(tokenize_terms(d)) for d in docs],
        center_embeddings=True,
    )
    assert centered.groups[0] is not None and centered.groups[0] == centered.groups[1]
    assert centered.groups[2] is None
    assert centered.cluster_coherence[centered.groups[0]] > 0.7

    class _MockBert:
        embedding_centering = False
        semantic_floor = 0.42

        def is_available(self) -> bool:
            return True

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            out = []
            for item in texts:
                if "zurich" in item.lower() or "bridge" in item.lower():
                    out.append([0.98, 0.20])
                else:
                    out.append([0.0, 1.0])
            return out

    passages = rerank_evidence_passages(
        [(claim, 0.9)],
        [
            RawCandidatePassage(
                source_type="news",
                provider="Reuters",
                title="Zurich bridge reopened April 12, 2024",
                snippet="Zurich inspectors reopened the central railway bridge on 12 April 2024.",
                url="https://reuters.example/bridge",
                publisher="Reuters",
                published_at="2024-04-12T10:00:00Z",
            ),
            RawCandidatePassage(
                source_type="news",
                provider="BBC News",
                title="Commuters return as Zurich bridge reopens after checks",
                snippet=(
                    "Inspectors confirmed the central railway bridge reopened on April 12, 2024."
                ),
                url="https://bbc.example/bridge",
                publisher="BBC News",
                published_at="2024-04-12T11:00:00Z",
            ),
            RawCandidatePassage(
                source_type="news",
                provider="Alpine Times",
                title="Davos snowstorm bulletin",
                snippet="Mountain snowstorm closed schools in Davos.",
                url="https://alpine.example/snow",
                publisher="Alpine Times",
                published_at="2024-12-01T08:00:00Z",
            ),
        ],
        sentence_embedder=_MockBert(),
    )
    assert len(passages) == 2
    assert all(p.semantic_score is not None and p.semantic_score >= 0.9 for p in passages)
    assert passages[0].event_cluster == 1 and passages[1].event_cluster == 1
    summaries = build_event_clusters([(claim, 0.9)], passages)
    assert len(summaries) == 1
    assert summaries[0].cluster_id == 1
    assert summaries[0].event_date == "2024-04-12"
    assert summaries[0].source_count == 2
    assert summaries[0].publishers == ["Reuters", "BBC News"]


def test_event_clustering_separates_quantities_and_merges_acronym_and_yearless_codate() -> None:
    docs = [
        "Severe flooding submerged Shahrah-e-Faisal in Karachi on October 12, 2024.",
        (
            "Rescue teams cleared stranded vehicles on Karachi's "
            "Shahrah-e-Faisal after October 12 flooding."
        ),
        "Twelve passengers died in a coach crash near Quetta on May 4, 2025.",
        "Forty-one passengers died in a bus crash near Quetta on May 4, 2025.",
        "European Central Bank cut interest rates by 25 basis points on June 6, 2024.",
        "On 6 June 2024, the ECB lowered its benchmark policy rate by 0.25 percentage points.",
    ]
    vectors = [
        [1.0, 0.0, 0.0],
        [0.92, 0.05, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.99, 0.02],
        [0.0, 0.0, 1.0],
        [0.0, 0.05, 0.90],
    ]
    result = cluster_events(
        [vectors[0]],
        vectors,
        docs,
        [f"doc-{i}" for i in range(len(docs))],
        [set(tokenize_terms(d)) for d in docs],
    )
    karachi_a, karachi_b, quetta_12, quetta_41, ecb_full, ecb_abbr = result.groups
    assert karachi_a is not None and karachi_a == karachi_b
    assert quetta_12 is None and quetta_41 is None
    assert ecb_full is not None and ecb_full == ecb_abbr


def test_event_clustering_ignores_publisher_attributions_and_wire_datelines() -> None:
    docs = [
        (
            "ISLAMABAD: Finance Division kept petrol price unchanged while cutting diesel "
            "by Rs 4 per litre."
        ),
        (
            "Geo News confirmed federal authorities kept petrol price unchanged and slashed "
            "diesel by Rs 4 per litre."
        ),
    ]
    vectors = [[0.98, 0.15], [0.97, 0.18]]
    result = cluster_events(
        [vectors[0]],
        vectors,
        docs,
        ["dawn-fuel", "geo-fuel"],
        [set(tokenize_terms(d)) for d in docs],
    )
    assert result.groups[0] is not None and result.groups[0] == result.groups[1]


def test_event_clustering_ignores_channel_numbers_clocks_and_propagates_coherence() -> None:
    """Broadcast channel numbers and clock times do not split stories; coherence propagates."""
    from app.services.rag_retrieval import (
        RawCandidatePassage,
        build_event_clusters,
        rerank_evidence_passages,
    )

    docs = [
        "24 News HD reported at 3:30 pm that SBP held the policy rate unchanged in Karachi.",
        "92 News HD said at 4 pm the State Bank of Pakistan held its key policy rate in Karachi.",
    ]
    vectors = [[0.99, 0.10], [0.97, 0.14]]
    res = cluster_events(
        [vectors[0]],
        vectors,
        docs,
        ["ch-24", "ch-92"],
        [set(tokenize_terms(d)) for d in docs],
    )
    assert res.groups[0] is not None and res.groups[0] == res.groups[1]
    assert 1 in res.cluster_coherence and res.cluster_coherence[1] > 0.95

    class _CoherenceEmbedder:
        embedding_centering = False
        semantic_floor = 0.45

        def is_available(self) -> bool:
            return True

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            # Give identical direction so pairwise coherence is ~1.0 (not overwritten by 0.5).
            return [[0.8, 0.6] for _ in texts]

    claims = [("State Bank of Pakistan kept its benchmark policy rate unchanged in Karachi.", 0.9)]
    coherence_map: dict[int, float] = {}
    passages = rerank_evidence_passages(
        claims,
        [
            RawCandidatePassage(
                source_type="news",
                provider="24 News HD",
                title="SBP policy rate decision announced in Karachi",
                snippet=docs[0],
                url="https://24newshd.example/sbp",
                publisher="24 News HD",
                published_at="2026-12-10T10:30:00Z",
            ),
            RawCandidatePassage(
                source_type="news",
                provider="92 News HD",
                title="State Bank of Pakistan holds key policy rate in Karachi",
                snippet=docs[1],
                url="https://92newshd.example/sbp",
                publisher="92 News HD",
                published_at="2026-12-10T11:00:00Z",
            ),
        ],
        sentence_embedder=_CoherenceEmbedder(),
        coherence_out=coherence_map,
    )
    assert coherence_map and coherence_map[1] >= 0.99
    built = build_event_clusters(claims, passages, cluster_coherence=coherence_map)
    assert built and built[0].coherence_score == coherence_map[1]


def test_event_clustering_rejects_country_masked_city_splits_and_multidate_merges() -> None:
    """Broad country overlap must not mask distinct cities, routes must not mask counts."""
    docs = [
        "Heavy flooding submerged roads in Karachi, Pakistan after October 12, 2024 rains.",
        "Rescue teams cleared flooded avenues in Karachi, Pakistan on Oct 12 2024.",
        "Protesters blocked highway traffic in Lahore, Pakistan on October 12, 2024.",
        "Twelve passengers died in a crash near Highway 4 in Quetta on May 4, 2025.",
        "Forty-one passengers died in a crash near Highway 4 in Quetta on May 4, 2025.",
        (
            "Updated October 13, 2024 after the October 12 storm hit the north rail corridor "
            "outside Zurich."
        ),
        "November 18, 2024 windstorm damaged power lines along the rail corridor near Zurich.",
    ]
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.95, 0.05, 0.0, 0.0],
        [0.94, 0.06, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.99, 0.02, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.96, 0.05],
    ]
    res = cluster_events(
        [vectors[0]],
        vectors,
        docs,
        [f"story-{i}" for i in range(len(docs))],
        [set(tokenize_terms(d)) for d in docs],
    )
    kar_a, kar_b, lahore, q_12, q_41, oct_storm, nov_storm = res.groups
    assert kar_a is not None and kar_a == kar_b
    assert lahore is None
    assert q_12 is None and q_41 is None
    assert oct_storm is None and nov_storm is None
    assert different_event_date(docs[5], docs[6]) is True
