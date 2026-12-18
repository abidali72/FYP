"""Comprehensive, leakage-free baseline evaluator across SentinelIQ AI modules."""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from app.core.config import Settings
from app.dependencies.services import get_sentence_embedder, get_vision_service
from app.services.event_clustering import cluster_events
from app.services.rag_retrieval import (
    _has_explicit_negation_cue,
    apply_factual_stance_guards,
    classify_stance,
    tokenize_terms,
)

from ai.base.registry import ModelRegistry
from ai.geolocation.evaluation.metrics import compute_geoparsing_metrics
from ai.geolocation.inference.service import GeolocationService
from ai.geolocation.resolution.disambiguator import geodesic_distance_km
from ai.nlp.config import NLPConfig
from ai.nlp.evaluation.metrics import (
    binary_roc_auc,
    brier_score,
    classification_report,
    expected_calibration_error,
    negative_log_likelihood,
    selective_metrics,
)
from ai.nlp.inference.nli_stance import TransformersNLIStanceClassifier
from ai.nlp.models.loader import load_sequence_classifier
from ai.nlp.models.ner import load_entity_extractor
from ai.nlp.preprocessing.text import prepare_input
from ai.ocr.evaluation.metrics import (
    character_error_rate,
    word_error_rate,
)
from ai.ocr.inference.service import OCRService
from ai.vision.evaluation.metrics import (
    classification_report as vis_classification_report,
)
from shared.contracts.enums import ModuleStatus
from shared.contracts.vision import VisionResult

REPO_ROOT = Path(__file__).resolve().parents[1]
BM_ROOT = REPO_ROOT / "datasets" / "benchmarks"
OUT_DIR = REPO_ROOT / "storage" / "benchmarks" / "baseline_audit"


def eval_ir_suite() -> dict[str, Any]:
    """Measure Precision@K, Recall@K, MRR, and nDCG@10 on AVeriTeC-IR & SciFact-IR."""
    settings = Settings()
    embedder = get_sentence_embedder(settings)

    def _run_ir(
        corpus_path: Path,
        queries_path: Path,
        qrels_map: dict[str, set[str]],
        max_queries: int = 200,
    ) -> dict[str, Any]:
        corpus = [
            json.loads(line)
            for line in corpus_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        queries = [
            json.loads(line)
            for line in queries_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        queries = [q for q in queries if q["query_id"] in qrels_map][:max_queries]

        doc_ids = [d["doc_id"] for d in corpus]
        doc_texts = [f"{d.get('title', '')} {d['text']}".strip() for d in corpus]
        tok_docs = [list(tokenize_terms(t)) for t in doc_texts]
        n_docs = len(tok_docs)
        avgdl = sum(len(td) for td in tok_docs) / max(1, n_docs)
        df_map: Counter[str] = Counter()
        tf_docs: list[Counter[str]] = []
        postings: dict[str, list[int]] = defaultdict(list)
        for di, td in enumerate(tok_docs):
            c = Counter(td)
            tf_docs.append(c)
            for term in c:
                df_map[term] += 1
                postings[term].append(di)

        def _bm25_fast(q_text: str) -> list[float]:
            scores = [0.0] * n_docs
            k1, b = 1.5, 0.75
            for term in set(tokenize_terms(q_text)):
                df = df_map.get(term, 0)
                if not df:
                    continue
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                for di in postings[term]:
                    tf = tf_docs[di][term]
                    dl = len(tok_docs[di])
                    scores[di] += (
                        idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(1e-9, avgdl)))
                    )
            return scores

        # Cache dense embeddings for reproducible fast reruns
        cache_file = OUT_DIR / f"_emb_{corpus_path.parent.name}.npz"
        t0 = time.perf_counter()
        if cache_file.is_file():
            npz = np.load(cache_file)
            d_vecs = npz["d_vecs"]
            q_vecs = npz["q_vecs"]
        else:
            print(
                f"    IR embedding {len(doc_texts)} docs + {len(queries)} queries...",
                flush=True,
            )
            d_vecs = (
                np.asarray(embedder.embed_texts(doc_texts), dtype=np.float32)
                if embedder.is_available()
                else None
            )
            if d_vecs is not None:
                norms = np.linalg.norm(d_vecs, axis=1, keepdims=True)
                d_vecs = d_vecs / np.maximum(norms, 1e-8)
            q_vecs = (
                np.asarray(
                    embedder.embed_texts(
                        [q["claim"] if "claim" in q else q["text"] for q in queries]
                    ),
                    dtype=np.float32,
                )
                if embedder.is_available()
                else None
            )
            if q_vecs is not None:
                qnorms = np.linalg.norm(q_vecs, axis=1, keepdims=True)
                q_vecs = q_vecs / np.maximum(qnorms, 1e-8)
            if d_vecs is not None and q_vecs is not None:
                np.savez(cache_file, d_vecs=d_vecs, q_vecs=q_vecs)
        embed_s = time.perf_counter() - t0
        bm25_all = [_bm25_fast(q["claim"] if "claim" in q else q["text"]) for q in queries]

        results: dict[str, dict[str, float]] = {}
        for mode in ("bm25", "dense", "hybrid_rrf"):
            if mode in ("dense", "hybrid_rrf") and d_vecs is None:
                continue
            p5s, r5s, r10s, mrrs, ndcg10s = [], [], [], [], []
            for qi, q in enumerate(queries):
                gold = qrels_map[q["query_id"]]

                if mode == "bm25":
                    scores = bm25_all[qi]
                    ranked_idx = sorted(range(n_docs), key=lambda i: scores[i], reverse=True)[:10]
                elif mode == "dense":
                    sims = d_vecs @ q_vecs[qi]
                    ranked_idx = np.argsort(-sims)[:10].tolist()
                else:
                    bm25 = bm25_all[qi]
                    bm_rank = {
                        idx: rank
                        for rank, idx in enumerate(
                            sorted(range(n_docs), key=lambda i: bm25[i], reverse=True)[:60],
                            1,
                        )
                    }
                    sims = d_vecs @ q_vecs[qi]
                    dn_rank = {
                        idx: rank for rank, idx in enumerate(np.argsort(-sims)[:60].tolist(), 1)
                    }
                    cand_ids = set(bm_rank) | set(dn_rank)
                    rrf = {
                        idx: (1.0 / (60 + bm_rank[idx]) if idx in bm_rank else 0.0)
                        + (1.0 / (60 + dn_rank[idx]) if idx in dn_rank else 0.0)
                        for idx in cand_ids
                    }
                    ranked_idx = sorted(cand_ids, key=lambda i: rrf[i], reverse=True)[:10]

                top10 = [doc_ids[i] for i in ranked_idx]
                top5 = top10[:5]
                p5s.append(sum(1 for did in top5 if did in gold) / 5.0)
                r5s.append(sum(1 for did in top5 if did in gold) / len(gold))
                r10s.append(sum(1 for did in top10 if did in gold) / len(gold))
                rr = 0.0
                for rk, did in enumerate(top10, 1):
                    if did in gold:
                        rr = 1.0 / rk
                        break
                mrrs.append(rr)
                dcg = sum(1.0 / math.log2(rk + 1) for rk, did in enumerate(top10, 1) if did in gold)
                idcg = sum(1.0 / math.log2(rk + 1) for rk in range(1, min(len(gold), 10) + 1))
                ndcg10s.append(dcg / idcg if idcg > 0 else 0.0)

            results[mode] = {
                "queries": float(len(queries)),
                "precision@5": round(sum(p5s) / len(p5s), 4),
                "recall@5": round(sum(r5s) / len(r5s), 4),
                "recall@10": round(sum(r10s) / len(r10s), 4),
                "mrr@10": round(sum(mrrs) / len(mrrs), 4),
                "ndcg@10": round(sum(ndcg10s) / len(ndcg10s), 4),
            }
        return {
            "corpus_size": len(corpus),
            "embed_seconds": round(embed_s, 2),
            "modes": results,
        }

    out: dict[str, Any] = {}
    av_dir = BM_ROOT / "averitec_splits"
    av_q_raw = [
        json.loads(line)
        for line in (av_dir / "averitec_ir_queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    av_held = [q for q in av_q_raw if q["split"] == "heldout"]
    av_qrels = {q["query_id"]: set(q["gold_doc_ids"]) for q in av_held}
    (OUT_DIR / "_tmp_av_held_q.jsonl").write_text(
        "\n".join(json.dumps(q) for q in av_held) + "\n", encoding="utf-8"
    )
    out["averitec_ir_heldout"] = _run_ir(
        av_dir / "averitec_ir_corpus.jsonl",
        OUT_DIR / "_tmp_av_held_q.jsonl",
        av_qrels,
        max_queries=285,
    )

    sf_dir = BM_ROOT / "retrieval_scifact"
    if (sf_dir / "corpus.jsonl").is_file() and (sf_dir / "test_qrels.jsonl").is_file():
        sf_qrels: dict[str, set[str]] = defaultdict(set)
        for line in (sf_dir / "test_qrels.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["score"] > 0:
                    sf_qrels[r["query_id"]].add(r["doc_id"])
        out["scifact_test"] = _run_ir(
            sf_dir / "corpus.jsonl", sf_dir / "queries.jsonl", sf_qrels, max_queries=300
        )
    return out


def eval_nli_stress() -> dict[str, Any]:
    """Benchmark heuristic classify_stance vs baseline NLI on the NLI stress test."""
    rows = [
        json.loads(line)
        for line in (BM_ROOT / "nli_stress/nli_stress_test.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    labels = ["corroborating", "contradicting", "related"]

    nli = TransformersNLIStanceClassifier(
        model_dir=REPO_ROOT / "model_artifacts/nlp/nli-stance-verifier",
        device="cpu",
        batch_size=16,
    )
    t0 = time.perf_counter()
    nli_preds = nli.predict_stance_batch([(r["passage"], r["claim"]) for r in rows])
    nli_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(rows))

    nli_base = TransformersNLIStanceClassifier(
        model_dir=REPO_ROOT / "model_artifacts/nlp/nli-stance-verifier-base",
        device="cpu",
        batch_size=16,
    )
    nli_base_preds = nli_base.predict_stance_batch([(r["passage"], r["claim"]) for r in rows])

    heur_preds = [classify_stance(r["claim"], r["passage"], source_type="news") for r in rows]
    guarded_heur_preds = [
        apply_factual_stance_guards(
            r["claim"],
            r["passage"],
            title=r["passage"],
            stance=pred,
            has_explicit_refute=_has_explicit_negation_cue(r["claim"], r["passage"], r["passage"]),
        )
        for r, pred in zip(rows, heur_preds, strict=True)
    ]
    guarded_base_preds = [
        apply_factual_stance_guards(
            r["claim"],
            r["passage"],
            title=r["passage"],
            stance=pred.stance,
            entailment=pred.entailment,
            contradiction=pred.contradiction,
            has_explicit_refute=_has_explicit_negation_cue(r["claim"], r["passage"], r["passage"]),
        )
        for r, pred in zip(rows, nli_base_preds, strict=True)
    ]

    out: dict[str, Any] = {"total": len(rows), "xsmall_ms_per_pair": round(nli_ms, 2)}
    for name, pred_list in [
        ("heuristic_classify_stance", heur_preds),
        ("guarded_heuristic", guarded_heur_preds),
        ("nli_deberta_v3_xsmall", [p.stance for p in nli_preds]),
        ("guarded_nli_deberta_v3_base", guarded_base_preds),
    ]:
        yt = [labels.index(r["gold_stance"]) for r in rows]
        yp = [labels.index(p) for p in pred_list]
        rep = classification_report(yt, yp, labels)
        by_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"ok": 0, "n": 0})
        for r, p in zip(rows, pred_list, strict=True):
            by_cat[r["category"]]["n"] += 1
            if p == r["gold_stance"]:
                by_cat[r["category"]]["ok"] += 1
        out[name] = {
            "accuracy": rep["accuracy"],
            "macro_f1": rep["macro_f1"],
            "per_category": {k: f"{v['ok']}/{v['n']}" for k, v in sorted(by_cat.items())},
        }
    return out


def _clustering_metrics(gold_ids: list[str], pred_groups: list[int | None]) -> dict[str, float]:
    # Treat None predictions as singleton clusters for standard cluster evaluation
    assigned = [f"C-{g}" if g is not None else f"SINGLE-{i}" for i, g in enumerate(pred_groups)]
    tp = fp = fn = 0
    for i in range(len(gold_ids)):
        for j in range(i + 1, len(gold_ids)):
            same_gold = gold_ids[i] == gold_ids[j]
            same_pred = assigned[i] == assigned[j]
            if same_gold and same_pred:
                tp += 1
            elif not same_gold and same_pred:
                fp += 1
            elif same_gold and not same_pred:
                fn += 1
    p_prec = tp / (tp + fp) if (tp + fp) else 1.0
    p_rec = tp / (tp + fn) if (tp + fn) else 1.0
    p_f1 = (2 * p_prec * p_rec / (p_prec + p_rec)) if (p_prec + p_rec) else 0.0

    # B-cubed
    g_map: dict[str, set[int]] = defaultdict(set)
    c_map: dict[str, set[int]] = defaultdict(set)
    for i, (g, c) in enumerate(zip(gold_ids, assigned, strict=True)):
        g_map[g].add(i)
        c_map[c].add(i)
    b3_p = sum(
        len(g_map[g] & c_map[c]) / len(c_map[c]) for g, c in zip(gold_ids, assigned, strict=True)
    ) / len(gold_ids)
    b3_r = sum(
        len(g_map[g] & c_map[c]) / len(g_map[g]) for g, c in zip(gold_ids, assigned, strict=True)
    ) / len(gold_ids)
    b3_f1 = (2 * b3_p * b3_r / (b3_p + b3_r)) if (b3_p + b3_r) else 0.0

    neg_pairs = sum(
        1
        for i in range(len(gold_ids))
        for j in range(i + 1, len(gold_ids))
        if gold_ids[i] != gold_ids[j]
    )
    pos_pairs = tp + fn
    return {
        "pairwise_precision": round(p_prec, 4),
        "pairwise_recall": round(p_rec, 4),
        "pairwise_f1": round(p_f1, 4),
        "bcubed_precision": round(b3_p, 4),
        "bcubed_recall": round(b3_r, 4),
        "bcubed_f1": round(b3_f1, 4),
        "false_merge_rate": round(fp / neg_pairs, 4) if neg_pairs else 0.0,
        "false_split_rate": round(fn / pos_pairs, 4) if pos_pairs else 0.0,
    }


def eval_events() -> dict[str, Any]:
    embedder = get_sentence_embedder(Settings())
    out: dict[str, Any] = {}
    for split in ("dev", "heldout"):
        docs = json.loads((BM_ROOT / "events" / f"events_{split}.json").read_text(encoding="utf-8"))
        texts = [d["text"] for d in docs]
        vecs = embedder.embed_texts(texts)
        res = cluster_events(
            [vecs[0]],
            vecs,
            texts,
            [d["doc_id"] for d in docs],
            [set(tokenize_terms(t)) for t in texts],
        )
        out[split] = _clustering_metrics([d["cluster_id"] for d in docs], res.groups)
    return out


def eval_nlp_liar2() -> dict[str, Any]:
    path = BM_ROOT / "nlp_independent" / "liar2_test.tsv"
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    texts = [r["text"] for r in rows]
    out: dict[str, Any] = {"samples": len(rows)}
    for ckpt in (
        "tinybert-4l-credibility-v2",
        "tinybert-4l-credibility-v2-2",
        "tinybert-4l-liar-binary",
    ):
        clf = load_sequence_classifier(
            REPO_ROOT / "model_artifacts/nlp" / ckpt, device="cpu", batch_size=64
        )
        probs = clf.predict_proba(texts)
        yt = [clf.card.labels.index(r["label"]) for r in rows]
        yp = [0 if p[0] >= p[1] else 1 for p in probs]
        margins = [abs(p[0] - p[1]) for p in probs]
        rep = classification_report(yt, yp, clf.card.labels)
        sel = selective_metrics(margins, [a == b for a, b in zip(yt, yp, strict=True)], 0.50)
        out[ckpt] = {
            "temperature": clf.card.temperature,
            "accuracy": rep["accuracy"],
            "macro_f1": rep["macro_f1"],
            "roc_auc": binary_roc_auc(
                [1 if r["label"] == "fake" else 0 for r in rows],
                [p[clf.card.labels.index("fake")] for p in probs],
            ),
            "ece": expected_calibration_error(yt, probs),
            "mce": maximum_calibration_error(yt, probs),
            "brier": brier_score(yt, probs),
            "nll": negative_log_likelihood(yt, probs),
            "cov@0.5": sel["coverage"],
            "sel_acc@0.5": sel["selective_accuracy"],
        }
    return out


def maximum_calibration_error(
    y_true: list[int], probs: list[list[float]], n_bins: int = 10
) -> float:
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for yt, pr in zip(y_true, probs, strict=True):
        pred = int(max(range(len(pr)), key=lambda i: pr[i]))
        conf = float(pr[pred])
        idx = min(n_bins - 1, int(conf * n_bins))
        bins[idx].append((conf, 1 if pred == yt else 0))
    return round(
        max(
            (abs(sum(a for _, a in b) / len(b) - sum(c for c, _ in b) / len(b)) for b in bins if b),
            default=0.0,
        ),
        6,
    )


def eval_geolocation() -> dict[str, Any]:
    geo = GeolocationService()
    nlp_cfg = NLPConfig(registry_path=REPO_ROOT / "model_artifacts/registry.yaml")
    reg = ModelRegistry.load(nlp_cfg.registry_path)
    ner = load_entity_extractor(reg, nlp_cfg)
    from shared.contracts.vision import GPSCoordinates

    out: dict[str, Any] = {}
    for split in ("dev", "heldout"):
        docs = json.loads(
            (BM_ROOT / "geolocation" / f"geo_{split}.json").read_text(encoding="utf-8")
        )
        pred_coords: list[tuple[float, float] | None] = []
        gold_coords: list[tuple[float, float]] = []
        country_ok = 0
        country_total = 0
        refusal_ok = 0
        refusal_total = 0
        exif_conflict_hits = 0
        exif_conflict_total = 0
        for doc in docs:
            prep = prepare_input(user_text=doc["text"])
            ents = ner.extract(prep) if ner is not None else None
            exif_pt = GPSCoordinates(**doc["exif_gps"]) if doc.get("exif_gps") else None
            res = geo.analyze(user_text=doc["text"], ocr_text=None, entities=ents, exif_gps=exif_pt)
            if doc.get("expected_exif_conflict"):
                exif_conflict_total += 1
                if res.coordinate_conflict_detected:
                    exif_conflict_hits += 1
            for req_ref in doc.get("ambiguous_refused", []):
                refusal_total += 1
                if not any(req_ref.lower() in loc.resolved_name.lower() for loc in res.locations):
                    refusal_ok += 1
            for exp in doc.get("expected", []):
                country_total += 1
                gold_coords.append((exp["lat"], exp["lon"]))
                match = next(
                    (
                        loc
                        for loc in res.locations
                        if exp["name"].lower() in loc.resolved_name.lower()
                        or geodesic_distance_km(loc.latitude, loc.longitude, exp["lat"], exp["lon"])
                        <= 150.0
                    ),
                    res.locations[0] if res.locations else None,
                )
                if match is not None:
                    pred_coords.append((match.latitude, match.longitude))
                    if match.country_code == exp["country_code"]:
                        country_ok += 1
                else:
                    pred_coords.append(None)
        geo_m = asdict(compute_geoparsing_metrics(pred_coords, gold_coords))
        out[split] = {
            **geo_m,
            "country_accuracy": round(country_ok / country_total, 4) if country_total else 1.0,
            "ambiguous_refusal_rate": round(refusal_ok / refusal_total, 4)
            if refusal_total
            else None,
            "exif_conflict_recall": (
                round(exif_conflict_hits / exif_conflict_total, 4) if exif_conflict_total else None
            ),
        }
    return out


def eval_ocr() -> dict[str, Any]:
    ocr = OCRService()
    manifest = json.loads((BM_ROOT / "ocr_eval" / "manifest.json").read_text(encoding="utf-8"))
    cers: list[float] = []
    wers: list[float] = []
    chrome_leaks = 0
    by_cond: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for item in manifest:
        res = ocr.extract(REPO_ROOT / item["image_path"])
        hyp = res.cleaned_text
        ref = item["reference_text"]
        cer = character_error_rate(ref, hyp)
        wer = word_error_rate(ref, hyp)
        cers.append(cer)
        wers.append(wer)
        by_cond[item["condition"]].append((cer, wer))
        for bad in item.get("ui_chrome_lines", []):
            for tok in ("10:42", "9:15", "retweets", "likes", "subscribe"):
                if tok in bad.lower() and tok in hyp.lower():
                    chrome_leaks += 1
                    break
    return {
        "overall": {
            "samples": len(manifest),
            "mean_cer": round(sum(cers) / max(1, len(cers)), 4),
            "mean_wer": round(sum(wers) / max(1, len(wers)), 4),
        },
        "chrome_leak_count": chrome_leaks,
        "by_condition": {
            k: {
                "cer": round(sum(x[0] for x in v) / len(v), 4),
                "wer": round(sum(x[1] for x in v) / len(v), 4),
            }
            for k, v in by_cond.items()
        },
    }


def _deepfake_score(result: VisionResult) -> float | None:
    """Use only confident, face-backed scores for thresholded benchmark decisions."""
    df = result.deepfake
    if df is None or df.status != ModuleStatus.SUCCESS or not df.faces_detected:
        return None
    return df.deepfake_score


def _face_metrics(targets: list[int], scores: list[float]) -> dict[str, float | None]:
    predictions = [int(score >= 0.5) for score in scores]
    rep = (
        vis_classification_report(targets, predictions, ("authentic", "deepfake")) if scores else {}
    )
    return {
        "accuracy": rep.get("accuracy"),
        "macro_f1": rep.get("macro_f1"),
        "roc_auc": binary_roc_auc(targets, scores),
    }


def eval_vision() -> dict[str, Any]:
    settings = Settings()
    vis = get_vision_service(settings)
    out: dict[str, Any] = {}

    # 1. AI-generated / manipulation eval (cifake_mit, ai_gen_apache)
    for ds_name in ("cifake_mit", "ai_gen_apache"):
        items = json.loads(
            (BM_ROOT / "vision_multimodal" / ds_name / "manifest.json").read_text(encoding="utf-8")
        )
        yt, yp, scores = [], [], []
        qf_yt, qf_yp, qf_scores = [], [], []
        for idx, it in enumerate(items):
            if idx % 30 == 0:
                print(f"    vision [{ds_name}] {idx}/{len(items)}", flush=True)
            vr = vis.analyze(REPO_ROOT / it["image_path"])
            y = 1 if it["polarity"] == "manipulated" else 0
            p = (
                vr.manipulation.manipulation_score
                if (vr.manipulation and vr.manipulation.manipulation_score is not None)
                else 0.5
            )
            yt.append(y)
            scores.append(float(p))
            yp.append(1 if p >= 0.5 else 0)
            if it.get("qf70_path"):
                vrq = vis.analyze(REPO_ROOT / it["qf70_path"])
                pq = (
                    vrq.manipulation.manipulation_score
                    if (vrq.manipulation and vrq.manipulation.manipulation_score is not None)
                    else 0.5
                )
                qf_yt.append(y)
                qf_scores.append(float(pq))
                qf_yp.append(1 if pq >= 0.5 else 0)
        rep = vis_classification_report(yt, yp, ("authentic", "manipulated"))
        probs = [[1.0 - s, s] for s in scores]
        qf_rep = (
            vis_classification_report(qf_yt, qf_yp, ("authentic", "manipulated")) if qf_yt else {}
        )
        out[ds_name] = {
            "samples": len(yt),
            "accuracy": rep["accuracy"],
            "macro_f1": rep["macro_f1"],
            "roc_auc": binary_roc_auc(yt, scores),
            "ece": expected_calibration_error(yt, probs),
            "brier": brier_score(yt, probs),
            "qf70_accuracy": qf_rep.get("accuracy"),
            "qf70_roc_auc": binary_roc_auc(qf_yt, qf_scores) if qf_yt else None,
        }

    # 2. Compare face and whole-image decisions on the same scored images.
    df_items = json.loads(
        (BM_ROOT / "vision_multimodal" / "deepfake_faces" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    det_yt, det_scores = [], []
    paired_yt, paired_df, paired_manip = [], [], []
    statuses: Counter[str] = Counter()
    models_used: set[str] = set()
    with_face = no_face = 0
    for idx, it in enumerate(df_items):
        if idx % 30 == 0:
            print(f"    vision [deepfake_faces] {idx}/{len(df_items)}", flush=True)
        if it.get("polarity") not in ("authentic", "deepfake"):
            statuses["unknown_label"] += 1
            continue
        vr = vis.analyze(REPO_ROOT / it["image_path"])
        models_used.update(m.model_id for m in (vr.model_meta, *vr.sub_models) if m)
        y = 1 if it["polarity"] == "deepfake" else 0
        df = vr.deepfake
        statuses[df.status.value if df else "unknown"] += 1
        if df and df.faces_detected:
            with_face += 1
        elif df and df.status == ModuleStatus.MISSING_RESULTS and df.frames_evaluated:
            no_face += 1
        p = _deepfake_score(vr)
        if p is None:
            continue
        det_yt.append(y)
        det_scores.append(p)
        mp = vr.manipulation
        if mp and mp.status == ModuleStatus.SUCCESS and mp.manipulation_score is not None:
            paired_yt.append(y)
            paired_df.append(p)
            paired_manip.append(mp.manipulation_score)
    rep_det = _face_metrics(det_yt, det_scores)
    unscored = len(df_items) - len(det_yt)
    out["deepfake_faces"] = {
        "samples": len(df_items),
        "models_used": sorted(models_used),
        "status_counts": dict(statuses),
        "scored": len(det_yt),
        "unscored": unscored,
        "with_face": with_face,
        "no_face": no_face,
        "face_detection_rate": round(with_face / (with_face + no_face), 4)
        if with_face + no_face
        else None,
        "accuracy_all": rep_det["accuracy"] if not unscored else None,
        "macro_f1_all": rep_det["macro_f1"] if not unscored else None,
        "accuracy_faces_only": rep_det["accuracy"],
        "macro_f1_faces_only": rep_det["macro_f1"],
        "roc_auc_faces_only": rep_det["roc_auc"],
        "ece_faces_only": expected_calibration_error(det_yt, [[1.0 - s, s] for s in det_scores])
        if det_yt
        else None,
        "paired_comparison": {
            "samples": len(paired_yt),
            "deepfake": _face_metrics(paired_yt, paired_df),
            "manipulation": _face_metrics(paired_yt, paired_manip),
        },
    }

    # 3. Benign distortion false-positive audit (all authentic images!)
    ben_items = json.loads(
        (BM_ROOT / "vision_multimodal" / "benign_distortions" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    fpr_by_cond: dict[str, dict[str, int]] = defaultdict(
        lambda: {"manip_fp": 0, "df_fp": 0, "df_scored": 0, "overall_fp": 0, "n": 0}
    )
    for it in ben_items:
        vr = vis.analyze(REPO_ROOT / it["image_path"])
        c = it["condition"]
        fpr_by_cond[c]["n"] += 1
        if vr.manipulation and (vr.manipulation.manipulation_score or 0.0) >= 0.5:
            fpr_by_cond[c]["manip_fp"] += 1
        df_score = _deepfake_score(vr)
        if df_score is not None:
            fpr_by_cond[c]["df_scored"] += 1
            fpr_by_cond[c]["df_fp"] += int(df_score >= 0.5)
        if (vr.visual_risk_score or 0.0) >= 0.5:
            fpr_by_cond[c]["overall_fp"] += 1
    out["benign_distortion_fpr"] = {
        k: {
            "n": v["n"],
            "manip_fpr": round(v["manip_fp"] / v["n"], 4),
            "df_scored": v["df_scored"],
            "df_unscored": v["n"] - v["df_scored"],
            "df_fpr": round(v["df_fp"] / v["df_scored"], 4) if v["df_scored"] else None,
            "visual_risk_fpr": round(v["overall_fp"] / v["n"], 4),
        }
        for k, v in fpr_by_cond.items()
    }
    return out


def main() -> None:
    import sys

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "baseline_summary.json"
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    )
    only = sys.argv[2] if len(sys.argv) == 3 and sys.argv[1] == "--only" else None
    tasks = [
        ("nli_stress", eval_nli_stress),
        ("events", eval_events),
        ("geolocation", eval_geolocation),
        ("ocr", eval_ocr),
        ("nlp_liar2", eval_nlp_liar2),
        ("ir", eval_ir_suite),
        ("vision", eval_vision),
    ]
    for name, fn in tasks:
        if only is not None and name != only:
            continue
        t0 = time.perf_counter()
        print(f"Running baseline [{name}]...", flush=True)
        res = fn()
        summary[name] = {"elapsed_s": round(time.perf_counter() - t0, 2), **res}
        print(
            f"  done [{name}] in {summary[name]['elapsed_s']}s: {json.dumps(summary[name])[:220]}",
            flush=True,
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
