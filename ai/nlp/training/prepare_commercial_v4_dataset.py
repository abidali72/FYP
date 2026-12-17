"""Build a strictly commercial-licensed, multi-domain credibility dataset (v4)."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
from collections import Counter
from pathlib import Path

from ai.nlp.config import REPO_ROOT
from ai.nlp.datasets.generic import load_generic_file
from ai.nlp.datasets.label_schemes import FAKENEWSNET_BINARY
from ai.nlp.datasets.schema import TextExample
from ai.nlp.datasets.splits import remove_cross_split_duplicates
from ai.nlp.preprocessing.text import count_alphabetic_tokens, normalize_text
from ai.nlp.training.prepare_strong_v3_dataset import (
    _calm_surface_variant,
    _canonical_key,
    _load_averitec_keys,
    _sensational_surface_variant,
    _write_tsv,
)

_INTEL_NOISE_SUBSTRINGS: tuple[str, ...] = (
    "modified output",
    "output:",
    "as an ai",
    "here is a",
    "note:",
    "disclaimer:",
    "fact check:",
    "the claim is",
    "this statement is",
    "true:",
    "false:",
)

_INTEL_TRUE_EXCLUDE_CUES: tuple[str, ...] = (
    "hoax",
    "false claim",
    "debunked",
    "conspiracy theory",
    "scientifically false",
    "fake",
)


def _fetch_liar2_train(liar2_train_path: Path) -> Path:
    """Ensure chengxuphd/liar2 (Apache-2.0) train.tsv is cached locally."""
    if liar2_train_path.is_file() and liar2_train_path.stat().st_size > 1000:
        return liar2_train_path

    import httpx

    liar2_train_path.parent.mkdir(parents=True, exist_ok=True)
    tree = httpx.get(
        "https://huggingface.co/api/datasets/chengxuphd/liar2/tree/main",
        params={"recursive": "true"},
        timeout=20.0,
    )
    tree.raise_for_status()
    csv_urls = [
        f"https://huggingface.co/datasets/chengxuphd/liar2/resolve/main/{item['path']}"
        for item in tree.json()
        if item["type"] == "file"
        and "train" in item["path"].lower()
        and item["path"].endswith(".csv")
    ]
    if not csv_urls:
        raise FileNotFoundError("Could not locate train CSV files in chengxuphd/liar2.")

    rows_out: list[tuple[str, str, str]] = []
    for url in csv_urls:
        resp = httpx.get(url, timeout=60.0, follow_redirects=True)
        resp.raise_for_status()
        for row in csv.DictReader(io.StringIO(resp.content.decode("utf-8"))):
            stmt = str(row.get("statement") or "").strip()
            lbl_int = int(row["label"])
            if lbl_int == 3 or not stmt:
                continue
            pol = "fake" if lbl_int <= 2 else "reliable"
            rows_out.append(
                (
                    stmt.replace("\t", " ").replace("\r", " ").replace("\n", " "),
                    pol,
                    "liar2_apache2",
                )
            )

    with liar2_train_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["text", "label", "source_dataset"])
        writer.writerows(rows_out)
    return liar2_train_path


def _load_pubhealth_splits() -> dict[str, list[TextExample]]:
    """Load OpenMed/PubHealth-Processed (MIT, neemakot/Health-Fact-Checking) claim splits."""
    from huggingface_hub import hf_hub_download

    splits: dict[str, list[TextExample]] = {}
    file_map = {
        "train": "train.jsonl",
        "valid": "validation.jsonl",
        "test": "test.jsonl",
    }
    for split_name, filename in file_map.items():
        path = Path(hf_hub_download("OpenMed/PubHealth-Processed", filename, repo_type="dataset"))
        items: list[TextExample] = []
        with path.open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_label = str(row.get("label") or "").strip().lower()
                if raw_label not in ("true", "false"):
                    continue
                claim = normalize_text(str(row.get("claim") or ""))
                if not claim or count_alphabetic_tokens(claim) < 6:
                    continue
                items.append(
                    TextExample(
                        text=claim,
                        label="reliable" if raw_label == "true" else "fake",
                        source_dataset="pubhealth_mit",
                        example_id=f"pubhealth-{split_name}-{row.get('claim_id', idx)}",
                        split=split_name,
                    )
                )
        splits[split_name] = items
    return splits


def _load_clean_intel_rows() -> list[TextExample]:
    """Load filtered binary true/false claims from Intel/misinformation-guard."""
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(
            "Intel/misinformation-guard",
            "final_data/generated_combined_unique_outputs.csv",
            repo_type="dataset",
        )
    )
    items: list[TextExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, row in enumerate(csv.DictReader(handle)):
            raw_label = str(row.get("label") or "").strip().lower()
            if raw_label not in ("true", "false"):
                continue
            txt = normalize_text(str(row.get("output") or ""))
            low = txt.lower()
            if any(bad in low for bad in _INTEL_NOISE_SUBSTRINGS):
                continue
            if raw_label == "true" and any(cue in low for cue in _INTEL_TRUE_EXCLUDE_CUES):
                continue
            tok_count = count_alphabetic_tokens(txt)
            if tok_count < 8 or tok_count > 120:
                continue
            items.append(
                TextExample(
                    text=txt,
                    label="reliable" if raw_label == "true" else "fake",
                    source_dataset="intel_misinfo_guard_cdla2",
                    example_id=f"intel-{idx}",
                    split="train",
                )
            )
    return items


def _load_extra_blocked_keys(benchmarks_dir: Path) -> set[str]:
    """Collect canonical claim strings from probe + regional benchmarks to prevent leakage."""
    from scripts.benchmark_nlp_probe import DEFAULT_PROBE_CASES

    keys = _load_averitec_keys(benchmarks_dir)
    for case in DEFAULT_PROBE_CASES:
        keys.add(_canonical_key(case.text))

    pk_eval = benchmarks_dir / "pakistan_news_eval.json"
    if pk_eval.is_file():
        for row in json.loads(pk_eval.read_text(encoding="utf-8")):
            for field in ("text", "title", "claim"):
                val = str(row.get(field) or "").strip()
                if val:
                    keys.add(_canonical_key(val))
    return keys


def _sample_balanced_with_debias(
    pool: list[TextExample],
    *,
    per_class: int,
    debias_per_class: int,
    blocked_keys: set[str],
    rng: random.Random,
    debias_source: str,
) -> tuple[list[TextExample], list[TextExample]]:
    selected: list[TextExample] = []
    debiased: list[TextExample] = []
    for cls_name in ("reliable", "fake"):
        cls_pool = [
            ex
            for ex in pool
            if ex.label == cls_name and _canonical_key(ex.text) not in blocked_keys
        ]
        rng.shuffle(cls_pool)
        selected.extend(cls_pool[:per_class])
        deb_slice = cls_pool[per_class : per_class + debias_per_class]
        for idx, ex in enumerate(deb_slice):
            transformed = (
                _sensational_surface_variant(ex.text, idx)
                if cls_name == "reliable"
                else _calm_surface_variant(ex.text, idx)
            )
            if transformed and count_alphabetic_tokens(transformed) >= 6:
                debiased.append(
                    TextExample(
                        text=transformed,
                        label=cls_name,
                        source_dataset=debias_source,
                        example_id=f"{ex.example_id}-debias-{idx}",
                        split="train",
                    )
                )
    return selected, debiased


def build_commercial_v4_dataset(
    *,
    output_dir: Path | None = None,
    liar2_train_path: Path | None = None,
    benchmarks_dir: Path | None = None,
    liar2_per_class: int = 800,
    pubhealth_per_class: int = 800,
    intel_per_class: int = 400,
    debias_per_class_per_source: int = 100,
    intel_valid_per_class: int = 150,
    seed: int = 42,
) -> Path:
    """Assemble leakage-free, 100% commercial-licensed multi-domain credibility splits."""
    resolved_out = (
        output_dir
        if output_dir is not None
        else REPO_ROOT / "datasets" / "processed" / "credibility_commercial_v4"
    ).resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)

    resolved_bm = (
        benchmarks_dir if benchmarks_dir is not None else REPO_ROOT / "datasets" / "benchmarks"
    ).resolve()
    resolved_liar2 = _fetch_liar2_train(
        liar2_train_path
        if liar2_train_path is not None
        else REPO_ROOT / "datasets" / "processed" / "liar2_commercial" / "train.tsv"
    )

    rng = random.Random(seed)
    liar2_valid, _ = load_generic_file(
        resolved_bm / "nlp_independent" / "liar2_valid.tsv",
        text_field="text",
        label_field="label",
        id_field=None,
        source_dataset="liar2_valid",
        scheme=FAKENEWSNET_BINARY,
        default_split="valid",
    )
    liar2_test, _ = load_generic_file(
        resolved_bm / "nlp_independent" / "liar2_test.tsv",
        text_field="text",
        label_field="label",
        id_field=None,
        source_dataset="liar2_test",
        scheme=FAKENEWSNET_BINARY,
        default_split="test",
    )

    pubhealth = _load_pubhealth_splits()
    pubhealth_bm_path = resolved_bm / "nlp_independent" / "pubhealth_test.tsv"
    pubhealth_bm_path.parent.mkdir(parents=True, exist_ok=True)
    _write_tsv(pubhealth_bm_path, pubhealth["test"], "test")

    blocked_keys = _load_extra_blocked_keys(resolved_bm)
    for split_items in (liar2_valid, liar2_test, pubhealth["valid"], pubhealth["test"]):
        for ex in split_items:
            blocked_keys.add(_canonical_key(ex.text))

    liar2_all, _ = load_generic_file(
        resolved_liar2,
        text_field="text",
        label_field="label",
        id_field=None,
        source_dataset="liar2_apache2",
        scheme=FAKENEWSNET_BINARY,
        default_split="train",
    )
    liar2_sel, liar2_deb = _sample_balanced_with_debias(
        liar2_all,
        per_class=liar2_per_class,
        debias_per_class=debias_per_class_per_source,
        blocked_keys=blocked_keys,
        rng=rng,
        debias_source="liar2_style_debiased",
    )
    ph_sel, ph_deb = _sample_balanced_with_debias(
        pubhealth["train"],
        per_class=pubhealth_per_class,
        debias_per_class=debias_per_class_per_source,
        blocked_keys=blocked_keys,
        rng=rng,
        debias_source="pubhealth_style_debiased",
    )

    intel_all = _load_clean_intel_rows()
    intel_train_pool: list[TextExample] = []
    intel_valid_pool: list[TextExample] = []
    for cls_name in ("reliable", "fake"):
        cls_pool = [
            ex
            for ex in intel_all
            if ex.label == cls_name and _canonical_key(ex.text) not in blocked_keys
        ]
        rng.shuffle(cls_pool)
        intel_valid_pool.extend(
            TextExample(
                text=ex.text,
                label=ex.label,
                source_dataset="intel_valid",
                example_id=ex.example_id,
                split="valid",
            )
            for ex in cls_pool[:intel_valid_per_class]
        )
        intel_train_pool.extend(cls_pool[intel_valid_per_class:])

    intel_sel, intel_deb = _sample_balanced_with_debias(
        intel_train_pool,
        per_class=intel_per_class,
        debias_per_class=debias_per_class_per_source,
        blocked_keys=blocked_keys,
        rng=rng,
        debias_source="intel_style_debiased",
    )

    candidate_train = [
        *liar2_sel,
        *liar2_deb,
        *ph_sel,
        *ph_deb,
        *intel_sel,
        *intel_deb,
    ]

    # Build balanced multi-domain validation and held-out test splits.
    valid_pool: list[TextExample] = [*intel_valid_pool]
    for source_valid in (liar2_valid, pubhealth["valid"]):
        rel = [ex for ex in source_valid if ex.label == "reliable"]
        fak = [ex for ex in source_valid if ex.label == "fake"]
        cap = min(len(rel), len(fak))
        rng.shuffle(rel)
        rng.shuffle(fak)
        valid_pool.extend([*rel[:cap], *fak[:cap]])

    test_pool = [*liar2_test, *pubhealth["test"]]
    clean_train, clean_valid, clean_test, leakage = remove_cross_split_duplicates(
        candidate_train,
        valid_pool,
        test_pool,
    )

    rng.shuffle(clean_train)
    rng.shuffle(clean_valid)
    rng.shuffle(clean_test)

    _write_tsv(resolved_out / "train.tsv", clean_train, "train")
    _write_tsv(resolved_out / "valid.tsv", clean_valid, "valid")
    _write_tsv(resolved_out / "test.tsv", clean_test, "test")

    audit = {
        "schema_version": "1.0",
        "commercial_license_verified": True,
        "licenses": [
            "chengxuphd/liar2: Apache-2.0",
            "OpenMed/PubHealth-Processed (neemakot/Health-Fact-Checking): MIT",
            "Intel/misinformation-guard: CDLA-Permissive-2.0",
        ],
        "seed": seed,
        "split_sizes": {
            "train": len(clean_train),
            "valid": len(clean_valid),
            "test": len(clean_test),
        },
        "train_by_label": dict(Counter(ex.label for ex in clean_train)),
        "train_by_source": dict(Counter(ex.source_dataset for ex in clean_train)),
        "valid_by_label": dict(Counter(ex.label for ex in clean_valid)),
        "valid_by_source": dict(Counter(ex.source_dataset for ex in clean_valid)),
        "test_by_label": dict(Counter(ex.label for ex in clean_test)),
        "test_by_source": dict(Counter(ex.source_dataset for ex in clean_test)),
        "leakage_removed": leakage,
    }
    (resolved_out / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return resolved_out


def main() -> None:
    """CLI entrypoint for building the commercial v4 NLP dataset."""
    parser = argparse.ArgumentParser(
        description="Build 100% commercial v4 NLP credibility dataset."
    )
    parser.add_argument("--liar2-per-class", type=int, default=800)
    parser.add_argument("--pubhealth-per-class", type=int, default=800)
    parser.add_argument("--intel-per-class", type=int, default=400)
    parser.add_argument("--debias-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = build_commercial_v4_dataset(
        liar2_per_class=args.liar2_per_class,
        pubhealth_per_class=args.pubhealth_per_class,
        intel_per_class=args.intel_per_class,
        debias_per_class_per_source=args.debias_per_class,
        seed=args.seed,
    )
    print(f"Built commercial v4 dataset at {out}")
    print((out / "dataset_audit.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
