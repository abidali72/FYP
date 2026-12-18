"""Build a commercial-licensed (Apache-2.0) 3-way media bias dataset for NLP training."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ai.nlp.config import REPO_ROOT
from ai.nlp.datasets.schema import TextExample
from ai.nlp.datasets.splits import remove_cross_split_duplicates
from ai.nlp.preprocessing.text import count_alphabetic_tokens, normalize_text

DATASET_ID = "siddharthmb/article-bias-prediction-media-splits"
DATASET_LICENSE = "Apache-2.0"

# Verified against dataset schema:
#   bias == 0 -> CNN, Politico, Vox, Slate ("left")
#   bias == 1 -> NPR, CSM, The Hill, USA TODAY, WSJ News ("center")
#   bias == 2 -> Fox News, National Review, NY Post, Townhall ("right")
# Note: upstream `bias_text` ClassLabel indices are unordered (['left', 'right', 'center']),
# so integer `bias` (or string name when decoded) is the authoritative mapping.
INT_BIAS_TO_SLANT: dict[int, str] = {
    0: "left",
    1: "center",
    2: "right",
}


def resolve_bias_label(row: dict[str, Any]) -> str | None:
    """Resolve authoritative 3-way slant ('left', 'center', 'right') from a dataset row."""
    raw_bias = row.get("bias")
    if isinstance(raw_bias, int) and not isinstance(raw_bias, bool):
        return INT_BIAS_TO_SLANT.get(raw_bias)
    if isinstance(raw_bias, str) and raw_bias.strip().isdigit():
        return INT_BIAS_TO_SLANT.get(int(raw_bias.strip()))

    raw_text = row.get("bias_text")
    if isinstance(raw_text, str):
        cleaned = raw_text.strip().lower()
        if cleaned == "centre":
            return "center"
        if cleaned in {"left", "center", "right"}:
            return cleaned
    return None


def map_article_bias_rows(
    rows: Iterable[dict[str, Any]],
    *,
    split_name: str,
    max_per_class: int | None = None,
    min_alpha_tokens: int = 15,
    max_chars: int = 3000,
    seed: int = 42,
    source_prefix: str = "abp_media_splits_apache2",
) -> tuple[list[TextExample], Counter[str]]:
    """Filter, format, deduplicate per-split, and balance 3-way media-bias rows."""
    by_class: dict[str, list[TextExample]] = {"left": [], "center": [], "right": []}
    seen_texts: set[str] = set()
    sources_counter: Counter[str] = Counter()

    for idx, row in enumerate(rows):
        slant = resolve_bias_label(row)
        if slant is None:
            continue

        title = normalize_text(str(row.get("title") or ""))
        body = normalize_text(str(row.get("content") or row.get("content_original") or ""))
        combined = f"{title}. {body}".strip() if (title and body) else (title or body)
        combined = normalize_text(combined)[:max_chars].strip()
        if count_alphabetic_tokens(combined) < min_alpha_tokens:
            continue

        norm_key = combined.casefold()
        if norm_key in seen_texts:
            continue
        seen_texts.add(norm_key)

        outlet = normalize_text(str(row.get("source") or "unknown")) or "unknown"
        sources_counter[outlet] += 1
        row_id = str(row.get("ID") or f"{split_name}-{idx}").strip()
        by_class[slant].append(
            TextExample(
                text=combined,
                label=slant,
                source_dataset=f"{source_prefix}:{outlet}",
                example_id=f"abp-{split_name}-{row_id}",
                split=split_name,
            )
        )

    rng = random.Random(seed)
    out: list[TextExample] = []
    target_cap = (
        max_per_class
        if max_per_class is not None
        else min((len(items) for items in by_class.values() if items), default=0)
    )
    for slant in ("left", "center", "right"):
        pool = by_class[slant]
        rng.shuffle(pool)
        out.extend(pool[:target_cap] if target_cap > 0 else pool)
    rng.shuffle(out)
    return out, sources_counter


def _iter_parquet_rows(parquet_path: Path) -> Iterable[dict[str, Any]]:
    columns = ["ID", "title", "content", "content_original", "source", "bias", "bias_text"]
    try:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(parquet_path)
        available = set(pf.schema_arrow.names)
        selected = [col for col in columns if col in available]
        for batch in pf.iter_batches(batch_size=512, columns=selected):
            yield from batch.to_pylist()
        return
    except ImportError:
        pass

    try:
        import pandas as pd

        df = pd.read_parquet(parquet_path)
        present = [col for col in columns if col in df.columns]
        yield from df[present].to_dict(orient="records")
        return
    except ImportError as exc:
        raise RuntimeError(
            "Reading Hugging Face Parquet splits requires `pyarrow` (or `pandas`). "
            "Install `pyarrow` in this environment before running dataset preparation."
        ) from exc


def _write_bias_tsv(path: Path, examples: list[TextExample], split_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["id", "text", "label", "split", "source"])
        for ex in examples:
            flat = ex.text.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
            writer.writerow([ex.example_id, flat, ex.label, split_name, ex.source_dataset])


def build_commercial_media_bias_dataset(
    *,
    output_dir: Path | None = None,
    train_per_class: int = 4500,
    valid_per_class: int = 600,
    test_per_class: int = 400,
    seed: int = 42,
) -> Path:
    """Download siddharthmb/article-bias-prediction-media-splits (Apache-2.0) and write splits."""
    from huggingface_hub import hf_hub_download

    resolved_out = (
        output_dir
        if output_dir is not None
        else REPO_ROOT / "datasets" / "processed" / "media_bias_commercial_v1"
    ).resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)

    split_files = {
        "train": ("data/train-00000-of-00001.parquet", train_per_class),
        "valid": ("data/valid-00000-of-00001.parquet", valid_per_class),
        "test": ("data/test-00000-of-00001.parquet", test_per_class),
    }

    split_examples: dict[str, list[TextExample]] = {}
    split_outlets: dict[str, set[str]] = {}
    for split_name, (rel_file, cap) in split_files.items():
        pq_path = Path(hf_hub_download(DATASET_ID, rel_file, repo_type="dataset"))
        examples, outlet_counts = map_article_bias_rows(
            _iter_parquet_rows(pq_path),
            split_name=split_name,
            max_per_class=cap,
            seed=seed,
        )
        split_examples[split_name] = examples
        split_outlets[split_name] = set(outlet_counts.keys())

    clean_train, clean_valid, clean_test, leakage = remove_cross_split_duplicates(
        split_examples["train"],
        split_examples["valid"],
        split_examples["test"],
    )

    _write_bias_tsv(resolved_out / "train.tsv", clean_train, "train")
    _write_bias_tsv(resolved_out / "valid.tsv", clean_valid, "valid")
    _write_bias_tsv(resolved_out / "test.tsv", clean_test, "test")

    audit = {
        "schema_version": "1.0",
        "dataset_id": DATASET_ID,
        "commercial_license_verified": True,
        "licenses": [
            f"{DATASET_ID}: {DATASET_LICENSE}",
        ],
        "seed": seed,
        "split_sizes": {
            "train": len(clean_train),
            "valid": len(clean_valid),
            "test": len(clean_test),
        },
        "train_by_label": dict(Counter(ex.label for ex in clean_train)),
        "valid_by_label": dict(Counter(ex.label for ex in clean_valid)),
        "test_by_label": dict(Counter(ex.label for ex in clean_test)),
        "media_source_counts": {k: len(v) for k, v in split_outlets.items()},
        "media_source_overlap": {
            "train_valid": len(split_outlets["train"] & split_outlets["valid"]),
            "train_test": len(split_outlets["train"] & split_outlets["test"]),
            "valid_test": len(split_outlets["valid"] & split_outlets["test"]),
        },
        "leakage_removed": leakage,
    }
    (resolved_out / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return resolved_out


def main() -> None:
    """CLI entrypoint for building the Apache-2.0 3-way media bias corpus."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-per-class", type=int, default=4500)
    parser.add_argument("--valid-per-class", type=int, default=600)
    parser.add_argument("--test-per-class", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = build_commercial_media_bias_dataset(
        train_per_class=args.train_per_class,
        valid_per_class=args.valid_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
    )
    print(f"Built commercial media-bias dataset at {out}")
    print((out / "dataset_audit.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
