"""Build a clean, commercial-licensed, de-biased v5 credibility dataset (LIAR2 + PubHealth)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from ai.nlp.config import REPO_ROOT
from ai.nlp.datasets.generic import load_generic_file
from ai.nlp.datasets.label_schemes import FAKENEWSNET_BINARY
from ai.nlp.datasets.schema import TextExample
from ai.nlp.preprocessing.text import count_alphabetic_tokens, normalize_text
from ai.nlp.training.prepare_commercial_v4_dataset import (
    _fetch_liar2_train,
    _load_extra_blocked_keys,
    _load_pubhealth_splits,
)
from ai.nlp.training.prepare_strong_v3_dataset import _canonical_key, _write_tsv

_DOUBLE_QUOTE_RUN_RE = re.compile(r'"{2,}')


def clean_csv_quote_artifacts(text: str) -> str:
    """Repair CSV double-quote escaping artifacts without altering claim wording or casing."""
    cleaned = normalize_text(text)
    if not cleaned:
        return ""
    had_double_quotes = bool(_DOUBLE_QUOTE_RUN_RE.search(cleaned))
    if had_double_quotes:
        cleaned = _DOUBLE_QUOTE_RUN_RE.sub('"', cleaned)
    stripped = cleaned.strip()
    if stripped.startswith('"') and had_double_quotes:
        stripped = stripped[1:].lstrip()
        if stripped.endswith('"') and stripped.count('"') % 2 == 1:
            stripped = stripped[:-1].rstrip()
    elif stripped.startswith('"') and stripped.count('"') % 2 == 1:
        stripped = stripped[1:].lstrip()
    elif stripped.startswith('"') and stripped.endswith('"') and stripped.count('"') == 2:
        stripped = stripped[1:-1].strip()
    return normalize_text(stripped)


def _artifact_audit(items: list[TextExample]) -> dict[str, dict[str, int]]:
    report: dict[str, dict[str, int]] = {}
    for label in ("reliable", "fake"):
        sub = [ex for ex in items if ex.label == label]
        report[label] = {
            "count": len(sub),
            "allcaps": sum(
                1
                for ex in sub
                if sum(ch.isupper() for ch in ex.text) / max(1, sum(ch.isalpha() for ch in ex.text))
                > 0.5
            ),
            "has_excl": sum(1 for ex in sub if "!" in ex.text),
            "has_double_excl": sum(1 for ex in sub if "!!" in ex.text),
            "has_double_quote_artifact": sum(1 for ex in sub if '""' in ex.text),
            "leading_quote": sum(1 for ex in sub if ex.text.lstrip().startswith('"')),
        }
    return report


def _dedup_and_drop_conflicts(items: list[TextExample]) -> tuple[list[TextExample], int, int]:
    """Deduplicate by canonical key and drop any key that carries conflicting labels."""
    labels_by_key: dict[str, set[str]] = {}
    for ex in items:
        key = _canonical_key(ex.text)
        if key:
            labels_by_key.setdefault(key, set()).add(ex.label)

    conflicting = {k for k, lbls in labels_by_key.items() if len(lbls) > 1}
    seen: set[str] = set()
    kept: list[TextExample] = []
    dups_removed = 0
    conflicts_removed = 0
    for ex in items:
        key = _canonical_key(ex.text)
        if not key:
            continue
        if key in conflicting:
            conflicts_removed += 1
            continue
        if key in seen:
            dups_removed += 1
            continue
        seen.add(key)
        kept.append(ex)
    return kept, dups_removed, conflicts_removed


def _balance_per_source(
    items: list[TextExample],
    *,
    rng: random.Random,
) -> list[TextExample]:
    """Downsample each source to equal reliable/fake counts for unbiased validation/calibration."""
    by_source: dict[str, dict[str, list[TextExample]]] = {}
    for ex in items:
        by_source.setdefault(ex.source_dataset, {"reliable": [], "fake": []})[ex.label].append(ex)

    balanced: list[TextExample] = []
    for source_name in sorted(by_source):
        rel = list(by_source[source_name]["reliable"])
        fak = list(by_source[source_name]["fake"])
        cap = min(len(rel), len(fak))
        rng.shuffle(rel)
        rng.shuffle(fak)
        balanced.extend(rel[:cap])
        balanced.extend(fak[:cap])
    return balanced


def build_commercial_v5_dataset(
    *,
    output_dir: Path | None = None,
    liar2_train_path: Path | None = None,
    benchmarks_dir: Path | None = None,
    liar2_items: dict[str, list[TextExample]] | None = None,
    pubhealth_items: dict[str, list[TextExample]] | None = None,
    extra_blocked_keys: set[str] | None = None,
    min_alpha_tokens: int = 5,
    balance_valid: bool = True,
    seed: int = 42,
) -> Path:
    """Assemble clean, quote-repaired, leak-free commercial v5 splits (LIAR2 + PubHealth)."""
    resolved_out = (
        output_dir
        if output_dir is not None
        else REPO_ROOT / "datasets" / "processed" / "credibility_commercial_v5"
    ).resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    resolved_bm = (
        benchmarks_dir if benchmarks_dir is not None else REPO_ROOT / "datasets" / "benchmarks"
    ).resolve()

    rng = random.Random(seed)

    if liar2_items is None:
        resolved_liar2 = _fetch_liar2_train(
            liar2_train_path
            if liar2_train_path is not None
            else REPO_ROOT / "datasets" / "processed" / "liar2_commercial" / "train.tsv"
        )
        l_train, _ = load_generic_file(
            resolved_liar2,
            text_field="text",
            label_field="label",
            id_field=None,
            source_dataset="liar2_apache2",
            scheme=FAKENEWSNET_BINARY,
            default_split="train",
        )
        l_valid, _ = load_generic_file(
            resolved_bm / "nlp_independent" / "liar2_valid.tsv",
            text_field="text",
            label_field="label",
            id_field=None,
            source_dataset="liar2_apache2",
            scheme=FAKENEWSNET_BINARY,
            default_split="valid",
        )
        l_test, _ = load_generic_file(
            resolved_bm / "nlp_independent" / "liar2_test.tsv",
            text_field="text",
            label_field="label",
            id_field=None,
            source_dataset="liar2_apache2",
            scheme=FAKENEWSNET_BINARY,
            default_split="test",
        )
        liar2_items = {"train": l_train, "valid": l_valid, "test": l_test}

    if pubhealth_items is None:
        pubhealth_items = _load_pubhealth_splits()

    blocked_keys = (
        set(extra_blocked_keys)
        if extra_blocked_keys is not None
        else _load_extra_blocked_keys(resolved_bm)
    )

    def _clean_items(
        raw_items: list[TextExample],
        *,
        source_name: str,
        split_name: str,
    ) -> list[TextExample]:
        cleaned_out: list[TextExample] = []
        for idx, ex in enumerate(raw_items):
            txt = clean_csv_quote_artifacts(ex.text)
            if not txt or count_alphabetic_tokens(txt) < min_alpha_tokens:
                continue
            cleaned_out.append(
                TextExample(
                    text=txt,
                    label=ex.label,
                    source_dataset=source_name,
                    example_id=ex.example_id or f"{source_name}-{split_name}-{idx}",
                    split=split_name,
                )
            )
        return cleaned_out

    raw_test = [
        *_clean_items(liar2_items["test"], source_name="liar2_apache2", split_name="test"),
        *_clean_items(pubhealth_items["test"], source_name="pubhealth_mit", split_name="test"),
    ]
    clean_test, test_dups, test_conflicts = _dedup_and_drop_conflicts(raw_test)
    test_keys = {_canonical_key(ex.text) for ex in clean_test}

    raw_valid = [
        *_clean_items(liar2_items["valid"], source_name="liar2_apache2", split_name="valid"),
        *_clean_items(pubhealth_items["valid"], source_name="pubhealth_mit", split_name="valid"),
    ]
    valid_filtered: list[TextExample] = []
    valid_test_leak = 0
    for ex in raw_valid:
        key = _canonical_key(ex.text)
        if key in test_keys:
            valid_test_leak += 1
            continue
        valid_filtered.append(ex)
    clean_valid_all, valid_dups, valid_conflicts = _dedup_and_drop_conflicts(valid_filtered)
    valid_keys = {_canonical_key(ex.text) for ex in clean_valid_all}

    protected_keys = blocked_keys | test_keys | valid_keys

    # Also compute exact raw uncleaned keys from valid/test/extra so quote-repaired vs raw match.
    for split_list in (
        liar2_items["valid"],
        liar2_items["test"],
        pubhealth_items["valid"],
        pubhealth_items["test"],
    ):
        for ex in split_list:
            protected_keys.add(_canonical_key(ex.text))

    raw_train = [
        *_clean_items(liar2_items["train"], source_name="liar2_apache2", split_name="train"),
        *_clean_items(pubhealth_items["train"], source_name="pubhealth_mit", split_name="train"),
    ]
    train_filtered: list[TextExample] = []
    train_protected_leak = 0
    for ex in raw_train:
        key = _canonical_key(ex.text)
        if key in protected_keys:
            train_protected_leak += 1
            continue
        train_filtered.append(ex)
    clean_train, train_dups, train_conflicts = _dedup_and_drop_conflicts(train_filtered)

    clean_valid = (
        _balance_per_source(clean_valid_all, rng=rng) if balance_valid else clean_valid_all
    )

    rng.shuffle(clean_train)
    rng.shuffle(clean_valid)
    rng.shuffle(clean_test)

    _write_tsv(resolved_out / "train.tsv", clean_train, "train")
    _write_tsv(resolved_out / "valid.tsv", clean_valid, "valid")
    _write_tsv(resolved_out / "valid_full.tsv", clean_valid_all, "valid")
    _write_tsv(resolved_out / "test.tsv", clean_test, "test")

    # Sanity-check zero overlap using canonical keys across written splits.
    tr_k = {_canonical_key(ex.text) for ex in clean_train}
    va_k = {_canonical_key(ex.text) for ex in clean_valid}
    te_k = {_canonical_key(ex.text) for ex in clean_test}
    assert not (tr_k & va_k), "Leakage detected between train and valid."
    assert not (tr_k & te_k), "Leakage detected between train and test."
    assert not (va_k & te_k), "Leakage detected between valid and test."

    audit = {
        "schema_version": "2.0",
        "commercial_license_verified": True,
        "licenses": [
            "chengxuphd/liar2: Apache-2.0",
            "OpenMed/PubHealth-Processed (neemakot/Health-Fact-Checking): MIT",
        ],
        "excluded_sources": [
            "Intel/misinformation-guard (excluded due to observed synthetic label noise)",
        ],
        "asymmetric_style_augmentation": False,
        "csv_quote_artifact_repair": True,
        "balance_valid_per_source": balance_valid,
        "seed": seed,
        "split_sizes": {
            "train": len(clean_train),
            "valid": len(clean_valid),
            "valid_full": len(clean_valid_all),
            "test": len(clean_test),
        },
        "train_by_source_label": {
            f"{src}:{lbl}": cnt
            for (src, lbl), cnt in sorted(
                Counter((ex.source_dataset, ex.label) for ex in clean_train).items()
            )
        },
        "valid_by_source_label": {
            f"{src}:{lbl}": cnt
            for (src, lbl), cnt in sorted(
                Counter((ex.source_dataset, ex.label) for ex in clean_valid).items()
            )
        },
        "test_by_source_label": {
            f"{src}:{lbl}": cnt
            for (src, lbl), cnt in sorted(
                Counter((ex.source_dataset, ex.label) for ex in clean_test).items()
            )
        },
        "leakage_and_cleaning": {
            "train_removed_overlap_with_valid_test_or_benchmarks": train_protected_leak,
            "train_duplicates_removed": train_dups,
            "train_conflicts_removed": train_conflicts,
            "valid_removed_overlap_with_test": valid_test_leak,
            "valid_duplicates_removed": valid_dups,
            "valid_conflicts_removed": valid_conflicts,
            "test_duplicates_removed": test_dups,
            "test_conflicts_removed": test_conflicts,
        },
        "artifacts": {
            "train": _artifact_audit(clean_train),
            "valid": _artifact_audit(clean_valid),
            "test": _artifact_audit(clean_test),
        },
    }
    audit_path = resolved_out / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Verify TSV round-trip row count matches expectations.
    with (resolved_out / "train.tsv").open(encoding="utf-8") as fh:
        written_rows = sum(1 for _ in csv.DictReader(fh, delimiter="\t"))
    assert written_rows == len(clean_train), f"Expected {len(clean_train)} rows, got {written_rows}"
    return resolved_out


def main() -> None:
    """CLI entrypoint for building the clean commercial v5 credibility dataset."""
    parser = argparse.ArgumentParser(description="Build clean commercial v5 NLP dataset.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "datasets" / "processed" / "credibility_commercial_v5",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = build_commercial_v5_dataset(output_dir=args.output_dir, seed=args.seed)
    print((out / "dataset_audit.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
