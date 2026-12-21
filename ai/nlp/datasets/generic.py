"""Generic CSV/TSV/JSONL loader supporting configurable columns and label mappings."""

import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ai.nlp.datasets.schema import LabelScheme, LoadReport, TextExample
from ai.nlp.preprocessing.text import normalize_text


def _iter_rows(path: Path) -> Iterable[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    yield parsed
        return

    delimiter = "\t" if suffix == ".tsv" else ","
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            yield dict(row)


def load_generic_file(
    path: Path,
    *,
    text_field: str = "text",
    label_field: str = "label",
    split_field: str | None = None,
    id_field: str | None = "id",
    source_field: str | None = None,
    source_dataset: str = "generic",
    scheme: LabelScheme | None = None,
    label_map: Mapping[str, str | None] | None = None,
    default_split: str = "train",
) -> tuple[list[TextExample], LoadReport]:
    """Load CSV, TSV, or JSONL samples with flexible field and label mapping."""
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Dataset file not found: '{resolved}'")

    mapping: Mapping[str, str | None] | None = label_map
    if mapping is None and scheme is not None:
        mapping = scheme.source_label_map

    examples: list[TextExample] = []
    total_rows = 0
    skipped_malformed = 0
    dropped_by_scheme = 0

    for idx, row in enumerate(_iter_rows(resolved)):
        total_rows += 1
        raw_text = row.get(text_field)
        raw_label_val = row.get(label_field)
        if raw_text is None or raw_label_val is None:
            skipped_malformed += 1
            continue

        norm_text = normalize_text(str(raw_text))
        raw_label = str(raw_label_val).strip()
        if not norm_text or not raw_label:
            skipped_malformed += 1
            continue

        if mapping is not None:
            lookup_key = raw_label if raw_label in mapping else raw_label.lower()
            if lookup_key not in mapping:
                skipped_malformed += 1
                continue
            mapped_label = mapping[lookup_key]
            if mapped_label is None:
                dropped_by_scheme += 1
                continue
        else:
            mapped_label = raw_label

        split_val = (
            str(row.get(split_field) or default_split).strip() if split_field else default_split
        )
        ex_id = (
            str(row.get(id_field)).strip()
            if id_field and row.get(id_field) is not None
            else f"{source_dataset}-{default_split}-{idx}"
        )
        row_source = (
            str(row.get(source_field) or source_dataset).strip() if source_field else source_dataset
        )
        examples.append(
            TextExample(
                text=norm_text,
                label=mapped_label,
                source_dataset=row_source or source_dataset,
                example_id=ex_id,
                split=split_val,
                metadata={"raw_label": raw_label},
            )
        )

    report = LoadReport(
        total_rows=total_rows,
        skipped_malformed=skipped_malformed,
        dropped_by_scheme=dropped_by_scheme,
        kept=len(examples),
    )
    return examples, report
