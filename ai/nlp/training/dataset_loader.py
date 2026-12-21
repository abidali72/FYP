"""Shared split loading, deduplication, and cross-split leakage removal for CLIs."""

from dataclasses import dataclass

from ai.nlp.datasets.fakenewsnet import load_fakenewsnet_dir
from ai.nlp.datasets.generic import load_generic_file
from ai.nlp.datasets.label_schemes import get_scheme
from ai.nlp.datasets.liar import load_liar_split
from ai.nlp.datasets.schema import LoadReport, TextExample
from ai.nlp.datasets.splits import hash_split, remove_cross_split_duplicates
from ai.nlp.training.config import TrainingConfig, resolve_repo_path


@dataclass(frozen=True, slots=True)
class LoadedSplits:
    """Cleaned train/valid/test splits alongside loader and leakage audit metadata."""

    train: list[TextExample]
    valid: list[TextExample]
    test: list[TextExample]
    load_reports: dict[str, LoadReport]
    leakage_counts: dict[str, int]


def load_training_splits(config: TrainingConfig, *, include_test: bool = True) -> LoadedSplits:
    """Load and clean splits, optionally skipping the test file for overlap checks."""
    ds = config.dataset
    scheme = get_scheme(ds.label_scheme)
    reports: dict[str, LoadReport] = {}

    if ds.loader == "liar":
        if ds.train_path is None or ds.valid_path is None or ds.test_path is None:
            raise ValueError("LIAR loader requires train_path, valid_path, and test_path.")
        train_raw, reports["train"] = load_liar_split(
            resolve_repo_path(ds.train_path), scheme, "train"
        )
        valid_raw, reports["valid"] = load_liar_split(
            resolve_repo_path(ds.valid_path), scheme, "valid"
        )
        test_raw = []
        if include_test:
            test_raw, reports["test"] = load_liar_split(
                resolve_repo_path(ds.test_path), scheme, "test"
            )
    elif ds.loader == "fakenewsnet":
        if ds.data_dir is None:
            raise ValueError("FakeNewsNet loader requires data_dir.")
        split_map, report = load_fakenewsnet_dir(
            resolve_repo_path(ds.data_dir),
            scheme,
            seed=ds.hash_split_seed,
        )
        train_raw = split_map["train"]
        valid_raw = split_map["valid"]
        test_raw = split_map["test"]
        reports["combined"] = report
    elif ds.loader == "generic":
        source_name = ds.source_dataset or config.dataset.label_scheme.lower()
        if ds.train_path is None:
            raise ValueError("Generic loader requires at least train_path.")
        if ds.valid_path is not None and ds.test_path is not None:
            train_raw, reports["train"] = load_generic_file(
                resolve_repo_path(ds.train_path),
                text_field=ds.text_field,
                label_field=ds.label_field,
                split_field=ds.split_field,
                id_field=ds.id_field,
                source_field=ds.source_field,
                source_dataset=source_name,
                scheme=scheme,
                default_split="train",
            )
            valid_raw, reports["valid"] = load_generic_file(
                resolve_repo_path(ds.valid_path),
                text_field=ds.text_field,
                label_field=ds.label_field,
                split_field=ds.split_field,
                id_field=ds.id_field,
                source_field=ds.source_field,
                source_dataset=source_name,
                scheme=scheme,
                default_split="valid",
            )
            test_raw = []
            if include_test:
                test_raw, reports["test"] = load_generic_file(
                    resolve_repo_path(ds.test_path),
                    text_field=ds.text_field,
                    label_field=ds.label_field,
                    split_field=ds.split_field,
                    id_field=ds.id_field,
                    source_field=ds.source_field,
                    source_dataset=source_name,
                    scheme=scheme,
                    default_split="test",
                )
        else:
            all_rows, reports["combined"] = load_generic_file(
                resolve_repo_path(ds.train_path),
                text_field=ds.text_field,
                label_field=ds.label_field,
                split_field=ds.split_field,
                id_field=ds.id_field,
                source_field=ds.source_field,
                source_dataset=source_name,
                scheme=scheme,
                default_split="train",
            )
            train_raw, valid_raw, test_raw = [], [], []
            for item in all_rows:
                split_name = (
                    item.split
                    if ds.split_field is not None
                    else hash_split(
                        f"{item.example_id}:{item.text}",
                        seed=ds.hash_split_seed,
                    )
                )
                normalized_split = split_name.lower()
                if normalized_split in ("val", "valid", "validation", "dev"):
                    valid_raw.append(item)
                elif normalized_split == "test":
                    test_raw.append(item)
                else:
                    train_raw.append(item)
    else:  # pragma: no cover - guarded by TrainingConfig Literal
        raise ValueError(f"Unsupported dataset loader: {ds.loader}")

    train_clean, valid_clean, test_clean, leakage_counts = remove_cross_split_duplicates(
        train_raw,
        valid_raw,
        test_raw if include_test else [],
    )
    return LoadedSplits(
        train=train_clean,
        valid=valid_clean,
        test=test_clean,
        load_reports=reports,
        leakage_counts=leakage_counts,
    )
