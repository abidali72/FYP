"""Build a clean, leakage-free multi-domain v2 dataset (LIAR + public news corpora)."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from ai.nlp.config import REPO_ROOT
from ai.nlp.datasets.fakenewsnet import load_fakenewsnet_dir
from ai.nlp.datasets.label_schemes import FAKENEWSNET_BINARY, LIAR_BINARY
from ai.nlp.datasets.liar import load_liar_split
from ai.nlp.datasets.schema import TextExample
from ai.nlp.datasets.splits import remove_cross_split_duplicates
from ai.nlp.preprocessing.text import count_alphabetic_tokens, normalize_text

LIAR_DATASET_URL = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"
LIAR_MIRROR_BASE_URL = "https://raw.githubusercontent.com/tfs4/liar_dataset/master"

_DATELINE_RE = re.compile(
    r"^\s*(?:[A-Z][A-Za-z0-9.,'/\s-]{1,50})?"
    r"\((?:Reuters|AP|AFP|UPI|Bloomberg|BBC|CNN|CNBC|NPR|POLITICO)\)\s*[-–—:]\s*",
    re.IGNORECASE,
)
_BARE_WIRE_PREFIX_RE = re.compile(
    r"^\s*(?:WASHINGTON|NEW YORK|LONDON|MOSCOW|PARIS|BEIJING|BRUSSELS|GENEVA|BERLIN|"
    r"LOS ANGELES|CHICAGO|TOKYO|SYDNEY)\s*[-–—]\s*"
)
_ARTIFACT_RE = re.compile(
    r"(?:\bFeatured image via[^\n.]+|\b21st Century Wire(?: says)?\b|"
    r"\bREAD MORE:[^\n]+|\[(IMAGE|VIDEO|PHOTOS?)\]|\((IMAGE|VIDEO|WATCH)\)|"
    r"@[A-Za-z0-9_]{2,30})",
    re.IGNORECASE,
)


def _raise_csv_limit() -> None:
    limit = sys.maxsize
    while limit > 131_072:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


_raise_csv_limit()


def clean_news_boilerplate(text: str, *, title: str | None = None, max_chars: int = 1600) -> str:
    """Remove wire-service datelines and social/blog boilerplate that cause dataset shortcuts."""
    body = normalize_text(text)
    body = _DATELINE_RE.sub("", body)
    body = _BARE_WIRE_PREFIX_RE.sub("", body)
    body = _ARTIFACT_RE.sub(" ", body)
    body = normalize_text(body)

    if title:
        clean_title = _ARTIFACT_RE.sub(" ", normalize_text(title))
        clean_title = _DATELINE_RE.sub("", clean_title)
        clean_title = normalize_text(clean_title)
        if clean_title and not body.lower().startswith(clean_title[:40].lower()):
            combined = f"{clean_title}. {body}" if body else clean_title
        else:
            combined = body or clean_title
    else:
        combined = body

    if len(combined) > max_chars:
        cutoff = combined[:max_chars].rfind(". ")
        combined = combined[: cutoff + 1] if cutoff >= max_chars // 2 else combined[:max_chars]
    return combined.strip()


def ensure_liar_raw(liar_dir: Path) -> Path:
    """Ensure LIAR train/valid/test TSV files exist, downloading from UCSB or mirror if absent."""
    expected = ("train.tsv", "valid.tsv", "test.tsv")
    if all((liar_dir / name).is_file() for name in expected):
        return liar_dir

    import httpx

    liar_dir.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }
    try:
        resp = httpx.get(LIAR_DATASET_URL, headers=headers, follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            for member in zf.namelist():
                base = Path(member).name
                if base in (*expected, "README"):
                    (liar_dir / base).write_bytes(zf.read(member))
        if all((liar_dir / name).is_file() for name in expected):
            return liar_dir
    except (httpx.HTTPError, zipfile.BadZipFile):
        pass

    for name in (*expected, "README"):
        resp = httpx.get(
            f"{LIAR_MIRROR_BASE_URL}/{name}",
            headers=headers,
            follow_redirects=True,
            timeout=30.0,
        )
        if name == "README" and resp.status_code == 404:
            continue
        resp.raise_for_status()
        (liar_dir / name).write_bytes(resp.content)
    return liar_dir


def parse_gonzalo_csv_file(
    csv_path: Path,
    *,
    split_name: str,
    limit_per_class: int | None = None,
    min_alpha_tokens: int = 12,
) -> list[TextExample]:
    """Read a GonzaloA/fake_news semicolon CSV into cleaned, balanced TextExamples."""
    by_label: dict[str, list[TextExample]] = {"reliable": [], "fake": []}
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for idx, row in enumerate(reader):
            raw_lbl = str(row.get("label") or "").strip()
            if raw_lbl == "0":
                mapped = "fake"
            elif raw_lbl == "1":
                mapped = "reliable"
            else:
                continue

            if limit_per_class is not None and len(by_label[mapped]) >= limit_per_class:
                if all(len(v) >= limit_per_class for v in by_label.values()):
                    break
                continue

            cleaned = clean_news_boilerplate(
                str(row.get("text") or ""),
                title=str(row.get("title") or ""),
            )
            if count_alphabetic_tokens(cleaned) < min_alpha_tokens:
                continue

            row_id = str(row.get("") or row.get("id") or f"{split_name}-{idx}").strip()
            by_label[mapped].append(
                TextExample(
                    text=cleaned,
                    label=mapped,
                    source_dataset="gonzalo_fake_news",
                    example_id=f"gonzalo-{split_name}-{row_id}",
                    split=split_name,
                    metadata={"raw_label": raw_lbl},
                )
            )
    return [*by_label["reliable"], *by_label["fake"]]


def download_gonzalo_splits(
    *,
    train_per_class: int = 6000,
    eval_per_class: int = 1200,
) -> dict[str, list[TextExample]]:
    """Download and clean GonzaloA/fake_news train/evaluation/test CSVs via huggingface_hub."""
    from huggingface_hub import hf_hub_download

    mapping = {
        "train": ("train.csv", train_per_class),
        "valid": ("evaluation.csv", eval_per_class),
        "test": ("test.csv", eval_per_class),
    }
    splits: dict[str, list[TextExample]] = {"train": [], "valid": [], "test": []}
    for split_name, (filename, cap) in mapping.items():
        local_csv = Path(
            hf_hub_download(
                repo_id="GonzaloA/fake_news",
                filename=filename,
                repo_type="dataset",
            )
        )
        splits[split_name] = parse_gonzalo_csv_file(
            local_csv,
            split_name=split_name,
            limit_per_class=cap,
        )
    return splits


def build_combined_v2_dataset(
    *,
    output_dir: Path | None = None,
    liar_dir: Path | None = None,
    fakenewsnet_dir: Path | None = None,
    include_hf_news: bool = True,
    news_train_per_class: int = 6000,
    news_eval_per_class: int = 1200,
    seed: int = 42,
) -> Path:
    """Merge, clean, deduplicate, and export multi-domain train/valid/test TSV splits."""
    resolved_out = (
        output_dir if output_dir is not None else REPO_ROOT / "datasets" / "raw" / "combined_v2"
    ).resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)

    resolved_liar = (
        liar_dir if liar_dir is not None else REPO_ROOT / "datasets" / "raw" / "liar"
    ).resolve()
    ensure_liar_raw(resolved_liar)

    train_raw: list[TextExample] = []
    valid_raw: list[TextExample] = []
    test_raw: list[TextExample] = []

    liar_tr, _ = load_liar_split(resolved_liar / "train.tsv", LIAR_BINARY, "train")
    liar_va, _ = load_liar_split(resolved_liar / "valid.tsv", LIAR_BINARY, "valid")
    liar_te, _ = load_liar_split(resolved_liar / "test.tsv", LIAR_BINARY, "test")
    train_raw.extend(liar_tr)
    valid_raw.extend(liar_va)
    test_raw.extend(liar_te)

    if include_hf_news:
        hf_splits = download_gonzalo_splits(
            train_per_class=news_train_per_class,
            eval_per_class=news_eval_per_class,
        )
        train_raw.extend(hf_splits["train"])
        valid_raw.extend(hf_splits["valid"])
        test_raw.extend(hf_splits["test"])

    resolved_fnn = (
        fakenewsnet_dir
        if fakenewsnet_dir is not None
        else REPO_ROOT / "datasets" / "raw" / "fakenewsnet"
    ).resolve()
    if resolved_fnn.is_dir() and any(resolved_fnn.glob("*.csv")):
        fnn_splits, _ = load_fakenewsnet_dir(resolved_fnn, FAKENEWSNET_BINARY, seed=seed)
        train_raw.extend(fnn_splits["train"])
        valid_raw.extend(fnn_splits["valid"])
        test_raw.extend(fnn_splits["test"])

    clean_train, clean_valid, clean_test, leakage = remove_cross_split_duplicates(
        train_raw,
        valid_raw,
        test_raw,
    )

    rng = random.Random(seed)
    rng.shuffle(clean_train)
    rng.shuffle(clean_valid)
    rng.shuffle(clean_test)

    def _write_tsv(path: Path, items: Sequence[TextExample], split_label: str) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["id", "text", "label", "split", "source"])
            for ex in items:
                flat_text = ex.text.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
                writer.writerow(
                    [ex.example_id, flat_text, ex.label, split_label, ex.source_dataset]
                )

    _write_tsv(resolved_out / "train.tsv", clean_train, "train")
    _write_tsv(resolved_out / "valid.tsv", clean_valid, "valid")
    _write_tsv(resolved_out / "test.tsv", clean_test, "test")

    def _split_summary(items: Sequence[TextExample]) -> dict[str, object]:
        return {
            "total": len(items),
            "labels": dict(Counter(ex.label for ex in items)),
            "sources": dict(Counter(ex.source_dataset for ex in items)),
        }

    audit = {
        "seed": seed,
        "leakage_counts": leakage,
        "splits": {
            "train": _split_summary(clean_train),
            "valid": _split_summary(clean_valid),
            "test": _split_summary(clean_test),
        },
    }
    (resolved_out / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )
    return resolved_out


def main() -> None:
    """CLI entrypoint to generate cleaned combined_v2 training/validation/test TSV splits."""
    parser = argparse.ArgumentParser(
        description="Prepare cleaned multi-domain credibility splits (LIAR + public news)."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--liar-dir", type=Path, default=None)
    parser.add_argument("--fakenewsnet-dir", type=Path, default=None)
    parser.add_argument("--liar-only", action="store_true")
    parser.add_argument("--news-train-per-class", type=int, default=6000)
    parser.add_argument("--news-eval-per-class", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = build_combined_v2_dataset(
        output_dir=args.output_dir,
        liar_dir=args.liar_dir,
        fakenewsnet_dir=args.fakenewsnet_dir,
        include_hf_news=not args.liar_only,
        news_train_per_class=args.news_train_per_class,
        news_eval_per_class=args.news_eval_per_class,
        seed=args.seed,
    )
    audit = json.loads((out / "dataset_audit.json").read_text(encoding="utf-8"))
    print(f"Prepared combined_v2 dataset at {out}")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
