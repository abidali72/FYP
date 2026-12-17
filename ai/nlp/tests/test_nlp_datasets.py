"""Unit tests for LIAR, FakeNewsNet, generic loaders, deduplication, and splits."""

from pathlib import Path

from ai.nlp.datasets.fakenewsnet import load_fakenewsnet_dir
from ai.nlp.datasets.generic import load_generic_file
from ai.nlp.datasets.label_schemes import FAKENEWSNET_BINARY, LIAR_BINARY, LIAR_SIXWAY
from ai.nlp.datasets.liar import load_liar_split
from ai.nlp.datasets.schema import TextExample
from ai.nlp.datasets.splits import hash_split, remove_cross_split_duplicates


def _liar_row(row_id: str, label: str, statement: str) -> str:
    cols = [
        row_id,
        label,
        statement,
        "economy",
        "Speaker",
        "Senator",
        "NY",
        "independent",
        "0",
        "1",
        "2",
        "3",
        "4",
        "Press briefing",
    ]
    return "\t".join(cols)


def test_liar_loader_maps_labels_drops_half_true_and_skips_malformed(tmp_path: Path) -> None:
    """LIAR loader drops half-true under LIAR_BINARY, skips bad rows, and preserves 6-way."""
    tsv = tmp_path / "train.tsv"
    tsv.write_text(
        "\n".join(
            [
                _liar_row("1", "pants-fire", "Completely fabricated budget claim."),
                _liar_row("2", "half-true", "Partially accurate tax claim."),
                _liar_row("3", "true", "Confirmed statistical report."),
                "bad\trow\tonly_three_cols",
            ]
        ),
        encoding="utf-8",
    )

    binary_examples, binary_report = load_liar_split(tsv, LIAR_BINARY, "train")
    assert [ex.label for ex in binary_examples] == ["fake", "reliable"]
    assert binary_report.skipped_malformed == 1
    assert binary_report.dropped_by_scheme == 1
    assert binary_report.kept == 2

    six_examples, six_report = load_liar_split(tsv, LIAR_SIXWAY, "train")
    assert [ex.label for ex in six_examples] == ["pants-fire", "half-true", "true"]
    assert six_report.kept == 3


def test_fakenewsnet_generic_dedupe_and_hash_split(tmp_path: Path) -> None:
    """FakeNewsNet/generic loaders, cross-split leakage removal, and hash_split work cleanly."""
    fnn_dir = tmp_path / "fnn"
    fnn_dir.mkdir()
    (fnn_dir / "politifact_fake.csv").write_text(
        "id,news_url,title,tweet_ids\n1,http://x,Fake headline example,\n",
        encoding="utf-8",
    )
    (fnn_dir / "gossipcop_real.csv").write_text(
        "id,url,title,tweet_ids\n2,http://y,Verified entertainment headline,\n",
        encoding="utf-8",
    )

    splits, report = load_fakenewsnet_dir(fnn_dir, FAKENEWSNET_BINARY, seed=42)
    assert report.kept == 2
    assert hash_split("key-1", seed=42) == hash_split("key-1", seed=42)

    jsonl_file = tmp_path / "babe.jsonl"
    jsonl_file.write_text(
        '{"id": "1", "text": "Loaded phrasing claim here.", "label": "1"}\n'
        '{"id": "2", "text": "Neutral phrasing statement.", "label": "0"}\n',
        encoding="utf-8",
    )
    gen_examples, gen_report = load_generic_file(jsonl_file)
    assert gen_report.kept == 2
    assert [ex.label for ex in gen_examples] == ["1", "0"]

    train = [TextExample("Repeated claim text.", "fake", "liar", "1", "train")]
    valid = [
        TextExample("Repeated   CLAIM text.", "fake", "liar", "2", "valid"),
        TextExample("Unique validation text.", "reliable", "liar", "3", "valid"),
    ]
    test = [
        TextExample("Unique validation text.", "reliable", "liar", "4", "test"),
        TextExample("Unique test text.", "fake", "liar", "5", "test"),
    ]
    c_train, c_valid, c_test, counts = remove_cross_split_duplicates(train, valid, test)
    assert len(c_train) == 1
    assert [e.example_id for e in c_valid] == ["3"]
    assert [e.example_id for e in c_test] == ["5"]
    assert counts["valid_leakage_removed"] == 1
    assert counts["test_leakage_removed"] == 1


def test_fakenewsnet_loads_csv_field_exceeding_128kb_default_limit(tmp_path: Path) -> None:
    """Ensure FakeNewsNet loader raises csv.field_size_limit for >128KB tweet_ids fields."""
    fnn_dir = tmp_path / "fnn_large"
    fnn_dir.mkdir(parents=True, exist_ok=True)
    oversized_tweet_ids = "1234567890 " * 20_000  # ~220 KB (> 131,072 byte default)
    (fnn_dir / "politifact_fake.csv").write_text(
        "id,url,title,tweet_ids\n"
        f"1,http://example.com,Fabricated emergency rumor headline,{oversized_tweet_ids}\n",
        encoding="utf-8",
    )

    splits, report = load_fakenewsnet_dir(fnn_dir, FAKENEWSNET_BINARY, seed=42)
    assert report.kept == 1
    total_loaded = sum(len(examples) for examples in splits.values())
    assert total_loaded == 1


def test_prepare_v2_dataset_cleans_datelines_and_builds_leak_free_splits(tmp_path: Path) -> None:
    """Boilerplate cleaner strips Reuters/wire prefixes and builds deduplicated combined splits."""
    from ai.nlp.training.prepare_v2_dataset import (
        build_combined_v2_dataset,
        clean_news_boilerplate,
        parse_gonzalo_csv_file,
    )

    cleaned = clean_news_boilerplate(
        "WASHINGTON (Reuters) - Municipal officials confirmed transit maintenance today. "
        "Featured image via ExampleBlog @reporter_handle",
        title="Transit maintenance confirmed [IMAGE]",
    )
    assert "(Reuters)" not in cleaned
    assert "WASHINGTON" not in cleaned
    assert "Featured image" not in cleaned
    assert "Transit maintenance confirmed" in cleaned

    csv_file = tmp_path / "gonzalo_sample.csv"
    csv_file.write_text(
        ";title;text;label\n"
        "0;City transit schedule update;LONDON (Reuters) - Commuter trains ran normally across "
        "every central station after routine maintenance inspections completed today.;1\n"
        "1;Shocking secret cure hoax;Viral social rumors claim lemons cure every disease "
        "overnight while media cartels censor doctors everywhere today!;0\n",
        encoding="utf-8",
    )
    parsed = parse_gonzalo_csv_file(csv_file, split_name="train", min_alpha_tokens=8)
    assert [ex.label for ex in parsed] == ["reliable", "fake"]
    assert "(Reuters)" not in parsed[0].text

    liar_dir = tmp_path / "liar"
    liar_dir.mkdir()
    for split_name, stmt in (
        ("train", "Public audit confirmed city reserve balances increased last quarter."),
        ("valid", "Regional health data showed hospital capacity remained stable."),
        ("test", "Municipal transport report documented zero service outages yesterday."),
    ):
        (liar_dir / f"{split_name}.tsv").write_text(
            _liar_row(f"id-{split_name}", "true", stmt)
            + "\n"
            + _liar_row(f"id-{split_name}-f", "false", f"Fake claim {stmt}")
            + "\n",
            encoding="utf-8",
        )

    out_dir = tmp_path / "combined_v2"
    built_dir = build_combined_v2_dataset(
        output_dir=out_dir,
        liar_dir=liar_dir,
        fakenewsnet_dir=tmp_path / "no_fnn",
        include_hf_news=False,
    )
    assert (built_dir / "train.tsv").is_file()
    assert (built_dir / "dataset_audit.json").is_file()


def test_ensure_liar_raw_falls_back_to_mirror_on_403(tmp_path: Path, monkeypatch) -> None:
    """When UCSB returns 403 Forbidden, ensure_liar_raw downloads TSVs from mirror."""
    import httpx

    from ai.nlp.training import prepare_v2_dataset as mod

    def _fake_get(url: str, **_kwargs):
        req = httpx.Request("GET", url)
        if "cs.ucsb.edu" in url:
            return httpx.Response(403, request=req)
        if url.endswith("README"):
            return httpx.Response(404, request=req)
        split = url.rsplit("/", 1)[-1].split(".")[0]
        return httpx.Response(200, request=req, text=_liar_row(split, "true", f"Row {split}"))

    monkeypatch.setattr(httpx, "get", _fake_get)
    liar_dir = mod.ensure_liar_raw(tmp_path / "liar_mirror")
    for split in ("train.tsv", "valid.tsv", "test.tsv"):
        assert (liar_dir / split).is_file()
