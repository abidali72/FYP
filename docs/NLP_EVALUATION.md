# NLP Evaluation Protocol & Reproducibility

## 1. Evaluation Protocol

1. **Split Hygiene**:
   - **LIAR**: Uses the official `train.tsv`, `valid.tsv`, and `test.tsv` splits.
   - **FakeNewsNet / single-file datasets**: Uses deterministic SHA-256 `hash_split` (80% train / 10% valid / 10% test).
   - **Leakage Removal**: Before training, calibration, or evaluation, `remove_cross_split_duplicates()` removes duplicate normalized lowercased texts inside `train` and drops any `valid`/`test` text whose fingerprint matches an earlier split.
2. **Preprocessing Parity**: Training, calibration, evaluation, and live inference all invoke the exact same `normalize_text()` (`PREPROCESSING_VERSION = "1.0.0"`).
3. **Post-Hoc Calibration**: Validation logits are used once in `ai.nlp.training.calibrate` to fit a scalar temperature \( T \in [0.50, 5.00] \) (step `0.05`) minimizing validation Negative Log-Likelihood (NLL).

---

## 2. Metric Definitions (`ai/nlp/evaluation/metrics.py`)

All metrics are implemented deterministically using NumPy only:

- **Classification Report**: Per-class Precision, Recall, F1 (`zero-division -> 0.0`), Accuracy, Macro-F1, Weighted-F1, and Confusion Matrix—computed both on raw training labels and aggregated polarity (`reliable` vs. `fake`).
- **ROC-AUC (`P(fake)`)**: Exact rank-based Mann-Whitney U statistic with average tie handling (`None` if only one class is present).
- **Expected Calibration Error (ECE)**: Top-label confidence vs. accuracy across `15` equal-width bins in `[0, 1]`.
- **Multiclass Brier Score & NLL**: Proper scoring rules measuring probability calibration quality.
- **Selective Prediction & Thresholding**: Evaluates `coverage` (fraction of samples with margin confidence `>= threshold`) and `selective_accuracy` on accepted samples. Higher thresholds reduce false-positive `potentially_fake` calls by routing ambiguous items to `uncertain`.
- **Alphabetic Token-Length Slices**: Reports accuracy and Macro-F1 across `<15`, `15-30`, `31-60`, and `>60` alphabetic tokens to surface short-text vs. long-text behavior.

---

## 3. Comparing credibility checkpoints

The registry selects [ELECTRA v4](../model_artifacts/nlp/electra-small-credibility-commercial-v4/eval_test.json). Its archived report recorded 0.677436 polarity macro-F1 and 0.650350 margin coverage on 2,574 examples. Of these, 1,331 had fewer than 15 alphabetic tokens. The [DistilRoBERTa v3.4 report](../model_artifacts/nlp/distilroberta-base-credibility-v3-4/eval_test.json) used 3,413 examples. Neither report identifies the evaluated pairs. These scores cannot establish which checkpoint performs better.

New reports preserve the margin-only `selective` metrics. The separate `length_gated_selective` metrics also apply the service's default 15-alphabetic-token minimum. Coverage uses all examples as the denominator. Selective accuracy uses only accepted examples. These figures describe linguistic classification. Evaluate claim–evidence agreement separately through the verification service.

### Inspect existing reports

Run from the repository root. This command only reads local reports.

```bash
python scripts/colab_train_nlp_v4.py \
  --check-reports model_artifacts/nlp/distilroberta-base-credibility-v3-4 \
  --baseline-dir model_artifacts/nlp/electra-small-credibility-commercial-v4
```

Each new report contains `samples_sha256`, the SHA-256 of a compact UTF-8 JSON array of sorted `[text, expected_label]` pairs. The evaluator hashes the exact inputs and mapped labels after preprocessing, deduplication and leakage removal. The probe uses text and expected verdict. Row order, IDs and file paths do not affect the digest. Case, changed labels and repeated examples do.

A missing or invalid fingerprint, an unpaired report, different samples, incompatible labels or different thresholds block promotion. Incomparable pairs get a reason and no metric delta. LIAR2 and PubHealth are optional only when absent on both sides. The gate requires a primary polarity macro-F1 gain of at least 0.01, no macro-F1 or ROC-AUC loss exceeding 0.005 on any split, and candidate ECE at most 0.10. The probe must keep at least as many correct decisive calls without increasing wrong decisive calls. Seven examples can catch regressions but cannot establish generalization.

### Re-evaluate two local checkpoints

Restore each checkpoint with its original training and validation files, plus the baseline test file. Use trusted weight checksums from the [v4 registry](../model_artifacts/registry.yaml) and [v3.4 registry history](https://github.com/abidali72/FYP/blob/0201f681edf5ea06d4c1e0d6d1d041979187a79a/model_artifacts/registry.yaml). The example compares the research-only v3.4 candidate with the current baseline. It does not change registration or commercial approval.

```bash
python scripts/colab_train_nlp_v4.py \
  --compare-only model_artifacts/nlp/distilroberta-base-credibility-v3-4 \
  --config ai/nlp/training/configs/credibility_strong_v3_4_distilroberta_cpu.yaml \
  --baseline-dir model_artifacts/nlp/electra-small-credibility-commercial-v4 \
  --baseline-config ai/nlp/training/configs/credibility_commercial_v4_electra_cpu.yaml \
  --baseline-sha256 2459c60038cff602404575bcbaa37ff7cf41ac08418dd8c49c30d3df76d1a7d9 \
  --candidate-sha256 59eb75d12754312b541d4511423123d2cb66f635afd50e57eae1518638deb109 \
  --save-dir storage/benchmarks/distilroberta-v34-vs-electra-v4
```

Use a new output directory for each run. The command verifies each checkpoint's weights, excludes baseline test inputs that appear in either training or validation set, then passes the same surviving examples to both models at 0.50. It also processes `nlp_independent/{liar2,pubhealth}_test.tsv` when present under `--benchmarks-dir` (default `datasets/benchmarks`). Review the printed retained counts and `promotion_check.json` or `promotion_check.md` alongside the two sets of reports. The overlap check uses normalized, lowercased text. It cannot detect every paraphrase or establish the provenance of supplied training files.

Both comparison modes exit before dataset preparation, training, registration or uploading. Passing a legacy baseline directory during regular Colab training also produces an incomparable check. Re-evaluate both checkpoints with `--compare-only` instead of copying a digest onto an archived report.

---

## 4. Reproducibility Commands

```powershell
. .\scripts\_common.ps1
$VenvPython = Join-Path (Get-BackendVenvDir -RepoRoot $PWD) "Scripts\python.exe"

# 1. Train
& $VenvPython -m ai.nlp.training.train_classifier --config ai/nlp/training/configs/credibility_liar_binary.yaml

# 2. Calibrate on validation split
& $VenvPython -m ai.nlp.training.calibrate --model-dir model_artifacts/nlp/deberta-v3-small-liar-binary --config ai/nlp/training/configs/credibility_liar_binary.yaml

# 3. Evaluate on test split (writes eval_test.json and eval_test.md)
& $VenvPython -m ai.nlp.evaluation.evaluate --model-dir model_artifacts/nlp/deberta-v3-small-liar-binary --config ai/nlp/training/configs/credibility_liar_binary.yaml --split test --threshold 0.50

# 4. Register evaluated artifact
& $VenvPython -m ai.nlp.training.register_model --role nlp_credibility --model-dir model_artifacts/nlp/deberta-v3-small-liar-binary
```

---

## 5. Automated Test Suite (`ai/nlp/tests/`)

The automated NLP test suite runs independently of the backend, PostgreSQL, and network access:

- **Synthetic test-only BERT fixture**: Built dynamically in `tmp_path` with random initialization (`test-tiny-random`) solely to verify tokenization, forward pass, temperature scaling, training/calibration/evaluation/registration CLI plumbing, and `NLPResult` contract compliance. It is **never** registered in `model_artifacts/registry.yaml` and its random outputs are never asserted as verdicts or reported as benchmark metrics.
- **Deterministic NER double**: Uses `spacy.blank("en")` + `entity_ruler` for repeatable geographic tagging checks, plus an optional `en_core_web_sm` test when the spaCy package is installed.
