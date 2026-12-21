# Promotion Check: `electra-small-credibility-commercial-v5-1` vs `electra-small-credibility-commercial-v4`

- **Decision**: **NOT RECOMMENDED** (`recommend_promotion=False`)

- `eval_test.json` matched 2560 pairs at 0.5 (`1193ece4754b492701acb3fb97034c6916670bc22ff7ed0d5ef129dd6a75e3fc`)
- `eval_liar2_test.json` matched 1614 pairs at 0.5 (`d1e1814dbb0e7defad72b390332e3f57d9dd5253e82b9cf761e62b332c054d05`)
- `eval_pubhealth_test.json` matched 946 pairs at 0.5 (`f6c638668a9599932d48f2a4d76f533b3ca24aa5f09aa48f6acbfce6bbedcb86`)
- `probe_report.json` matched 7 pairs at 0.5 (`4c6d0f5369ec8137360082eddcb33f994feff60b5e63161ca774239e959d1217`)

## Metrics Comparison

| Artifact | Metric | Baseline | Candidate | Delta |
| --- | --- | --- | --- | --- |
| `eval_test.json` | `macro_f1` | 0.6779 | 0.7336 | +0.0557 |
| `eval_test.json` | `roc_auc` | 0.7477 | 0.8262 | +0.0785 |
| `eval_test.json` | `ece` | 0.0680 | 0.0412 | -0.0268 |
| `eval_test.json` | `coverage` | 0.6512 | 0.5832 | -0.0680 |
| `eval_test.json` | `length_gated_coverage` | 0.2887 | 0.2281 | -0.0605 |
| `eval_test.json` | `length_gated_accuracy` | 0.7199 | 0.8408 | +0.1209 |
| `eval_test.json` | `selective_accuracy` | 0.7588 | 0.8600 | +0.1012 |
| `eval_liar2_test.json` | `macro_f1` | 0.6130 | 0.6716 | +0.0585 |
| `eval_liar2_test.json` | `roc_auc` | 0.6953 | 0.7761 | +0.0808 |
| `eval_liar2_test.json` | `ece` | 0.0906 | 0.0555 | -0.0351 |
| `eval_liar2_test.json` | `coverage` | 0.6066 | 0.5050 | -0.1016 |
| `eval_liar2_test.json` | `length_gated_coverage` | 0.3296 | 0.2590 | -0.0706 |
| `eval_liar2_test.json` | `length_gated_accuracy` | 0.7237 | 0.8517 | +0.1280 |
| `eval_liar2_test.json` | `selective_accuracy` | 0.7273 | 0.8491 | +0.1218 |
| `eval_pubhealth_test.json` | `macro_f1` | 0.7377 | 0.7883 | +0.0506 |
| `eval_pubhealth_test.json` | `roc_auc` | 0.8267 | 0.8781 | +0.0514 |
| `eval_pubhealth_test.json` | `ece` | 0.0548 | 0.0636 | +0.0089 |
| `eval_pubhealth_test.json` | `coverage` | 0.7273 | 0.7167 | -0.0106 |
| `eval_pubhealth_test.json` | `length_gated_coverage` | 0.2188 | 0.1755 | -0.0433 |
| `eval_pubhealth_test.json` | `length_gated_accuracy` | 0.7101 | 0.8133 | +0.1031 |
| `eval_pubhealth_test.json` | `selective_accuracy` | 0.8038 | 0.8732 | +0.0694 |
| `probe_report.json` | `decisive_correct_count` | 5 | 3 | -2 |
| `probe_report.json` | `decisive_wrong_count` | 2 | 1 | -1 |
| `probe_report.json` | `uncertain_count` | 0 | 3 | +3 |
| `probe_report.json` | `total_cases` | 7 | 7 | +0 |

## Promotion Gates

| Gate | Status | Detail |
| --- | --- | --- |
| `comparable_inputs` | PASS | Matched evaluated inputs, labels, sample counts and confidence thresholds. |
| `eval_test_macro_f1_improvement` | PASS | Delta +0.0557 (min +0.01) |
| `no_split_regression` | PASS | All matched splits within -0.005. |
| `candidate_ece_calibrated` | PASS | Candidate ECE 0.0412 (max 0.10) |
| `probe_non_regression` | FAIL | Decisive correct delta -2, decisive wrong delta -1. |
