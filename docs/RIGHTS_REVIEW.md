# sentilliQ Model and Dataset Rights Review

**Updated:** 2026-12-17  
**Registry checked:** [model_artifacts/registry.yaml](../model_artifacts/registry.yaml)

This review documents the upstream model licenses and training dataset provenance for all 10 roles registered in `model_artifacts/registry.yaml`. In line with [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md), `commercial_use_approved: true` is set only where both model weights and inspected training data have permissive commercial rights or first-party commercial-safe provenance; optional roles with unresolved upstream corpus provenance remain `commercial_use_approved: false` and are automatically disabled when `APP_ENV=staging` or `APP_ENV=production` (`release_mode=True`).

---

## Required Release Roles (`REQUIRED_RELEASE_ROLES`)

| Role | Registered Artifact | Weights License | Training Corpus / Provenance | Commercial Approval | Notes |
| --- | --- | --- | --- | --- | --- |
| `nlp_credibility` | `electra-small-credibility-commercial-v4` (`4.0.0`) | Apache-2.0 (`google/electra-small-discriminator`) | `chengxuphd/liar2` (`Apache-2.0`), `OpenMed/PubHealth-Processed` / `neemakot/Health-Fact-Checking` (`MIT`), `Intel/misinformation-guard` (`CDLA-Permissive-2.0`, noise-filtered) | **Approved (`true`)** | Replaced `distilroberta-base-credibility-v3-4` (which mixed research-only LIAR/GonzaloA corpora). Held-out metrics: `probe_report` `5/7` decisive correct (`0/7` uncertain), `eval_pubhealth_test` acc `0.7422` (`macro_f1=0.7390`, `roc_auc=0.8266`), `eval_liar2_test` acc `0.6545` (`roc_auc=0.6941`). |
| `vision_face_detector` | `mediapipe-face-detector` (`1.0.0`) | Apache-2.0 (Google MediaPipe BlazeFace -> `zmurez/MediaPipePyTorch` -> Qualcomm AI Hub ONNX via `Heliosoph/mediapipe-face-onnx`) | Google MediaPipe proprietary face detection dataset (non-WIDER-FACE; no third-party non-commercial research scrape) | **Approved (`true`)** | Replaced `yunet-face-detector` (MIT code trained on non-commercial WIDER FACE). `deepfake_faces` suite (`baseline_summary.json`): `face_detection_rate=0.9333`, `accuracy_all=0.8333`, `macro_f1_all=0.8310`. |
| `vision_deepfake` | `efficientnet-b0-deepfake-v2-gpu` (`2.0.0`) | BSD-3-Clause (`torchvision/efficientnet_b0`) | `Sowaiba01/Deepfake` (`MIT`) | **Approved (`true`)** | Existing commercial artifact verified against registry SHA-256 (`079a2721...`). |
| `vision_manipulation` | `efficientnet-b0-manipulation-v2-gpu` (`2.0.0`) | BSD-3-Clause (`torchvision/efficientnet_b0`) | `Tigger-jpeg` (`Apache-2.0`) + `CIFAKE` (`MIT`) | **Approved (`true`)** | Existing commercial artifact verified against registry SHA-256 (`21e5bfad...`). |

---

## Optional Roles

| Role | Registered Artifact | Weights License | Training Corpus / Provenance | Commercial Approval | Release Behavior & Review Status |
| --- | --- | --- | --- | --- | --- |
| `verification_nli` | `nli-deberta-v3-base-mnli-fever-anli` (`1.0.0`) | MIT (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) | MNLI + FEVER + ANLI | **Approved (`true`)** | Approved prior to this update; verified SHA-256. |
| `verification_nli_fast` | `nli-deberta-v3-xsmall` (`1.0.0`) | MIT / Apache-2.0 (`cross-encoder/nli-deberta-v3-xsmall`) | NLI entailment benchmark corpora | **Approved (`true`)** | Approved prior to this update; verified SHA-256. |
| `verification_reranker` | `msmarco-minilm-l6-v2` (`1.0.0`) | Apache-2.0 (`cross-encoder/ms-marco-MiniLM-L6-v2`) | MS MARCO Passage Ranking | **Approved (`true`)** | Approved prior to this update; verified SHA-256. |
| `verification_embedder` | `all-MiniLM-L6-v2` (`1.0.0`) | Apache-2.0 (`sentence-transformers/all-MiniLM-L6-v2`) | Includes `dataset:ms_marco` (Microsoft MS MARCO carries non-commercial dataset terms) alongside NLI/QA corpora | **Unapproved (`false`)** | Optional (`release_ready` stays `true`). RAG falls back to BM25 + cross-encoder/NLI when `release_mode=True`. Keep `false` unless legal counsel signs off on MS MARCO dataset provenance or a strictly commercial clean embedder is trained. |
| `urdu_translator` | `opus-mt-ur-en` (`1.0.0`) | Apache-2.0 / CC-BY-4.0 (`Helsinki-NLP/opus-mt-ur-en`) | OPUS / Tatoeba-Challenge (`urd-eng`), aggregating heterogeneous OPUS subcorpora whose upstream terms vary per constituent corpus | **Unapproved (`false`)** | Optional (`release_ready` stays `true`). Disabled cleanly in `release_mode=True` pending legal audit of constituent OPUS `urd-eng` subcorpora. |
| `nlp_media_bias` | `political-bias-bert` (`1.0.0`) | MIT (`bucketresearch/politicalBiasBERT`) | `upstream_author_corpus_unspecified` (model card cites Baly et al. 2020 without formal dataset license grant) | **Unapproved (`false`)** | Optional; disabled in `release_mode=True`. Clean commercial training pipeline added (`ai/nlp/training/prepare_commercial_media_bias_dataset.py` + `scripts/colab_train_media_bias.py` using `distilbert/distilroberta-base` + `siddharthmb/article-bias-prediction-media-splits`, `Apache-2.0`); mark `approved` once the trained artifact is evaluated and registered via `--commercial-nlp-media-bias`. |
