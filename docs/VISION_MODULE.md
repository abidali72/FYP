# Computer Vision Module (`ai/vision/`)

## 1. Purpose & Honest Limitations

`ai/vision/` implements media validation, deterministic image forensics (ELA + EXIF), streaming video keyframe extraction, and interfaces/pipelines for whole-image manipulation detection and facial deepfake classification, returning the canonical `VisionResult` contract (`shared/contracts/vision.py`).

> **Operational Limitation (No Pre-Trained Manipulation/Deepfake Weights Bundled)**:
> `model_artifacts/registry.yaml` ships empty (`models: {}`). Out of the box, deterministic `ela` and `exif` execute normally on still images, while `manipulation` and `deepfake` report `status: "unavailable_model"` and top-level `VisionResult` returns `status: "unavailable_model"` (`visual_risk_score: null`). The system **never** substitutes ImageNet classifiers or heuristic ELA residuals as operational manipulation/deepfake predictions.

---

## 2. Package Architecture

```text
ai/vision/
├── config.py                 # VisionConfig (size/duration caps, thresholds, roles)
├── preprocessing/
│   ├── validation.py         # Magic-byte sniffing, dimension/pixel/size caps
│   ├── image.py              # EXIF-oriented RGB decoding & normalized tensor batching
│   ├── forensics.py          # Deterministic JPEG ELA heatmaps & EXIF/GPS extraction
│   └── face_crop.py          # FaceBox & margin-expanded (1.3x) square face cropper
├── video/
│   ├── probe.py              # ffprobe / OpenCV duration, dimension & format validation
│   ├── extractor.py          # Memory-bounded grab()/retrieve() 1 fps keyframe sampler
│   └── aggregator.py         # top_k_mean / max_pool pooling & FlaggedVideoFrame builder
├── models/
│   ├── errors.py             # VisionModelUnavailableError, VisionModelCardError, VisionIntegrityError
│   ├── model_card.py         # VisionModelCard enforcing is_task_finetuned & non-ImageNet data
│   ├── loader.py             # Local-only EfficientNet-B0, ViT-B/16, & HF ViT loaders + SHA-256
│   ├── face_detector.py      # OpenCV FaceDetectorYN (YuNet ONNX) wrapper
│   └── download.py           # Opt-in CLI for YuNet & optional baseline ViT downloads
├── inference/
│   ├── decision.py           # Margin confidence, risk tiers, non-penalized aggregation
│   └── service.py            # VisionService implementing VisionServiceProtocol (lazy imports)
├── training/
│   ├── configs/              # YAML recipes for FF++ c23 (EfficientNet-B0) & CASIA/CIFAKE (ViT-B/16)
│   ├── config.py             # VisionTrainingConfig enforcing group-disjoint deepfake splits
│   ├── datasets.py           # Manifest loader + cross-split leakage check + JPEG augmentations
│   ├── train_classifier.py   # Plain PyTorch fine-tuning loop (safetensors / HF save)
│   ├── calibrate.py          # Validation NLL temperature scaling
│   └── register_model.py     # SHA-256-verified registration CLI for registry.yaml
├── evaluation/
│   ├── metrics.py            # NumPy P/R/F1, ROC-AUC, ECE, Brier, NLL, video-pooled metrics
│   └── evaluate.py           # Image, video-pooled, and JPEG QF=70/50 robustness evaluator
└── tests/                    # Independent unit & integration tests (synthetic fixtures only)
```

---

## 3. ImageNet Guardrail & `VisionModelCard`

General 1000-class ImageNet classifiers cannot detect splicing, AI synthesis, or facial deepfakes. `VisionModelCard` (`model_card.json`) enforces:
1. `is_task_finetuned: true` (rejected if `false`).
2. `2 <= len(labels) <= 10` (blocks 1000-class ImageNet heads).
3. Non-empty `training_datasets` that do not consist solely of `"ImageNet"`.
4. Explicit `label_polarity` mapping every class to `{"manipulated", "authentic"}` (`manipulation` task) or `{"deepfake", "authentic"}` (`deepfake` task).

---

## 4. Datasets & Pretrained Artifact Terms

| Resource | Task | License / Access Terms | Key Caveats |
| :--- | :--- | :--- | :--- |
| **FaceForensics++ (`c23`)** (Rössler et al., ICCV 2019) | Facial deepfake detection | Requires TUM Google Form agreement; **non-commercial research only**; no redistribution | Must split strictly by source `video_id` |
| **Celeb-DF v2** (Li et al., CVPR 2020) | Cross-dataset deepfake evaluation | Requires official request form; **non-commercial research**; "as is" | Recommended held-out generalization test set |
| **CASIA v2.0** (Dong et al., IEEE ChinaSIP 2013) | Image splicing & copy-move tampering | **Non-commercial academic research** terms (not CC-licensed) | Pair with JPEG compression augmentations |
| **CIFAKE** (Bird & Lotfi, 2023) | Real vs. synthetic imagery | **CC BY 4.0** | `32x32` native resolution; pair with higher-res tampering data |
| **MediaPipe BlazeFace ONNX** (`Heliosoph/mediapipe-face-onnx`) | Default `vision_face_detector` | **Apache-2.0** (Google MediaPipe proprietary dataset) | Runs locally via `cv2.dnn` |
| **OpenCV Zoo YuNet** (`face_detection_yunet_2023mar.onnx`) | Legacy local face detector option | **MIT License** (trained on WIDER FACE — non-commercial corpus) | Runs locally via `cv2.FaceDetectorYN` |
| **`dima806/deepfake_vs_real_image_detection`** | Optional baseline `vision_deepfake` (`ViTForImageClassification`, `0=Real`, `1=Fake`) | **Apache-2.0** | Author warns of **concept drift** on newer generators; baseline only |

---

## 5. CLI Workflows

```powershell
. .\scripts\_common.ps1
$VenvPython = Join-Path (Get-BackendVenvDir -RepoRoot $PWD) "Scripts\python.exe"

# Download Apache-2.0 MediaPipe BlazeFace detector
& $VenvPython -m ai.vision.models.download --preset mediapipe-face-detector
& $VenvPython -m ai.vision.training.register_model --role vision_face_detector --model-dir model_artifacts/vision/mediapipe_face_detector --commercial-use-approved

# Fine-tune -> Calibrate -> Evaluate -> Register a task-trained model
& $VenvPython -m ai.vision.training.train_classifier --config ai/vision/training/configs/deepfake_ffpp_efficientnet.yaml
& $VenvPython -m ai.vision.training.calibrate --model-dir model_artifacts/vision/efficientnet-b0-ffpp-deepfake --config ai/vision/training/configs/deepfake_ffpp_efficientnet.yaml
& $VenvPython -m ai.vision.evaluation.evaluate --model-dir model_artifacts/vision/efficientnet-b0-ffpp-deepfake --config ai/vision/training/configs/deepfake_ffpp_efficientnet.yaml --split test
& $VenvPython -m ai.vision.training.register_model --role vision_deepfake --model-dir model_artifacts/vision/efficientnet-b0-ffpp-deepfake
```
