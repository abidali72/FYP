# sentilliQ Google Colab GPU Training Suite

All Google Colab GPU training notebooks for **sentilliQ** live in this directory. Every notebook mounts Google Drive (`/content/drive/MyDrive/final fyp`), syncs the latest `ai/`, `shared/`, `scripts/`, and `backend/` code from your workspace, runs GPU training/calibration/evaluation, and copies finished model artifacts back into `model_artifacts/` on Google Drive.

## Available Notebooks

| Notebook | Target Models / Registry Roles | Recommended Runtime | Output Directory |
| :--- | :--- | :--- | :--- |
| [sentilliq_train_all_models_colab.ipynb](sentilliq_train_all_models_colab.ipynb) | **Master All-in-One**: NLP Credibility v4 (`nlp_credibility`), Vision Manipulation (`vision_manipulation`), Vision Deepfake (`vision_deepfake`), and commercial Media Bias (`nlp_media_bias`) | T4 / L4 / A100 GPU | `model_artifacts/nlp/` & `model_artifacts/vision/` |
| [sentilliq_train_nlp_v4_colab.ipynb](sentilliq_train_nlp_v4_colab.ipynb) | **NLP Credibility v4 (Commercial)** (`microsoft/deberta-v3-base`, LIAR2 + PubHealth + Intel/misinformation-guard, role `nlp_credibility`) | L4 / A100 GPU (or T4 fp32) | `model_artifacts/nlp/deberta-v3-base-credibility-commercial-v4/` |
| [sentilliq_train_vision_colab.ipynb](sentilliq_train_vision_colab.ipynb) | **Vision Manipulation & Deepfake v3** (`torchvision/convnext_tiny`, Diffusion/Flux/Sora/Veo + FFHQ portrait hard negatives, roles `vision_manipulation`, `vision_deepfake`) | T4 / L4 GPU | `model_artifacts/vision/convnext-tiny-*-v3-gpu/` |
| [sentilliq_train_nlp_bias_colab.ipynb](sentilliq_train_nlp_bias_colab.ipynb) | **NLP Media Bias (Commercial Apache-2.0) & Loaded Language** (`distilroberta-media-bias-commercial-v1` on `siddharthmb/article-bias-prediction-media-splits`, roles `nlp_media_bias`, `nlp_loaded_language`) | T4 / L4 GPU | `model_artifacts/nlp/distilroberta-media-bias-commercial-v1/` |
| [sentilliq_train_nlp_v2_colab.ipynb](sentilliq_train_nlp_v2_colab.ipynb) | Legacy **NLP Credibility v2** (`microsoft/deberta-v3-small`, role `nlp_credibility`) | T4 GPU | `model_artifacts/nlp/deberta-v3-small-credibility-v2/` |

## Underlying CLI Scripts & Configs

- **NLP Credibility v4**: `scripts/colab_train_nlp_v4.py` with `ai/nlp/training/configs/credibility_commercial_v4_deberta_gpu.yaml`
- **Vision Manipulation & Deepfake**: `scripts/colab_train_vision.py` with `ai/vision/training/configs/manipulation_convnext_v3_gpu.yaml` and `ai/vision/training/configs/deepfake_convnext_v3_gpu.yaml` (legacy `v2`: `manipulation_effnet_v2_gpu.yaml` and `deepfake_effnet_v2_gpu.yaml`)
- **NLP Media Bias / Loaded Language**: `scripts/colab_train_media_bias.py` with `ai/nlp/training/configs/media_bias_commercial_v1_distilroberta_gpu.yaml`, plus `ai/nlp/training/configs/loaded_language_babe.yaml`

## Activating Colab-Trained Models Locally

Once Colab finishes copying the trained folders into `g:\My Drive\final fyp\model_artifacts\`, register and SHA-256 verify all discovered checkpoints in `model_artifacts/registry.yaml`:

```powershell
powershell -ExecutionPolicy Bypass -Command ". '.\scripts\_common.ps1'; `$VenvPython = Join-Path (Get-BackendVenvDir -RepoRoot `$PWD) 'Scripts\python.exe'; `$env:PYTHONPATH='.'; & `$VenvPython scripts/register_colab_models.py --auto-discover --allow-unevaluated-bias"
```

Then run full project verification:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/check.ps1
```

For the commercial DeBERTa-v3-base credibility checkpoint specifically, inspect `promotion_check.md` first and, only if promotion is recommended and `docs/RIGHTS_REVIEW.md` is signed off, register and mark it approved with:

```powershell
powershell -ExecutionPolicy Bypass -Command ". '.\scripts\_common.ps1'; `$VenvPython = Join-Path (Get-BackendVenvDir -RepoRoot `$PWD) 'Scripts\python.exe'; `$env:PYTHONPATH='.'; & `$VenvPython scripts/register_colab_models.py --nlp-credibility model_artifacts/nlp/deberta-v3-base-credibility-commercial-v4 --commercial-nlp-credibility"
```

After training `distilroberta-media-bias-commercial-v1` and reviewing its metrics + updating `docs/RIGHTS_REVIEW.md`, register and approve `nlp_media_bias` with:

```powershell
powershell -ExecutionPolicy Bypass -Command ". '.\scripts\_common.ps1'; `$VenvPython = Join-Path (Get-BackendVenvDir -RepoRoot `$PWD) 'Scripts\python.exe'; `$env:PYTHONPATH='.'; & `$VenvPython scripts/register_colab_models.py --nlp-media-bias model_artifacts/nlp/distilroberta-media-bias-commercial-v1 --commercial-nlp-media-bias"
```
