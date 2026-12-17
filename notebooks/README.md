# sentilliQ Google Colab GPU Training Suite

All Google Colab GPU training notebooks for **sentilliQ** live in this directory. Every notebook mounts Google Drive (`/content/drive/MyDrive/final fyp`), syncs the latest `ai/`, `shared/`, `scripts/`, and `backend/` code from your workspace, runs GPU training/calibration/evaluation, and copies finished model artifacts back into `model_artifacts/` on Google Drive.

## Available Notebooks

| Notebook | Target Models / Registry Roles | Recommended Runtime | Output Directory |
| :--- | :--- | :--- | :--- |
| [sentilliq_train_all_models_colab.ipynb](sentilliq_train_all_models_colab.ipynb) | **Master All-in-One**: NLP Credibility v4 (`nlp_credibility`), Vision Manipulation (`vision_manipulation`), Vision Deepfake (`vision_deepfake`), and Media Bias baseline (`nlp_media_bias`) | T4 / L4 / A100 GPU | `model_artifacts/nlp/` & `model_artifacts/vision/` |
| [sentilliq_train_nlp_v4_colab.ipynb](sentilliq_train_nlp_v4_colab.ipynb) | **NLP Credibility v4** (`microsoft/deberta-v3-base`, bidirectional style-debiased ~20k corpus, role `nlp_credibility`) | T4 / L4 / A100 GPU | `model_artifacts/nlp/deberta-v3-base-credibility-v4/` |
| [sentilliq_train_vision_colab.ipynb](sentilliq_train_vision_colab.ipynb) | **Vision Manipulation & Deepfake v3** (`torchvision/convnext_tiny`, Diffusion/Flux/Sora/Veo + FFHQ portrait hard negatives, roles `vision_manipulation`, `vision_deepfake`) | T4 / L4 GPU | `model_artifacts/vision/convnext-tiny-*-v3-gpu/` |
| [sentilliq_train_nlp_bias_colab.ipynb](sentilliq_train_nlp_bias_colab.ipynb) | **NLP Media Bias & Loaded Language** (`political-bias-bert` baseline + optional BABE / 3-way bias fine-tuning, roles `nlp_media_bias`, `nlp_loaded_language`) | T4 GPU | `model_artifacts/nlp/` |
| [sentilliq_train_nlp_v2_colab.ipynb](sentilliq_train_nlp_v2_colab.ipynb) | Legacy **NLP Credibility v2** (`microsoft/deberta-v3-small`, role `nlp_credibility`) | T4 GPU | `model_artifacts/nlp/deberta-v3-small-credibility-v2/` |

## Underlying CLI Scripts & Configs

- **NLP Credibility v4**: `scripts/colab_train_nlp_v4.py` with `ai/nlp/training/configs/credibility_strong_v4_deberta_gpu.yaml`
- **Vision Manipulation & Deepfake**: `scripts/colab_train_vision.py` with `ai/vision/training/configs/manipulation_convnext_v3_gpu.yaml` and `ai/vision/training/configs/deepfake_convnext_v3_gpu.yaml` (legacy `v2`: `manipulation_effnet_v2_gpu.yaml` and `deepfake_effnet_v2_gpu.yaml`)
- **NLP Media Bias / Loaded Language**: `ai.nlp.models.download --preset political-bias-bert`, `ai/nlp/training/configs/media_bias_generic.yaml`, and `ai/nlp/training/configs/loaded_language_babe.yaml`

## Activating Colab-Trained Models Locally

Once Colab finishes copying the trained folders into `g:\My Drive\final fyp\model_artifacts\`, register and SHA-256 verify all discovered checkpoints in `model_artifacts/registry.yaml`:

```powershell
powershell -ExecutionPolicy Bypass -Command ". '.\scripts\_common.ps1'; `$VenvPython = Join-Path (Get-BackendVenvDir -RepoRoot `$PWD) 'Scripts\python.exe'; `$env:PYTHONPATH='.'; & `$VenvPython scripts/register_colab_models.py --auto-discover --allow-unevaluated-bias"
```

Then run full project verification:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/check.ps1
```
