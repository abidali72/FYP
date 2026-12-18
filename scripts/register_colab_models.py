"""Register Colab-trained NLP and Vision checkpoints into model_artifacts/registry.yaml."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def register_colab_models(
    *,
    registry_path: Path,
    nlp_credibility: Path | None = None,
    nlp_media_bias: Path | None = None,
    nlp_loaded_language: Path | None = None,
    vision_manipulation: Path | None = None,
    vision_deepfake: Path | None = None,
    auto_discover: bool = False,
    allow_unevaluated_bias: bool = False,
    commercial_vision: bool = True,
    commercial_nlp_credibility: bool = False,
    commercial_nlp_media_bias: bool = False,
) -> dict[str, tuple[str, str]]:
    """Validate, register, and SHA-256 verify trained Colab artifacts."""
    from ai.base.fetch import locate_weights_file, verify_present_models
    from ai.base.registry import (
        ModelRegistry,
        RegistryEntry,
        register_model,
        sha256_file,
    )
    from ai.nlp.models.loader import find_weights_file as find_nlp_weights
    from ai.nlp.training.register_model import (
        register_artifact as register_nlp_artifact,
    )
    from ai.vision.models.loader import find_vision_weights_file
    from ai.vision.training.register_model import register_vision_artifact

    resolved_registry = Path(registry_path).resolve()
    artifacts_root = resolved_registry.parent

    if auto_discover:
        if nlp_credibility is None:
            for name in (
                "deberta-v3-base-credibility-commercial-v4",
                "deberta-v3-base-credibility-v4",
            ):
                cand = artifacts_root / "nlp" / name
                if find_nlp_weights(cand) is not None and (cand / "eval_test.json").is_file():
                    nlp_credibility = cand
                    break

        if nlp_media_bias is None:
            for name in (
                "distilroberta-media-bias-commercial-v1",
                "bert-base-cased-media-bias-3way",
                "political-bias-bert",
            ):
                cand = artifacts_root / "nlp" / name
                has_eval = (cand / "eval_test.json").is_file() or (
                    allow_unevaluated_bias and name == "political-bias-bert"
                )
                if find_nlp_weights(cand) is not None and has_eval:
                    nlp_media_bias = cand
                    break

        cand_loaded = artifacts_root / "nlp" / "deberta-v3-small-babe-loaded-language"
        if (
            nlp_loaded_language is None
            and find_nlp_weights(cand_loaded) is not None
            and (cand_loaded / "eval_test.json").is_file()
        ):
            nlp_loaded_language = cand_loaded

        if vision_manipulation is None:
            for name in (
                "convnext-tiny-manipulation-v3-gpu",
                "efficientnet-b0-manipulation-v2-gpu",
            ):
                cand_manip = artifacts_root / "vision" / name
                if (
                    find_vision_weights_file(cand_manip) is not None
                    and (cand_manip / "eval_test.json").is_file()
                ):
                    vision_manipulation = cand_manip
                    break

        if vision_deepfake is None:
            for name in (
                "convnext-tiny-deepfake-v3-gpu",
                "efficientnet-b0-deepfake-v2-gpu",
            ):
                cand_df = artifacts_root / "vision" / name
                if (
                    find_vision_weights_file(cand_df) is not None
                    and (cand_df / "eval_test.json").is_file()
                ):
                    vision_deepfake = cand_df
                    break

    registered: dict[str, tuple[str, str]] = {}

    def _check_weights(model_dir: Path, runtime: str = "pytorch") -> Path:
        weights = locate_weights_file(model_dir, runtime=runtime)
        if weights is None:
            raise FileNotFoundError(f"No model weights found in '{model_dir}'.")
        return weights

    def _verify_commercial_audit(target_dir: Path, flag_name: str) -> None:
        audit_path = Path(target_dir) / "dataset_audit.json"
        if not audit_path.is_file():
            raise ValueError(
                f"Cannot mark '{target_dir}' commercially approved without "
                f"'{audit_path.name}' verifying dataset commercial licenses."
            )
        try:
            audit_payload = json.loads(audit_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to read '{audit_path}': {exc}") from exc
        if (
            not isinstance(audit_payload, dict)
            or audit_payload.get("commercial_license_verified") is not True
        ):
            raise ValueError(
                f"Refusing {flag_name}: '{audit_path}' must record "
                "commercial_license_verified: true."
            )

    if commercial_nlp_credibility and nlp_credibility is not None:
        _verify_commercial_audit(nlp_credibility, "--commercial-nlp-credibility")
    if commercial_nlp_media_bias and nlp_media_bias is not None:
        _verify_commercial_audit(nlp_media_bias, "--commercial-nlp-media-bias")

    for role, target in (
        ("nlp_credibility", nlp_credibility),
        ("nlp_loaded_language", nlp_loaded_language),
    ):
        if target is None:
            continue
        _check_weights(target)
        entry = register_nlp_artifact(
            role=role,
            model_dir=target,
            registry_path=resolved_registry,
            allow_unevaluated=False,
            commercial_use_approved=(
                commercial_nlp_credibility if role == "nlp_credibility" else False
            ),
        )
        registered[role] = (entry.model_id, entry.weights_sha256 or "")

    if nlp_media_bias is not None:
        _check_weights(nlp_media_bias)
        entry = register_nlp_artifact(
            role="nlp_media_bias",
            model_dir=nlp_media_bias,
            registry_path=resolved_registry,
            allow_unevaluated=allow_unevaluated_bias,
            commercial_use_approved=commercial_nlp_media_bias,
        )
        registered["nlp_media_bias"] = (entry.model_id, entry.weights_sha256 or "")

    for role, target in (
        ("vision_manipulation", vision_manipulation),
        ("vision_deepfake", vision_deepfake),
    ):
        if target is None:
            continue
        _check_weights(target)
        entry = register_vision_artifact(
            role=role,
            model_dir=target,
            registry_path=resolved_registry,
            allow_unevaluated=False,
            commercial_use_approved=commercial_vision,
        )
        registered[role] = (entry.model_id, entry.weights_sha256 or "")

    if not registered:
        raise ValueError(
            "No eligible trained checkpoints found to register. Pass explicit paths or "
            "ensure auto-discovered folders contain weights and eval_test.json."
        )

    # Ensure commercial_use_approved=False on non-commercial NLP entries explicitly.
    registry = ModelRegistry.load(resolved_registry)
    for role in ("nlp_credibility", "nlp_media_bias", "nlp_loaded_language"):
        if role == "nlp_credibility" and commercial_nlp_credibility:
            continue
        if role == "nlp_media_bias" and commercial_nlp_media_bias:
            continue
        if role in registered:
            existing: RegistryEntry | None = registry.get(role)
            if existing is not None and existing.commercial_use_approved:
                updated = existing.model_copy(update={"commercial_use_approved": False})
                register_model(resolved_registry, role, updated)

    verified = verify_present_models(ModelRegistry.load(resolved_registry))
    for role, weights_path in verified.items():
        if role in registered:
            model_id, _ = registered[role]
            registered[role] = (model_id, sha256_file(weights_path))
    return registered


def main() -> None:
    """CLI entrypoint for registering Colab-trained artifacts in registry.yaml."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=REPO_ROOT / "model_artifacts" / "registry.yaml",
        help="Path to model_artifacts/registry.yaml.",
    )
    parser.add_argument("--nlp-credibility", type=Path, default=None)
    parser.add_argument("--nlp-media-bias", type=Path, default=None)
    parser.add_argument("--nlp-loaded-language", type=Path, default=None)
    parser.add_argument("--vision-manipulation", type=Path, default=None)
    parser.add_argument("--vision-deepfake", type=Path, default=None)
    parser.add_argument(
        "--auto-discover",
        action="store_true",
        help="Auto-discover standard Colab output folders under model_artifacts/.",
    )
    parser.add_argument(
        "--allow-unevaluated-bias",
        action="store_true",
        help="Allow registering baseline political-bias-bert without eval_test.json.",
    )
    parser.add_argument(
        "--commercial-vision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mark Vision entries as commercial_use_approved (default True).",
    )
    parser.add_argument(
        "--commercial-nlp-credibility",
        action="store_true",
        help=(
            "Mark nlp_credibility as commercial_use_approved after explicit rights review "
            "(docs/RIGHTS_REVIEW.md) and verified dataset_audit.json."
        ),
    )
    parser.add_argument(
        "--commercial-nlp-media-bias",
        action="store_true",
        help=(
            "Mark nlp_media_bias as commercial_use_approved after explicit rights review "
            "(docs/RIGHTS_REVIEW.md) and verified dataset_audit.json."
        ),
    )
    args = parser.parse_args()

    outcomes = register_colab_models(
        registry_path=args.registry,
        nlp_credibility=args.nlp_credibility,
        nlp_media_bias=args.nlp_media_bias,
        nlp_loaded_language=args.nlp_loaded_language,
        vision_manipulation=args.vision_manipulation,
        vision_deepfake=args.vision_deepfake,
        auto_discover=args.auto_discover,
        allow_unevaluated_bias=args.allow_unevaluated_bias,
        commercial_vision=args.commercial_vision,
        commercial_nlp_credibility=args.commercial_nlp_credibility,
        commercial_nlp_media_bias=args.commercial_nlp_media_bias,
    )
    print("\nRegistered & SHA-256 verified models:")
    for role, (model_id, digest) in outcomes.items():
        print(f"  - {role}: {model_id} (sha256={digest[:16]}...)")


if __name__ == "__main__":
    main()
