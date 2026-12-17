"""Explicit CLI for registering an evaluated NLP model directory in registry.yaml."""

import argparse
import os
from pathlib import Path

from ai.base.registry import RegistryEntry, register_model, sha256_file
from ai.nlp.config import REPO_ROOT
from ai.nlp.models.loader import find_weights_file
from ai.nlp.models.model_card import NLPModelCard
from shared.contracts.enums import ModelRuntime


def register_artifact(
    *,
    role: str,
    model_dir: Path,
    registry_path: Path,
    allow_unevaluated: bool = False,
    commercial_use_approved: bool = False,
) -> RegistryEntry:
    """Validate an NLP artifact directory and register it under `role` in registry.yaml."""
    resolved_dir = Path(model_dir).resolve()
    resolved_registry = Path(registry_path).resolve()

    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"Model directory '{resolved_dir}' does not exist.")

    eval_test_path = resolved_dir / "eval_test.json"
    if not allow_unevaluated and not eval_test_path.is_file():
        raise RuntimeError(
            f"Refusing to register '{resolved_dir}' without eval_test.json. "
            "Run evaluation first or pass --allow-unevaluated."
        )

    card = NLPModelCard.load(resolved_dir)
    weights_file = find_weights_file(resolved_dir)
    weights_sha = sha256_file(weights_file) if weights_file is not None else None

    try:
        rel_path = Path(os.path.relpath(resolved_dir, resolved_registry.parent)).as_posix()
    except ValueError:
        rel_path = resolved_dir.as_posix()

    entry = RegistryEntry(
        model_id=card.model_id,
        version=card.version,
        task=card.task,
        runtime=ModelRuntime.PYTORCH,
        path=rel_path,
        weights_sha256=weights_sha,
        base_model=card.base_model,
        is_baseline=card.is_baseline,
        calibrated=card.calibrated,
        license=card.license,
        commercial_use_approved=commercial_use_approved,
    )
    register_model(resolved_registry, role, entry)
    return entry


def main() -> None:
    """CLI entrypoint for registering an evaluated NLP model in registry.yaml."""
    parser = argparse.ArgumentParser(description="Register a local NLP model in registry.yaml.")
    parser.add_argument(
        "--role",
        required=True,
        help="Logical registry role (e.g. nlp_credibility, nlp_media_bias, nlp_loaded_language).",
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="Model directory.")
    parser.add_argument(
        "--registry",
        type=Path,
        default=REPO_ROOT / "model_artifacts" / "registry.yaml",
        help="Path to registry.yaml.",
    )
    parser.add_argument(
        "--allow-unevaluated",
        action="store_true",
        help="Permit registering a model before eval_test.json exists.",
    )
    parser.add_argument(
        "--commercial-use-approved",
        action="store_true",
        help="Mark registered entry as approved for commercial release after rights review.",
    )
    args = parser.parse_args()

    entry = register_artifact(
        role=args.role,
        model_dir=args.model_dir,
        registry_path=args.registry,
        allow_unevaluated=args.allow_unevaluated,
        commercial_use_approved=args.commercial_use_approved,
    )
    print(f"Registered role '{args.role}' -> {entry.model_id} ({entry.path})")


if __name__ == "__main__":
    main()
