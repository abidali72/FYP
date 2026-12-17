"""Download and register the local MarianMT Urdu-to-English translator model."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.base.fetch import locate_weights_file  # noqa: E402
from ai.base.registry import RegistryEntry, register_model, sha256_file  # noqa: E402

DEFAULT_MODEL_ID = "opus-mt-ur-en"
DEFAULT_BASE_MODEL = "Helsinki-NLP/opus-mt-ur-en"
DEFAULT_ROLE = "urdu_translator"
DEFAULT_TARGET_REL = "nlp/urdu-translator"

logger = logging.getLogger("scripts.download_urdu_translator")


def download_and_register_urdu_translator(
    *,
    registry_path: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    model_id: str = DEFAULT_MODEL_ID,
    role: str = DEFAULT_ROLE,
    target_rel: str = DEFAULT_TARGET_REL,
) -> Path:
    """Download MarianMT Urdu->English weights as safetensors and register SHA-256."""
    from transformers import MarianMTModel, MarianTokenizer

    resolved_registry = Path(registry_path).resolve()
    target_dir = (resolved_registry.parent / target_rel).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading MarianMT tokenizer & weights for %s into %s", base_model, target_dir)
    tokenizer = MarianTokenizer.from_pretrained(base_model)
    model = MarianMTModel.from_pretrained(base_model)
    model.eval()
    model = model.float()

    tokenizer.save_pretrained(str(target_dir))
    model.save_pretrained(str(target_dir), safe_serialization=True)

    weights_path = locate_weights_file(target_dir, runtime="pytorch")
    if weights_path is None:
        raise RuntimeError(f"Saved translator directory '{target_dir}' has no weights file.")

    digest = sha256_file(weights_path)
    entry = RegistryEntry(
        model_id=model_id,
        version="1.0.0",
        task="translation",
        runtime="pytorch",
        path=target_rel,
        weights_sha256=digest,
        base_model=base_model,
        is_baseline=False,
        calibrated=False,
        license=f"CC-BY-4.0 / Apache-2.0 ({base_model})",
    )
    register_model(resolved_registry, role, entry)
    logger.info("Registered role=%s model_id=%s sha256=%s", role, model_id, digest)
    return weights_path


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=REPO_ROOT / "model_artifacts" / "registry.yaml",
        help="Path to model_artifacts/registry.yaml.",
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--role", default=DEFAULT_ROLE)
    parser.add_argument("--target-rel", default=DEFAULT_TARGET_REL)
    args = parser.parse_args(argv)
    download_and_register_urdu_translator(
        registry_path=args.registry,
        base_model=args.base_model,
        model_id=args.model_id,
        role=args.role,
        target_rel=args.target_rel,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
