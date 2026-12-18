"""Publish approved local model artifacts to Hugging Face Hub for cold-boot deploy."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ROLES_TO_HOST: tuple[str, ...] = (
    "nlp_credibility",
    "vision_deepfake",
    "vision_manipulation",
)

ROLE_REPO_SUFFIXES: dict[str, str] = {
    "nlp_credibility": "sentilliq-nlp-credibility",
    "vision_deepfake": "sentilliq-vision-deepfake",
    "vision_manipulation": "sentilliq-vision-manipulation",
    "vision_face_detector": "sentilliq-vision-face-detector",
    "nlp_media_bias": "sentilliq-nlp-media-bias",
}

ALLOW_UPLOAD_PATTERNS: list[str] = [
    "config.json",
    "model.safetensors",
    "pytorch_model.bin",
    "model.pt",
    "*.onnx",
    "*.data",
    "tokenizer*",
    "vocab.txt",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "sentencepiece.bpe.model",
    "spm.model",
    "source.spm",
    "target.spm",
    "preprocessor_config.json",
    "model_card.json",
    "face_detector_meta.json",
    "calibration.json",
    "eval_*.json",
    "eval_*.md",
    "probe_report.json",
    "probe_report.md",
    "dataset_audit.json",
    "promotion_check.json",
    "promotion_check.md",
    "training_log.json",
    "LICENSE*",
    "README.md",
]


def main(argv: list[str] | None = None) -> int:
    """Upload verified artifact folders to Hugging Face Hub and verify release preflight."""
    parser = argparse.ArgumentParser(
        description="Upload registered local release artifacts to Hugging Face Hub.",
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=REPO_ROOT / "model_artifacts" / "registry.yaml",
    )
    parser.add_argument(
        "--namespace",
        type=str,
        default=os.getenv("HF_NAMESPACE", "").strip(),
        help="Hugging Face username or org (auto-detected from HF_TOKEN when omitted).",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=(os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip(),
        help="Hugging Face write token (defaults to HF_TOKEN or cached login).",
    )
    parser.add_argument(
        "--roles",
        nargs="+",
        default=list(DEFAULT_ROLES_TO_HOST),
        help="Registry roles to publish.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create public model repos instead of private repos.",
    )
    parser.add_argument(
        "--allow-unapproved",
        action="store_true",
        help="Allow uploading roles whose commercial_use_approved is False.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned uploads and env variables without network writes.",
    )
    args = parser.parse_args(argv)

    from ai.base.fetch import build_release_preflight
    from ai.base.registry import REQUIRED_RELEASE_ROLES, ModelRegistry

    registry = ModelRegistry.load(args.registry)
    selected_roles = [str(r).strip() for r in args.roles if str(r).strip()]

    for role in selected_roles:
        entry = registry.get(role)
        if entry is None:
            print(
                f"ERROR: Role '{role}' is not registered in {args.registry}.",
                file=sys.stderr,
            )
            return 2
        if (
            role in REQUIRED_RELEASE_ROLES
            and not entry.approved_for_release
            and not args.allow_unapproved
        ):
            print(
                f"ERROR: Refusing to publish unapproved required role '{role}' ({entry.model_id}). "
                "Approve/replace the model first or pass --allow-unapproved.",
                file=sys.stderr,
            )
            return 2

    from huggingface_hub import HfApi, get_token

    token = args.hf_token or get_token() or None
    if not args.dry_run and not token:
        print(
            "ERROR: No Hugging Face token found. Set HF_TOKEN (or run `hf auth login`) with "
            "write permissions, then re-run scripts/publish_models_hf.py.",
            file=sys.stderr,
        )
        return 1

    api = HfApi(token=token)
    namespace = args.namespace
    if not namespace:
        if token:
            namespace = str(api.whoami().get("name") or "").strip()
        if not namespace:
            if args.dry_run:
                namespace = "<your-hf-username>"
            else:
                print(
                    "ERROR: Could not resolve Hugging Face username; pass --namespace.",
                    file=sys.stderr,
                )
                return 1

    env_lines: list[str] = []
    for role in selected_roles:
        entry = registry.get(role)
        assert entry is not None
        model_dir = registry.resolve_path(entry)
        suffix = ROLE_REPO_SUFFIXES.get(role, f"sentilliq-{role.replace('_', '-')}")
        repo_id = f"{namespace}/{suffix}"
        env_var = f"{role.upper()}_HF_REPO"
        env_lines.append(f"{env_var}={repo_id}")

        if args.dry_run:
            print(
                f"[DRY RUN] Would upload {model_dir} -> hf://{repo_id} "
                f"({entry.model_id} v{entry.version})"
            )
            continue

        print(f"Uploading {role} ({entry.model_id}) from {model_dir} -> {repo_id}...")
        api.create_repo(
            repo_id=repo_id,
            repo_type="model",
            private=not args.public,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(model_dir),
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=ALLOW_UPLOAD_PATTERNS,
            commit_message=f"Publish {entry.model_id} v{entry.version} for sentilliQ release",
        )
        os.environ[env_var] = repo_id

    print("\n# Add these environment variables for cold-boot deployment (.env / Render / Compose):")
    for line in env_lines:
        print(line)
    if not args.public:
        print("HF_TOKEN=<your-hf-read-token>")

    if not args.dry_run:
        report = build_release_preflight(args.registry)
        print(
            f"\nPreflight with configured env: release_ready={report['release_ready']} "
            f"cold_boot_ready={report['cold_boot_ready']}"
        )
        if not (report["release_ready"] and report["cold_boot_ready"]):
            print(
                f"Remaining blockers: {report['required_blockers']} | "
                f"{report['cold_boot_blockers']}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
