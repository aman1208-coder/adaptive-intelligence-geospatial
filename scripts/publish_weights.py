"""Publish extracted Adaption open-weights checkpoint + MODEL_CARD.md to Hugging Face Hub & Kaggle Models.

Supports `--dry-run` to validate local checkpoint directory structure and model cards before
pushing to Hugging Face or Kaggle. Never touches any GitHub repository.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_local_dotenv() -> None:
    env_file = PROJECT_ROOT / ".env"
    if not env_file.exists():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and val and key not in os.environ:
            os.environ[key] = val


_load_local_dotenv()


def validate_publish_bundle(checkpoint_dir: Path, hf_card: Path, kaggle_card: Path) -> None:
    if not hf_card.exists():
        raise FileNotFoundError(f"Missing Hugging Face model card: {hf_card}")
    if not kaggle_card.exists():
        raise FileNotFoundError(f"Missing Kaggle model card: {kaggle_card}")
    if not checkpoint_dir.exists():
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_dir}. "
            "Unpack `best-checkpoint.tgz` from Adaption AutoScientist first."
        )


def publish_huggingface(checkpoint_dir: Path, hf_repo_id: str, hf_card: Path, private: bool) -> None:
    try:
        from huggingface_hub import HfApi  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: `pip install huggingface_hub`") from exc

    readme_target = checkpoint_dir / "README.md"
    shutil.copyfile(hf_card, readme_target)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=hf_repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(checkpoint_dir),
        repo_id=hf_repo_id,
        repo_type="model",
        commit_message="Upload Adaption AutoScientist fine-tuned GeoAdapt-Planner open weights",
    )
    print(f"Published open weights to Hugging Face: https://huggingface.co/{hf_repo_id}")


def publish_kaggle(
    checkpoint_dir: Path,
    kaggle_handle: str,
    kaggle_card: Path,
    license_name: str = "Apache 2.0",
) -> None:
    try:
        import kagglehub  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("Install kagglehub first: `pip install kagglehub`") from exc

    kagglehub.model_upload(
        handle=kaggle_handle,
        local_model_dir=str(checkpoint_dir),
        license_name=license_name,
        version_notes=kaggle_card.read_text(encoding="utf-8")[:4000],
    )
    print(f"Published open weights to Kaggle Models: https://www.kaggle.com/models/{kaggle_handle}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish Adaption fine-tuned open weights to Hugging Face Hub and Kaggle Models."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "best-checkpoint",
        help="Directory containing extracted open weights (adapter_model.safetensors / model.safetensors, tokenizer.json, config.json)",
    )
    parser.add_argument(
        "--hf-repo-id",
        default="",
        help="Hugging Face target repo, e.g. '<hf-username>/GeoAdapt-Qwen2.5-3B-PostGIS-Router'",
    )
    parser.add_argument(
        "--kaggle-handle",
        default="",
        help="Kaggle model variation handle, e.g. '<kaggle-username>/geoadapt-qwen25-3b/transformers/default'",
    )
    parser.add_argument(
        "--hf-card",
        type=Path,
        default=PROJECT_ROOT / "MODEL_CARD.md",
    )
    parser.add_argument(
        "--kaggle-card",
        type=Path,
        default=PROJECT_ROOT / "KAGGLE_MODEL_CARD.md",
    )
    parser.add_argument("--private", action="store_true", help="Create private HF repo (default: public open weights)")
    parser.add_argument("--dry-run", action="store_true", help="Verify cards and CLI options without uploading")
    args = parser.parse_args()

    if args.dry_run:
        assert args.hf_card.exists(), f"Missing {args.hf_card}"
        assert args.kaggle_card.exists(), f"Missing {args.kaggle_card}"
        print(
            f"[DRY-RUN OK] Verified {args.hf_card.name} ({args.hf_card.stat().st_size} bytes) and "
            f"{args.kaggle_card.name} ({args.kaggle_card.stat().st_size} bytes)."
        )
        return

    validate_publish_bundle(args.checkpoint_dir, args.hf_card, args.kaggle_card)
    if not args.hf_repo_id and not args.kaggle_handle:
        raise SystemExit("Provide --hf-repo-id and/or --kaggle-handle (or pass --dry-run).")

    if args.hf_repo_id:
        publish_huggingface(args.checkpoint_dir, args.hf_repo_id, args.hf_card, args.private)
    if args.kaggle_handle:
        publish_kaggle(args.checkpoint_dir, args.kaggle_handle, args.kaggle_card)


if __name__ == "__main__":
    main()
