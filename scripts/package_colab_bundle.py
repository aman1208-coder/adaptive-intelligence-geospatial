"""Create a clean ZIP bundle of `adaptive-intelligence-geospatial/` for Google Colab T4 / Kaggle GPU.

Excludes `__pycache__`, `.pytest_cache`, `.env` secrets, and redundant raw `.tgz` archives while
including `geo_adaption/`, `scripts/`, `data/eval.jsonl`, `MODEL_CARD.md`, `KAGGLE_MODEL_CARD.md`,
and `artifacts/best-checkpoint/` (if present).
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv", ".git"}
EXCLUDE_FILES = {".env", "best-checkpoint.tgz", "colab_eval_bundle.zip"}


def build_colab_bundle(output_zip: Path, *, require_checkpoint: bool = False) -> dict[str, object]:
    ckpt_dir = PROJECT_ROOT / "artifacts" / "best-checkpoint"
    has_checkpoint = ckpt_dir.exists() and any(ckpt_dir.iterdir())
    if require_checkpoint and not has_checkpoint:
        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found in {ckpt_dir}. Complete Adaption training first."
        )

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    added_files = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PROJECT_ROOT.rglob("*")):
            rel = path.relative_to(PROJECT_ROOT)
            if any(part in EXCLUDE_DIRS for part in rel.parts):
                continue
            if path.is_dir():
                continue
            if path.name in EXCLUDE_FILES or path.resolve() == output_zip.resolve():
                continue
            # Keep Colab upload small: skip 1079-row train splits when bundling strictly for eval, keep eval.jsonl
            if rel.parts[0] == "data" and path.name in ("train.jsonl", "adaption_adaptive_data_train.jsonl"):
                continue
            arcname = f"adaptive-intelligence-geospatial/{rel.as_posix()}"
            zf.write(path, arcname=arcname)
            added_files += 1

    return {
        "bundle_path": str(output_zip),
        "size_bytes": output_zip.stat().st_size,
        "files_included": added_files,
        "includes_best_checkpoint": has_checkpoint,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Colab T4 GPU evaluation ZIP bundle.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "colab_eval_bundle.zip",
    )
    parser.add_argument(
        "--require-checkpoint",
        action="store_true",
        help="Fail if artifacts/best-checkpoint/ is not populated yet",
    )
    args = parser.parse_args()
    info = build_colab_bundle(args.output, require_checkpoint=args.require_checkpoint)
    print(info)


if __name__ == "__main__":
    main()
