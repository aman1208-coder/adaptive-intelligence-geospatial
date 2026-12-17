"""End-to-end Adaption SDK runner (`Adaptive Data` -> `AutoScientist` -> Open Weights Download).

Includes `--dry-run` pre-flight validation to verify:
  1. JSONL structure, row count (>= 1,000 rows recommended), UTF-8 encoding, and non-empty
     `instruction` / `output` columns matching `column_mapping={"prompt": "instruction", "completion": "output"}`.
  2. Every `output` row parses cleanly against `GeoIntelligenceOutput` + PostGIS AST invariants.
  3. Parameter bounds (`max_iterations` in [1, 5], `target_win_rate` in (0.5, 1.0]).
  4. Optional live `ADAPTION_API_KEY` authentication & `client.autoscientist.list_models()` check
     without uploading files or spending training credits!

Does NOT touch any Git remote or `reference-geospatial-repo/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_local_dotenv() -> None:
    """Load key=value pairs from `adaptive-intelligence-geospatial/.env` if present."""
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

from geo_adaption.schemas import GeoIntelligenceOutput  # noqa: E402

COLUMN_MAPPING: dict[str, str] = {
    "prompt": "instruction",
    "completion": "output",
}


def preflight_validate_dataset(
    train_file: Path,
    *,
    max_iterations: int = 3,
    target_win_rate: float = 0.88,
) -> dict[str, Any]:
    """Validate local JSONL dataset schema, column mapping, and AutoScientist bounds before spending credits."""
    if not train_file.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {train_file}. Run `python scripts/prepare_dataset.py` first."
        )
    if not (1 <= max_iterations <= 5):
        raise ValueError(f"AutoScientist max_iterations must be in [1, 5], got {max_iterations}.")
    if not (0.5 < target_win_rate <= 1.0):
        raise ValueError(
            f"AutoScientist target_win_rate must be in (0.5, 1.0], got {target_win_rate}."
        )

    prompt_col = COLUMN_MAPPING["prompt"]
    completion_col = COLUMN_MAPPING["completion"]

    row_count = 0
    max_chars = 0
    scenarios: dict[str, int] = {}

    with train_file.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise ValueError(f"Blank line found in {train_file.name} at line {line_no}.")
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc

            if not isinstance(record, dict):
                raise ValueError(f"Line {line_no} is not a JSON object.")

            prompt_val = record.get(prompt_col)
            comp_val = record.get(completion_col)
            if not isinstance(prompt_val, str) or len(prompt_val.strip()) < 20:
                raise ValueError(
                    f"Line {line_no} missing or too-short mapped prompt column '{prompt_col}'."
                )
            if not isinstance(comp_val, str) or not comp_val.strip():
                raise ValueError(
                    f"Line {line_no} missing or empty mapped completion column '{completion_col}'."
                )

            # Verify every target completion satisfies our Pydantic v2 & PostGIS AST contract
            try:
                comp_obj = json.loads(comp_val)
                GeoIntelligenceOutput.model_validate(comp_obj)
            except Exception as exc:
                raise ValueError(
                    f"Line {line_no} completion failed GeoIntelligenceOutput validation: {exc}"
                ) from exc

            row_count += 1
            max_chars = max(max_chars, len(prompt_val) + len(comp_val))
            sc = str(record.get("scenario", "unspecified"))
            scenarios[sc] = scenarios.get(sc, 0) + 1

    if row_count == 0:
        raise ValueError(f"Dataset {train_file} is empty.")

    return {
        "file": str(train_file),
        "rows_validated": row_count,
        "meets_1000_row_sft_recommendation": row_count >= 1000,
        "column_mapping": COLUMN_MAPPING,
        "max_row_chars": max_chars,
        "max_iterations": max_iterations,
        "target_win_rate": target_win_rate,
        "scenario_counts": scenarios,
    }


def preflight_check_adaption_sdk(base_model: str = "") -> dict[str, Any]:
    """Non-billable check of `adaption` package installation, `ADAPTION_API_KEY`, and available base models."""
    api_key = os.environ.get("ADAPTION_API_KEY", "").strip()
    info: dict[str, Any] = {
        "api_key_present": bool(api_key) and api_key != "your_adaption_api_key_here",
        "sdk_installed": False,
        "available_models_checked": False,
        "available_models_sample": [],
        "requested_base_model": base_model or "(auto-select by AutoScientist)",
    }

    try:
        from adaption import Adaption  # type: ignore[import-not-found]

        info["sdk_installed"] = True
    except ImportError:
        info["note"] = "Install SDK via `pip install adaption` before live training."
        return info

    if not info["api_key_present"]:
        info["note"] = "Set ADAPTION_API_KEY environment variable to verify live account & model catalog."
        return info

    client = Adaption(api_key=api_key, max_retries=5)
    list_fn = getattr(client.autoscientist, "list_models", None)
    if callable(list_fn):
        models_resp = list_fn()
        raw_items = getattr(models_resp, "models", None) or getattr(models_resp, "data", models_resp)
        model_ids: list[str] = []
        if isinstance(raw_items, (list, tuple)):
            for item in raw_items:
                mid = getattr(item, "id", None) or (item.get("id") if isinstance(item, dict) else str(item))
                if mid:
                    model_ids.append(str(mid))
        info["available_models_checked"] = True
        info["available_models_sample"] = model_ids[:15]
        if base_model and model_ids and base_model not in model_ids:
            info["warning"] = (
                f"Requested --base-model '{base_model}' was not exact-matched in list_models(). "
                "train_on_adaption.py will automatically match the closest Qwen/3B catalog ID or let AutoScientist auto-select."
            )
    return info


def run_adaption_pipeline(args: argparse.Namespace) -> None:
    report = preflight_validate_dataset(
        args.train_file,
        max_iterations=args.max_iterations,
        target_win_rate=args.target_win_rate,
    )
    print(
        f"[Pre-flight OK] Validated {report['rows_validated']} rows in {args.train_file.name} "
        f"(column_mapping={COLUMN_MAPPING})"
    )

    if args.dry_run:
        sdk_report = preflight_check_adaption_sdk(args.base_model)
        print(json.dumps({"dataset_preflight": report, "adaption_sdk_preflight": sdk_report}, indent=2))
        print("\n[DRY-RUN COMPLETE] Zero credits spent. Remove `--dry-run` to start training on Adaption.")
        return

    try:
        from adaption import Adaption  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "Adaption Python SDK is not installed. Run: `pip install adaption` first."
        ) from exc

    api_key = os.environ.get("ADAPTION_API_KEY", "").strip()
    if not api_key or api_key == "your_adaption_api_key_here":
        raise SystemExit("Set a valid ADAPTION_API_KEY in your environment before launching training.")

    client = Adaption(api_key=api_key, max_retries=5)

    # Resolve base_model against list_models() (`models_resp.models`) so an incompatible model slug never aborts mid-run
    selected_model = args.base_model.strip()
    list_fn = getattr(client.autoscientist, "list_models", None)
    if selected_model and callable(list_fn):
        try:
            models_resp = list_fn()
            raw_items = getattr(models_resp, "models", None) or getattr(models_resp, "data", models_resp)
            valid_ids = [
                str(getattr(m, "id", None) or (m.get("id") if isinstance(m, dict) else m))
                for m in (raw_items if isinstance(raw_items, (list, tuple)) else [])
            ]
            if valid_ids and selected_model not in valid_ids:
                low_req = selected_model.lower()
                exact_ci = [m for m in valid_ids if m.lower() == low_req]
                qwen_small = [
                    m
                    for m in valid_ids
                    if "qwen" in m.lower()
                    and any(sz in m.lower() for sz in ("3b", "3.5-4b", "3.5-2b", "4b"))
                    and "base" not in m.lower()
                ]
                qwen_any_4b = [m for m in valid_ids if "qwen" in m.lower() and ("4b" in m.lower() or "2b" in m.lower())]
                fallback = (exact_ci or qwen_small or qwen_any_4b or [""])[0]
                print(
                    f"      [Notice] '{selected_model}' not exact-matched in catalog {valid_ids[:8]}... "
                    + (f"Mapped to '{fallback}'." if fallback else "Letting AutoScientist auto-select optimal model.")
                )
                selected_model = fallback
        except Exception as exc:
            print(f"      [Notice] Could not pre-query list_models ({exc}); proceeding with '{selected_model}'.")

    if args.dataset_id:
        dataset_id = args.dataset_id.strip()
        print(f"[1/4] Reusing existing uploaded dataset_id={dataset_id}...")
    else:
        print(f"[1/4] Uploading {args.train_file.name} to Adaption...")
        if args.skip_adapt:
            uploaded = client.datasets.upload_file(
                str(args.train_file),
                name=args.dataset_name,
                processing_mode="raw",
                column_mapping=COLUMN_MAPPING,
            )
        else:
            uploaded = client.datasets.upload_file(
                str(args.train_file),
                name=args.dataset_name,
                processing_mode="adapt",
            )
        dataset_id = getattr(uploaded, "dataset_id", None) or getattr(uploaded, "id")
        print(f"      Uploaded dataset_id={dataset_id}")

    if args.skip_adapt:
        print("[2/4] Waiting for raw SFT dataset materialization (--skip-adapt)...")
        wait_fn = getattr(client.datasets, "wait_for_completion", None)
        if callable(wait_fn):
            raw_status = wait_fn(dataset_id, timeout=args.adapt_timeout_seconds)
            if getattr(raw_status, "status", "") == "failed":
                raise SystemExit(f"Raw dataset materialization failed: {getattr(raw_status, 'error_data', '')}")
        adapted_dataset_id = dataset_id
    else:
        print("[2/4] Running Adaptive Data schema mapping & data shaping...")
        cur_status = getattr(client.datasets.get_status(dataset_id), "status", "")
        if cur_status in ("completed", "ready", "succeeded"):
            print(f"      Dataset {dataset_id} already adapted (status={cur_status}); skipping duplicate adapt call.")
            adapted_dataset_id = dataset_id
        else:
            adapt_job = client.datasets.adapt(
                dataset_id,
                column_mapping=COLUMN_MAPPING,
            )
            adapt_target_id = getattr(adapt_job, "dataset_id", None) or dataset_id
            print(
                f"      Adaptive Data run_id={getattr(adapt_job, 'run_id', 'n/a')} | "
                f"dataset_id={adapt_target_id} | est_min={getattr(adapt_job, 'estimated_minutes', 'n/a')}"
            )
            print("      Waiting for Adaptive Data processing to complete...")
            adapt_status = client.datasets.wait_for_completion(
                adapt_target_id,
                timeout=args.adapt_timeout_seconds,
            )
            if getattr(adapt_status, "status", "") == "failed":
                err_data = getattr(adapt_status, "error_data", "unknown error")
                raise SystemExit(f"Adaptive Data run failed: {err_data}")
            adapted_dataset_id = adapt_target_id
            print(
                f"      Adaptive Data ready: dataset_id={adapted_dataset_id} "
                f"(rows={getattr(adapt_status, 'row_count', 'ready')})"
            )

    print("[3/4] Launching AutoScientist closed-loop optimization...")
    create_kwargs: dict[str, Any] = {
        "dataset_id": adapted_dataset_id,
        "training_method": "instruction",
        "max_iterations": args.max_iterations,
        "target_win_rate": args.target_win_rate,
    }
    if args.augmentation_domain_rows > 0:
        create_kwargs["augmentation_domain_rows"] = args.augmentation_domain_rows
    # Only pass source column_mapping when training directly on an unadapted raw dataset
    if args.skip_adapt:
        create_kwargs["column_mapping"] = COLUMN_MAPPING
    if selected_model:
        create_kwargs["model"] = selected_model

    run = client.autoscientist.create(**create_kwargs)
    run_id = getattr(run, "id")
    resolved_model = getattr(run, "model", selected_model or "auto-selected")
    print(f"      AutoScientist run started: run_id={run_id} (model={resolved_model})")

    # Persist run metadata locally so dataset_id and run_id are permanently recorded for HackCulture
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    meta_path = args.checkpoint_dir / "adaption_run_metadata.json"
    meta_payload = {
        "uploaded_dataset_id": dataset_id,
        "adapted_dataset_id": adapted_dataset_id,
        "autoscientist_run_id": run_id,
        "resolved_base_model": resolved_model,
        "max_iterations": args.max_iterations,
        "target_win_rate": args.target_win_rate,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    print(f"      Saved run provenance -> {meta_path}")

    if not args.wait:
        print(
            f"\nRun submitted asynchronously. Re-run with `--download-only --run-id {run_id}` "
            "once status reaches 'succeeded'."
        )
        return

    _poll_and_download(
        client,
        run_id=run_id,
        output_dir=args.checkpoint_dir,
        poll_sec=args.poll_seconds,
    )


def _poll_and_download(client: object, *, run_id: str, output_dir: Path, poll_sec: int) -> None:
    autosci = getattr(client, "autoscientist")
    while True:
        status_obj = autosci.get(run_id)
        state = getattr(status_obj, "status", "unknown")
        iters = getattr(status_obj, "iterations_completed", None)
        win_rate = getattr(status_obj, "best_win_rate", None)
        extra = f" | iter={iters} | best_win_rate={win_rate}" if iters is not None else ""
        print(f"      [AutoScientist {run_id}] status={state}{extra}")
        if state == "succeeded":
            break
        if state in ("failed", "cancelled"):
            err = getattr(status_obj, "error", "unknown error")
            raise SystemExit(f"AutoScientist run {run_id} {state}: {err}")
        time.sleep(poll_sec)

    if not getattr(status_obj, "download_available", True):
        raise SystemExit(f"Run {run_id} succeeded, but download_available is False.")

    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "best-checkpoint.tgz"
    print(f"[4/4] Streaming open-weights checkpoint archive to {archive_path}...")
    with autosci.with_streaming_response.download(run_id) as response:
        if hasattr(response, "stream_to_file"):
            response.stream_to_file(str(archive_path))
        else:
            archive_path.write_bytes(response.read())

    extract_dir = output_dir / "best-checkpoint"
    extract_dir.mkdir(parents=True, exist_ok=True)
    # Adaption may serve gzip or Zstandard (magic b"\x28\xb5\x2f\xfd") archives
    magic = archive_path.read_bytes()[:4]
    mode = "r:zst" if magic == b"\x28\xb5\x2f\xfd" else "r:*"
    with tarfile.open(archive_path, mode) as tar:
        tar.extractall(path=extract_dir, filter="data")
    print(f"      Extracted open weights to: {extract_dir}")

    meta_path = output_dir / "adaption_run_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {"autoscientist_run_id": run_id}
    meta["status"] = "succeeded"
    meta["best_win_rate"] = getattr(status_obj, "best_win_rate", None)
    meta["iterations_completed"] = getattr(status_obj, "iterations_completed", None)
    meta["extracted_checkpoint_dir"] = str(extract_dir)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train & download GeoAdapt-Planner open weights on Adaption (Adaptive Data + AutoScientist)."
    )
    parser.add_argument(
        "--train-file",
        type=Path,
        default=PROJECT_ROOT / "data" / "adaption_adaptive_data_train.jsonl",
        help="Path to JSONL prepared by scripts/prepare_dataset.py",
    )
    parser.add_argument(
        "--dataset-id",
        default="",
        help="Optional existing uploaded dataset_id to resume without re-uploading",
    )
    parser.add_argument(
        "--dataset-name",
        default="geoadapt-postgis-smart-routing-v1",
        help="Dataset display name inside Adaption",
    )
    parser.add_argument(
        "--base-model",
        default="",
        help="Optional stock base model ID from client.autoscientist.list_models() (leave blank to let AutoScientist auto-select, or pass e.g. Qwen/Qwen2.5-3B-Instruct)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="AutoScientist iterations (1 to 5, default: 3)",
    )
    parser.add_argument(
        "--target-win-rate",
        type=float,
        default=0.88,
        help="Early-stop win rate target in (0.5, 1.0] (default: 0.88)",
    )
    parser.add_argument(
        "--augmentation-domain-rows",
        type=int,
        default=250,
        help="Domain-targeted synthetic rows added by AutoScientist so effective rows after Adaptive Data holdout stay >= 1000 (default: 250)",
    )
    parser.add_argument(
        "--skip-adapt",
        action="store_true",
        help="Skip Adaptive Data rewrite step and train AutoScientist directly on the uploaded JSONL",
    )
    parser.add_argument(
        "--adapt-timeout-seconds",
        type=int,
        default=3600,
        help="Timeout when waiting for Adaptive Data processing (default: 3600)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run non-billable pre-flight checks on JSONL schema, column mapping, and ADAPTION_API_KEY without uploading or spending credits",
    )
    parser.add_argument("--wait", action="store_true", help="Poll until training finishes and download weights")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--download-only", action="store_true", help="Download an already completed run")
    parser.add_argument("--run-id", default="", help="Existing AutoScientist run_id for --download-only")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts",
        help="Directory to save and unpack best-checkpoint.tgz",
    )
    args = parser.parse_args()

    if args.download_only:
        if not args.run_id:
            raise SystemExit("--download-only requires --run-id <autoscientist_run_id>")
        from adaption import Adaption  # type: ignore[import-not-found]

        client = Adaption(api_key=os.environ["ADAPTION_API_KEY"])
        _poll_and_download(
            client,
            run_id=args.run_id,
            output_dir=args.checkpoint_dir,
            poll_sec=args.poll_seconds,
        )
        return

    run_adaption_pipeline(args)


if __name__ == "__main__":
    main()
