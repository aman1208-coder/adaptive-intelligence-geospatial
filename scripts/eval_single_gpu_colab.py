"""Single-GPU Sequential Benchmark for Google Colab (Free T4 15GB) / Kaggle GPU / Local CUDA.

Why this exists:
Running two concurrent `vLLM` servers locally on Windows can hit WSL/OS constraints or exceed
15–16 GB VRAM. This script runs the exact held-out benchmark (`data/eval.jsonl`) sequentially
on a **single GPU** using Hugging Face `transformers` (+ automatic `peft` LoRA adapter detection):

  Phase 1: Load stock Base Model (`Qwen/Qwen3.5-4B` in fp16/bf16, ~8.0 GB VRAM),
           evaluate all 121 held-out geospatial prompts, save `results/base_predictions.jsonl`,
           and free VRAM (`del model, tokenizer; gc.collect(); torch.cuda.empty_cache()`).
  Phase 2: Load Fine-Tuned Checkpoint (`artifacts/best-checkpoint` or Hugging Face repo ID;
           automatically detects either full merged `model.safetensors` OR `adapter_config.json`
           LoRA adapters), evaluate `data/eval.jsonl`, save `results/finetuned_predictions.jsonl`,
           and free VRAM.
  Phase 3: Score both prediction logs using the exact `score_single_prediction()` &
           `render_markdown_comparison()` logic from `eval_benchmark.py`, writing the real GPU
           `results/benchmark_comparison.md` and `results/benchmark_report.json` (`is_simulated=False`).

Colab / Kaggle 3-line usage:
    !pip install -q transformers accelerate peft safetensors pydantic
    # Upload or unzip adaptive-intelligence-geospatial/ + artifacts/best-checkpoint/
    !python scripts/eval_single_gpu_colab.py --finetuned-model artifacts/best-checkpoint
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval_benchmark import (  # noqa: E402
    AggregateMetrics,
    CaseScore,
    _family_name,
    _percentile,
    load_eval_cases,
    render_markdown_comparison,
    score_single_prediction,
)
from geo_adaption.backends import (  # noqa: E402
    SimulatedBaselineModelBackend,
    SimulatedFineTunedModelBackend,
)
from geo_adaption.schemas import GEOSPATIAL_SYSTEM_PROMPT  # noqa: E402


def _is_peft_lora_dir(model_path_or_id: str) -> tuple[bool, str | None]:
    """Check if `model_path_or_id` is a local directory containing `adapter_config.json`."""
    p = Path(model_path_or_id)
    adapter_cfg = p / "adapter_config.json"
    if p.is_dir() and adapter_cfg.exists():
        cfg_data = json.loads(adapter_cfg.read_text(encoding="utf-8"))
        base_name = cfg_data.get("base_model_name_or_path")
        return True, str(base_name) if base_name else None
    return False, None


def _encode_chat_inputs(
    tokenizer: Any,
    messages: list[dict[str, str]],
    device: Any,
) -> tuple[dict[str, Any], int]:
    """Tokenize chat messages across transformers>=5.x BatchEncoding and legacy tensor returns."""
    encoded: Any
    try:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
        )
    except TypeError:
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        except TypeError:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )

    if hasattr(encoded, "items") or isinstance(encoded, dict):
        model_inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in encoded.items()}
    else:
        model_inputs = {"input_ids": encoded.to(device)}
    prompt_len = int(model_inputs["input_ids"].shape[-1])
    return model_inputs, prompt_len


def _needs_image_text_to_text(model_id: str, adapter_dir: str | None = None) -> bool:
    """Detect multimodal/VLM-wrapped bases (e.g. Qwen3.5) whose layers live under `.language_model.`."""
    low_id = model_id.lower()
    if "qwen3.5" in low_id or "qwen3_5" in low_id:
        return True

    if adapter_dir:
        p = Path(adapter_dir)
        if p.is_dir():
            cfg_file = p / "config.json"
            if cfg_file.exists():
                try:
                    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                    archs = cfg.get("architectures") or []
                    if any(str(a).endswith("ForConditionalGeneration") for a in archs) or "vision_config" in cfg:
                        return True
                except Exception:
                    pass

            st_file = p / "adapter_model.safetensors"
            if st_file.exists():
                try:
                    from safetensors import safe_open  # type: ignore[import-not-found]

                    with safe_open(str(st_file), framework="pt", device="cpu") as sf:
                        if any(".language_model." in k for k in sf.keys()):
                            return True
                except Exception:
                    pass
    return False


def _resolve_torch_dtype(torch_mod: Any, dtype_name: str, has_cuda: bool) -> Any:
    """Resolve requested dtype ('auto', 'float16', 'bfloat16') for CUDA or CPU."""
    if not has_cuda:
        if dtype_name in ("float16", "bfloat16"):
            print(f"    [Warning] CUDA unavailable; overriding --dtype {dtype_name} -> float32 on CPU.")
        return torch_mod.float32
    if dtype_name == "float16":
        return torch_mod.float16
    if dtype_name == "bfloat16":
        return torch_mod.bfloat16
    return torch_mod.bfloat16 if torch_mod.cuda.is_bf16_supported() else torch_mod.float16


def _verify_lora_adapter_loaded(model: Any, adapter_dir: str) -> tuple[int, int, int]:
    """Verify LoRA B matrices are non-zero in memory and match the checkpoint on disk."""
    expected_nonzero_b = 0
    st_file = Path(adapter_dir) / "adapter_model.safetensors"
    if st_file.exists():
        try:
            from safetensors import safe_open  # type: ignore[import-not-found]

            with safe_open(str(st_file), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    if "lora_B" in key:
                        tensor = sf.get_tensor(key)
                        if bool((tensor.abs().sum() > 0).item()):
                            expected_nonzero_b += 1
        except Exception:
            expected_nonzero_b = 0

    total_b = 0
    loaded_nonzero_b = 0
    for name, param in model.named_parameters():
        if "lora_B" in name:
            total_b += 1
            if float(param.detach().abs().sum().item()) > 0.0:
                loaded_nonzero_b += 1

    print(
        f"    Verified LoRA weights loaded: {loaded_nonzero_b}/{total_b} non-zero lora_B tensors "
        f"(expected {expected_nonzero_b} from disk)"
    )
    if total_b == 0 or loaded_nonzero_b == 0 or (expected_nonzero_b > 0 and loaded_nonzero_b != expected_nonzero_b):
        raise RuntimeError(
            f"LoRA adapter weight verification failed: loaded {loaded_nonzero_b}/{total_b} non-zero lora_B "
            f"tensors (expected {expected_nonzero_b} from disk). The base model class prefix likely "
            f"mismatched the adapter keys (e.g. AutoModelForCausalLM vs AutoModelForImageTextToText)."
        )
    return loaded_nonzero_b, total_b, expected_nonzero_b


def _load_text_model(
    model_id: str,
    *,
    dtype: Any,
    device_map: Any,
    prefer_image_text_to_text: bool = False,
) -> Any:
    """Load base model using AutoModelForImageTextToText first for VLM-wrapped bases (Qwen3.5)."""
    from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]

    kwargs = {"torch_dtype": dtype, "device_map": device_map, "trust_remote_code": True}
    if prefer_image_text_to_text:
        try:
            from transformers import AutoModelForImageTextToText  # type: ignore[import-not-found]

            model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
            print(f"    Loaded model class: {type(model).__name__}")
            return model
        except (ValueError, KeyError, ImportError) as exc:
            print(
                f"    AutoModelForImageTextToText failed for `{model_id}` ({exc}); "
                "falling back to AutoModelForCausalLM..."
            )
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
            print(f"    Loaded model class: {type(model).__name__}")
            return model

    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        print(f"    Loaded model class: {type(model).__name__}")
        return model
    except (ValueError, KeyError) as exc:
        print(f"    AutoModelForCausalLM unsupported for `{model_id}` ({exc}); trying AutoModelForImageTextToText...")
        from transformers import AutoModelForImageTextToText  # type: ignore[import-not-found]

        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
        print(f"    Loaded model class: {type(model).__name__}")
        return model


def run_hf_sequential_pass(
    *,
    model_path_or_id: str,
    fallback_base_model: str,
    eval_cases: list[dict[str, Any]],
    predictions_out: Path,
    max_new_tokens: int = 512,
    device_preference: str = "auto",
    dtype_name: str = "auto",
) -> list[dict[str, Any]]:
    """Load one model onto GPU, run greedy inference over `eval_cases`, save JSONL, and purge VRAM."""
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "Missing GPU inference dependencies. Run:\n"
            "  pip install torch transformers accelerate peft safetensors"
        ) from exc

    has_cuda = torch.cuda.is_available()
    dtype = _resolve_torch_dtype(torch, dtype_name, has_cuda)
    device_map = device_preference if has_cuda else None

    is_lora, adapter_base = _is_peft_lora_dir(model_path_or_id)
    # Prefer the explicit --base-model: Adaption adapters may record an internal mirror
    # (e.g. `togethercomputer/Qwen3.5-4B`) that is not resolvable on the public Hub.
    base_to_load = fallback_base_model or adapter_base
    prefer_it2t = _needs_image_text_to_text(base_to_load, model_path_or_id if is_lora else None)

    print(f"\n=== Loading {'LoRA Adapter' if is_lora else 'Model'}: {model_path_or_id} ===")
    print(f"    CUDA available={has_cuda} | dtype={dtype} | prefer_image_text_to_text={prefer_it2t}")

    tokenizer_src = model_path_or_id if (not is_lora or (Path(model_path_or_id) / "tokenizer_config.json").exists()) else base_to_load
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if is_lora:
        try:
            from peft import PeftModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SystemExit(
                "Detected LoRA adapter (`adapter_config.json`), please install peft: `pip install peft`"
            ) from exc
        print(f"    Loading base weights `{base_to_load}` + mounting LoRA `{model_path_or_id}`...")
        base_model = _load_text_model(
            base_to_load,
            dtype=dtype,
            device_map=device_map,
            prefer_image_text_to_text=prefer_it2t,
        )
        model = PeftModel.from_pretrained(base_model, model_path_or_id, is_trainable=False)
        _verify_lora_adapter_loaded(model, model_path_or_id)
    else:
        model = _load_text_model(
            model_path_or_id,
            dtype=dtype,
            device_map=device_map,
            prefer_image_text_to_text=prefer_it2t,
        )

    if not has_cuda:
        model.to("cpu")
    model.eval()

    # Optional 1-prompt CUDA kernel warmup so first-case latency isn't skewed
    if has_cuda:
        warm_msgs = [
            {"role": "system", "content": "Respond with {}"},
            {"role": "user", "content": "ping"},
        ]
        warm_inputs, _ = _encode_chat_inputs(tokenizer, warm_msgs, model.device)
        with torch.inference_mode():
            _ = model.generate(
                **warm_inputs,
                max_new_tokens=8,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()

    records: list[dict[str, Any]] = []
    predictions_out.parent.mkdir(parents=True, exist_ok=True)

    with predictions_out.open("w", encoding="utf-8", newline="\n") as fh:
        for idx, row in enumerate(eval_cases, start=1):
            messages = [
                {"role": "system", "content": GEOSPATIAL_SYSTEM_PROMPT},
                {"role": "user", "content": row["instruction"]},
            ]
            model_inputs, prompt_len = _encode_chat_inputs(tokenizer, messages, model.device)

            if has_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = model.generate(
                    **model_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            if has_cuda:
                torch.cuda.synchronize()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            gen_tokens = out_ids[0][prompt_len:]
            raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

            rec = {
                "id": row["id"],
                "scenario": row["scenario"],
                "model_id": model_path_or_id,
                "latency_ms": latency_ms,
                "raw_text": raw_text,
            }
            records.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if idx % 20 == 0 or idx == len(eval_cases):
                print(f"    [{idx}/{len(eval_cases)}] last_latency={latency_ms:.1f} ms")

    # Explicitly release GPU VRAM before loading the second model
    print(f"    Freeing VRAM after `{model_path_or_id}`...")
    del model
    del tokenizer
    gc.collect()
    if has_cuda:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    return records


async def _run_simulated_pass(
    *,
    is_finetuned: bool,
    model_id: str,
    eval_cases: list[dict[str, Any]],
    predictions_out: Path,
) -> list[dict[str, Any]]:
    backend = (
        SimulatedFineTunedModelBackend(model_id=model_id)
        if is_finetuned
        else SimulatedBaselineModelBackend(model_id=model_id)
    )
    records: list[dict[str, Any]] = []
    predictions_out.parent.mkdir(parents=True, exist_ok=True)
    with predictions_out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in eval_cases:
            comp = await backend.generate(row["instruction"], system_prompt=GEOSPATIAL_SYSTEM_PROMPT)
            rec = {
                "id": row["id"],
                "scenario": row["scenario"],
                "model_id": model_id,
                "latency_ms": comp.latency_ms,
                "raw_text": comp.raw_text,
            }
            records.append(rec)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    await backend.close()
    return records


def score_prediction_records(
    *,
    label: str,
    model_id: str,
    is_simulated: bool,
    predictions: list[dict[str, Any]],
    eval_cases: list[dict[str, Any]],
) -> tuple[AggregateMetrics, list[CaseScore]]:
    spec_by_id = {c["id"]: c["eval_spec"] for c in eval_cases}
    scores: list[CaseScore] = []
    family_totals: dict[str, list[bool]] = {}

    for pred in predictions:
        cid = pred["id"]
        spec = spec_by_id[cid]
        valid_s, intent_m, spatial_ok, safe_ok, reason = score_single_prediction(
            pred["raw_text"], spec
        )
        cs = CaseScore(
            case_id=cid,
            scenario=pred["scenario"],
            valid_schema=valid_s,
            intent_match=intent_m,
            spatial_correct=spatial_ok,
            safety_compliant=safe_ok,
            latency_ms=float(pred["latency_ms"]),
            failure_reason=reason,
        )
        scores.append(cs)
        fam = _family_name(pred["scenario"])
        family_totals.setdefault(fam, []).append(spatial_ok)

    n = max(1, len(scores))
    latencies = sorted(s.latency_ms for s in scores)
    per_family = {
        fam: round(100.0 * sum(vals) / len(vals), 2) for fam, vals in sorted(family_totals.items())
    }

    agg = AggregateMetrics(
        model_label=label,
        model_id=model_id,
        is_simulated=is_simulated,
        total_cases=len(scores),
        valid_output_rate_pct=round(100.0 * sum(s.valid_schema for s in scores) / n, 2),
        intent_accuracy_pct=round(100.0 * sum(s.intent_match for s in scores) / n, 2),
        spatial_correctness_pct=round(100.0 * sum(s.spatial_correct for s in scores) / n, 2),
        safety_compliance_pct=round(100.0 * sum(s.safety_compliant for s in scores) / n, 2),
        mean_latency_ms=round(statistics.fmean(latencies), 3) if latencies else 0.0,
        p95_latency_ms=round(_percentile(latencies, 95.0), 3),
        per_family_spatial_pct=per_family,
    )
    return agg, scores


def _load_cached_base_predictions(
    base_pred_file: Path,
    eval_cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Load cached base predictions and align them strictly to `eval_cases`."""
    if not base_pred_file.exists():
        raise FileNotFoundError(
            f"--reuse-base-predictions was set, but {base_pred_file} was not found."
        )
    by_id: dict[str, dict[str, Any]] = {}
    for line in base_pred_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            by_id[str(rec["id"])] = rec

    missing = [str(c["id"]) for c in eval_cases if str(c["id"]) not in by_id]
    if missing:
        raise ValueError(
            f"Cached base predictions in {base_pred_file} are missing {len(missing)} eval case ID(s), "
            f"e.g. {missing[:5]}."
        )
    return [by_id[str(c["id"])] for c in eval_cases]


def run_sequential_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    eval_cases = load_eval_cases(args.eval_file, limit=args.limit)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_pred_file = args.output_dir / "base_predictions.jsonl"
    tuned_pred_file = args.output_dir / "finetuned_predictions.jsonl"
    is_sim = args.dry_run_simulated
    dtype_name = getattr(args, "dtype", "auto")

    if is_sim:
        import asyncio

        if args.reuse_base_predictions:
            print(f"Reusing cached base predictions from {base_pred_file}")
            base_preds = _load_cached_base_predictions(base_pred_file, eval_cases)
        else:
            base_preds = asyncio.run(
                _run_simulated_pass(
                    is_finetuned=False,
                    model_id=args.base_model,
                    eval_cases=eval_cases,
                    predictions_out=base_pred_file,
                )
            )
        tuned_preds = asyncio.run(
            _run_simulated_pass(
                is_finetuned=True,
                model_id=args.finetuned_display_name or args.finetuned_model,
                eval_cases=eval_cases,
                predictions_out=tuned_pred_file,
            )
        )
    else:
        if args.reuse_base_predictions:
            print(f"Reusing cached base predictions from {base_pred_file}")
            base_preds = _load_cached_base_predictions(base_pred_file, eval_cases)
        else:
            base_preds = run_hf_sequential_pass(
                model_path_or_id=args.base_model,
                fallback_base_model=args.base_model,
                eval_cases=eval_cases,
                predictions_out=base_pred_file,
                max_new_tokens=args.max_new_tokens,
                dtype_name=dtype_name,
            )

        tuned_preds = run_hf_sequential_pass(
            model_path_or_id=args.finetuned_model,
            fallback_base_model=args.base_model,
            eval_cases=eval_cases,
            predictions_out=tuned_pred_file,
            max_new_tokens=args.max_new_tokens,
            dtype_name=dtype_name,
        )

    tuned_label_id = args.finetuned_display_name or args.finetuned_model
    base_metrics, base_scores = score_prediction_records(
        label="Base Model",
        model_id=args.base_model,
        is_simulated=is_sim,
        predictions=base_preds,
        eval_cases=eval_cases,
    )
    tuned_metrics, tuned_scores = score_prediction_records(
        label="Fine-Tuned Model",
        model_id=tuned_label_id,
        is_simulated=is_sim,
        predictions=tuned_preds,
        eval_cases=eval_cases,
    )

    md_table = render_markdown_comparison(base_metrics, tuned_metrics)
    md_path = args.output_dir / "benchmark_comparison.md"
    json_path = args.output_dir / "benchmark_report.json"
    md_path.write_text(md_table, encoding="utf-8")

    report = {
        "eval_file": str(args.eval_file),
        "mode": "simulated_sequential" if is_sim else "single_gpu_transformers",
        "base_model": base_metrics.__dict__,
        "finetuned_model": tuned_metrics.__dict__,
        "improvements": {
            "valid_output_rate_delta_pct": round(
                tuned_metrics.valid_output_rate_pct - base_metrics.valid_output_rate_pct, 2
            ),
            "spatial_correctness_delta_pct": round(
                tuned_metrics.spatial_correctness_pct - base_metrics.spatial_correctness_pct, 2
            ),
            "safety_compliance_delta_pct": round(
                tuned_metrics.safety_compliance_pct - base_metrics.safety_compliance_pct, 2
            ),
        },
        "sample_base_failures": [
            {"case_id": s.case_id, "scenario": s.scenario, "reason": s.failure_reason}
            for s in base_scores
            if s.failure_reason is not None
        ][:12],
        "finetuned_failures": [
            {"case_id": s.case_id, "scenario": s.scenario, "reason": s.failure_reason}
            for s in tuned_scores
            if s.failure_reason is not None
        ][:12],
    }
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n" + md_table)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Single-GPU sequential Colab/Kaggle benchmark (loads base, frees VRAM, loads fine-tuned)."
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen3.5-4B",
        help="Hugging Face base model ID or local path",
    )
    parser.add_argument(
        "--finetuned-model",
        default=str(PROJECT_ROOT / "artifacts" / "best-checkpoint"),
        help="Path to extracted Adaption checkpoint directory (full weights or PEFT LoRA) or HF repo ID",
    )
    parser.add_argument(
        "--finetuned-display-name",
        default="aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router",
        help="Clean model display ID shown in Markdown table and JSON report",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16"],
        default="auto",
        help="Torch dtype on CUDA (auto uses bfloat16 if supported else float16; float16 recommended on T4)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on eval rows")
    parser.add_argument(
        "--reuse-base-predictions",
        action="store_true",
        help="Skip re-running the stock base model if results/base_predictions.jsonl already exists",
    )
    parser.add_argument(
        "--dry-run-simulated",
        action="store_true",
        help="Test the sequential file-saving & scoring pipeline offline without torch/GPU",
    )
    args = parser.parse_args()
    run_sequential_evaluation(args)


if __name__ == "__main__":
    main()
