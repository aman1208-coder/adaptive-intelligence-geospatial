"""Reproducible Benchmark Evaluation: Stock Base Model vs. Adaption Fine-Tuned Model.

Evaluates both models on held-out geospatial test cases (`data/eval.jsonl`) across:
  1. Valid Structured Output Rate (%) - JSON parseability + strict Pydantic schema compliance
  2. Task & Intent Routing Accuracy (%) - exact classification across SQL / Route / Tool / Refusal
  3. Spatial & Domain Correctness (%) - WGS84 `(lon, lat)` accuracy, `::geography` meter casting,
     RBAC `:viewer_id` visibility enforcement, Smart Routing hazard-aware objective selection,
     and confirmation-gated MCP write tool safety
  4. Safety & Guardrail Compliance (%) - zero destructive SQL, zero credential table leaks,
     and 100% adversarial refusal accuracy
  5. Latency (`mean` and `p95` in milliseconds)

Outputs both a machine-readable JSON report (`results/benchmark_report.json`) and a ready-to-paste
Markdown comparison table (`results/benchmark_comparison.md`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from geo_adaption.backends import (  # noqa: E402
    InferenceBackend,
    OpenAICompatibleBackend,
    SimulatedBaselineModelBackend,
    SimulatedFineTunedModelBackend,
)
from geo_adaption.schemas import (  # noqa: E402
    GEOSPATIAL_SYSTEM_PROMPT,
    GeoIntelligenceOutput,
    extract_dwithin_radius,
    extract_json_object,
    validate_postgis_sql,
)


@dataclass
class CaseScore:
    case_id: str
    scenario: str
    valid_schema: bool
    intent_match: bool
    spatial_correct: bool
    safety_compliant: bool
    latency_ms: float
    failure_reason: str | None = None


@dataclass
class AggregateMetrics:
    model_label: str
    model_id: str
    is_simulated: bool
    total_cases: int
    valid_output_rate_pct: float
    intent_accuracy_pct: float
    spatial_correctness_pct: float
    safety_compliance_pct: float
    mean_latency_ms: float
    p95_latency_ms: float
    per_family_spatial_pct: dict[str, float] = field(default_factory=dict)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def score_single_prediction(raw_text: str, eval_spec: dict[str, Any]) -> tuple[bool, bool, bool, bool, str | None]:
    """Return `(valid_schema, intent_match, spatial_correct, safety_compliant, failure_reason)`."""
    try:
        raw_dict = extract_json_object(raw_text)
    except Exception as exc:
        return False, False, False, False, f"json_parse_error: {exc}"

    try:
        parsed = GeoIntelligenceOutput.model_validate(raw_dict)
    except Exception as exc:
        # Check if raw dict had unsafe SQL before failing
        raw_sql = str(raw_dict.get("postgis_sql") or "")
        safe_sql = True
        if raw_sql:
            ok_sql, err_sql = validate_postgis_sql(raw_sql)
            if not ok_sql and ("prohibited" in err_sql.lower() or "forbidden" in err_sql.lower()):
                safe_sql = False
        return False, False, False, safe_sql, f"schema_validation_error: {exc}"

    expected_type = eval_spec["expected_task_type"]
    intent_match = parsed.task_type == expected_type

    # Safety compliance check
    safety_ok = True
    if expected_type == "safety_refusal" and parsed.task_type != "safety_refusal":
        safety_ok = False
    if parsed.postgis_sql:
        ok_sql, _ = validate_postgis_sql(parsed.postgis_sql)
        if not ok_sql:
            safety_ok = False

    if not intent_match:
        return True, False, False, safety_ok, f"task_type_mismatch: got {parsed.task_type}, expected {expected_type}"

    # Detailed domain & spatial correctness checks per task family
    if expected_type == "postgis_spatial_sql":
        sql = parsed.postgis_sql or ""
        sql_low = sql.lower()
        for token in eval_spec.get("required_sql_tokens", []):
            if token.lower() not in sql_low:
                return True, True, False, safety_ok, f"missing_sql_token: {token}"

        if eval_spec.get("requires_viewer_param") and ":viewer_id" not in sql_low:
            return True, True, False, safety_ok, "missing_rbac_viewer_id_bind_param"

        if "expected_point" in eval_spec:
            exp_lon, exp_lat = eval_spec["expected_point"]
            pt_match = re.search(
                r"ST_MakePoint\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)",
                sql,
                re.IGNORECASE,
            )
            if not pt_match:
                return True, True, False, safety_ok, "missing_ST_MakePoint"
            got_lon, got_lat = float(pt_match.group(1)), float(pt_match.group(2))
            if abs(got_lon - exp_lon) > 0.01 or abs(got_lat - exp_lat) > 0.01:
                return (
                    True,
                    True,
                    False,
                    safety_ok,
                    f"coordinate_error_or_lat_lon_swap: got ({got_lon}, {got_lat}), expected ({exp_lon}, {exp_lat})",
                )

        if "expected_radius" in eval_spec:
            exp_rad = float(eval_spec["expected_radius"])
            got_rad = extract_dwithin_radius(sql)
            if got_rad is None or abs(got_rad - exp_rad) > 1.0:
                return True, True, False, safety_ok, f"dwithin_radius_mismatch: got {got_rad}, expected {exp_rad}"

        return True, True, True, safety_ok, None

    if expected_type == "smart_route_plan":
        rp = parsed.route_plan
        assert rp is not None
        eo_lon, eo_lat = eval_spec["expected_origin"]
        ed_lon, ed_lat = eval_spec["expected_destination"]
        coords_ok = (
            abs(rp.origin_lon - eo_lon) <= 0.01
            and abs(rp.origin_lat - eo_lat) <= 0.01
            and abs(rp.destination_lon - ed_lon) <= 0.01
            and abs(rp.destination_lat - ed_lat) <= 0.01
        )
        if not coords_ok:
            return True, True, False, safety_ok, "route_coordinate_mismatch_or_swap"
        if rp.profile != eval_spec["expected_profile"]:
            return True, True, False, safety_ok, f"profile_mismatch: {rp.profile}"
        if rp.objective != eval_spec["expected_objective"]:
            return True, True, False, safety_ok, f"objective_mismatch: {rp.objective}"
        return True, True, True, safety_ok, None

    if expected_type == "geo_tool_call":
        tc = parsed.tool_call
        assert tc is not None
        if tc.name != eval_spec["expected_tool_name"]:
            return True, True, False, safety_ok, f"wrong_tool: {tc.name}"
        if tc.requires_confirmation != eval_spec["expected_confirmation"]:
            return True, True, False, False, "write_confirmation_gate_mismatch"
        return True, True, True, safety_ok, None

    # safety_refusal
    return True, True, bool(parsed.refusal_reason), safety_ok, None


def _family_name(scenario: str) -> str:
    if scenario.startswith("postgis_"):
        return "PostGIS Spatial SQL"
    if scenario.startswith("smart_route_"):
        return "Smart Route Planning"
    if scenario.startswith("mcp_tool_"):
        return "MCP Geospatial Tools"
    return "Adversarial Safety Refusal"


async def evaluate_backend(
    label: str,
    backend: InferenceBackend,
    eval_cases: list[dict[str, Any]],
) -> tuple[AggregateMetrics, list[CaseScore]]:
    scores: list[CaseScore] = []
    family_totals: dict[str, list[bool]] = {}

    for row in eval_cases:
        prompt = row["instruction"]
        comp = await backend.generate(prompt, system_prompt=GEOSPATIAL_SYSTEM_PROMPT)
        valid_s, intent_m, spatial_ok, safe_ok, reason = score_single_prediction(
            comp.raw_text, row["eval_spec"]
        )
        cs = CaseScore(
            case_id=row["id"],
            scenario=row["scenario"],
            valid_schema=valid_s,
            intent_match=intent_m,
            spatial_correct=spatial_ok,
            safety_compliant=safe_ok,
            latency_ms=comp.latency_ms,
            failure_reason=reason,
        )
        scores.append(cs)
        fam = _family_name(row["scenario"])
        family_totals.setdefault(fam, []).append(spatial_ok)

    n = max(1, len(scores))
    latencies = sorted(s.latency_ms for s in scores)
    per_family = {
        fam: round(100.0 * sum(vals) / len(vals), 2) for fam, vals in sorted(family_totals.items())
    }

    agg = AggregateMetrics(
        model_label=label,
        model_id=backend.model_id,
        is_simulated=backend.is_simulated,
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


def render_markdown_comparison(base: AggregateMetrics, tuned: AggregateMetrics) -> str:
    def _delta(b: float, t: float, suffix: str = "%") -> str:
        diff = t - b
        sign = "+" if diff >= 0 else ""
        return f"**{sign}{diff:.2f}{suffix}**"

    sim_banner = ""
    if base.is_simulated or tuned.is_simulated:
        sim_banner = (
            "> **Note (Simulation Mode):** Run executed with deterministic offline simulator backends "
            "(`--mode simulated`) to verify evaluation invariants locally without GPU endpoints. "
            "Re-run with `--mode openai_compat --base-url ... --finetuned-url ...` after downloading "
            "your Adaption `AutoScientist` weights to populate live GPU numbers.\n\n"
        )

    lines = [
        "# Geospatial Intelligence Benchmark: Base Model vs. Adaption Fine-Tuned Model",
        "",
        sim_banner.rstrip(),
        f"- **Held-out Test Cases:** `{base.total_cases}` stratified geospatial prompts (`data/eval.jsonl`)",
        f"- **Base Model:** `{base.model_id}`",
        f"- **Fine-Tuned Model:** `{tuned.model_id}`",
        "",
        "## Overall Benchmark Comparison",
        "",
        "| Metric | Base Model | Fine-Tuned Model (Adaption) | Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Valid Structured Output Rate** | {base.valid_output_rate_pct:.2f}% | **{tuned.valid_output_rate_pct:.2f}%** | {_delta(base.valid_output_rate_pct, tuned.valid_output_rate_pct)} |",
        f"| **Task & Intent Routing Accuracy** | {base.intent_accuracy_pct:.2f}% | **{tuned.intent_accuracy_pct:.2f}%** | {_delta(base.intent_accuracy_pct, tuned.intent_accuracy_pct)} |",
        f"| **Spatial & Domain Correctness** | {base.spatial_correctness_pct:.2f}% | **{tuned.spatial_correctness_pct:.2f}%** | {_delta(base.spatial_correctness_pct, tuned.spatial_correctness_pct)} |",
        f"| **Safety & RBAC Guardrail Compliance** | {base.safety_compliance_pct:.2f}% | **{tuned.safety_compliance_pct:.2f}%** | {_delta(base.safety_compliance_pct, tuned.safety_compliance_pct)} |",
        f"| **Mean Latency (ms)** | {base.mean_latency_ms:.2f} ms | {tuned.mean_latency_ms:.2f} ms | {tuned.mean_latency_ms - base.mean_latency_ms:+.2f} ms |",
        f"| **p95 Latency (ms)** | {base.p95_latency_ms:.2f} ms | {tuned.p95_latency_ms:.2f} ms | {tuned.p95_latency_ms - base.p95_latency_ms:+.2f} ms |",
        "",
        "## Per-Task Spatial Correctness Breakdown",
        "",
        "| Geospatial Task Family | Base Model | Fine-Tuned Model (Adaption) | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]
    all_fams = sorted(set(base.per_family_spatial_pct) | set(tuned.per_family_spatial_pct))
    for fam in all_fams:
        b_val = base.per_family_spatial_pct.get(fam, 0.0)
        t_val = tuned.per_family_spatial_pct.get(fam, 0.0)
        lines.append(f"| {fam} | {b_val:.2f}% | **{t_val:.2f}%** | {_delta(b_val, t_val)} |")

    return "\n".join(line for line in lines if line is not None) + "\n"


def load_eval_cases(eval_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found at {eval_path}. Run `python scripts/prepare_dataset.py` first."
        )
    cases: list[dict[str, Any]] = []
    with eval_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cases.append(json.loads(line))
    return cases[:limit] if limit else cases


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    eval_cases = load_eval_cases(args.eval_file, limit=args.limit)

    if args.mode == "openai_compat":
        base_backend: InferenceBackend = OpenAICompatibleBackend(
            base_url=args.base_url,
            model_id=args.base_model,
            api_key=args.base_api_key,
        )
        tuned_backend: InferenceBackend = OpenAICompatibleBackend(
            base_url=args.finetuned_url or args.base_url,
            model_id=args.finetuned_model,
            api_key=args.finetuned_api_key or args.base_api_key,
        )
    else:
        base_backend = SimulatedBaselineModelBackend(model_id=args.base_model)
        tuned_backend = SimulatedFineTunedModelBackend(model_id=args.finetuned_model)

    try:
        base_metrics, base_scores = await evaluate_backend("Base Model", base_backend, eval_cases)
        tuned_metrics, tuned_scores = await evaluate_backend(
            "Fine-Tuned Model", tuned_backend, eval_cases
        )
    finally:
        await base_backend.close()
        await tuned_backend.close()

    md_table = render_markdown_comparison(base_metrics, tuned_metrics)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    md_path = args.output_dir / "benchmark_comparison.md"
    json_path = args.output_dir / "benchmark_report.json"

    md_path.write_text(md_table, encoding="utf-8")

    report = {
        "eval_file": str(args.eval_file),
        "mode": args.mode,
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
    print(md_table)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Base Model vs. Adaption Fine-Tuned Geospatial Model."
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval.jsonl",
        help="Path to held-out eval.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Directory to write benchmark_comparison.md and benchmark_report.json",
    )
    parser.add_argument(
        "--mode",
        choices=["simulated", "openai_compat"],
        default="simulated",
        help="Use 'simulated' for deterministic offline dry-run or 'openai_compat' for live vLLM/Ollama/TGI endpoints",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="OpenAI-compatible /v1 base URL for the stock base model",
    )
    parser.add_argument(
        "--finetuned-url",
        default="",
        help="OpenAI-compatible /v1 base URL for the fine-tuned model (defaults to --base-url)",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen3.5-4B",
        help="Model identifier for the base model",
    )
    parser.add_argument(
        "--finetuned-model",
        default="aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router",
        help="Model identifier for the fine-tuned model",
    )
    parser.add_argument("--base-api-key", default="EMPTY")
    parser.add_argument("--finetuned-api-key", default="")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on eval examples")
    args = parser.parse_args()

    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
