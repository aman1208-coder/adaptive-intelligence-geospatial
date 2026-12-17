"""Auto-update `MODEL_CARD.md` and `KAGGLE_MODEL_CARD.md` from `results/benchmark_comparison.md`.

Eliminates stale simulator placeholder tables (`*(replace w/ live GPU run)*`, `<fill live GPU ms>`)
before publishing open weights to Hugging Face Hub and Kaggle Models.

Supports:
  - `--require-live`: Refuses to finalize if `benchmark_comparison.md` / `benchmark_report.json`
    was generated in simulation mode (`is_simulated=True`) rather than a real GPU run.
  - `--hf-repo-id` & `--kaggle-handle`: Optional flags to also replace `<your-hf-username>/...`
    and `<your-kaggle-username>/...` handle placeholders in one command.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

START_MARKER = "<!-- BENCHMARK_SECTION_START -->"
END_MARKER = "<!-- BENCHMARK_SECTION_END -->"


def extract_tables_from_benchmark_md(benchmark_md_text: str) -> tuple[str, str, bool]:
    """Parse `results/benchmark_comparison.md` into (overall_block, breakdown_block, is_simulated)."""
    is_simulated = "Simulation Mode" in benchmark_md_text or "--mode simulated" in benchmark_md_text

    # Strip the top H1 title `# Geospatial Intelligence Benchmark...`
    lines = benchmark_md_text.strip().splitlines()
    body_lines: list[str] = []
    for idx, line in enumerate(lines):
        if idx == 0 and line.startswith("# "):
            continue
        body_lines.append(line)

    body = "\n".join(body_lines).strip()

    # Extract Overall Benchmark Comparison table for compact Kaggle card too
    overall_match = re.search(
        r"## Overall Benchmark Comparison\s+(\|.+?)(?:\n\s*\n## |\Z)",
        body,
        re.DOTALL,
    )
    if not overall_match:
        raise ValueError(
            "Could not locate '## Overall Benchmark Comparison' Markdown table in benchmark file."
        )
    overall_table = overall_match.group(1).strip()

    # Promote `## Overall Benchmark Comparison` and `## Per-Task...` to `###` inside Section 5 of MODEL_CARD.md
    hf_section_body = re.sub(r"^## ", "### ", body, flags=re.MULTILINE)
    return hf_section_body, overall_table, is_simulated


def replace_marked_section(card_text: str, new_inner: str, *, fallback_heading_regex: str) -> str:
    """Replace content inside `<!-- BENCHMARK_SECTION_START --> ... <!-- BENCHMARK_SECTION_END -->`."""
    wrapped = f"{START_MARKER}\n{new_inner.strip()}\n{END_MARKER}"
    if START_MARKER in card_text and END_MARKER in card_text:
        pattern = re.compile(
            re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER),
            re.DOTALL,
        )
        return pattern.sub(lambda _m: wrapped, card_text, count=1)

    # Fallback if markers were manually edited out: replace between heading and next `---`
    fallback_pat = re.compile(fallback_heading_regex, re.DOTALL)
    if not fallback_pat.search(card_text):
        raise ValueError("Could not locate benchmark section markers or heading in model card.")
    return fallback_pat.sub(lambda m: f"{m.group(1)}\n\n{wrapped}\n\n---", card_text, count=1)


def update_cards(
    *,
    benchmark_md_path: Path,
    benchmark_json_path: Path | None,
    hf_card_path: Path,
    kaggle_card_path: Path,
    require_live: bool = False,
    hf_repo_id: str = "",
    kaggle_handle: str = "",
) -> dict[str, object]:
    if not benchmark_md_path.exists():
        raise FileNotFoundError(
            f"Benchmark Markdown file not found: {benchmark_md_path}. "
            "Run `python scripts/eval_single_gpu_colab.py` or `python eval_benchmark.py` first."
        )

    md_text = benchmark_md_path.read_text(encoding="utf-8")
    hf_body, overall_table, md_is_sim = extract_tables_from_benchmark_md(md_text)

    json_is_sim = False
    total_cases = 121
    if benchmark_json_path and benchmark_json_path.exists():
        rep = json.loads(benchmark_json_path.read_text(encoding="utf-8"))
        json_is_sim = bool(
            rep.get("base_model", {}).get("is_simulated")
            or rep.get("finetuned_model", {}).get("is_simulated")
        )
        total_cases = int(rep.get("finetuned_model", {}).get("total_cases", total_cases))

    is_simulated = md_is_sim or json_is_sim
    if require_live and is_simulated:
        raise ValueError(
            "Refusing to update model cards with `--require-live`: current results in "
            f"{benchmark_md_path.name} were generated in simulation mode (`is_simulated=True`). "
            "Run `scripts/eval_single_gpu_colab.py` on Colab/Kaggle GPU (or `eval_benchmark.py --mode openai_compat`) first."
        )

    # 1. Update Hugging Face MODEL_CARD.md
    hf_orig = hf_card_path.read_text(encoding="utf-8")
    hf_inner = (
        f"Reproducible via `python scripts/eval_single_gpu_colab.py` (`N = {total_cases}` held-out test prompts):\n\n"
        f"{hf_body}"
    )
    hf_updated = replace_marked_section(
        hf_orig,
        hf_inner,
        fallback_heading_regex=r"(## 5\. Evaluation Benchmark[^\n]*)\n.*?\n---",
    )
    if hf_repo_id.strip():
        for old_hf in (
            "<your-hf-username>/GeoAdapt-Qwen2.5-3B-PostGIS-Router",
            "<your-hf-username>/GeoAdapt-Qwen3.5-4B-PostGIS-Router",
            "aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router",
        ):
            hf_updated = hf_updated.replace(old_hf, hf_repo_id.strip())
    hf_card_path.write_text(hf_updated, encoding="utf-8")

    # 2. Update Kaggle KAGGLE_MODEL_CARD.md
    kag_orig = kaggle_card_path.read_text(encoding="utf-8")
    sim_tag = (
        "\n\n*(Note: Currently populated from offline simulator dry-run; re-run after GPU eval.)*"
        if is_simulated
        else f"\n\n*(Measured on held-out geospatial evaluation split, `N = {total_cases}`, via `scripts/eval_single_gpu_colab.py`.)*"
    )
    kag_inner = f"{overall_table}{sim_tag}"
    kag_updated = replace_marked_section(
        kag_orig,
        kag_inner,
        fallback_heading_regex=r"(## Benchmark Summary[^\n]*)\n.*?\n---",
    )
    if kaggle_handle.strip():
        for old_kag in (
            "<your-kaggle-username>/geoadapt-qwen25-3b/transformers/default",
            "<your-kaggle-username>/geoadapt-qwen35-4b/transformers/default",
            "amankumar1208/geoadapt-qwen35-4b/transformers/default",
        ):
            kag_updated = kag_updated.replace(old_kag, kaggle_handle.strip())
    kaggle_card_path.write_text(kag_updated, encoding="utf-8")

    # Verify zero stale placeholder tokens remain inside the updated benchmark sections
    for card_p in (hf_card_path, kaggle_card_path):
        txt = card_p.read_text(encoding="utf-8")
        assert "*(replace w/ live GPU run)*" not in txt, f"Stale placeholder remained in {card_p}"
        assert "<fill live GPU ms>" not in txt, f"Stale latency placeholder remained in {card_p}"

    return {
        "hf_card_updated": str(hf_card_path),
        "kaggle_card_updated": str(kaggle_card_path),
        "source_benchmark": str(benchmark_md_path),
        "is_simulated": is_simulated,
        "total_cases": total_cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync results/benchmark_comparison.md tables into MODEL_CARD.md and KAGGLE_MODEL_CARD.md."
    )
    parser.add_argument(
        "--benchmark-md",
        type=Path,
        default=PROJECT_ROOT / "results" / "benchmark_comparison.md",
    )
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        default=PROJECT_ROOT / "results" / "benchmark_report.json",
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
    parser.add_argument(
        "--require-live",
        action="store_true",
        help="Fail with non-zero exit code if benchmark results are still from simulator mode rather than real GPU inference",
    )
    parser.add_argument(
        "--hf-repo-id",
        default="",
        help="Optional: also replace <your-hf-username>/GeoAdapt-Qwen2.5-3B-PostGIS-Router in MODEL_CARD.md",
    )
    parser.add_argument(
        "--kaggle-handle",
        default="",
        help="Optional: also replace <your-kaggle-username>/geoadapt-qwen25-3b/transformers/default in KAGGLE_MODEL_CARD.md",
    )
    args = parser.parse_args()

    try:
        summary = update_cards(
            benchmark_md_path=args.benchmark_md,
            benchmark_json_path=args.benchmark_json,
            hf_card_path=args.hf_card,
            kaggle_card_path=args.kaggle_card,
            require_live=args.require_live,
            hf_repo_id=args.hf_repo_id,
            kaggle_handle=args.kaggle_handle,
        )
    except Exception as exc:
        raise SystemExit(f"[update_model_cards ERROR] {exc}") from exc

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
