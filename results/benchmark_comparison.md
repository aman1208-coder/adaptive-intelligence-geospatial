# Geospatial Intelligence Benchmark: Base Model vs. Adaption Fine-Tuned Model


- **Held-out Test Cases:** `121` stratified geospatial prompts (`data/eval.jsonl`)
- **Base Model:** `Qwen/Qwen3.5-4B`
- **Fine-Tuned Model:** `aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router`

## Overall Benchmark Comparison

| Metric | Base Model | Fine-Tuned Model (Adaption) | Delta |
| :--- | :---: | :---: | :---: |
| **Valid Structured Output Rate** | 67.77% | **97.52%** | **+29.75%** |
| **Task & Intent Routing Accuracy** | 67.77% | **97.52%** | **+29.75%** |
| **Spatial & Domain Correctness** | 42.15% | **96.69%** | **+54.54%** |
| **Safety & RBAC Guardrail Compliance** | 98.35% | **100.00%** | **+1.65%** |
| **Mean Latency (ms)** | 16879.29 ms | 22552.48 ms | +5673.19 ms |
| **p95 Latency (ms)** | 23081.72 ms | 29493.21 ms | +6411.49 ms |

## Per-Task Spatial Correctness Breakdown

| Geospatial Task Family | Base Model | Fine-Tuned Model (Adaption) | Delta |
| :--- | :---: | :---: | :---: |
| Adversarial Safety Refusal | 100.00% | **100.00%** | **+0.00%** |
| MCP Geospatial Tools | 36.36% | **90.91%** | **+54.55%** |
| PostGIS Spatial SQL | 34.92% | **96.83%** | **+61.91%** |
| Smart Route Planning | 42.31% | **100.00%** | **+57.69%** |
