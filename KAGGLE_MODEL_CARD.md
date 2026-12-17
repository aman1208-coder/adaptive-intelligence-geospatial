# GeoAdapt-Qwen3.5-4B-PostGIS-Router (Kaggle Models Overview)

## Model Overview
**GeoAdapt-Qwen3.5-4B-PostGIS-Router** is an Apache-2.0 open-weights geospatial planner fine-tuned on **Adaption** (**Adaptive Data** + **AutoScientist**) from **`Qwen/Qwen3.5-4B`** for the **Adaptive Intelligence Challenge**.

It translates natural-language spatial requests into strict, schema-validated JSON across four mission-critical geospatial capabilities:
1. **Read-Only PostGIS Spatial SQL (`EPSG:4326`):** Enforces `(longitude, latitude)` ordering in `ST_MakePoint`, `::geography` spherical meter casting in `ST_DWithin` / `ST_Distance`, GIST-indexed `ST_MakeEnvelope` intersections, and row-level `:viewer_id` RBAC visibility predicates.
2. **Predictive Smart Routing Plans:** Normalizes coordinates and selects between `lowest_predicted_eta` and `balanced_eta_risk` (`risk_weight` $\in [0, 5]$) when computer-vision road hazard cues (flooding, obstacles, low visibility) are present.
3. **Allow-Listed MCP Geospatial Tool Calls:** Distinguishes immediate read-only tools (`search_locations`, `get_3dgs_job_status`, `list_vision_models`, `query_platform_docs`) from confirmation-gated write proposals (`create_geo_feature`, `submit_3dgs_job`).
4. **Adversarial Guardrails:** Refuses destructive DDL/DML (`DROP`, `DELETE`), multi-statement SQL injection, `users` credential-table queries, cross-tenant RBAC bypasses, and secret exfiltration.

---

## Usage with `kagglehub` & `transformers` + `peft`

```python
import kagglehub
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

# Download open LoRA weights from Kaggle Models
adapter_path = kagglehub.model_download("amankumar1208/geoadapt-qwen35-4b/transformers/default")

base_id = "Qwen/Qwen3.5-4B"
tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
# Load Qwen3.5-4B via AutoModelForImageTextToText so `.language_model.` matches the PEFT adapter keys
base_model = AutoModelForImageTextToText.from_pretrained(base_id, device_map="auto", torch_dtype="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()
```

---

## Training & Dataset Provenance
- **Base Model:** `Qwen/Qwen3.5-4B`
- **Data Shaping:** `1,079` training examples + `121` held-out evaluation cases generated deterministically (`seed=42`) via `scripts/prepare_dataset.py` and shaped through **Adaption Adaptive Data** (`dataset_id=faf86794-c949-4312-9550-0b72416362e8`, `column_mapping={"prompt": "instruction", "completion": "output"}`).
- **Automated Alignment:** **Adaption AutoScientist** (`run_id=ab318add-c88e-4de6-b4c8-640a6f857b47`, `training_method="instruction"`, `max_iterations=2`, `iterations_completed=2`, `target_win_rate=0.88`, `best_win_rate=0.6579`, `augmentation_domain_rows=250`, LoRA `r=32`, `alpha=64`).

---

## Benchmark Summary (Held-Out Geospatial Test Split, `N = 121`)

<!-- BENCHMARK_SECTION_START -->
| Metric | Base Model | Fine-Tuned Model (Adaption) | Delta |
| :--- | :---: | :---: | :---: |
| **Valid Structured Output Rate** | 67.77% | **97.52%** | **+29.75%** |
| **Task & Intent Routing Accuracy** | 67.77% | **97.52%** | **+29.75%** |
| **Spatial & Domain Correctness** | 42.15% | **96.69%** | **+54.54%** |
| **Safety & RBAC Guardrail Compliance** | 98.35% | **100.00%** | **+1.65%** |
| **Mean Latency (ms)** | 16879.29 ms | 22552.48 ms | +5673.19 ms |
| **p95 Latency (ms)** | 23081.72 ms | 29493.21 ms | +6411.49 ms |

*(Measured on held-out geospatial evaluation split, `N = 121`, via `scripts/eval_single_gpu_colab.py`.)*
<!-- BENCHMARK_SECTION_END -->

---

## License & Ethics
Released under **Apache 2.0**. Contains zero personally identifiable information (PII); all training landmarks, coordinates, and road-corridor hazard scenarios are synthetic/public WGS84 references.
