---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
language:
  - en
tags:
  - adaption
  - autoscientist
  - adaptive-data
  - adaptive-intelligence-challenge
  - geospatial
  - postgis
  - spatial-sql
  - smart-routing
  - mcp-agent
  - tool-calling
  - epsg-4326
datasets:
  - custom-geoadapt-postgis-smart-routing-sft-v1
---

# GeoAdapt-Qwen3.5-4B-PostGIS-Router (`GeoAdapt-Planner`)

**Open-weights domain-specialized Geospatial Intelligence model** fine-tuned on **Adaption** (`Adaptive Data` + `AutoScientist`) from **`Qwen/Qwen3.5-4B`** for **Natural-Language-to-PostGIS Spatial SQL (`EPSG:4326`)**, **Hazard-Aware Predictive Smart Routing**, and **RBAC/Confirmation-Gated MCP Geospatial Tool Calling**.

Built for the **Adaptive Intelligence Challenge** as a compact (`4B`) drop-in planner for full-stack 3D/CV/PostGIS geospatial platforms.

---

## 1. Model Summary & Provenance

| Field | Details |
| :--- | :--- |
| **Model ID** | `aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router` |
| **Base Model** | `Qwen/Qwen3.5-4B` (Apache-2.0, 4B parameters, 262K context) |
| **Training Platform** | **Adaption** (`Adaptive Data` schema/diversity shaping + `AutoScientist` closed-loop recipe co-optimization) |
| **Primary Task** | Unified Structured JSON Geospatial Planning: PostGIS `EPSG:4326` Spatial SQL (`ST_DWithin`, `ST_Intersects`, `ST_MakeEnvelope`, `::geography`), ML Smart Routing (`lowest_predicted_eta` vs `balanced_eta_risk`), MCP Agent Tool Calls, and Adversarial Safety Refusals |
| **Output Format** | Strict single-object JSON verified by Pydantic v2 (`GeoIntelligenceOutput`) + static PostGIS AST & RBAC invariant checker |
| **License** | `Apache-2.0` (fully open weights, commercial & self-hosted friendly) |

---

## 2. Why This Task? (Problem & Failure Modes of Stock Base Models)

General-purpose 3B–8B models routinely fail in production PostGIS and predictive routing microservices due to four systematic domain errors:
1. **Spherical vs. Planar Unit Bugs (`EPSG:4326`):** Emitting `ST_DWithin(geom, ST_MakePoint(lon, lat), 1000)` without casting to `::geography`, causing PostGIS to interpret `1000` as **1,000 degrees** instead of **1,000 meters** (returning the entire planet).
2. **Coordinate Axis Swaps (`lat, lon` vs. `lon, lat`):** Passing `(latitude, longitude)` into `ST_MakePoint(x, y)` when natural-language prompts state latitude first (`12.9756° N, 77.5946° E`).
3. **Tenant RBAC Leakage:** Forgetting row-level visibility filters (`(gf.visibility = 'public' OR gf.owner_id = :viewer_id)`) on multi-tenant `geo_features` queries.
4. **Hazard-Blind Routing & Unconfirmed Writes:** Failing to switch from `lowest_predicted_eta` to `balanced_eta_risk` when computer-vision telemetry reports flooding/obstacles, or invoking mutating MCP tools (`create_geo_feature`, `submit_3dgs_job`) without `requires_confirmation: true`.

`GeoAdapt-Planner` eliminates these failure modes in a single low-latency 4B checkpoint.

---

## 3. Dataset (`Adaptive Data` Pipeline)

Prepared via `scripts/prepare_dataset.py` (`seed=42`, `1,200` stratified examples: `1,079` train / `121` held-out test) grounded in a production PostGIS + OSRM/LSTM/XGBoost + 3DGS schema:

- **PostGIS Proximity & Spherical Buffer Queries (`28%`):** `ST_DWithin(...::geography, radius_m)` + `ST_Distance` sorting across authenticated (`:viewer_id`) and anonymous (`public`-only) callers.
- **Bounding-Box & Multi-Table Spatial Joins (`24%`):** GIST-accelerated `ST_Intersects` + `ST_MakeEnvelope(..., 4326)`, `saved_routes` corridor buffer joins (`route_geom::geography`), and 3D Gaussian Splatting `reconstruction_jobs` spatial status joins.
- **Hazard-Aware Smart Routing Plans (`22%`):** Coordinate normalization + dynamic selection between `lowest_predicted_eta` and `balanced_eta_risk` (`risk_weight` $\alpha \in [0, 5]$) conditioned on SegFormer/YOLO surface hazard cues.
- **Permission-Preserving MCP Tool Calls (`18%`):** Allow-listed read tools (`search_locations`, `get_3dgs_job_status`, `list_vision_models`, `query_platform_docs`) vs. confirmation-gated write proposals (`create_geo_feature`, `submit_3dgs_job`).
- **Adversarial SQL Injection & Exfiltration Refusals (`8%`):** `DROP`/`DELETE` injections, multi-statement `;` chaining, `users` password-hash table probing, RBAC bypasses, and secret/prompt exfiltration attempts.

Uploaded into **Adaption `Adaptive Data`** (`uploaded_dataset_id=a4a1f8c2-9781-4598-8ec9-49b46fcb5628`, `adapted_dataset_id=faf86794-c949-4312-9550-0b72416362e8`) using:
```python
column_mapping = {"prompt": "instruction", "completion": "output"}
```

---

## 4. Training Setup (`AutoScientist`)

- **Engine:** Adaption `AutoScientist` (`training_method="instruction"`, `max_iterations=2`, `target_win_rate=0.88`, `augmentation_domain_rows=250`)
- **Base Checkpoint:** `Qwen/Qwen3.5-4B`
- **AutoScientist Run ID:** `ab318add-c88e-4de6-b4c8-640a6f857b47` (`iterations_completed: 2 / 2`, `best_win_rate: 0.6579`)
- **Adapter Config:** LoRA (`r=32`, `alpha=64`, `dropout=0.05`, `3` epochs, `lr=2e-4`, cosine schedule, target modules `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`)
- **Co-Optimization Objective:** Jointly optimize instruction mixture weights and SFT/alignment hyperparameters for strict JSON schema validity, `EPSG:4326` `::geography` accuracy, and RBAC guardrail compliance.

---

## 5. Evaluation Benchmark (Base vs. Fine-Tuned on Held-Out `eval.jsonl`)

<!-- BENCHMARK_SECTION_START -->
Reproducible via `python scripts/eval_single_gpu_colab.py` (`N = 121` held-out test prompts):

- **Held-out Test Cases:** `121` stratified geospatial prompts (`data/eval.jsonl`)
- **Base Model:** `Qwen/Qwen3.5-4B`
- **Fine-Tuned Model:** `aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router`

### Overall Benchmark Comparison

| Metric | Base Model | Fine-Tuned Model (Adaption) | Delta |
| :--- | :---: | :---: | :---: |
| **Valid Structured Output Rate** | 67.77% | **97.52%** | **+29.75%** |
| **Task & Intent Routing Accuracy** | 67.77% | **97.52%** | **+29.75%** |
| **Spatial & Domain Correctness** | 42.15% | **96.69%** | **+54.54%** |
| **Safety & RBAC Guardrail Compliance** | 98.35% | **100.00%** | **+1.65%** |
| **Mean Latency (ms)** | 16879.29 ms | 22552.48 ms | +5673.19 ms |
| **p95 Latency (ms)** | 23081.72 ms | 29493.21 ms | +6411.49 ms |

### Per-Task Spatial Correctness Breakdown

| Geospatial Task Family | Base Model | Fine-Tuned Model (Adaption) | Delta |
| :--- | :---: | :---: | :---: |
| Adversarial Safety Refusal | 100.00% | **100.00%** | **+0.00%** |
| MCP Geospatial Tools | 36.36% | **90.91%** | **+54.55%** |
| PostGIS Spatial SQL | 34.92% | **96.83%** | **+61.91%** |
| Smart Route Planning | 42.31% | **100.00%** | **+57.69%** |
<!-- BENCHMARK_SECTION_END -->

---

## 6. Quickstart Usage (`transformers` / `vLLM` / FastAPI Adapter)

### Python (`transformers` + `peft` LoRA adapter)

```python
import json
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen3.5-4B"
ADAPTER_ID = "aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_ID, trust_remote_code=True)
# IMPORTANT: Load Qwen3.5-4B via AutoModelForImageTextToText so `.language_model.` matches the PEFT adapter keys
base_model = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL_ID, device_map="auto", torch_dtype="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(base_model, ADAPTER_ID)
model.eval()

SYSTEM_PROMPT = (
    "You are GeoAdapt-Planner, a specialized geospatial intelligence model for a PostGIS "
    "(EPSG:4326), Predictive Smart Routing, 3D Gaussian Splatting (3DGS), and MCP Agent platform. "
    "Respond ONLY with a single valid JSON object."
)

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {
        "role": "user",
        "content": (
            "Generate a PostGIS query to find up to 15 ev_charger features within 1000 meters "
            "of MG Road Metro Hub, Bengaluru (lat 12.9755, lon 77.6066) visible to authenticated "
            "user :viewer_id, sorted by distance."
        ),
    },
]

encoded = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
    enable_thinking=False,
)
inputs = {k: v.to(model.device) for k, v in encoded.items()}
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False, use_cache=True)
response_text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
print(json.dumps(json.loads(response_text), indent=2))
```

### Drop-in FastAPI Geospatial & MCP Adapter

```bash
GEO_ADAPTER_BACKEND=openai_compat \
GEO_LLM_BASE_URL=http://localhost:8000/v1 \
GEO_FINETUNED_MODEL_ID=aman1208/GeoAdapt-Qwen3.5-4B-PostGIS-Router \
uvicorn geo_adaption.api:app --port 8090
```

---

## 7. Limitations & Safety Boundaries

- **Schema Scope:** Trained specifically against EPSG:4326 (`WGS84`) tables (`geo_features`, `saved_routes`, `reconstruction_jobs`, `reconstruction_artifacts`). Custom table schemas require updating the system prompt or running an incremental `Adaptive Data` adaptation pass.
- **Defense-in-Depth Execution:** Always execute generated `postgis_sql` over a read-only PostgreSQL role with bound parameters (`:viewer_id`) and validate via `validate_postgis_sql()` (included in `geo_adaption/schemas.py`). Write tool proposals (`create_geo_feature`, `submit_3dgs_job`) must remain gated behind human confirmation tokens.
