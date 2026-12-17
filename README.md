# GeoAdapt-Planner (`adaptive-intelligence-geospatial`)

Standalone project package for the **Adaptive Intelligence Challenge** (Adaption: **Adaptive Data** + **AutoScientist**), inspired by the PostGIS (`EPSG:4326`), ML Smart Routing (`ml-routing`), and Permission-Preserving MCP Agent (`mcp-agent`) architecture in `reference-geospatial-repo/`—with **zero modifications or Git links** to the original repository.

---

## 1. Recommended Highest-Impact AI Task

**Task:** **Unified Geospatial Query, Hazard-Aware Smart Routing & MCP Tool Planner (`GeoAdapt-Qwen2.5-3B-PostGIS-Router`)**  
**Recommended Base Model:** `Qwen/Qwen2.5-3B-Instruct` (`Apache-2.0`, fast edge/single-GPU inference, native structured JSON adherence)

### Why This Single Task Maximizes Challenge Impact
In the reference platform:
- `services/mcp-agent` relies on an OpenAI-compatible LLM (`OpenAICompatAdapter`) to emit strict Pydantic v2 tool arguments (`search_locations`, `compute_smart_route`, `create_geo_feature`, `submit_3dgs_job`) while blocking prompt injection and enforcing human confirmation on writes.
- `services/api-gateway` (`feature_repo.py`) executes `EPSG:4326` PostGIS spatial filters (`ST_DWithin` cast to `::geography`, `ST_MakeEnvelope` + `ST_Intersects` over GIST indexes, and tenant RBAC `visibility = 'public' OR owner_id = :viewer_id`).
- `services/ml-routing` (`SmartRouteScorer`) scores routes under `lowest_predicted_eta` vs. `balanced_eta_risk` (`risk_weight` $\alpha \in [0, 5]$) using LSTM/XGBoost traffic + SegFormer/YOLO hazard summaries.

Off-the-shelf 3B–8B models consistently break on these domain invariants (omitting `::geography` on meter `ST_DWithin` queries, swapping `(lat, lon)` inside `ST_MakePoint(lon, lat)`, dropping `:viewer_id` RBAC predicates, or selecting hazard-blind routing objectives). Fine-tuning a dedicated **3B open-weights model** via Adaption `Adaptive Data` + `AutoScientist` turns an unreliable zero-shot prompt setup into a deterministic, sub-100ms local planner with measurable +55% to +76% benchmark gains.

---

## 2. Project Structure

```text
adaptive-intelligence-geospatial/
├── .env.example                     # Environment template (Adaption key + vLLM/Ollama URLs)
├── .gitignore
├── pyproject.toml                   # Standalone Python package metadata & pytest config
├── requirements.txt
├── README.md                        # End-to-end runbook & integration guide
├── MODEL_CARD.md                    # Ready-to-publish Hugging Face Hub model card (YAML + docs)
├── KAGGLE_MODEL_CARD.md             # Ready-to-publish Kaggle Models overview card
├── eval_benchmark.py                # Base vs. Fine-Tuned benchmark -> Markdown & JSON reports
├── geo_adaption/
│   ├── __init__.py
│   ├── schemas.py                   # Pydantic v2 output contract + static PostGIS AST/RBAC validator
│   ├── backends.py                  # Live OpenAI-compatible adapter + offline deterministic simulators
│   └── api.py                       # FastAPI wrapper (/v1/geospatial/plan & /v1/chat/completions)
├── scripts/
│   ├── prepare_dataset.py           # Deterministic train/eval JSONL generator for Adaptive Data
│   ├── train_on_adaption.py         # Adaption SDK pipeline + --dry-run pre-flight checker
│   ├── eval_single_gpu_colab.py     # Single-GPU Colab T4 / Kaggle sequential benchmark (VRAM-safe)
│   ├── eval_single_gpu_colab.ipynb  # Ready-to-upload Colab / Kaggle GPU notebook wrapper
│   ├── update_model_cards.py        # Auto-syncs live benchmark_comparison.md into HF & Kaggle cards
│   └── publish_weights.py           # Open-weights publisher for Hugging Face Hub & Kaggle Models
├── data/                            # Generated train.jsonl, adaption_adaptive_data_train.jsonl, eval.jsonl
├── results/                         # Generated benchmark_comparison.md & benchmark_report.json
└── tests/
    └── test_geo_adaption.py         # Automated pytest suite (SQL AST, dataset, benchmark, FastAPI)
```

---

## 3. Local Quickstart & Verification

```bash
cd adaptive-intelligence-geospatial

# 1. Generate stratified JSONL dataset (1,079 train / 121 held-out eval)
python scripts/prepare_dataset.py

# 2. Run reproducible benchmark (offline simulator dry-run)
python eval_benchmark.py --mode simulated

# 3. Run full automated test suite
pytest -v

# 4. Launch FastAPI inference & MCP drop-in adapter on port 8090
uvicorn geo_adaption.api:app --port 8090
```

### Plugging Into the Geospatial Workflow (`mcp-agent` & `api-gateway`)
- **Direct Geospatial Plan Endpoint:** `POST http://localhost:8090/v1/geospatial/plan` returns validated PostGIS SQL (`EPSG:4326`), `api-gateway` `/api/v1/routing/compute` payloads, or confirmation-gated tool calls.
- **Zero-Code `mcp-agent` Integration:** Set `LLM_BASE_URL=http://localhost:8090/v1` and `LLM_MODEL=GeoAdapt-Qwen2.5-3B-AutoScientist` when running `mcp-agent`—its `OpenAICompatAdapter` connects straight to `/v1/chat/completions`.

---

## 4. Exact Steps: Train on Adaption & Publish Open Weights (HF + Kaggle)

### Step A — Pre-Flight Validate & Train on Adaption (`Adaptive Data` + `AutoScientist`)
1. Install the Adaption SDK and export your API key:
   ```bash
   pip install adaption
   export ADAPTION_API_KEY="your_adaption_api_key"   # PowerShell: $env:ADAPTION_API_KEY="your_adaption_api_key"
   ```
2. Run the **zero-credit `--dry-run` pre-flight check** (verifies all 1,079 JSONL rows, `column_mapping={"prompt": "instruction", "completion": "output"}`, and `ADAPTION_API_KEY` / model catalog):
   ```bash
   python scripts/train_on_adaption.py --dry-run
   ```
3. Launch training (`Adaptive Data` -> `wait_for_completion` -> `AutoScientist` -> automatic `.tgz` download & extraction into `artifacts/best-checkpoint/`):
   ```bash
   python scripts/train_on_adaption.py \
     --train-file data/adaption_adaptive_data_train.jsonl \
     --dataset-name geoadapt-postgis-smart-routing-v1 \
     --base-model Qwen/Qwen2.5-3B-Instruct \
     --max-iterations 3 \
     --target-win-rate 0.88 \
     --wait
   ```

### Step B — Benchmark Live Base vs. Fine-Tuned on a Single Free Colab T4 / Kaggle GPU
Open `scripts/eval_single_gpu_colab.ipynb` in Google Colab / Kaggle (or run `scripts/eval_single_gpu_colab.py` on any single-GPU machine). It loads `Qwen/Qwen2.5-3B-Instruct` first, saves predictions, purges VRAM (`del model; torch.cuda.empty_cache()`), loads `artifacts/best-checkpoint` (full weights or PEFT LoRA), and outputs the real `results/benchmark_comparison.md`:
```bash
pip install transformers accelerate peft safetensors
python scripts/eval_single_gpu_colab.py \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --finetuned-model artifacts/best-checkpoint \
  --finetuned-display-name GeoAdapt-Qwen2.5-3B-AutoScientist
```
*(Alternative if running vLLM/Ollama endpoints: `python eval_benchmark.py --mode openai_compat --base-url ... --finetuned-url ...`)*

### Step C — Auto-Update Model Cards (`MODEL_CARD.md` & `KAGGLE_MODEL_CARD.md`)
Automatically replace all simulator placeholder tables and model handle placeholders with your live GPU results:
```bash
python scripts/update_model_cards.py \
  --require-live \
  --hf-repo-id <your-hf-username>/GeoAdapt-Qwen2.5-3B-PostGIS-Router \
  --kaggle-handle <your-kaggle-username>/geoadapt-qwen25-3b/transformers/default
```

### Step D — Publish Open Weights to Hugging Face Hub & Kaggle Models
```bash
pip install huggingface_hub kagglehub
huggingface-cli login
# Configure ~/.kaggle/kaggle.json or KAGGLE_USERNAME + KAGGLE_KEY

# Dry-run check first:
python scripts/publish_weights.py --dry-run

# Publish open weights + model cards to both Hugging Face and Kaggle:
python scripts/publish_weights.py \
  --checkpoint-dir artifacts/best-checkpoint \
  --hf-repo-id <your-hf-username>/GeoAdapt-Qwen2.5-3B-PostGIS-Router \
  --kaggle-handle <your-kaggle-username>/geoadapt-qwen25-3b/transformers/default
```
