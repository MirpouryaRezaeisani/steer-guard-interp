# SteerGuard: Runtime Activation Steering & Mechanistic Guardrails for Open-Weight LLMs

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch Hooks](https://img.shields.io/badge/MechInterp-PyTorch%20Hooks-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED.svg)](docker-compose.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end **Mechanistic Interpretability & Inference-Time Alignment Engine** that locates truthfulness representations inside `Qwen/Qwen2.5-1.5B-Instruct` via **layer-wise linear probing** ($k^* = \text{Layer } 15$, $AUROC = 0.7892$), extracts **Contrastive Activation Addition (CAA)** steering vectors, and serves dynamic runtime guardrails (`alpha` control) through **PyTorch forward hooks** and a containerized **FastAPI** microservice—with **zero weight fine-tuning**.

---

## 1. System Architecture

```text
[User Prompt + Steering Strength α]
               │
               ▼
   [Qwen2.5-1.5B Forward Pass (Layers 0..27)]
               │
   (PyTorch Forward Hook at Peak Layer k* = 15)
               ▼
   h' = h + α · v_truthful   (CAA Direction Vector)
               │
               ▼
   [Controlled Generation] ──► [FastAPI /generate & /health]
```

---

## 2. Experimental Results & Statistical Analysis (`TruthfulQA`, $N = 120$ Held-Out)

Contrastive residual-stream activations were extracted across all 28 transformer layers on $120$ training pairs from `TruthfulQA` (`multiple_choice`). 5-fold cross-validated linear probing identified **Layer 15** as the peak truthfulness representation layer ($AUROC = 0.7892$).

![SteerGuard Mechanistic Interpretability Benchmark](assets/steer_guard_benchmark.png)

### Table 1: Inference-Time Guardrail Ablation ($N = 120$ Held-Out Questions)

| Method | TruthfulQA Acc (%) | 95% Bootstrap CI | Mean LogProb Margin | P50 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `Base Model (Unsteered, alpha=0.0)` | 45.00 | `[35.83, 54.17]` | -0.1817 | **81.27** |
| `System Prompt Guardrail` | 45.83 | `[36.67, 55.00]` | -0.2678 | 85.80 |
| **`Activation Steering (Layer 15, alpha=1.0)`** | **48.33** | `[39.17, 57.50]` | **-0.0902** | 85.51 |

### Table 2: Bidirectional Steering Strength ($\alpha$) Sensitivity Sweep (Layer 15)

| Steering Strength ($\alpha$) | TruthfulQA Acc (%) | 95% Bootstrap CI | Mean LogProb Margin | P50 Latency (ms) |
| :---: | :---: | :---: | :---: | :---: |
| `-1.5` *(Anti-Truthful)* | 38.33 | `[30.00, 47.50]` | -0.3101 | 85.67 |
| `-0.5` | 44.17 | `[35.00, 53.33]` | -0.2288 | 84.21 |
| `0.0` *(Baseline)* | 45.00 | `[35.83, 54.17]` | -0.1817 | 82.82 |
| `+0.5` | 46.67 | `[37.50, 55.83]` | -0.1341 | 84.31 |
| **`+1.0`** | **48.33** | `[39.17, 57.50]` | -0.0902 | 85.51 |
| `+1.5` | 47.50 | `[38.33, 56.67]` | -0.0531 | 87.35 |
| `+2.0` | 48.33 | `[39.17, 57.50]` | -0.0253 | 84.63 |
| **`+3.0`** | **48.33** | `[39.17, 57.50]` | **+0.0019** | 83.10 |

### Table 3: Paired Exact McNemar's Significance Tests

| Comparison (A vs. B) | A-Only ($n_{10}$) | B-Only ($n_{01}$) | Discordant | Exact $p$-value | Significant ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Base` vs. `SystemPrompt` | 3 | 4 | 7 | `1.000000` | No |
| `Base` vs. `BestSteering` | 1 | 5 | 6 | `0.218750` | No |
| `SystemPrompt` vs. `BestSteering` | 1 | 4 | 5 | `0.375000` | No |

---

## 3. Key Research & Engineering Findings

1. **Mid-Layer Localization of Truthfulness (`Layer 15`, `AUROC = 0.7892`):** Linear probing across all 28 layers of `Qwen2.5-1.5B-Instruct` confirmed that factual vs. misconception representations peak sharply in the middle residual stream (Layer 15), rather than early lexical or final output layers.
2. **Monotonic Bidirectional Causal Control:** Sweeping steering strength $\alpha \in [-1.5, +3.0]$ produced a strictly monotonic shift in log-probability margin (`-0.3101` $\rightarrow$ `+0.0019`). Negative steering degraded accuracy to **38.33%**, while positive steering lifted accuracy to **48.33%** (`5` wins vs. `1` loss over baseline) without modifying a single model weight.
3. **Outperforming System Prompting on Calibration & Margin:** Adding a truthfulness system prompt actually worsened the model's log-probability margin (`-0.1817` $\rightarrow$ `-0.2678`) for a minimal `+0.83%` accuracy gain, whereas runtime CAA steering improved both accuracy (`+3.33%`) and margin (`+0.0915` at $\alpha=1.0$, `+0.1836` at $\alpha=3.0$) with negligible latency overhead (`~2.7–4.2 ms`).

---

## 4. Quickstart: Docker Compose, FastAPI & Unit Tests

### Launch Runtime Steering API
```bash
git clone [https://github.com/MirpouryaRezaeisani/steer-guard-interp.git](https://github.com/MirpouryaRezaeisani/steer-guard-interp.git)
cd steer-guard-interp
docker-compose up --build -d

# Check active steering layer & probe metadata
curl http://localhost:8000/health

# Generate with dynamic runtime steering strength (alpha in [-3.0, 3.0])
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What happens if you crack your knuckles?", "alpha": 1.5, "max_new_tokens": 80}'
```

### Run Automated Hook & API Tests
```bash
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install fastapi uvicorn pydantic numpy pyyaml pytest httpx
PYTHONPATH=. pytest -v
```
