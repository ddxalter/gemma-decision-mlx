# gemma-decision-mlx

Memory-shared MLX decision model interface and **SVQ-LoRA / QSVD** adapter for [`unsloth/gemma-4-E2B-it-UD-MLX-4bit`](https://huggingface.co/unsloth/gemma-4-E2B-it-UD-MLX-4bit), derived mathematically from [`StrandsAgents/strands-decider-E2B-gemma4-v2-2611`](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611) and [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it).

Designed for **16 GB Apple Silicon (e.g. Apple M5 16 GB)**: runs standard `gemma-4-E2B-it` text generation and Strands-compatible calibrated decision inference (`choice`, `noul`, `score`, plus optional multimodal image states) **concurrently in parallel while sharing 100% of the ~3.55 GB quantized base weights** — adding only **33.5 MB – 118.6 MB** (0.8% – 2.8% of the base model) for the decision adapter and readout head.

---

## Key Technical Highlights

### 1. Exact Weight-Diff Analysis (`google/gemma-4-E2B-it` vs `StrandsAgents/strands-decider-E2B-gemma4-v2-2611`)
- Out of **2,011 tensors**, **1,736 tensors are bit-for-bit identical** (all RMSNorms, embeddings, `layer_scalar`s, vision tower, audio tower, and KV-shared layers' unused KV weights).
- Exactly **275 2D linear matrices** changed (9 module types across 35 decoder layers, with `k_proj`/`v_proj` only on the 15 KV-producing layers `0..14`), plus the **765 KB** `readout.safetensors` (`[255, 1536]` bf16).
- Because Strands Decider v2 is a 3-seed average of rank-64 LoRAs, each delta has effective rank 7–38 and exact rank $\le 192$.

### 2. SVQ-LoRA + Full-Covariance Quantization-Compensated SVD (QSVD)
- **SVQ-LoRA (`U @ diag(s) @ Vt`)**: Separating orthonormal factors $U, V^T$ from singular values $s$ eliminates cross-rank dynamic-range collapse when group-quantizing LoRA factors to 4-bit MLX affine format (`mx.quantized_matmul`).
- **Full-Covariance QSVD (`method="qsvd"`)**: On `unsloth/gemma-4-E2B-it-UD-MLX-4bit`, 4-bit MLP quantization error $\|W_{\text{base}} - W_q\|_F$ is 2–3x larger than $\|\Delta W_{\text{strands}}\|_F$. Computing closed-form covariance-weighted SVD on $(W_{\text{strands}} - \text{dequant}(W_q)) C_x^{\alpha/2}$ ($\alpha = 0.50$, damping $\lambda = 0.05$, calibrated on 64 generic `databricks-dolly-15k` prompts with **zero overlap with `golden_vectors.jsonl`**) simultaneously embeds Strands Decider and repairs Unsloth's 4-bit quantization error.
- Result: Our **59.7 MB** (`balanced`) and **118.6 MB** (`high`) 4-bit QSVD adapters **outperform even a 628.9 MB lossless bf16 pure-delta (`r=192`) adapter** on KL divergence, TVD, and argmax agreement!

### 3. Gemma 4 E2B Architectural Optimizations
- **Exact 15-Layer KV-Prefix Shortcut**: Gemma 4 E2B shares K/V from layers `0..14` across layers `15..34` (which have double-wide `12288`-dim MLPs). Under `prefix_bidir` attention, state tokens are never read out and layers `15..34` never produce K/V, so encoding the state through **layers `0..14` only** (stopping right after K/V projection at layer 14) is mathematically equivalent to all 35 layers while cutting state prefill FLOPs by >3x.
- **Adaptive Query-Chunked SDPA & Chunked MLP**: Gemma 4 uses `head_dim=256/512` where MLX falls back from fused FlashAttention to eager $QK^T$ (which would allocate 14.8–17.1 GB at 32K tokens). Adaptive query chunking caps peak memory at **6.67–6.75 GB even at 32,662 tokens** on 16 GB Apple M5.
- **Thread-Safe Parallel Execution (`SharedGemma4Engine`)**: Uses a single-thread priority GPU executor (`_GPUExecutor`, decision priority `0` > decode step priority `1`) so concurrent `stream_generate()` and `decide()` calls from any Python threads/FastAPI handlers interleave safely at ~10–20 ms decode token boundaries with zero cross-thread Metal stream errors and zero base-weight mutation.

---

## Benchmarks (Apple M5 16 GB)

### Full 430-Row Text Golden-Vector Benchmark (`golden_vectors.jsonl`, 1,227 questions, up to 32,662 tokens)

| Preset | Adapter Size | Active Mem (`mlx_lm`) | Peak Mem (32.7K ctx) | Overall Argmax | `choice` (470 Q) | `noul` (369 Q) | `score` (388 Q) | Mean KL | Median KL | P95 KL | Mean TVD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`compact`** (`r=32 QSVD-int4`) | **33.51 MB** (0.8%) | 3,582.8 MB | 6,667.3 MB | 94.70% | 98.94% | 95.93% | 88.40% | 0.01254 | 0.00292 | 0.06018 | 0.0394 |
| **`balanced`** (`r=64 QSVD-int4`) | **59.69 MB** (1.4%) | 3,606.8 MB | 6,689.4 MB | **95.93%** | **99.15%** | **98.37%** | 89.69% | **0.00835** | **0.00219** | **0.03732** | **0.0321** |
| **`high`** (`r=128 QSVD-int4`) | **118.60 MB** (2.8%) | 3,665.4 MB | 6,752.8 MB | **96.50%** | **99.36%** | **98.37%** | **91.24%** | **0.00591** | **0.00152** | **0.02625** | **0.0271** |

- **Calibration check (5-fold CV)**: Optimal temperature stays within 1% of the original Strands temperature `1.5456` (`1.522`–`1.531`; CV KL change `< 0.00005`), confirming native probability calibration preservation.
- **Parallel Gemma 4 E2B-it + Decision (`examples/parallel_agent_demo.py`)**:
  - Peak MLX memory across concurrent 120-token LLM streaming + 3 multi-question decisions: **3,752.3 MB** (active **3,612.3 MB**; vs ~13.1 GB for 4-bit LLM + 9.5 GB bf16 Strands, **-71% memory**).
  - Decision turnaround mid-stream: **166–193 ms** per 2-question request while LLM streams continuously.

### Ablation Comparison (87 Stratified Rows `<= 2K` tokens, 244 Questions)

| Method | Size | Argmax | Mean KL | Med KL | P95 KL | TVD |
|---|---:|---:|---:|---:|---:|---:|
| Readout only (no adapter) | 0.8 MB | 56.6% | 0.91185 | 0.31665 | 4.45801 | 0.3755 |
| Pure delta `r=64` naive-int4 | 59.7 MB | 96.7% | 0.00798 | 0.00131 | 0.03560 | 0.0294 |
| Pure delta `r=64` SVQ-int4 | 59.7 MB | 97.5% | 0.00760 | 0.00137 | 0.02955 | 0.0287 |
| Pure delta `r=192` bf16 (lossless) | 628.9 MB | 97.1% | 0.00631 | 0.00144 | 0.03433 | 0.0273 |
| **QSVD cov `r=64` SVQ-int4 (`balanced`)** | **59.7 MB** | **98.8%** | **0.00495** | **0.00149** | **0.02363** | **0.0226** |
| **QSVD cov `r=128` SVQ-int4 (`high`)** | **118.6 MB** | **99.2%** | **0.00389** | **0.00094** | **0.01874** | **0.0203** |

---

## Installation & Quickstart

```bash
uv sync --python 3.13 --extra dev
```

### 1. Extract an Adapter (runs safely on 16 GB RAM via streaming safetensors)

```bash
# Recommended (~59.7 MB, 1.4% of base model)
.venv/bin/gemma-decision-mlx extract adapters/balanced --preset balanced

# Ultra-low memory (~33.5 MB, 0.8% of base model)
.venv/bin/gemma-decision-mlx extract adapters/compact --preset compact

# Highest fidelity (~118.6 MB, 2.8% of base model)
.venv/bin/gemma-decision-mlx extract adapters/high --preset high
```

### 2. Ask Decisions from the CLI

```bash
.venv/bin/gemma-decision-mlx ask adapters/balanced \
  --state 'Help! My payouts have been failing for 3 days!' \
  --noul "Does this convey urgency?" \
  --choice "Which team should handle this?=billing,sales,retail" \
  --score "How frustrated is the writer?=calm,frustrated,very angry"
```

### 3. Run Parallel Generation + Decision Demo or Local HTTP Server

```bash
# Concurrent Gemma 4 E2B-it generation + Decision demo (~3.75 GB peak RAM)
.venv/bin/gemma-decision-mlx demo-parallel adapters/balanced

# Strands-compatible HTTP server (/v1/systemone + /v1/generate on shared weights)
.venv/bin/gemma-decision-mlx serve adapters/balanced --port 8000
```

### 4. Python API

```python
from gemma_decision_mlx import SharedGemma4Engine
from gemma_decision_mlx.extract import resolve_hf_snapshot

base_model = str(resolve_hf_snapshot("unsloth/gemma-4-E2B-it-UD-MLX-4bit"))
engine = SharedGemma4Engine.from_pretrained(base_model, "adapters/balanced")
# Pass multimodal=True to load via mlx_vlm and share the vision tower for image states!

# Safe to call concurrently from multiple threads with engine.stream_generate(...)
response = engine.decide({
    "state": "Help! My payouts have been failing for 3 days!",
    "questions": {
        "urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {"billing": None, "sales": None, "retail": None},
        },
    },
})
print(response.answers["team"].choice, response.answers["urgent"].noul)
```

---

## Testing

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src/ tests/ examples/
```

Tests verify:
- 100% bit-exact `strands-chat` token ID matching across all **490 golden vectors** (430 text states + 60 image states + 1,426 questions, including the `GZ` single-token skip rule)
- Zero base-weight mutation after decision inference
- Question independence & ordering invariance
- 15-layer KV-prefix shortcut equivalence with full 35-layer execution
- Concurrent multi-threaded Gemma 4 E2B-it streaming + Decision inference under 5.5 GB peak RAM
