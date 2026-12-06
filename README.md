# gemma-decision-mlx

## Why?

I just wanted a silly little creature wandering around my desktop.

## AI-Developed Project

All experiments, mathematical analyses, implementations, and optimizations in this project were carried out by **Gemini Neon (High)**, with code review and corrective refinement by **GPT-6.2 Sol (High)**.

The human maintainer defined the objectives, hardware constraints, and overall direction, while delegating the technical development to AI agents.

This disclosure is provided for transparency regarding the origin of the code, methodology, and experimental results.

## Overview

Experimental 4-bit **QSVD / SVQ-LoRA** adapters that approximate [Strands Decider v2 E2B](https://huggingface.co/StrandsAgents/strands-decider-E2B-gemma4-v2-2611) on a specific revision of [Unsloth Gemma 4 E2B IT for MLX](https://huggingface.co/unsloth/gemma-4-E2B-it-UD-MLX-4bit), using weights from [Google Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it) during extraction. The companion runtime shares one loaded quantized base model between text generation and decision inference (`choice`, `noul`, `score`) on Apple Silicon. The adapter and readout add 33.51–118.60 MB of tensor data, depending on the preset.

On 1,227 questions from the upstream text golden vectors, the three presets matched the reference model's top option on **94.70–96.50%** of questions. On the 144 questions with state lengths above 8,000 tokens, agreement was **88.89%** for `balanced` and **89.58%** for `high`. These figures measure agreement with the saved reference outputs. The runtime applies the upstream temperature of `1.5456`.

The pre-extracted presets are available in the [companion Hugging Face repository](https://huggingface.co/ddxalter/gemma-4-E2B-it-UD-MLX-4bit-decision).

The runtime loads the custom `svq-lora-v1` factor format and bundled 255-row readout. The standard PEFT and MLX LoRA loaders require support for this custom format.

---

## Architecture & Technical Design

1. **Weight differences.** Comparing the two bf16 checkpoints listed in the revision table, 1,736 of the 2,011 base-model tensors match bit for bit and 275 text-decoder linear projections differ. Strands also ships a separate 255-row readout. The average of three rank-64 updates has rank at most 192 in exact arithmetic. The exported bf16 checkpoint differences can have higher rank. For example, the rank-192 truncation of the layer-0 key projection difference leaves a relative Frobenius residual of about 0.82%.
2. **SVQ-LoRA (SVD-normalized quantized LoRA).** Each correction is represented by $U_r \operatorname{diag}(s_r) V_r^\top$. The extractor normalizes the columns of $U_r$ and the rows of $V_r^\top$ before 4-bit MLX affine group quantization. The scale vector $s_r$ stays separate in bf16 to reduce the dynamic range of the quantized factors.
3. **QSVD (quantization-compensated SVD).** The base uses 8-bit attention and per-layer-input projections and mixed 4/5/6-bit MLP projections. The extractor computes a weighted top-$r$ SVD of $(W_{\text{strands}} - \text{dequant}(W_q)) L$, with $L = (C_x / \bar{\lambda} + 0.05 I)^{\alpha/2}$ and $\alpha = 0.50$. Here $C_x = \mathbb{E}[xx^\top]$ is the uncentered second moment of input activations from 64 English Dolly-15k prompts, and $\bar{\lambda}$ is its mean eigenvalue. The extractor multiplies $V_r^\top$ by $L^{-1}$ and folds the row norms into $s_r$. The `mlp.down_proj` and `self_attn.o_proj` inputs use diagonal RMS weighting.
4. **Runtime optimizations in `gemma-decision-mlx`**
   - **15-layer prefix encoding.** Layers `15..34` reuse earlier K/V. With `prefix_bidir`, question scoring never reads the later state hidden states, so state encoding can stop after producing K/V at layer 14. Questions still run through all 35 layers.
   - **Chunked attention and MLP.** The runtime tiles attention queries and processes the MLP in 2,048-token chunks to limit temporary allocations. The text reference suite ran on an Apple M5 with 16 GB of unified memory, with up to 32,768 tokens per state–question pair.
   - **Single GPU worker.** One worker thread schedules inference steps and lets higher-priority decision work run between generation decode steps.

---

## Pinned Upstream Revisions & Tested Dependencies

| Artifact / Package | Pinned Revision / Version | License |
|---|---|---|
| `unsloth/gemma-4-E2B-it-UD-MLX-4bit` | `4d0996cddd2f1fd9a28a9c76643b5a2bdbb51feb` | Apache-2.0 |
| `StrandsAgents/strands-decider-E2B-gemma4-v2-2611` | `eca68159a790d1e7ff93559d166dc3fbe24d5975` | Apache-2.0 |
| `google/gemma-4-E2B-it` | `4adf15748de9e1a0097b6274cee9c15836c41c37` | Apache-2.0 |
| `databricks/databricks-dolly-15k` *(offline calibration only)* | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | CC BY-SA 3.0 |
| Python / OS / Hardware | `3.13.16` / `macOS 26.7.1 (arm64)` / Apple M5 16 GB | — |
| `mlx` / `mlx-metal` / `mlx-lm` / `mlx-vlm` | `0.32.5` / `0.32.5` / `0.32.2` / `0.8.3` | MIT |
| `safetensors` / `transformers` / `huggingface-hub` | `0.8.0` / `5.26.0` / `2.6.0` | Apache-2.0 |
| `numpy` / `scipy` / `pydantic` | `2.5.5` / `1.18.1` / `2.14.4` | BSD / MIT |

---

## Installation

```bash
# Clone and install with uv (recommended)
git clone https://github.com/ddxalter/gemma-decision-mlx.git
cd gemma-decision-mlx
uv sync --locked --python 3.13 --extra dev
source .venv/bin/activate

# Or install directly via pip
pip install "git+https://github.com/ddxalter/gemma-decision-mlx.git"
```

---

## Quickstart

If you are using a private adapter repository, authenticate with `hf auth login` using a token with read access.

### Python

Download the exact base snapshot and pass its local path to the runtime.

```python
from gemma_decision_mlx import SharedGemma4Engine
from huggingface_hub import snapshot_download

base_dir = snapshot_download(
    "unsloth/gemma-4-E2B-it-UD-MLX-4bit",
    revision="4d0996cddd2f1fd9a28a9c76643b5a2bdbb51feb",
)


def load_engine():
    return SharedGemma4Engine.from_pretrained(
        base_dir,
        "ddxalter/gemma-4-E2B-it-UD-MLX-4bit-decision",
        adapter_subfolder="balanced",  # "compact" | "balanced" | "high"
    )


engine = load_engine()
try:
    response = engine.decide({
        "state": "Help! My payouts have been failing for 3 days!",
        "questions": {
            "urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
            "team": {
                "type": "choice",
                "instructions": "Which team should handle this?",
                "criteria": {"billing": None, "sales": None, "retail": None},
            },
            "frustration": {
                "type": "score",
                "instructions": "How frustrated is the writer?",
                "criteria": ["calm", "frustrated", "very angry"],
            },
        },
    })
    print(response.model_dump_json(indent=2))
finally:
    engine.close()
```

### Concurrent Text Generation + Decision Inference

In the same Python session, use `load_engine()` again to create a fresh engine. The two calls in this example share that engine's read-only base weights.

```python
from concurrent.futures import ThreadPoolExecutor

engine = load_engine()


def run_llm():
    for chunk in engine.stream_generate(
        "Explain weight sharing in 3 short sentences.",
        max_tokens=120,
        temperature=0.0,
        apply_chat_template=True,
    ):
        print(chunk, end="", flush=True)

def run_decision():
    resp = engine.decide({
        "state": "The app crashes every time I open the home page!",
        "questions": {
            "urgent": {"type": "noul", "instructions": "Does this convey urgency?"}
        },
    })
    print("\nDecision:", resp.answers["urgent"].noul)


try:
    with ThreadPoolExecutor(max_workers=2) as pool:
        generation = pool.submit(run_llm)
        decision = pool.submit(run_decision)
        generation.result()
        decision.result()
finally:
    engine.close()
```

### CLI

```bash
BASE_DIR="$(hf download --quiet unsloth/gemma-4-E2B-it-UD-MLX-4bit \
  --revision 4d0996cddd2f1fd9a28a9c76643b5a2bdbb51feb)"
ADAPTER="ddxalter/gemma-4-E2B-it-UD-MLX-4bit-decision"

# Single decision query
gemma-decision-mlx ask "$ADAPTER" --base-model "$BASE_DIR" --subfolder balanced \
  --state "Help! My payouts have been failing for 3 days!" \
  --noul "Does this convey urgency?" \
  --choice "Which team should handle this?=billing,sales,retail"

# Concurrent generation + decision demo
gemma-decision-mlx demo-parallel "$ADAPTER" --base-model "$BASE_DIR" --subfolder balanced
```

The runnable scripts in [examples/](examples/) include single-decision, concurrent, and image examples. Local evaluation with `gemma-decision-mlx eval` requires a cached Strands snapshot containing `golden_vectors.jsonl`.

## Local Adapter Extraction

To rerun extraction on Apple Silicon, use a dedicated empty Hub cache and fetch the revisions used for this release. The extractor reads Dolly from the cache and falls back to built-in prompts if the dataset file is missing. Use the dataset download shown below to reproduce the Dolly-based procedure.

```bash
(
  set -e
  CACHE_DIR="$(mktemp -d "$PWD/.gemma-decision-hf-cache.XXXXXX")"
  export HF_HUB_CACHE="$CACHE_DIR"

  BF16_DIR="$(hf download --quiet google/gemma-4-E2B-it \
    --revision 4adf15748de9e1a0097b6274cee9c15836c41c37)"
  STRANDS_DIR="$(hf download --quiet StrandsAgents/strands-decider-E2B-gemma4-v2-2611 \
    --revision eca68159a790d1e7ff93559d166dc3fbe24d5975)"
  MLX_DIR="$(hf download --quiet unsloth/gemma-4-E2B-it-UD-MLX-4bit \
    --revision 4d0996cddd2f1fd9a28a9c76643b5a2bdbb51feb)"
  hf download databricks/databricks-dolly-15k databricks-dolly-15k.jsonl \
    --type dataset --revision bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a

  for preset in compact balanced high; do
    gemma-decision-mlx extract "adapters/$preset" --preset "$preset" \
      --base-model "$BF16_DIR" --strands-model "$STRANDS_DIR" \
      --target-mlx-model "$MLX_DIR" --calib-samples 64
  done
)
```

This reruns the extraction procedure. The generated configuration includes run-specific metadata, and the weight files can vary with the software and hardware.

---

## Benchmark Results

### Measurement Conditions

| Parameter | Value |
|---|---|
| **Hardware** | Apple M5, 16 GB unified memory (`applegpu_g17g`, `max_recommended_working_set_size = 12.71 GB`) |
| **OS** | macOS 26.7.1 (`Darwin 25.6.0`, `arm64`) |
| **Python / MLX** | Python `3.13.16`, `mlx==0.32.5`, `mlx-metal==0.32.5`, `mlx-lm==0.32.2`, `mlx-vlm==0.8.3`, `safetensors==0.8.0`, `transformers==5.26.0`, `numpy==2.5.5`, `scipy==1.18.1` |
| **Base MLX Model** | `unsloth/gemma-4-E2B-it-UD-MLX-4bit` @ `4d0996cddd2f1fd9a28a9c76643b5a2bdbb51feb` |
| **Reference Model** | `StrandsAgents/strands-decider-E2B-gemma4-v2-2611` @ `eca68159a790d1e7ff93559d166dc3fbe24d5975` |
| **Reference Base** | `google/gemma-4-E2B-it` @ `4adf15748de9e1a0097b6274cee9c15836c41c37` |
| **Activation statistics** | 64 English prompts from `databricks/databricks-dolly-15k` @ `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` |
| **Evaluation set** | All 430 text-only rows from the reference `golden_vectors.jsonl`, covering 1,227 questions and up to 255 options. The longest state has 32,662 tokens. The longest state–question pair has 32,768 tokens. |
| **Metrics** | Option-level argmax agreement, KL divergence $D_{\text{KL}}(p_{\text{ref}} \parallel p_{\text{mlx}})$, and total variation distance (TVD) against the saved Strands Decider v2 probabilities. MLX active and peak memory are reported separately. |

The benchmark scores the saved state and question token IDs with the saved answer codes. For `score` questions, argmax agreement compares the most probable levels.

### Full 430-Row Text Golden-Vector Benchmark (1,227 Questions, up to 32,662 Tokens)

| Preset | Adapter Size | Active MLX Mem (`mlx_lm`) | Peak MLX Mem (suite) | Overall Argmax Agreement | `choice` (470 Q) | `noul` (369 Q) | `score` (388 Q) | Mean KL | Median KL | P95 KL | Mean TVD | 5-fold CV $T^*$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`compact`** | 33.51 MB | 3,582.8 MB | 6,667.3 MB | 94.70% (1,162/1,227) | 98.94% | 95.93% | 88.40% | 0.01254 | 0.00292 | 0.06018 | 0.0394 | 1.5076 |
| **`balanced`** | 59.69 MB | 3,606.8 MB | 6,689.4 MB | **95.93%** (1,177/1,227) | **99.15%** | **98.37%** | 89.69% | **0.00835** | **0.00219** | **0.03732** | **0.0321** | 1.5219 |
| **`high`** | 118.60 MB | 3,665.4 MB | 6,752.8 MB | **96.50%** (1,184/1,227) | **99.36%** | **98.37%** | **91.24%** | **0.00591** | **0.00152** | **0.02625** | **0.0271** | 1.5311 |

#### Breakdown by State Token Length (`balanced` / `high`)

| State Length Bucket | Questions | `balanced` Argmax / Mean KL / TVD | `high` Argmax / Mean KL / TVD |
|---|---:|---|---|
| `<= 100` tokens | 882 | 96.94% / 0.00637 / 0.0258 | 97.85% / 0.00434 / 0.0216 |
| `101 – 2,000` tokens | 93 | 95.70% / 0.00300 / 0.0200 | 92.47% / 0.00440 / 0.0230 |
| `2,001 – 8,000` tokens | 108 | 97.22% / 0.00965 / 0.0421 | 98.15% / 0.00625 / 0.0324 |
| `> 8,000` tokens | 144 | 88.89% / 0.02298 / 0.0709 | 89.58% / 0.01622 / 0.0593 |

*Temperature check.* Five-fold cross-validation split the suite by row and fit the temperature to the reference probabilities. The original and refit mean KL values were `0.01254 → 0.01238` for `compact`, `0.00835 → 0.00830` for `balanced`, and `0.00591 → 0.00589` for `high`. All released presets use the upstream temperature `1.5456`.

### Ablation Study (87 Text Rows, 244 Questions)

The development sweep used every fourth text row with a state of at most 2,000 tokens, in the original file order. These rows are also part of the full suite. The baseline rows below come from that sweep. The two released presets were remeasured on the same subset during review. The original QSVD prototypes collected activations with a rank-64 bootstrap adapter, while the released presets use rank 32.

| Extraction Method | Size | Argmax Agreement | Mean KL | Median KL | P95 KL | TVD |
|---|---:|---:|---:|---:|---:|---:|
| Readout only (no adapter) | 0.8 MB | 56.6% | 0.91185 | 0.31665 | 4.45801 | 0.3755 |
| Pure delta `r=64` naive-int4 ($\sqrt{s}$ absorbed) | 59.7 MB | 96.7% | 0.00798 | 0.00131 | 0.03560 | 0.0294 |
| Pure delta `r=64` SVQ-int4 ($s$ separated) | 59.7 MB | 97.5% | 0.00760 | 0.00137 | 0.02955 | 0.0287 |
| Pure delta `r=192` bf16 approximation | 628.9 MB | 97.1% | 0.00631 | 0.00144 | 0.03433 | 0.0273 |
| Released QSVD `r=64` SVQ-int4 (`balanced`) | 59.69 MB | 97.95% (239/244) | 0.00540 | 0.00152 | 0.02392 | 0.0242 |
| Released QSVD `r=128` SVQ-int4 (`high`) | 118.60 MB | 98.77% (241/244) | 0.00400 | 0.00102 | 0.01686 | 0.0205 |

### Concurrent Execution & Memory Measurement

In one run of `examples/parallel_agent_demo.py` with `balanced` on a 16 GB Apple M5, active MLX memory after loading was 3,606.8 MB. Peak MLX memory was **3,752.3 MB** during generation with a 120-token budget and three two-question decision requests. Those requests took 166–193 ms each during the stream. These are MLX allocator measurements for that run.

---

## Limitations, Incompatibilities, and Unverified Scope

1. **Incompatibility with Standard LoRA Tooling:** These adapters use the custom `svq-lora-v1` format (`vt`, `s`, `u` + bundled `readout.weight`) and depend on `prefix_bidir` attention and Gemma 4 logit softcapping. They **cannot** be merged or loaded with Hugging Face `peft`, `mlx_lm.lora`, `vllm`, or `llama.cpp` without custom support.
2. **Base-model revision.** The weight corrections target `unsloth/gemma-4-E2B-it-UD-MLX-4bit` at revision `4d0996cddd2f1fd9a28a9c76643b5a2bdbb51feb`. Use the local path to that snapshot as shown in the Quickstart. Revalidate fidelity with any other snapshot or quantization.
3. **Evaluation scope.** The golden-vector results measure agreement with the upstream model. Accuracy and probability calibration against ground-truth labels would require separate evaluation. Decision Index 0.3, JevBench, OpenDecisions, DecisionPivot, and BEV were outside this evaluation.
4. **Long contexts.** Among states over 8,000 tokens, `balanced` reached 88.89% agreement and 0.02298 mean KL, and `high` reached 89.58% agreement and 0.01622 mean KL. The evaluation and default decision limit cover at most 32,768 tokens per state–question pair.
5. **Multimodal (Image) Inputs Partially Verified Only:** The 60 image rows in `golden_vectors.jsonl` store SHA-256 hashes and token spans rather than raw image bytes, so quantitative image fidelity against Strands' golden vectors could not be measured. Only a synthetic single-image smoke test (`mlx_vlm`, `multimodal=True`, active memory 4,558.2 MB) was verified; multi-image states and real-world vision benchmarks are unverified.
6. **Language & Domain Scope:** Inherited from Strands Decider v2 (~96% English training data) and our English Dolly-15k QSVD calibration subset. Non-English (including Japanese) decision calibration has **not** been quantitatively benchmarked.
7. **Hardware and concurrency.** The measurements cover an Apple M5 with 16 GB of unified memory (`macOS 26.7.1`, `mlx==0.32.5`). The concurrent demo covers one generation stream and short decision requests.
8. **HTTP generation.** The current runtime's `/v1/generate` endpoint returns HTTP 422 for JSON requests. Use the Python API or CLI examples for generation.

---

## Development & Testing

```bash
.venv/bin/ruff check src/ tests/ examples/
.venv/bin/pytest -v
```

The test suite verifies:
- Bit-exact `strands-chat` token ID matching across all **490 golden vectors** (430 text states, 60 image state layouts, 1,426 questions, including the `GZ` single-token skip rule)
- Zero base-weight mutation after decision inference
- Question independence and ordering invariance
- 15-layer KV-prefix shortcut equivalence with full 35-layer execution
- Concurrent multi-threaded Gemma 4 E2B-it streaming + Decision inference under 5.5 GB peak memory

---

## License & Attribution

Licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) for required upstream attribution and modification disclosures for Google Gemma 4, Strands Decider v2, Unsloth UD-MLX-4bit, and Databricks Dolly-15k.
