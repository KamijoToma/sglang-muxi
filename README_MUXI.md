# SGLang for MetaX / HPCC (Mars X203)

`sglang-muxi` is a maintained MetaX/HPCC (`Mars X203` 64 GiB HBM2e, `torch+mars`, Mars Triton `3.0.0`, `PyHCCL`) fork of [sgl-project/sglang](https://github.com/sgl-project/sglang), starting from upstream commit `28053272` with clean layered patches for **Qwen4-35B-A3B** Day-0 serving, PyHCCL CUDA Graph execution, tuned Triton attention/MoE/linear-attention kernels, and opt-in online `W8A16` MoE quantization.

---

## Key Features & Changes vs Upstream

1. **MetaX / HPCC Backend Integration (`is_metax()`)**:
   - Unified platform detection `is_metax()` in [`sglang.srt.utils.device`](python/sglang/srt/utils/device.py).
   - Automatic `/opt/hpcc/lib/libhccl.so` resolution and HCCL symbol aliasing inside [`pynccl_wrapper.py`](python/sglang/srt/distributed/device_communicators/pynccl_wrapper.py), enabling CUDA-Graph-safe `PyHCCL` AllReduce across full-mesh MarsLink.
   - Safe pure-Python/Triton fallbacks where `nvcc` or compiled `sgl_kernel` extensions are unavailable (`argmax_jit.py`, `spec_tree.py`, `qsa_indexer.py`, `hyperconnection.py`, `eagle_worker_v2.py`), plus `pin_memory=True` pinned host allocation for PLE offload tables (`qwen4_exp_ple_table.py`).
   - Mars Triton `3.0.0` compiler compatibility fixes (`fused_moe_triton_kernels.py`, `moe_fused_gate.py`, `elementwise.py`), including a `tl.cumsum`-free `track_mamba_state_if_needed_mars_kernel` in [`mamba_state_scatter_triton.py`](python/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py) to prevent Mamba state corruption / memory faults at `2048`-step checkpoints.

2. **Qwen4-Exp Day-0 Model & Tool/Reasoning Serving**:
   - Ported `Qwen4ExpForConditionalGeneration` (30 GDN layers + 10 QSA layers, 256-expert MoE, HyperConnection, PLE N-gram offload, Hybrid GDN+QSA RadixCache, and `NEXTN` MTP speculative decoding) aligned with upstream PR `#55182`.
   - Built-in `qwen4` XML parallel tool-call detector (`qwen4_detector.py`) and thinking parser (`reasoning_parser.py`).

3. **MetaX X203 Triton Kernels & Tuned Configs**:
   - **QSA Coalesced Sparse Decode (`sparse_attn.py`)**: Symmetric `[BLOCK_N, BLOCK_D]` contiguous K/V loads + `tl.trans(keys)`, `tl.constexpr` strides, Mars `num_splits` schedule, and `SINGLE_STAGE` bypass (`0.587 ms` / `10` layers at `B=1, L=1907`).
   - **QSA MQA (`mqa.py`) & GPU-Vectorized TopK (`fast_topk.py`)**: CUDA-Graph-safe `fast_topk` without host `.tolist()` synchronization + Triton MQA decode.
   - **Pure-Triton `moe_align_block_size` (`moe_align_block_size.py`) & `Mars_03` MoE Configs**: Eliminates PyTorch fallback stalls and bundles tuned BF16 & W8A16 configs under `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_0_0/`.
   - **GDN Decode Schedule (`fused_recurrent.py`)**: Batch-adaptive `(BV, num_warps, num_stages)` schedule (`1.08–1.26×` in BF16 and `1.47–1.99×` in FP32 across 30 GDN layers).

4. **Opt-In Online W8A16 MoE Quantization (`SGLANG_MARS_ONLINE_MOE_QUANT=w8a16`)**:
   - Compresses routed MoE expert weights to per-channel INT8 at load time inside [`unquant.py`](python/sglang/srt/layers/quantization/unquant.py), cutting per-GPU weight memory by **41.7%** (`34.05 GB -> 19.83 GB` at `TP=2`), expanding BF16 KV capacity by **+88.9%** (`~927K–999K -> 1.75M` tokens), and preserving cosine similarity `0.99989`. Off by default (preserves standard BF16 path when unset).

---

## Requirements & Environment Setup

Tested software stack on MetaX X203 (64 GiB HBM2e):
- HPCC `3.5.3.18` (KMD `3.6.11`), PyTorch `2.6.0+mars3.5.3.9`, Mars Triton `3.0.0`, Python `3.12`
- `transformers >= 5.19.0`, `safetensors >= 0.8.0`, `tiktoken`, `numpy == 1.26.4`, `loguru`, `xgrammar`, `pybase64`

Recommended environment variables:

```bash
export PYTHONPATH="/path/to/sglang-muxi/python:${PYTHONPATH:-}"
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export SGLANG_GDN_CHUNK_H_NUM_STAGES=1
export SGLANG_IS_FLASHINFER_AVAILABLE=false
export SGLANG_OPT_DFLASH_FUSED_CANDIDATE_AG=0
export SGLANG_DISABLE_LAZY_COMPACTION=0
export SGLANG_NCCL_SO_PATH=/opt/hpcc/lib/libhccl.so
export OMP_NUM_THREADS=1
```

---

## Launching Qwen4-35B-A3B

### 1. `TP=2` High-Throughput Serving (BF16)

```bash
HIP_VISIBLE_DEVICES=0,1 python3 -m sglang.launch_server \
  --model-path /path/to/Qwen4-35B-A3B \
  --chat-template /path/to/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja \
  --trust-remote-code \
  --language-model-only \
  --dtype bfloat16 \
  --kv-cache-dtype bfloat16 \
  --mamba-ssm-dtype bfloat16 \
  --tp-size 2 \
  --mem-fraction-static 0.88 \
  --cuda-graph-backend-decode full \
  --cuda-graph-backend-prefill disabled \
  --cuda-graph-max-bs-decode 128 \
  --enforce-disable-flashinfer-allreduce-fusion \
  --ple-offload-embedding \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --host 0.0.0.0 --port 30000
```

### 2. Low-Latency Single-Stream (`TP=2` + MTP `NEXTN` + Optional Online W8A16)

```bash
SGLANG_MARS_ONLINE_MOE_QUANT=w8a16 \
HIP_VISIBLE_DEVICES=0,1 python3 -m sglang.launch_server \
  --model-path /path/to/Qwen4-35B-A3B \
  --chat-template /path/to/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja \
  --trust-remote-code --language-model-only \
  --dtype bfloat16 --kv-cache-dtype bfloat16 --mamba-ssm-dtype bfloat16 \
  --tp-size 2 --mem-fraction-static 0.88 \
  --cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled \
  --cuda-graph-max-bs-decode 32 --max-running-requests 64 \
  --max-mamba-cache-size 1024 \
  --enforce-disable-flashinfer-allreduce-fusion \
  --ple-offload-embedding \
  --speculative-algorithm NEXTN --speculative-num-steps 1 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 2 \
  --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --host 0.0.0.0 --port 30000
```

### 3. Production Tips
- **Mixed prefill/decode latency isolation**: add `--enable-mixed-chunk` to keep worst-case inter-token latency under `1 s` (`968.8 ms` at `C=32` vs `17.2–18.6 s` without mixed chunking).
- **Zero host pinned-RAM dependence**: use `--tp-size 4 --no-ple-offload-embedding` (`27.12 GB` weights/GPU including HBM PLE + `1.12M` KV tokens).

---

## Verified Benchmark Summary (Qwen4-35B-A3B on MetaX X203)

Workload: short prompts (`18–34` in / `128` out) and `bfcl` (`1,907` in / `128` out; RadixCache hits `1,856` prefix tokens = `97.3%`).

| Configuration | GPUs | Weight / KV Pool | Single-Stream Decode (`bfcl`) | Peak Steady Decode Agg | Notes |
|---|---:|---|---:|---:|---|
| `TP=2` Eager (baseline) | 2 | `34.05 GB` / `749K` tok | `5.04–5.27 tok/s` | `36.40` (E2E @ `C=8`) | Host launch overhead |
| `TP=2` Full CG + QSA v2 (`P0`) | 2 | `34.05 GB` / `999K` tok | `62.25 tok/s` | **`2,739.20 tok/s`** (`B=128`) | GPU Util `95%`, `222 W` |
| `TP=2` GDN Tune + MTP `steps=1` (`P3`) | 2 | `34.05 GB` / `513K` tok | **`85.52–87.00 tok/s`** | `1,055.68 tok/s` (`B=32`) | Mean `accept_len = 1.90` |
| `TP=2` W8A16 + MTP `steps=1` (`P4`) | 2 | **`19.84 GB`** / **`1.29M`** tok | **`82.88–83.63 tok/s`** | **`1,352.32 tok/s`** (`B=32`) | `2.52×` MTP KV pool; 5-way BFCL `tool_calls` |
| `TP=2` W8A16 High-Batch (`P4`) | 2 | **`19.83 GB`** / **`1.75M`** tok | — | `2,393.60` (`B=204` active) | `+88.9%` KV pool vs `P2` |
| `TP=4` HBM PLE (`Wave 2`) | 4 | `27.12 GB` / `1.12M` tok | `61.57 tok/s` | `295.46` (E2E @ `C=32 cold`) | Prefill up to `4.5K tok/s`; zero host PLE |
| `DP=4 × TP=2` (`P1-A`) | 8 | `4×` independent pools | — | **`3,235.84 tok/s`** (`B_tot=512`) | Host Python scheduler contention bound |

---

## Known Limitations

- `--cuda-graph-backend-prefill disabled` is required because `PrefillCudaGraphRunner` imports `sgl_kernel.weak_ref_tensor` (not yet built on HPCC); this also blocks multi-node/multi-rank `--attn-dp-size + --ep-size` init.
- `--speculative-num-steps >= 2` currently raises `AttributeError: 'tuple' object has no attribute 'dtype'` in Mars Triton `3.0.0` at `qsa/graph_metadata.py:launch_draft_graph_metadata` (`steps=1` runs cleanly).
- Native FP8 GEMM (`tl.dot` on `float8_e4m3fn`) is unsupported by Mars Triton `3.0.0` LLVM lowering.
