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
   - Built-in `qwen4` XML parallel tool-call detector (`qwen4_detector.py`) and thinking parser (`reasoning_parser.py`), with `serving_chat.py` preserving special-token delimiters (`</think>`) for `qwen4` so OpenAI `/v1/chat/completions` cleanly separates `reasoning_content` and `content` across both streaming and non-streaming clients.

3. **MetaX X203 Triton Kernels & Tuned Configs**:
   - **QSA Coalesced Sparse Attention & Triton MQA (`sparse_attn.py`, `mqa.py`, `fast_topk.py`)**:
     - Decode: symmetric `[BLOCK_N, BLOCK_D]` contiguous K/V loads + `tl.trans(keys)`, Mars `num_splits` schedule (`0.587 ms` / `10` layers at `B=1, L=1907`), and **Split-N parallel 4-pass radix `fast_topk`** (`>4096` columns), cutting 200K 10-layer `fast_topk` latency **`4.95–6.55×`** (`7.75–7.92 ms -> 1.21–1.60 ms`).
     - Prefill: coalesced `[BLOCK_N, HEAD_DIM]` K loads + `(16, 2, 1)` MetaX config in `_sparse_gqa_prefill` / `_sparse_gqa_chunk_prefill` (**`7.54×`**, `149.0 -> 19.8 ms/layer` at `M=4096, L=37.6K`), plus pure-Triton BF16 `triton_qsa_mqa_prefill` replacing the PyTorch FP32 `einsum` fallback (**`9.6–11.0×`** at `37.6K–100K`).
   - **Pure-Triton `moe_align_block_size` (`moe_align_block_size.py`), `Mars_03` MoE Configs, and Sparse CUDA Graph Schedule (`cuda_graph_hook.py`)**: Eliminates PyTorch alignment fallbacks, bundles tuned BF16 & W8A16 configs under `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_0_0/` (including `M=8` DFlash2 block-verify tuning), and defaults MetaX decode CUDA graph capture to sparse powers of two (`1, 2, 4, ..., max_bs`), cutting resident HPCC threads per rank by **64%** (`1,727 -> 622`) and eliminating 64-vCPU container CFS throttling (`71% -> 0%`).
   - **GDN Decode & Verify Schedule (`fused_recurrent.py`, `fused_sigmoid_gating_recurrent.py`)**: Batch-adaptive `(BV, num_warps, num_stages)` decode schedule (`1.08–1.26×` in BF16 and `1.47–1.99×` in FP32 across 30 GDN layers), plus MetaX `target_verify` tuning (`BV=4/8, num_warps=1`: **`2.70×` at `T=4`**, **`3.33×` at `T=8`** across 30 GDN layers).
   - **DFlash2 on MetaX (`dflash.py`, `dflash_utils.py`, `dflash_worker_v2.py`, QSA pending ring)**: Sizes QSA pending ring via `qsa_pending_ring_size`, routes `candidate_topk` under TP through pure-Triton `topk_packed` + `merge_candidates` (`merge_candidates_fused`), and guards unsupported FlashInfer sampling/mid-serving aux graph paths (`_use_aux_graph` disabled on MetaX to avoid `hcblas` ATU faults on `bs>=2`).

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

### 3. Long-Context Coding-Agent Serving (`10K–200K+`, W8A16)

For real long-context tool-calling coding agents, reserve activation memory headroom alongside `W8A16` so chunked prefill inside `Qwen4ExpPLEGroupedNorm` never hits fragmentation/activation OOM:

```bash
SGLANG_MARS_ONLINE_MOE_QUANT=w8a16 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0,1 HIP_VISIBLE_DEVICES=0,1 python3 -m sglang.launch_server \
  --model-path /path/to/Qwen4-35B-A3B \
  --chat-template /path/to/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja \
  --trust-remote-code --language-model-only \
  --dtype bfloat16 --kv-cache-dtype bfloat16 --mamba-ssm-dtype bfloat16 \
  --tp-size 2 --mem-fraction-static 0.78 \
  --chunked-prefill-size 4096 --max-prefill-tokens 8192 \
  --cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled \
  --cuda-graph-bs-decode 1 2 4 8 16 32 64 128 204 \
  --max-mamba-cache-size 1024 --max-running-requests 256 \
  --enforce-disable-flashinfer-allreduce-fusion \
  --enable-cache-report \
  --ple-offload-embedding \
  --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --host 0.0.0.0 --port 30000
```

### 4. Long-Context Speculative Coding-Agent (`TP=2` W8A16 + DFlash2 `block=8`)

```bash
SGLANG_MARS_ONLINE_MOE_QUANT=w8a16 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
SGLANG_OPT_DFLASH_AUX_GRAPH=0 \
CUDA_VISIBLE_DEVICES=0,1 python3 -m sglang.launch_server \
  --model-path /path/to/Qwen4-35B-A3B \
  --chat-template /path/to/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja \
  --trust-remote-code --language-model-only \
  --dtype bfloat16 --kv-cache-dtype bfloat16 --mamba-ssm-dtype bfloat16 \
  --tp-size 2 --mem-fraction-static 0.80 \
  --chunked-prefill-size 4096 --max-prefill-tokens 8192 \
  --cuda-graph-backend-decode full --cuda-graph-backend-prefill disabled \
  --cuda-graph-bs-decode 1 2 4 8 16 32 \
  --max-running-requests 64 --max-mamba-cache-size 1024 \
  --enforce-disable-flashinfer-allreduce-fusion \
  --enable-cache-report \
  --ple-offload-embedding \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /path/to/Qwen4-35B-A3B-Dflash2 \
  --speculative-draft-attention-backend triton \
  --speculative-dflash-block-size 8 --speculative-num-draft-tokens 8 \
  --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --host 0.0.0.0 --port 30000
```

### 5. Production Tips
- **Enable `--enable-cache-report` for agent harnesses**: Without `--enable-cache-report`, RadixCache hits still accelerate prefill server-side (`88–99%`), but OpenAI `usage.prompt_tokens_details.cached_tokens` reports `0` to coding-agent clients.
- **Avoid mid-serving DFlash aux CUDA graphs on MetaX**: Keep `SGLANG_OPT_DFLASH_AUX_GRAPH=0` (`_use_aux_graph` is also guarded by `not _is_metax`), because lazy aux-graph capture on temporary streams at `bs >= 2` can trigger `hcblas` ATU faults (`xnack(0x8)`).
- **Avoid HPCC thread-explosion CFS throttling**: MetaX HPCC spawns ~51 persistent threads per captured CUDA graph; capturing 30 dense graphs hits container 64-vCPU CFS limits (`71%` throttled idle time). `sglang-muxi` now defaults MetaX decode graphs to sparse powers of two (`~6–9` graphs), cutting capture time **3.94×** (`187.3s -> 47.5s`) and restoring single-stream 10K decode from `20.2` to **`61.4 tok/s`** while keeping `bs=204` headroom.
- **Long-prompt activation headroom**: `--mem-fraction-static 0.78` + `--chunked-prefill-size 4096 --max-prefill-tokens 8192` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` leaves **`~10.8 GB`** free GPU memory after CUDA graph capture (vs `1.85 GB` at `0.88`) while still allocating **`1,151,680` KV tokens** under W8A16 (`200K` context uses only `17%` of the pool).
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

### Incremental Coding-Agent Context Scaling (`10K -> 200K`, `TP=2` W8A16 + 9 Sparse Graphs)

Multi-turn tool-calling agent session (`chunked_prefill_size=4096`, `1,151,680` total KV tokens, streaming `/v1/chat/completions`, `256` output tokens per turn):

| Stage | Turn | Prompt Tokens | RadixCache Prefix Hit | New Tokens | `TTFT` | Effective Prefill | Single-Stream Decode | `ITL P50` | KV Pool / VRAM (`MiB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **10K** | `append` | `10,250` | `576` (`5.6%`) | `9,674` | `5.63 s` | **`1,718.8 tok/s`** | **`61.36 tok/s`** | `16.63 ms` | `1%` / `54,442` |
| **10K** | `followup` | `10,410` | **`10,240` (`98.4%`)** | `170` | `0.49 s` | — | **`61.22 tok/s`** | `16.37 ms` | `1%` / `54,444` |
| **50K** | `append` | `50,663` | `10,496` (`20.7%`) | `40,167` | `21.07 s` | **`1,906.0 tok/s`** | **`55.68 tok/s`** | `18.04 ms` | `4%` / `55,244` |
| **50K** | `followup` | `50,953` | **`50,688` (`99.5%`)** | `265` | `0.80 s` | — | **`56.52 tok/s`** | `18.01 ms` | `4%` / `55,244` |
| **100K** | `append` | `99,885` | `50,944` (`51.0%`) | `48,941` | `26.77 s` | **`1,828.1 tok/s`** | **`49.96 tok/s`** | `19.66 ms` | `9%` / `55,246` |
| **100K** | `followup` | `100,177` | **`100,096` (`99.9%`)** | `81` | `0.58 s` | — | **`50.82 tok/s`** | `19.40 ms` | `9%` / `55,246` |
| **200K** | `append` | `199,466` | `100,160` (`50.2%`) | `99,306` | `58.25 s` | **`1,704.9 tok/s`** | **`42.32 tok/s`** | `23.51 ms` | `17%` / `55,266` |
| **200K** | `followup` | `199,758` | **`199,680` (`99.96%`)** | `78` | **`0.61 s`** | — | **`42.72 tok/s`** | `23.64 ms` | **`17%`** / `55,266` |

### Speculative Decoding & Prefill Scaling (`10K -> 200K`, `TP=2` W8A16 + Stacked MetaX Opts)

1. **Decode `10K -> 200K` (`Split-N fast_topk` + `GDN verify` + `MoE M=8` + `DFlash2 fused candidates`)**:
   - **DFlash2 (`block=8`)**: step latency `ITL P50` dropped at `200K` from `41.33 / 41.46 ms` to **`31.53 / 32.03 ms`** (`-9.43 to -9.80 ms`, nearly flat from `29.76 ms` at `10K`); `200K` client decode reached **`140.72` (append, `acc=3.52`) / `173.79 tok/s` (followup, `acc=4.82`)**, **`4.07×`** the non-speculative `42.72 tok/s` baseline.
   - **MTP (`steps=3, draft=4`)**: step latency `ITL P50` at `200K` dropped from `36.38 / 36.04 ms` to **`27.35 / 26.56 ms`** (`10K -> 200K` zero degradation vs `26.85 ms` at `10K`); `200K` decode reached **`130.17 / 145.70 tok/s`**.
2. **QSA Prefill (`coalesced sparse GQA` + `triton_qsa_mqa_prefill`) on Real Coding-Agent Session (`28.7K -> 53.0K`)**:
   - `4K`-chunk pure prefill throughput rose from **`1,897–1,981 tok/s`** to **`5,223–5,556 tok/s`** (`~2.75×`).
   - File-read `~19K` incremental prompt TTFT dropped from **`10.19 s`** (`18,441` new tokens) to **`5.40 s`** (`19,238` new tokens).

---

## Known Limitations

- `--cuda-graph-backend-prefill disabled` is required because `PrefillCudaGraphRunner` imports `sgl_kernel.weak_ref_tensor` (not yet built on HPCC); this also blocks multi-node/multi-rank `--attn-dp-size + --ep-size` init.
- Native FP8 GEMM (`tl.dot` on `float8_e4m3fn`) is unsupported by Mars Triton `3.0.0` LLVM lowering.
