from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_FAST_TOPK_SUPPORTED_K = (512, 2048)


if triton is not None:

    @triton.jit
    def _triton_fast_topk_kernel(
        score_ptr,
        lengths_ptr,
        row_starts_ptr,
        out_ptr,
        stride_s0,
        stride_out,
        max_cols,
        TOPK: tl.constexpr,
        BLOCK_TOPK: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_ROW_STARTS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        length = tl.load(lengths_ptr + row)
        start_col = tl.load(row_starts_ptr + row).to(tl.int64) if HAS_ROW_STARTS else 0
        rem_cols = (max_cols - start_col).to(tl.int32)
        eff_len = tl.minimum(length, tl.maximum(rem_cols, 0))
        out_row_ptr = out_ptr + row * stride_out

        # Fast short-row path: zero score reads, matching MQA min_scored_len contract.
        if eff_len <= TOPK:
            offs_k = tl.arange(0, BLOCK_TOPK)
            vals = tl.where(offs_k < eff_len, offs_k, -1).to(tl.int32)
            tl.store(out_row_ptr + offs_k, vals, mask=offs_k < TOPK)
            return

        row_ptr = score_ptr + row * stride_s0 + start_col
        bins = tl.arange(0, 256)
        offs_n = tl.arange(0, BLOCK_N)
        prefix = tl.full((), 0, dtype=tl.uint32)
        k_rem = tl.full((), TOPK, dtype=tl.int32)

        # 4-pass 8-bit MSB-first float32 radix selection on [start_col, start_col + eff_len).
        for pass_idx in tl.static_range(4):
            shift = 24 - pass_idx * 8
            hist = tl.zeros([256], dtype=tl.int32)
            for start in range(0, eff_len, BLOCK_N):
                offs = start + offs_n
                valid = offs < eff_len
                x = tl.load(row_ptr + offs, mask=valid, other=-float("inf"))
                x = tl.where(x == x, x, -float("inf"))
                x = tl.where(x == 0.0, 0.0, x)
                bits = x.to(tl.uint32, bitcast=True)
                sign_mask = (bits & 0x80000000) != 0
                key = tl.where(sign_mask, ~bits, bits | 0x80000000)
                if pass_idx == 0:
                    active = valid
                else:
                    active = valid & ((key >> (shift + 8)) == prefix)
                bucket = tl.where(active, ((key >> shift) & 0xFF).to(tl.int32), 0)
                inact = tl.sum((~active).to(tl.int32), axis=0)
                h = tl.histogram(bucket, 256) - tl.where(bins == 0, inact, 0)
                hist = hist + h

            total = tl.sum(hist, axis=0)
            suffix_gt = total - tl.cumsum(hist, axis=0)
            suffix_ge = suffix_gt + hist
            is_t = (suffix_gt < k_rem) & (suffix_ge >= k_rem)
            t_bin = tl.sum(tl.where(is_t, bins, 0), axis=0)
            gt_cnt = tl.sum(tl.where(is_t, suffix_gt, 0), axis=0)
            k_rem = k_rem - gt_cnt
            prefix = (prefix << 8) | t_bin.to(tl.uint32)

        threshold_key = prefix
        num_gt = TOPK - k_rem
        gt_cursor = tl.full((), 0, dtype=tl.int32)
        eq_cursor = tl.full((), 0, dtype=tl.int32)

        for start in range(0, eff_len, BLOCK_N):
            offs = start + offs_n
            valid = offs < eff_len
            x = tl.load(row_ptr + offs, mask=valid, other=-float("inf"))
            x = tl.where(x == x, x, -float("inf"))
            x = tl.where(x == 0.0, 0.0, x)
            bits = x.to(tl.uint32, bitcast=True)
            sign_mask = (bits & 0x80000000) != 0
            key = tl.where(sign_mask, ~bits, bits | 0x80000000)

            is_gt = valid & (key > threshold_key)
            is_eq = valid & (key == threshold_key)

            pos_gt = gt_cursor + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
            tl.store(out_row_ptr + pos_gt, offs.to(tl.int32), mask=is_gt)
            gt_cursor += tl.sum(is_gt.to(tl.int32), axis=0)

            pos_eq = num_gt + eq_cursor + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
            eq_mask = is_eq & (pos_eq < TOPK)
            tl.store(out_row_ptr + pos_eq, offs.to(tl.int32), mask=eq_mask)
            eq_cursor += tl.sum(is_eq.to(tl.int32), axis=0)

    @triton.jit
    def _triton_fast_topk_split_hist_kernel(
        score_ptr,
        lengths_ptr,
        row_starts_ptr,
        hist_ptr,
        prefix_ptr,
        stride_s0,
        max_cols,
        PASS_IDX: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        HAS_ROW_STARTS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1)
        length = tl.load(lengths_ptr + row)
        start_col = tl.load(row_starts_ptr + row).to(tl.int64) if HAS_ROW_STARTS else 0
        rem_cols = (max_cols - start_col).to(tl.int32)
        eff_len = tl.minimum(length, tl.maximum(rem_cols, 0))
        if eff_len <= TOPK:
            return

        num_tiles = (eff_len + BLOCK_N - 1) // BLOCK_N
        tiles_per_split = (num_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        split_start = split_id * tiles_per_split * BLOCK_N
        split_end = tl.minimum((split_id + 1) * tiles_per_split * BLOCK_N, eff_len)
        if split_start >= split_end:
            return

        row_ptr = score_ptr + row * stride_s0 + start_col
        bins = tl.arange(0, 256)
        offs_n = tl.arange(0, BLOCK_N)
        shift: tl.constexpr = 24 - PASS_IDX * 8
        prefix = tl.load(prefix_ptr + row) if PASS_IDX > 0 else tl.full((), 0, dtype=tl.uint32)
        hist = tl.zeros([256], dtype=tl.int32)

        for start in range(split_start, split_end, BLOCK_N):
            offs = start + offs_n
            valid = offs < split_end
            x = tl.load(row_ptr + offs, mask=valid, other=-float("inf"))
            x = tl.where(x == x, x, -float("inf"))
            x = tl.where(x == 0.0, 0.0, x)
            bits = x.to(tl.uint32, bitcast=True)
            sign_mask = (bits & 0x80000000) != 0
            key = tl.where(sign_mask, ~bits, bits | 0x80000000)
            if PASS_IDX == 0:
                active = valid
            else:
                active = valid & ((key >> (shift + 8)) == prefix)
            bucket = tl.where(active, ((key >> shift) & 0xFF).to(tl.int32), 0)
            inact = tl.sum((~active).to(tl.int32), axis=0)
            h = tl.histogram(bucket, 256) - tl.where(bins == 0, inact, 0)
            hist = hist + h

        tl.atomic_add(hist_ptr + row * 256 + bins, hist)

    @triton.jit
    def _triton_fast_topk_step_thresh_kernel(
        lengths_ptr,
        row_starts_ptr,
        hist_ptr,
        prefix_ptr,
        k_rem_ptr,
        num_gt_ptr,
        max_cols,
        PASS_IDX: tl.constexpr,
        TOPK: tl.constexpr,
        HAS_ROW_STARTS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        length = tl.load(lengths_ptr + row)
        start_col = tl.load(row_starts_ptr + row).to(tl.int64) if HAS_ROW_STARTS else 0
        rem_cols = (max_cols - start_col).to(tl.int32)
        eff_len = tl.minimum(length, tl.maximum(rem_cols, 0))
        if eff_len <= TOPK:
            return

        bins = tl.arange(0, 256)
        hist_row_ptr = hist_ptr + row * 256 + bins
        hist = tl.load(hist_row_ptr)
        tl.store(hist_row_ptr, tl.zeros([256], dtype=tl.int32))

        k_rem = tl.load(k_rem_ptr + row)
        prefix = tl.load(prefix_ptr + row) if PASS_IDX > 0 else tl.full((), 0, dtype=tl.uint32)

        total = tl.sum(hist, axis=0)
        suffix_gt = total - tl.cumsum(hist, axis=0)
        suffix_ge = suffix_gt + hist
        is_t = (suffix_gt < k_rem) & (suffix_ge >= k_rem)
        t_bin = tl.sum(tl.where(is_t, bins, 0), axis=0)
        gt_cnt = tl.sum(tl.where(is_t, suffix_gt, 0), axis=0)

        new_k_rem = k_rem - gt_cnt
        new_prefix = (prefix << 8) | t_bin.to(tl.uint32)
        tl.store(prefix_ptr + row, new_prefix)
        tl.store(k_rem_ptr + row, new_k_rem)
        if PASS_IDX == 3:
            tl.store(num_gt_ptr + row, TOPK - new_k_rem)

    @triton.jit
    def _triton_fast_topk_split_collect_kernel(
        score_ptr,
        lengths_ptr,
        row_starts_ptr,
        prefix_ptr,
        num_gt_ptr,
        gt_cur_ptr,
        eq_cur_ptr,
        out_ptr,
        stride_s0,
        stride_out,
        max_cols,
        TOPK: tl.constexpr,
        BLOCK_TOPK: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        HAS_ROW_STARTS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        split_id = tl.program_id(1)
        length = tl.load(lengths_ptr + row)
        start_col = tl.load(row_starts_ptr + row).to(tl.int64) if HAS_ROW_STARTS else 0
        rem_cols = (max_cols - start_col).to(tl.int32)
        eff_len = tl.minimum(length, tl.maximum(rem_cols, 0))
        out_row_ptr = out_ptr + row * stride_out

        if eff_len <= TOPK:
            if split_id == 0:
                offs_k = tl.arange(0, BLOCK_TOPK)
                vals = tl.where(offs_k < eff_len, offs_k, -1).to(tl.int32)
                tl.store(out_row_ptr + offs_k, vals, mask=offs_k < TOPK)
            return

        num_tiles = (eff_len + BLOCK_N - 1) // BLOCK_N
        tiles_per_split = (num_tiles + NUM_SPLITS - 1) // NUM_SPLITS
        split_start = split_id * tiles_per_split * BLOCK_N
        split_end = tl.minimum((split_id + 1) * tiles_per_split * BLOCK_N, eff_len)
        if split_start >= split_end:
            return

        row_ptr = score_ptr + row * stride_s0 + start_col
        offs_n = tl.arange(0, BLOCK_N)
        threshold_key = tl.load(prefix_ptr + row)
        num_gt = tl.load(num_gt_ptr + row)

        for start in range(split_start, split_end, BLOCK_N):
            offs = start + offs_n
            valid = offs < split_end
            x = tl.load(row_ptr + offs, mask=valid, other=-float("inf"))
            x = tl.where(x == x, x, -float("inf"))
            x = tl.where(x == 0.0, 0.0, x)
            bits = x.to(tl.uint32, bitcast=True)
            sign_mask = (bits & 0x80000000) != 0
            key = tl.where(sign_mask, ~bits, bits | 0x80000000)

            is_gt = valid & (key > threshold_key)
            is_eq = valid & (key == threshold_key)

            n_gt = tl.sum(is_gt.to(tl.int32), axis=0)
            if n_gt > 0:
                base_gt = tl.atomic_add(gt_cur_ptr + row, n_gt)
                pos_gt = base_gt + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
                tl.store(out_row_ptr + pos_gt, offs.to(tl.int32), mask=is_gt)

            n_eq = tl.sum(is_eq.to(tl.int32), axis=0)
            if n_eq > 0:
                base_eq = tl.atomic_add(eq_cur_ptr + row, n_eq)
                pos_eq = num_gt + base_eq + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
                eq_mask = is_eq & (pos_eq < TOPK)
                tl.store(out_row_ptr + pos_eq, offs.to(tl.int32), mask=eq_mask)


@cache_once
def _jit_fast_topk_module(topk: int) -> Module:
    """Compile and cache the JIT fast top-k module for a given k."""
    # Checks on the compile key live here, not in `fast_topk`: `cache_once`
    # keys on `topk`, so this runs once per specialisation.
    if topk not in _FAST_TOPK_SUPPORTED_K:
        raise RuntimeError(
            f"Unsupported topk {topk}. Supported: {_FAST_TOPK_SUPPORTED_K}"
        )
    args = make_cpp_args(topk, is_arch_support_pdl())
    return load_jit(
        "fast_topk",
        *args,
        cuda_files=["elementwise/fast_topk.cuh"],
        cuda_wrappers=[("fast_topk", f"FastTopKKernel<{args}>::run")],
    )


def fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Per-row top-k selection over a fp32 score matrix.

    Row b selects the `topk` largest values in
    ``score[b, row_starts[b] : row_starts[b] + lengths[b]]`` and returns their
    indices relative to ``row_starts[b]``. Slots beyond ``lengths[b]`` are -1.
    Output order within a row is unspecified (atomic collection order).

    Parameters
    ----------
    score      : CUDA fp32 tensor [B, L]
    lengths    : CUDA int32 tensor [B]
    topk       : number of indices per row; 512 or 2048
    row_starts : optional CUDA int32 tensor [B]; if omitted, every row starts at 0
                 and no tensor is allocated

    Returns
    -------
    CUDA int32 tensor [B, topk]
    """
    batch = score.shape[0]
    if "+mars" in torch.__version__:
        # Pure-Triton CUDA-Graph-safe topk (zero host sync / .tolist()).
        if batch == 0:
            return score.new_empty((0, topk), dtype=torch.int32)
        score_in = score if (score.dtype == torch.float32 and score.stride(1) == 1) else score.to(torch.float32).contiguous()
        lengths_i32 = (
            lengths
            if (lengths.device == score.device and lengths.dtype == torch.int32 and lengths.is_contiguous())
            else lengths.to(device=score.device, dtype=torch.int32).contiguous()
        )
        if row_starts is not None:
            starts_i32 = (
                row_starts
                if (row_starts.device == score.device and row_starts.dtype == torch.int32 and row_starts.is_contiguous())
                else row_starts.to(device=score.device, dtype=torch.int32).contiguous()
            )
            has_starts = True
        else:
            starts_i32 = lengths_i32
            has_starts = False

        max_cols = int(score_in.shape[1])
        block_topk = triton.next_power_of_2(topk)
        out = score.new_empty((batch, topk), dtype=torch.int32)

        if max_cols > 4096:
            num_splits = 32 if max_cols >= 16384 else (16 if max_cols >= 8192 else 8)
            dev = score_in.device
            hist_buf = torch.zeros((batch, 256), dtype=torch.int32, device=dev)
            prefix_buf = torch.zeros((batch,), dtype=torch.uint32, device=dev)
            k_rem_buf = torch.full((batch,), topk, dtype=torch.int32, device=dev)
            num_gt_buf = torch.zeros((batch,), dtype=torch.int32, device=dev)
            gt_cur_buf = torch.zeros((batch,), dtype=torch.int32, device=dev)
            eq_cur_buf = torch.zeros((batch,), dtype=torch.int32, device=dev)

            for pass_idx in range(4):
                _triton_fast_topk_split_hist_kernel[(batch, num_splits)](
                    score_in,
                    lengths_i32,
                    starts_i32,
                    hist_buf,
                    prefix_buf,
                    score_in.stride(0),
                    max_cols,
                    PASS_IDX=pass_idx,
                    TOPK=topk,
                    BLOCK_N=1024,
                    NUM_SPLITS=num_splits,
                    HAS_ROW_STARTS=has_starts,
                    num_warps=4,
                    num_stages=1,
                )
                _triton_fast_topk_step_thresh_kernel[(batch,)](
                    lengths_i32,
                    starts_i32,
                    hist_buf,
                    prefix_buf,
                    k_rem_buf,
                    num_gt_buf,
                    max_cols,
                    PASS_IDX=pass_idx,
                    TOPK=topk,
                    HAS_ROW_STARTS=has_starts,
                    num_warps=1,
                    num_stages=1,
                )

            _triton_fast_topk_split_collect_kernel[(batch, num_splits)](
                score_in,
                lengths_i32,
                starts_i32,
                prefix_buf,
                num_gt_buf,
                gt_cur_buf,
                eq_cur_buf,
                out,
                score_in.stride(0),
                out.stride(0),
                max_cols,
                TOPK=topk,
                BLOCK_TOPK=block_topk,
                BLOCK_N=1024,
                NUM_SPLITS=num_splits,
                HAS_ROW_STARTS=has_starts,
                num_warps=4,
                num_stages=1,
            )
            return out

        _triton_fast_topk_kernel[(batch,)](
            score_in,
            lengths_i32,
            starts_i32,
            out,
            score_in.stride(0),
            out.stride(0),
            max_cols,
            TOPK=topk,
            BLOCK_TOPK=block_topk,
            BLOCK_N=1024,
            HAS_ROW_STARTS=has_starts,
            num_warps=8,
            num_stages=1,
        )
        return out

    indices = score.new_empty((batch, topk), dtype=torch.int32)

    module = _jit_fast_topk_module(topk)
    module.fast_topk(score, row_starts, indices, lengths)
    return indices
