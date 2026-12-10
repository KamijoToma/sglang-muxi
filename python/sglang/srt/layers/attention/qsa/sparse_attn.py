"""Validated sparse GQA operators migrated from the QSA reference branch."""

from typing import Optional

import torch

from sglang.srt.utils.device import is_metax

_is_metax = is_metax()
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

_H20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (1024, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
_L20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]


def _get_best_config(total_q: int):
    if _is_metax:
        # MetaX X203 (Mars_03, 64 KiB LDS): BLOCK_N=16, num_warps=2 avoids spill/occupancy cliff (7.5x faster).
        return (16, 2, 1)
    if is_batch_invariant_mode_enabled():
        return (32, 4, 2)
    table = _H20_CONFIGS if "H20" in torch.cuda.get_device_name(0) else _L20_CONFIGS
    return next(cfg for limit, cfg in table if total_q <= limit)


@triton.jit
def _sparse_gqa_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_seqlens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    seq_start = tl.load(cu_seqlens + batch).to(tl.int64)
    seq_end = tl.load(cu_seqlens + batch + 1).to(tl.int64)
    query_relative = tl.program_id(0).to(tl.int64)
    query = seq_start + query_relative
    if query >= seq_end:
        return

    row_topk = tl.minimum(topk, query_relative + 1)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q
        + query * sq_m
        + (head_start + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + seq_start * sk_n + group * sk_h
    v_base = v + seq_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        valid = token >= 0
        keys = tl.load(
            k_base + token[:, None] * sk_n + offs_d[None, :] * sk_d,
            mask=valid[:, None],
            other=0.0,
        ).to(q_values.dtype)
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.where(valid[None, :], tl.dot(q_values, tl.trans(keys)), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (head_start + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_prefill[(max_seqlen_k, (cu_seqlens.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_seqlens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_chunk_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SLOT_INDICES: tl.constexpr,
):
    """One query row x one KV head group over its ``topk`` selected tokens.

    ``indices`` hold positions relative to row ``cu_k[batch]`` of ``k``/``v``
    (a packed context), or, with ``SLOT_INDICES``, rows of ``k``/``v`` itself
    (KV-pool slots; ``cu_k`` is unused)."""
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    if SLOT_INDICES:
        k_start = 0
    else:
        k_start = tl.load(cu_k + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    row_topk = tl.minimum(topk, visible)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + query * sq_m
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        valid = token >= 0
        if SLOT_INDICES:
            # 64-bit: slot * sk_n overflows int32 on a pool of a few M tokens.
            token = token.to(tl.int64)
        keys = tl.load(
            k_base + token[:, None] * sk_n + offs_d[None, :] * sk_d,
            mask=valid[:, None],
            other=0.0,
        )
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        # Direct callers and the KV pool can be FP8; packing uses Q's dtype.
        # QSA stores unscaled K/V, so a plain cast supports both callers.
        keys = keys.to(q_values.dtype)
        values = values.to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, tl.trans(keys)), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


# SR0 varies per batch for the KV-shard scratch slot table; do not recompile on it.
@triton.jit(do_not_specialize=["TOTAL_K", "BS", "SR0"])
def _pack_qsa_prefill_kv(
    k,
    v,
    packed_k,
    packed_v,
    req_to_token,
    req_indices,
    cu_k,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SK2: tl.constexpr,
    SV0: tl.constexpr,
    SV1: tl.constexpr,
    SV2: tl.constexpr,
    SR0,
    SR1: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    TOTAL_K,
    BS,
    COMPACT: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token = offsets // (HEADS * DIM)
    if COMPACT:
        valid = token < TOTAL_K
        lo = tl.full((BLOCK,), 0, tl.int32)
        hi = lo + BS
        steps = BS
        while steps > 0:
            mid = (lo + hi + 1) // 2
            start = tl.load(cu_k + mid).to(tl.int64)
            after = token >= start
            lo = tl.where(after, mid, lo)
            hi = tl.where(after, hi, mid - 1)
            steps = steps // 2
        start = tl.load(cu_k + lo, valid, 0).to(tl.int64)
        req = tl.load(req_indices + lo, valid, 0).to(tl.int64)
        token = token - start
        dst = offsets
    else:
        batch = tl.program_id(1)
        start = tl.load(cu_k + batch).to(tl.int64)
        end = tl.load(cu_k + batch + 1).to(tl.int64)
        valid = token < end - start
        req = tl.load(req_indices + batch).to(tl.int64)
        dst = start * HEADS * DIM + offsets
    head = offsets // DIM % HEADS
    dim = offsets % DIM
    slot = tl.load(req_to_token + req * SR0 + token * SR1, valid, 0).to(tl.int64)
    keys = tl.load(k + slot * SK0 + head * SK1 + dim * SK2, valid, 0.0)
    values = tl.load(v + slot * SV0 + head * SV1 + dim * SV2, valid, 0.0)
    tl.store(packed_k + dst, keys, valid)
    tl.store(packed_v + dst, values, valid)


def pack_qsa_prefill_kv(
    *, k, v, req_to_token, req_indices, cu_k, total_k, max_k, output_dtype=None
):
    heads, dim = k.shape[1:]
    packed_k = torch.empty(
        (total_k, heads, dim), dtype=output_dtype or k.dtype, device=k.device
    )
    packed_v = torch.empty(
        (total_k, heads, dim), dtype=output_dtype or v.dtype, device=v.device
    )
    batch_size = req_indices.numel()
    blocks_per_request = triton.cdiv(max_k * heads * dim, 1024)
    compact = (
        max_k * batch_size > 2 * total_k and blocks_per_request * batch_size >= 4096
    )
    grid = (
        (triton.cdiv(total_k * heads * dim, 1024),)
        if compact
        else (blocks_per_request, batch_size)
    )
    _pack_qsa_prefill_kv[grid](
        k,
        v,
        packed_k,
        packed_v,
        req_to_token,
        req_indices,
        cu_k,
        *k.stride(),
        *v.stride(),
        *req_to_token.stride(),
        HEADS=heads,
        DIM=dim,
        BLOCK=1024,
        TOTAL_K=total_k,
        BS=batch_size,
        COMPACT=compact,
    )
    return packed_k, packed_v


def sparse_gqa_fwd_interface_triton_ck(
    q, k, v, indices, cu_q, cu_k, kv_lens, scale, max_q: Optional[int] = None
):
    k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    if max_q is None:
        # Host sync; callers that know the longest entry pass it instead.
        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=False,
        num_warps=warps,
        num_stages=stages,
    )
    return out




@triton.jit
def _sparse_gqa_decode_splitk_stage1(
    q,
    k,
    v,
    out,
    mid_out,
    mid_lse,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    smo_b: tl.constexpr,
    smo_h: tl.constexpr,
    smo_s: tl.constexpr,
    smo_d: tl.constexpr,
    slse_b: tl.constexpr,
    slse_h: tl.constexpr,
    slse_s: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SINGLE_STAGE: tl.constexpr,
):
    split_id = tl.program_id(0)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS

    q_start = tl.load(cu_q + batch).to(tl.int64)
    q_end = tl.load(cu_q + batch + 1).to(tl.int64)
    if q_start >= q_end:
        return

    offs_h = tl.arange(0, BLOCK_M)
    h_mask = offs_h < GROUP_SIZE
    head_start = group * GROUP_SIZE

    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    row_topk = tl.maximum(tl.minimum(topk, kv_len), 0)
    num_tiles = (row_topk + BLOCK_N - 1) // BLOCK_N
    tiles_per_split = (num_tiles + NUM_SPLITS - 1) // NUM_SPLITS
    tile_start = split_id * tiles_per_split
    tile_end = tl.minimum(tile_start + tiles_per_split, num_tiles)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    q_mask = h_mask[:, None] & d_mask[None, :]

    if tile_start >= tile_end:
        if SINGLE_STAGE:
            tl.store(
                out
                + q_start * so_m
                + (head_start + offs_h[:, None]) * so_h
                + offs_d[None, :] * so_d,
                tl.zeros([BLOCK_M, BLOCK_D], dtype=out.dtype.element_ty),
                mask=q_mask,
            )
        else:
            tl.store(
                mid_lse + batch * slse_b + (head_start + offs_h) * slse_h + split_id * slse_s,
                tl.full([BLOCK_M], -float("inf"), tl.float32),
                mask=h_mask,
            )
        return

    k_start = tl.load(cu_k + batch).to(tl.int64)
    q_values = tl.load(
        q + q_start * sq_m + (head_start + offs_h[:, None]) * sq_h + offs_d[None, :] * sq_d,
        mask=q_mask,
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)

    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    idx_row = indices + q_start * si_m + group * si_g

    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)

    for tile in range(tile_start, tile_end):
        current = tile * BLOCK_N + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < row_topk, other=-1)
        valid = token >= 0
        kv_mask = valid[:, None] & d_mask[None, :]
        # Coalesced [BLOCK_N, BLOCK_D] loads on both K and V avoid 32x strided cache-line waste.
        keys = tl.load(
            k_base + token[:, None] * sk_n + offs_d[None, :] * sk_d,
            mask=kv_mask,
            other=0.0,
        ).to(q_values.dtype)
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=kv_mask,
            other=0.0,
        ).to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, tl.trans(keys)), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        has_prev = max_value > -float("inf")
        alpha = tl.where(has_prev, tl.math.exp2(max_value - next_max), 0.0)
        has_cur = next_max > -float("inf")
        probabilities = tl.where(
            has_cur[:, None], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max

    has_valid = normalizer > 0.0
    safe_norm = tl.where(has_valid, normalizer, 1.0)
    out_split = tl.where(has_valid[:, None], accumulator / safe_norm[:, None], 0.0)

    if SINGLE_STAGE:
        tl.store(
            out
            + q_start * so_m
            + (head_start + offs_h[:, None]) * so_h
            + offs_d[None, :] * so_d,
            out_split.to(out.dtype.element_ty),
            mask=q_mask,
        )
    else:
        lse_split = tl.where(has_valid, max_value + tl.math.log2(safe_norm), -float("inf"))
        tl.store(
            mid_lse + batch * slse_b + (head_start + offs_h) * slse_h + split_id * slse_s,
            lse_split,
            mask=h_mask,
        )
        tl.store(
            mid_out
            + batch * smo_b
            + (head_start + offs_h[:, None]) * smo_h
            + split_id * smo_s
            + offs_d[None, :] * smo_d,
            out_split,
            mask=q_mask,
        )


@triton.jit
def _sparse_gqa_decode_splitk_stage2(
    mid_out,
    mid_lse,
    out,
    cu_q,
    smo_b,
    smo_h,
    smo_s,
    smo_d,
    slse_b,
    slse_h,
    slse_s,
    so_m,
    so_h,
    so_d,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    q_start = tl.load(cu_q + batch).to(tl.int64)
    q_end = tl.load(cu_q + batch + 1).to(tl.int64)
    if q_start >= q_end:
        return

    offs_s = tl.arange(0, NUM_SPLITS)
    lse = tl.load(mid_lse + batch * slse_b + head * slse_h + offs_s * slse_s)
    global_max = tl.max(lse, axis=0)
    valid_s = lse > -float("inf")
    weights = tl.where(valid_s, tl.math.exp2(lse - global_max), 0.0)
    sum_w = tl.sum(weights, axis=0)
    has_any = (global_max > -float("inf")) & (sum_w > 0.0)
    safe_sum_w = tl.where(has_any, sum_w, 1.0)
    norm_w = tl.where(valid_s, weights / safe_sum_w, 0.0)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    load_mask = valid_s[:, None] & d_mask[None, :]
    mid_o = tl.load(
        mid_out
        + batch * smo_b
        + head * smo_h
        + offs_s[:, None] * smo_s
        + offs_d[None, :] * smo_d,
        mask=load_mask,
        other=0.0,
    )
    final_o = tl.sum(mid_o * norm_w[:, None], axis=0)
    tl.store(
        out + q_start * so_m + head * so_h + offs_d * so_d,
        final_o.to(out.dtype.element_ty),
        mask=d_mask,
    )


def sparse_gqa_packed_decode_triton(q, k, v, indices, cu_q, cu_k, kv_lens, scale):
    """Two-stage Split-K FlashDecoding for packed sparse attention (CUDA-Graph safe)."""

    k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    batch = cu_q.shape[0] - 1
    out = torch.empty_like(q)
    if batch <= 0 or total_q == 0:
        return out

    block_m = max(16, triton.next_power_of_2(group_size))
    block_d = max(16, triton.next_power_of_2(head_dim))
    rows = batch * num_kv_heads
    if _is_metax:
        block_n = 16
        warps = 4
        stages = 2 if rows >= 64 else 1
        if rows <= 2:
            num_splits = 64
        elif rows <= 8:
            num_splits = 16
        elif rows <= 32:
            num_splits = 4
        elif rows <= 64:
            num_splits = 8
        elif rows <= 128:
            num_splits = 4
        else:
            num_splits = 2
    else:
        block_n, warps, stages = _get_best_config(total_q)
        num_splits = 32 if rows <= 8 else 16

    single_stage = num_splits == 1
    if single_stage:
        mid_out = out
        mid_lse = out
        smo_strides = (out.stride(0), out.stride(1), 0, 0)
        slse_strides = (out.stride(0), out.stride(1), 0)
    else:
        mid_out = torch.empty(
            (batch, num_q_heads, num_splits, head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        mid_lse = torch.empty(
            (batch, num_q_heads, num_splits),
            dtype=torch.float32,
            device=q.device,
        )
        smo_strides = mid_out.stride()
        slse_strides = mid_lse.stride()

    _sparse_gqa_decode_splitk_stage1[(num_splits, rows)](
        q,
        k,
        v,
        out,
        mid_out,
        mid_lse,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        *smo_strides,
        *slse_strides,
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        NUM_SPLITS=num_splits,
        SINGLE_STAGE=single_stage,
        num_warps=warps,
        num_stages=stages,
    )
    if not single_stage:
        _sparse_gqa_decode_splitk_stage2[(batch, num_q_heads)](
            mid_out,
            mid_lse,
            out,
            cu_q,
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_out.stride(3),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            NUM_SPLITS=num_splits,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=1,
        )
    return out


@triton.jit
def _resolve_prefill_slots(
    indices,
    slots,
    cu_q,
    slot_table,
    slot_rows,
    topk,
    si_m,
    ss_m,
    st_m,
    BLOCK: tl.constexpr,
):
    """``slots[row, j] = slot_table[entry % slot_rows, indices[row, j]]``, -1
    where the index is; one program per query row of an entry."""
    entry = tl.program_id(1)
    q_start = tl.load(cu_q + entry)
    row = q_start + tl.program_id(0)
    if row >= tl.load(cu_q + entry + 1):
        return
    row = row.to(tl.int64)
    cols = tl.arange(0, BLOCK)
    token = tl.load(indices + row * si_m + cols, mask=cols < topk, other=-1)
    valid = token >= 0
    table_row = slot_table + (entry % slot_rows).to(tl.int64) * st_m
    slot = tl.load(table_row + token, mask=valid, other=-1)
    tl.store(slots + row * ss_m + cols, slot, mask=cols < topk)


def sparse_gqa_paged_prefill_triton(
    q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, *, max_q
):
    """Chunk-prefill sparse attention that reads K/V in place from the KV pool.

    Same entry geometry as ``sparse_gqa_fwd_interface_triton_ck`` (``cu_q`` and
    ``kv_lens`` per entry, ``indices`` are logical positions of the entry's
    request), but no packed copy of each request's context: entry ``e``'s
    position ``t`` is read from pool slot
    ``slot_table[e % slot_table.shape[0], t]``. Prefill CP passes two entries
    per request (zigzag prev blocks, then next blocks) over one table row per
    request. ``max_q`` is the longest entry's query count, from host lengths.
    The selected tokens, the current chunk's included, must already be in the
    pool.

    The slots are resolved in a pass of their own: looking them up inside the
    attention loop puts a second dependent load in front of every K/V load and
    made the kernel 1.5x slower."""
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    num_entries = cu_q.shape[0] - 1
    out = torch.empty_like(q)
    if total_q == 0 or num_entries == 0:
        return out
    indices = indices[:total_q]
    topk = indices.shape[-1]
    assert indices.ndim == 2 and indices.stride(-1) == 1
    assert slot_table.stride(-1) == 1
    slots = torch.empty((total_q, topk), dtype=slot_table.dtype, device=indices.device)
    _resolve_prefill_slots[(max_q, num_entries)](
        indices,
        slots,
        cu_q,
        slot_table,
        slot_table.shape[0],
        topk,
        indices.stride(0),
        slots.stride(0),
        slot_table.stride(0),
        BLOCK=triton.next_power_of_2(topk),
        num_warps=4,
    )
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    _sparse_gqa_chunk_prefill[(max_q, num_entries * num_kv_heads)](
        q,
        k_cache,
        v_cache,
        out,
        slots,
        cu_q,
        cu_q,
        kv_lens,
        scale,
        topk,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        slots.stride(0),
        0,
        slots.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=True,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _fa2_valid_counts(
    seq_lens,
    indices,
    counts,
    topk: tl.constexpr,
    stride_i: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_TOPK)
    length = tl.load(seq_lens + row)
    positions = tl.load(
        indices + row * stride_i + cols,
        mask=cols < topk,
        other=-1,
    )
    valid = (positions >= 0) & (positions < length)
    tl.store(counts + row, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit
def _fa2_prefix_sum(counts, cu_k, batch, BLOCK_B: tl.constexpr):
    rows = tl.arange(0, BLOCK_B)
    valid_rows = rows < batch
    row_counts = tl.load(counts + rows, mask=valid_rows, other=0)
    tl.store(cu_k, 0)
    tl.store(cu_k + rows + 1, tl.cumsum(row_counts, 0), mask=valid_rows)


def qwen_sparse_fa2_cu_seqlens_triton(
    seq_lens, indices, counts, cu_k, batch, topk, block_b: Optional[int] = None
):
    block_b = block_b or triton.next_power_of_2(batch)
    # One request per program: Triton caps a tile at 1M elements,
    # which [next_pow2(topk), next_pow2(batch)] exceeds at topk=2051, batch=512.
    _fa2_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )
    # Prefix sum is only over the batch dimension and remains a small 1-D
    # tensor, including during CUDA graph capture.
    _fa2_prefix_sum[(1,)](
        counts,
        cu_k,
        batch,
        BLOCK_B=block_b,
        num_warps=8,
    )


@triton.jit
def _compact_kv(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    pad_cols,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ZERO_FILL: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    )
    # 64-bit element offsets: slot * heads * dim exceeds int32 once the pool holds
    # more than 2^31 / (heads * dim) tokens (~4.2M for 2 x 256), which an FP8 pool
    # on one GPU does reach.
    src = slots.to(tl.int64)[:, None] * heads * dim + head * dim + dims[None, :]
    dst = (
        (pack_start + cols).to(tl.int64)[:, None] * heads * dim
        + head * dim
        + dims[None, :]
    )
    load_mask = valid[:, None] & (dims[None, :] < dim)
    if ZERO_FILL:
        # Strided (page-aligned) packing: the paged decode kernel reads whole pages,
        # so every slot in [valid_count, pad_cols) must hold zeros, never stale bytes.
        # `valid_count` here is the row's page-aligned stride, not its valid count, so
        # the store covers the full region while the load stays limited to valid rows.
        store_mask = (cols < pad_cols)[:, None] & (dims[None, :] < dim)
    else:
        store_mask = load_mask
    # Dequantize while gathering: the scratch is allocated in the query dtype, so an
    # FP8 pool is read as fp8 and stored as bf16. The QSA backend writes the pool
    # without per-tensor k/v scales (see set_kv_buffer calls in
    # qwen_sparse_attn_backend.py), so no scale is applied here either.
    out_dtype = out_k.dtype.element_ty
    tl.store(
        out_k + dst,
        tl.load(k + src, mask=load_mask, other=0.0).to(out_dtype),
        mask=store_mask,
    )
    tl.store(
        out_v + dst,
        tl.load(v + src, mask=load_mask, other=0.0).to(out_dtype),
        mask=store_mask,
    )


def qwen_sparse_valid_counts_triton(seq_lens, indices, counts, batch, topk):
    """Valid-count pass alone, without the packed cu_seqlens prefix sum."""
    _fa2_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )


def qwen_sparse_kv_extraction_compact_triton(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    batch,
    topk,
    zero_fill_cols: int = 0,
):
    """Gather the selected K/V rows into ``out_k``/``out_v``.

    ``zero_fill_cols`` > 0 selects the strided (page-aligned) layout used by the paged
    decode kernel: row ``b`` owns ``[cu_k[b], cu_k[b] + zero_fill_cols)`` and every slot
    past its valid rows is zero-filled. Paged kernels read whole pages and multiply the
    masked probabilities into V, so stale or uninitialized bytes there (NaN/Inf bit
    patterns) would otherwise leak into the output. ``0`` keeps the compact layout for
    the varlen fallback, whose rows are packed back-to-back.

    ``out_k``/``out_v`` may use a wider dtype than the pool (bf16 scratch for an FP8
    pool); rows are converted while gathering.

    Both layouts assume the valid entries of each ``indices`` row are contiguous at
    the front (``expand_qsa_block_indices`` sorts them that way): ``valid_count`` is a
    count, not a mask, so a ``-1`` in the middle of a row would shift the packing.
    """
    _, heads, dim = k.shape
    block_topk = 16
    zero_fill = zero_fill_cols > 0
    num_cols = zero_fill_cols if zero_fill else topk
    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](
        k,
        v,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        out_k,
        out_v,
        topk,
        heads,
        dim,
        req_to_token.stride(0),
        indices.stride(0),
        num_cols,
        BLOCK_TOPK=block_topk,
        BLOCK_D=triton.next_power_of_2(dim),
        ZERO_FILL=zero_fill,
        num_warps=8,
    )


__all__ = [
    "pack_qsa_prefill_kv",
    "qwen_sparse_fa2_cu_seqlens_triton",
    "qwen_sparse_valid_counts_triton",
    "qwen_sparse_kv_extraction_compact_triton",
    "sparse_gqa_fwd_interface_triton",
    "sparse_gqa_fwd_interface_triton_ck",
    "sparse_gqa_packed_decode_triton",
    "sparse_gqa_paged_prefill_triton",
]
