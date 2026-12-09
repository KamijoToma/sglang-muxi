from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.utils import is_metax, is_cuda, is_hip, is_musa, is_xpu

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_musa = is_musa()

if _is_cuda or _is_hip or _is_xpu or _is_musa:
    from sglang.kernels.ops.moe import moe_align_block_size as sgl_moe_align_block_size

if _is_cuda:
    from sglang.kernels.ops.moe.moe_align_small_numel import (
        SMALL_NUMEL_LIMIT,
        moe_align_small_numel,
    )

# Where the CUDA kernel's own small-batch single-block path stops: its
# per-thread histogram costs 4 * (buckets + 1) ** 2 bytes of shared memory.
_CUDA_SMALL_BATCH_MAX_BUCKETS = 64


@triton.jit
def _moe_align_count_rank_kernel(
    topk_ids_ptr,
    counts_ptr,
    ranks_ptr,
    num_experts,
    numel,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    eid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
    valid = (eid >= 0) & (eid < num_experts)
    bucket = tl.where(valid, eid + 1, 0)
    rank = tl.atomic_add(counts_ptr + bucket, 1, mask=mask)
    tl.store(ranks_ptr + offs, rank, mask=mask)


@triton.jit
def _moe_align_cumsum_kernel(
    counts_ptr,
    offsets_ptr,
    num_tokens_post_pad_ptr,
    num_buckets,
    block_size,
    E_PAD: tl.constexpr,
):
    offs = tl.arange(0, E_PAD)
    mask = offs < num_buckets
    cnt = tl.load(counts_ptr + offs, mask=mask, other=0)
    blocks = tl.where(mask, (cnt + block_size - 1) // block_size, 0)
    padded = blocks * block_size
    cum = tl.cumsum(padded, axis=0)
    off = cum - padded
    tl.store(offsets_ptr + offs, off, mask=mask)
    total = tl.sum(padded, axis=0)
    tl.store(num_tokens_post_pad_ptr, total)


@triton.jit
def _moe_align_fill_expert_and_pad_kernel(
    counts_ptr,
    offsets_ptr,
    expert_ids_ptr,
    sorted_ids_ptr,
    block_size,
    numel,
    BLOCK_PAD: tl.constexpr,
):
    b = tl.program_id(0)
    cnt = tl.load(counts_ptr + b)
    if cnt == 0:
        return
    off = tl.load(offsets_ptr + b)
    blocks = (cnt + block_size - 1) // block_size
    padded = blocks * block_size
    eid = b - 1
    b_start = off // block_size
    for i in range(0, blocks):
        tl.store(expert_ids_ptr + b_start + i, eid)
    pad_cnt = padded - cnt
    if pad_cnt > 0:
        offs_p = tl.arange(0, BLOCK_PAD)
        tl.store(
            sorted_ids_ptr + off + cnt + offs_p,
            numel,
            mask=offs_p < pad_cnt,
        )


@triton.jit
def _moe_align_scatter_kernel(
    topk_ids_ptr,
    ranks_ptr,
    offsets_ptr,
    sorted_ids_ptr,
    num_experts,
    numel,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    eid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int32)
    valid = (eid >= 0) & (eid < num_experts)
    bucket = tl.where(valid, eid + 1, 0)
    r = tl.load(ranks_ptr + offs, mask=mask, other=0)
    base = tl.load(offsets_ptr + bucket, mask=mask, other=0)
    tl.store(sorted_ids_ptr + base + r, offs.to(tl.int32), mask=mask)


def moe_align_block_size_triton_mars(
    topk_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    cumsum_buffer: torch.Tensor,
) -> None:
    """Pure-Triton, zero-host-sync, CUDA-Graph-safe moe_align_block_size for Mars."""
    dev = topk_ids.device
    numel = topk_ids.numel()
    num_buckets = num_experts + 1
    counts = torch.zeros((num_buckets,), dtype=torch.int32, device=dev)
    offsets = cumsum_buffer[:num_buckets]
    if numel > 0:
        ranks = torch.empty((numel,), dtype=torch.int32, device=dev)
        grid = (triton.cdiv(numel, 256),)
        _moe_align_count_rank_kernel[grid](
            topk_ids,
            counts,
            ranks,
            num_experts,
            numel,
            BLOCK=256,
        )
    e_pad = triton.next_power_of_2(max(num_buckets, 2))
    _moe_align_cumsum_kernel[(1,)](
        counts,
        offsets,
        num_tokens_post_pad,
        num_buckets,
        block_size,
        E_PAD=e_pad,
    )
    if numel > 0:
        _moe_align_fill_expert_and_pad_kernel[(num_buckets,)](
            counts,
            offsets,
            expert_ids,
            sorted_ids,
            block_size,
            numel,
            BLOCK_PAD=triton.next_power_of_2(max(block_size, 2)),
        )
        _moe_align_scatter_kernel[grid](
            topk_ids,
            ranks,
            offsets,
            sorted_ids,
            num_experts,
            numel,
            BLOCK=256,
        )


def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    ignore_invalid_expert: bool = False,
    *,
    return_inactive_prefix_count: bool = False,
    pad_expert_ids: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Aligns the token distribution across experts to be compatible with block
    size for matrix multiplication.

    Parameters:
    - topk_ids: A tensor of shape [total_tokens, top_k] representing the
        top-k expert indices for each token.
    - block_size: The block size used in block matrix multiplication.
    - num_experts: The total number of experts.

    Returns:
    - sorted_token_ids: A tensor containing the sorted token indices according
        to their allocated expert.
    - expert_ids: A tensor indicating the assigned expert index for each block.
    - num_tokens_post_padded: The total number of tokens after padding,
        ensuring divisibility by block_size. Opting into ``return_inactive_prefix_count``
        returns int32 ``[padded_tokens, inactive_blocks]`` from a supporting local
        producer; the second word counts negative physical blocks, not tokens.

    This function pads the number of tokens that each expert needs to process
    so that it is divisible by block_size.
    Padding ensures that during block matrix multiplication, the dimensions
    align correctly.

    Example:
    Given topk_ids = [[2, 3, 4], [1, 2, 4], [1, 3, 4], [1, 2, 3]],
    block_size = 4, and num_experts = 4:
    - We initially have 12 tokens (after repeating 'top_k' times) and 4 experts,
        with each expert needing to process 3 tokens.
    - As block_size is 4, we pad 1 token for each expert.
    - First, flatten topk_ids to [2, 3, 4, 1, 2, 4, 1, 3, 4, 1, 2, 3].
    - Then append padding tokens [12, 12, 12, 12] for each block.
    - After sorting by expert index, we obtain token_ids
        [3, 6, 9, 12, 0, 4, 10, 12, 1, 7, 11, 12, 2, 5, 8, 12].
        Tokens 12 are non-existent (padding) and are ignored in
        the subsequent matrix multiplication.
    - The padding ensures that the total number of tokens is now divisible
        by block_size for proper block matrix operations.
    """
    if pad_expert_ids and (not _is_cuda or ignore_invalid_expert):
        raise ValueError(
            "Padding expert IDs requires CUDA and the invalid-expert bucket"
        )

    if return_inactive_prefix_count:
        if not _is_cuda or ignore_invalid_expert or num_experts > 8191:
            raise ValueError(
                "Inactive-prefix counts require CUDA alignment with at most 8191 experts and the +1 bucket convention"
            )
    # ===== TO BE REFACTORED ====
    if _SGLANG_EXPERIMENTAL_LORA_OPTI and not pad_expert_ids:
        from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

        if lora_envs.SGLANG_OPT_USE_JIT_KERNEL_MOE_ALIGN.get() and num_experts <= 8191:
            from sglang.kernels.ops.lora.moe.virtual_experts import (
                _align_block_size_jit,
            )

            if return_inactive_prefix_count:
                return _align_block_size_jit(
                    topk_ids,
                    block_size,
                    num_experts,
                    return_inactive_prefix_count=return_inactive_prefix_count,
                    map_invalid_experts_to_sentinel=False,
                )
            return _align_block_size_jit(
                topk_ids,
                block_size,
                num_experts,
                map_invalid_experts_to_sentinel=False,
            )
    # ===== END TO BE REFACTORED ====

    if topk_ids.numel() < num_experts + 1:
        max_num_tokens_padded = topk_ids.numel() * block_size
    else:
        max_num_tokens_padded = topk_ids.numel() + (num_experts + 1) * (block_size - 1)
    # The align kernel pads sorted_ids with int4 stores.
    max_num_tokens_padded = (max_num_tokens_padded + 3) // 4 * 4

    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty(
        (2 if return_inactive_prefix_count else 1,),
        dtype=torch.int32,
        device=topk_ids.device,
    )

    # In EP, expert_ids for filtered experts are -1. We have num_experts + 1 ids in total.
    cumsum_buffer = torch.empty(
        (num_experts + 2,), dtype=torch.int32, device=topk_ids.device
    )

    # Tiny-batch fast path (bs=1 decode): one single-CTA triton launch replaces
    # the generic align + count_and_sort pair, covering the corner the CUDA
    # small-batch kernel cannot reach. Below that bucket limit the CUDA kernel
    # is already a single launch and does O(numel) work where this one does
    # O(numel ** 2) pairwise, so leave that side to it. ignore_invalid_expert is
    # a different contract from the "+1 offset" convention this kernel implements.
    if (
        _is_cuda
        and topk_ids.numel() <= SMALL_NUMEL_LIMIT
        and num_experts + 1 > _CUDA_SMALL_BATCH_MAX_BUCKETS
        and not ignore_invalid_expert
        and not pad_expert_ids
    ):
        moe_align_small_numel(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            write_inactive_prefix_count=return_inactive_prefix_count,
        )
        return sorted_ids, expert_ids, num_tokens_post_pad

    # ===== TO BE REFACTORED ====
    use_jit_align = return_inactive_prefix_count or pad_expert_ids
    if _SGLANG_EXPERIMENTAL_LORA_OPTI:
        from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

        use_jit_align = (
            use_jit_align or lora_envs.SGLANG_OPT_USE_JIT_KERNEL_MOE_ALIGN.get()
        )
    if use_jit_align:
        from sglang.kernels.ops.moe.moe_align import (
            moe_align_block_size as jit_moe_align_block_size,
        )

        jit_moe_align_block_size(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
            write_inactive_prefix_count=return_inactive_prefix_count,
            pad_expert_ids=pad_expert_ids,
        )
    # ===== END TO BE REFACTORED ====
    elif is_metax() and not ignore_invalid_expert:
        if num_experts + 1 <= 4096:
            moe_align_block_size_triton_mars(
                topk_ids,
                num_experts,
                block_size,
                sorted_ids,
                expert_ids,
                num_tokens_post_pad,
                cumsum_buffer,
            )
            return sorted_ids, expert_ids, num_tokens_post_pad
        from sglang.srt.rocm_muse_spark.muse_moe_triton import (
            moe_align_block_size_torch,
        )

        valid_ids = torch.where(
            (topk_ids >= 0) & (topk_ids < num_experts), topk_ids, -1
        )
        s_ids, b_ids, n_pad = moe_align_block_size_torch(
            valid_ids, num_experts + 1, -1, block_size
        )
        return (
            s_ids[:max_num_tokens_padded],
            b_ids[:max_num_m_blocks] - 1,
            n_pad,
        )
    else:
        sgl_moe_align_block_size(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
            ignore_invalid_expert,
        )
    return sorted_ids, expert_ids, num_tokens_post_pad
