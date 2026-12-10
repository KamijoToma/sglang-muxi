"""Weight-free TileLang MQA operators for the simple QSA indexer;
the torch implementations are the fallback and the reference."""

import functools
import math
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

from sglang.srt.utils.device import (
    is_metax,
    is_gfx95_supported,
    is_gfx942_supported,
    is_hip,
    is_npu,
)

_is_npu = is_npu()
_is_metax = is_metax()

try:
    import flashinfer.comm  # noqa: F401
except ImportError:
    pass

try:
    import tilelang
    from tilelang import language as T

    HAS_TILELANG = True
except ImportError:
    tilelang = None
    T = None
    HAS_TILELANG = False


def _validate_q(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {q.shape}")


def _validate_k(k: torch.Tensor) -> None:
    if k.ndim != 3 or k.shape[1] != 1 or k.shape[2] <= 0:
        raise ValueError(f"QSA MQA requires k [tokens, 1, head_dim], got {k.shape}")


def torch_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for packed, variable-length prefill MQA."""

    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    scores = torch.einsum("mhd,nd->mnh", q.float(), k[:, 0].float())
    logits = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
    valid = (columns >= row_starts.to(q.device).reshape(-1, 1)) & (
        columns < row_ends.to(q.device).reshape(-1, 1)
    )
    return logits.masked_fill(~valid, -float("inf"))


def _validate_decode_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
) -> None:
    _validate_q(q)
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError(
            "QSA decode cache must be [pages, page_size, 1, head_dim], "
            f"got {tuple(k_cache.shape)}"
        )
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if page_table.ndim != 2 or page_table.shape[0] != q.shape[0]:
        raise ValueError("QSA decode page table must have one row per query")
    if context_lens.numel() != q.shape[0]:
        raise ValueError("QSA decode context lengths must have one entry per query")


def torch_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for variable-length paged decode MQA."""

    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    batch = q.shape[0]
    page_size = k_cache.shape[1]
    total = page_table.shape[1] * page_size
    gathered = k_cache[page_table.long().clamp_min(0).reshape(-1), :, 0].reshape(
        batch, total, q.shape[-1]
    )
    scores = torch.einsum("bhd,bnd->bnh", q.float(), gathered.float())
    scores = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    positions = torch.arange(total, device=q.device).unsqueeze(0)
    scores.masked_fill_(
        positions >= context_lens.to(q.device).reshape(-1, 1), -float("inf")
    )
    logits = torch.full(
        (batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
    )
    copy_len = min(total, max_model_len)
    if copy_len:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits


# TileLang dtype names of the scoring-kernel operands. The logits stay fp32.
_TILELANG_DTYPES = {
    torch.bfloat16: "bfloat16",
    torch.float8_e4m3fn: "float8_e4m3fn",
}


# gfx942 (MI300X/MI325X) has 64 KiB of LDS per workgroup; gfx950 has 160 KiB.
_GFX942_LDS_BYTES = 64 * 1024


def _prefill_num_stages(
    block_q: int, heads: int, block_n: int, head_dim: int, dtype: torch.dtype
) -> int:
    """Pipeline depth for the prefill kernels. The default 3 stages need
    (block_q * heads + 3 * block_n) * head_dim elements of shared memory, which
    overflows gfx942's LDS for bf16 at head_dim 128; use the deepest that fits."""
    if not is_gfx942_supported():
        return 3
    itemsize = torch.empty((), dtype=dtype).element_size()
    for stages in (3, 2, 1):
        lds_bytes = (block_q * heads + stages * block_n) * head_dim * itemsize
        if lds_bytes <= _GFX942_LDS_BYTES:
            return stages
    return 1


def _scoring_dtype(q: torch.Tensor, k: torch.Tensor) -> torch.dtype:
    """The dtype both GEMM operands run in: fp8 only when Q and K already are."""
    if q.dtype == torch.float8_e4m3fn or k.dtype == torch.float8_e4m3fn:
        if q.dtype != k.dtype:
            raise ValueError(
                "QSA fp8 scoring needs Q and the compressed K in the same dtype, "
                f"got q={q.dtype} k={k.dtype}"
            )
        return torch.float8_e4m3fn
    return torch.bfloat16


if HAS_TILELANG:

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
        dtype: str = "bfloat16",
    ):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], dtype),  # type: ignore
            K: T.Tensor([keys, head_dim], dtype),  # type: ignore
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(rows, block_q), threads=threads) as bx:
                q_shared = T.alloc_shared([block_q * heads, head_dim], dtype)
                k_shared = T.alloc_shared([block_n, head_dim], dtype)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))

                T.copy(Q[row_base * heads, 0], q_shared)
                for ni in T.Pipelined(
                    T.ceildiv(end_max - start_min, block_n), num_stages=num_stages
                ):
                    T.copy(K[start_min + ni * block_n, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        Logits[row_base + qi, start_min + ni * block_n + n] = reduced[
                            n, qi
                        ]

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_relative_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
        key_splits: int = 1,
        dtype: str = "bfloat16",
    ):
        """The packed prefill kernel with request-relative columns: row r's score
        for key ``Starts[r] + j`` lands in ``Logits[r, j]``, so the workspace is
        [rows, longest request] instead of [rows, all keys of the batch]. A
        second grid dimension splits each row block's key range, which keeps the
        grid full when few rows are scored."""
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")
        width = T.dynamic("width")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], dtype),  # type: ignore
            K: T.Tensor([keys, head_dim], dtype),  # type: ignore
            Logits: T.Tensor([rows, width], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(rows, block_q), key_splits, threads=threads) as (
                bx,
                by,
            ):
                q_shared = T.alloc_shared([block_q * heads, head_dim], dtype)
                k_shared = T.alloc_shared([block_n, head_dim], dtype)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))
                num_tiles = T.ceildiv(end_max - start_min, block_n)
                tiles_per_split = T.ceildiv(num_tiles, key_splits)
                tile_begin = by * tiles_per_split
                tile_count = T.max(T.min(num_tiles - tile_begin, tiles_per_split), 0)

                T.copy(Q[row_base * heads, 0], q_shared)
                for ti in T.Pipelined(tile_count, num_stages=num_stages):
                    key_base = start_min + (tile_begin + ti) * block_n
                    T.copy(K[key_base, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        column = key_base + n - Starts[row_base + qi]
                        # A row block can straddle requests; keep each row to
                        # its own window.
                        if column >= 0:
                            if column < width:
                                Logits[row_base + qi, column] = reduced[n, qi]

        return kernel

    @tilelang.jit
    def _tilelang_qsa_mqa_mask_kernel(threads: int = 512, block_k: int = 4096):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(rows, threads=threads) as bx:
                tx = T.thread_binding(0, threads, thread="threadIdx.x")
                for block in T.Pipelined(T.ceildiv(keys, block_k)):
                    for item in T.serial(block_k // threads):
                        column = block * block_k + item * threads + tx
                        if column < Starts[bx] or column >= Ends[bx]:
                            Logits[bx, column] = -T.infinity(T.float32)

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        ctas_per_row: int = 1,
        min_scored_len: int = 0,
        threads: int = 128,
        dtype: str = "bfloat16",
        groups_per_cta: int = 0,
    ):
        # The MMA layout needs 64 GEMM rows; a compressed page has full_page // ratio,
        # so pages are packed as sub-pages of one 64-row tile.
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        sub_pages = GROUP // page_size
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], dtype),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], dtype),  # type: ignore
            PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([batch], T.int32),  # type: ignore
            Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
            Scale: T.float32,
        ):
            # groups_per_cta == 0: a fixed number of CTAs per row strides over that
            # row's groups, so the grid does not scale with the page-table width.
            # groups_per_cta > 0: each CTA scores that many consecutive groups and
            # the grid spans the page table; CTAs past a row's context exit at once.
            grid_y = (
                T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta)
                if groups_per_cta > 0
                else ctas_per_row
            )
            with T.Kernel(batch, grid_y, threads=threads) as (bx, cta):
                q_shared = T.alloc_shared([heads, head_dim], dtype)
                k_shared = T.alloc_shared([GROUP, head_dim], dtype)
                scores = T.alloc_fragment([GROUP, heads], T.float32)
                reduced = T.alloc_fragment([GROUP], T.float32)
                context_len = T.alloc_var(T.int32)
                context_len = ContextLens[bx]
                num_groups = T.ceildiv(context_len, GROUP)

                # Rows at or below min_scored_len select every block, so their
                # scores are never read. Branches on groups_per_cta are trace-time,
                # keeping ROCm-only terms out of the CUDA kernel.
                if (
                    context_len > min_scored_len and cta * groups_per_cta < num_groups
                    if groups_per_cta > 0
                    else context_len > min_scored_len
                ):
                    T.copy(Q[bx, 0, :, :], q_shared)
                    for step in T.serial(
                        groups_per_cta
                        if groups_per_cta > 0
                        else T.ceildiv(num_groups, ctas_per_row)
                    ):
                        group = (
                            cta * groups_per_cta + step
                            if groups_per_cta > 0
                            else step * ctas_per_row + cta
                        )
                        if group < num_groups:
                            # TileLang's pipeliner rejects dynamic loops around smem
                            # copies; unroll the sub-pages at the Python level.
                            for sp in range(sub_pages):
                                if (group * sub_pages + sp) * page_size < context_len:
                                    T.copy(
                                        KCache[
                                            PageTable[bx, group * sub_pages + sp],
                                            :,
                                            0,
                                            :,
                                        ],
                                        k_shared[
                                            sp * page_size : (sp + 1) * page_size, :
                                        ],
                                    )
                            T.gemm(
                                k_shared,
                                q_shared,
                                scores,
                                transpose_B=True,
                                clear_accum=True,
                                policy=T.GemmWarpPolicy.FullCol,
                            )
                            for token, head in T.Parallel(GROUP, heads):
                                scores[token, head] = T.max(scores[token, head], 0.0)
                            T.reduce_sum(scores, reduced, dim=1, clear=True)
                            for token in T.Parallel(GROUP):
                                position = group * GROUP + token
                                if position < context_len:
                                    Logits[bx, position] = reduced[token] / Scale

        return kernel


def tilelang_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Validated TileLang packed prefill kernel with weights removed."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    if not rows or not keys:
        logits = torch.zeros((rows, keys), dtype=torch.float32, device=q.device)
        return logits.masked_fill_(
            torch.ones_like(logits, dtype=torch.bool), -float("inf")
        )
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    padding = (-rows) % block_q
    padded_rows = rows + padding
    # A torch.cat of the padding rows would copy the whole [rows, keys] fp32 matrix,
    # doubling the dominant prefill buffer; allocate pre-padded instead.
    logits = torch.zeros((padded_rows, keys), dtype=torch.float32, device=q.device)
    scoring_dtype = _scoring_dtype(q, k)
    q_padded = q.to(scoring_dtype).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    _tilelang_qsa_mqa_prefill_kernel(
        heads=heads,
        head_dim=head_dim,
        block_q=block_q,
        num_stages=_prefill_num_stages(block_q, heads, 64, head_dim, scoring_dtype),
        dtype=_TILELANG_DTYPES[scoring_dtype],
    )(
        q_padded.reshape(-1, head_dim),
        k[:, 0].to(scoring_dtype).contiguous(),
        logits,
        starts,
        ends,
    )
    # A leading-dimension slice that retains every column is already
    # contiguous, so do not copy this large matrix again when removing padding.
    logits = logits[:rows]
    logits.div_(score_scale or math.sqrt(head_dim))
    _tilelang_qsa_mqa_mask_kernel()(logits, starts[:rows], ends[:rows])
    return logits


# Key-split levels for the relative prefill kernel; few levels bound the
# TileLang specializations.
_PREFILL_KEY_SPLIT_LEVELS = (1, 2, 4, 8, 16, 32, 64)


def _prefill_key_splits(row_blocks: int, width: int, block_n: int, device) -> int:
    """Enough key splits for about two CTAs per SM, never more than the tiles."""
    wanted = -(-2 * _num_sms(device.index or 0) // max(row_blocks, 1))
    max_useful = max(1, -(-width // block_n))
    for level in _PREFILL_KEY_SPLIT_LEVELS:
        if level >= wanted or level >= max_useful:
            return level
    return _PREFILL_KEY_SPLIT_LEVELS[-1]


def torch_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Reference for the request-relative layout: ``out[r, j]`` is row r's
    score for key ``row_starts[r] + j`` for ``j < row_ends[r] - row_starts[r]``,
    and -inf elsewhere."""
    full = torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    columns = row_starts.to(q.device).long().reshape(-1, 1) + torch.arange(
        width, device=q.device
    )
    valid = columns < row_ends.to(q.device).long().reshape(-1, 1)
    gathered = full.gather(1, columns.clamp(max=max(k.shape[0] - 1, 0)))
    return gathered.masked_fill(~valid, -float("inf"))


def tilelang_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Packed prefill scoring into request-relative columns.

    Returns fp32 [rows, width] where ``[r, :row_ends[r] - row_starts[r]]`` holds
    the same values ``tilelang_qsa_mqa_prefill`` puts at
    ``[r, row_starts[r]:row_ends[r]]``. Columns past a row's length are left
    undefined: callers must read only each row's own section (the fast top-k
    reads ``[start, start + length)``). ``width`` must cover the longest row
    and comes from host lengths, so no device sync is needed to size it."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    width = max(int(width), 1)
    if not rows or not keys:
        return torch.full(
            (rows, width), -float("inf"), dtype=torch.float32, device=q.device
        )
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    block_n = 64
    padding = (-rows) % block_q
    padded_rows = rows + padding
    logits = torch.empty((padded_rows, width), dtype=torch.float32, device=q.device)
    scoring_dtype = _scoring_dtype(q, k)
    q_padded = q.to(scoring_dtype).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    _tilelang_qsa_mqa_prefill_relative_kernel(
        heads=heads,
        head_dim=head_dim,
        block_n=block_n,
        block_q=block_q,
        key_splits=_prefill_key_splits(
            padded_rows // block_q, width, block_n, q.device
        ),
        num_stages=_prefill_num_stages(
            block_q, heads, block_n, head_dim, scoring_dtype
        ),
        dtype=_TILELANG_DTYPES[scoring_dtype],
    )(
        q_padded.reshape(-1, head_dim),
        k[:, 0].to(scoring_dtype).contiguous(),
        logits,
        starts,
        ends,
    )
    logits = logits[:rows]
    logits.div_(score_scale or math.sqrt(head_dim))
    return logits


# CTAs per decode row: few enough levels to bound the TileLang specializations, and
# a grid of about four waves (at least one CTA per row).
_DECODE_CTAS_PER_ROW_LEVELS = (1, 16, 256)


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _decode_ctas_per_row(rows: int, device: torch.device) -> int:
    wanted = -(-4 * _num_sms(device.index or 0) // max(rows, 1))
    for level in _DECODE_CTAS_PER_ROW_LEVELS:
        if level >= wanted:
            return level
    return _DECODE_CTAS_PER_ROW_LEVELS[-1]


def tilelang_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
) -> torch.Tensor:
    """Validated TileLang paged decode kernel with weights removed.

    With ``min_scored_len`` > 0, rows whose context length is at most that are not
    scored and the logits past each row's context length are left unset: only for
    a top-k that selects every block of a row that fits k and reads nothing past
    the length."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    page_size = int(k_cache.shape[1])
    if page_size < 8 or 64 % page_size != 0:
        raise ValueError(
            "TileLang QSA decode requires a compressed page size of "
            f"8/16/32/64 (64-row GEMM sub-page packing), got {page_size}"
        )
    if min_scored_len > 0:
        logits = torch.empty(
            (q.shape[0], max_model_len), dtype=torch.float32, device=q.device
        )
    else:
        logits = torch.full(
            (q.shape[0], max_model_len),
            -float("inf"),
            dtype=torch.float32,
            device=q.device,
        )
    # MI355X: four wavefronts per CTA (about 1.5x) and consecutive groups per CTA over
    # a page-table-wide grid (bit-exact); other devices keep the kernel defaults. Two
    # groups per CTA up to 48 rows, four above: measured fastest at each row count
    # (q.shape[0] is fixed per CUDA graph; the per-row context is not known here).
    gfx95_launch = (
        {"threads": 256, "groups_per_cta": 2 if q.shape[0] <= 48 else 4}
        if is_gfx95_supported()
        else {}
    )
    # An empty page table would give the page-table-wide grid zero CTAs.
    if (
        not q.shape[0]
        or not max_model_len
        or (gfx95_launch and not page_table.shape[1])
    ):
        return logits
    # CUDA MMA accepts an eight-wide N dimension, while ROCm MFMA requires
    # sixteen. Zero-padding preserves the weight-free head sum on both paths.
    query_heads, head_dim = q.shape[1:]
    head_alignment = 16 if is_hip() else 8
    kernel_heads = max(
        head_alignment,
        ((query_heads + head_alignment - 1) // head_alignment) * head_alignment,
    )
    scoring_dtype = _scoring_dtype(q, k_cache)
    q_kernel = q.to(scoring_dtype)
    if kernel_heads != query_heads:
        q_kernel = torch.cat(
            [
                q_kernel,
                q_kernel.new_zeros(q.shape[0], kernel_heads - query_heads, head_dim),
            ],
            dim=1,
        )
    _tilelang_qsa_mqa_decode_kernel(
        heads=kernel_heads,
        head_dim=head_dim,
        page_size=page_size,
        # Unused with groups_per_cta (it sets the grid); fixed so it does not
        # multiply the kernel specializations.
        ctas_per_row=(
            1 if gfx95_launch else _decode_ctas_per_row(q.shape[0], q.device)
        ),
        min_scored_len=min_scored_len,
        dtype=_TILELANG_DTYPES[scoring_dtype],
        **gfx95_launch,
    )(
        q_kernel.unsqueeze(1).contiguous(),
        k_cache.to(scoring_dtype).contiguous(),
        page_table.to(device=q.device, dtype=torch.int32).contiguous(),
        context_lens.to(device=q.device, dtype=torch.int32).contiguous(),
        logits,
        float(score_scale or math.sqrt(head_dim)),
    )
    return logits


def qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    if _is_npu:
        if score_scale is not None:
            raise ValueError("Custom MQA scale is outside the model contract")
        from sgl_kernel_npu.operators.indexer import qsa_mqa_packed

        return qsa_mqa_packed(q, k, row_starts, row_ends)
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    if q.is_cuda and _is_metax and triton is not None:
        return triton_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    return torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)


def qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Request-relative prefill scoring; see ``tilelang_qsa_mqa_prefill_relative``."""
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill_relative(
            q, k, row_starts, row_ends, width, score_scale
        )
    return torch_qsa_mqa_prefill_relative(
        q, k, row_starts, row_ends, width, score_scale
    )




_TRITON_DECODE_CTAS_PER_ROW_LEVELS = (1, 4, 16, 32, 64)


def _triton_decode_ctas_per_row(rows: int, device: torch.device) -> int:
    wanted = max(1, (2 * _num_sms(device.index or 0)) // max(rows, 1))
    for level in _TRITON_DECODE_CTAS_PER_ROW_LEVELS:
        if level >= wanted:
            return level
    return _TRITON_DECODE_CTAS_PER_ROW_LEVELS[-1]


if triton is not None:

    @triton.jit
    def _triton_qsa_mqa_prefill_kernel(
        q_ptr,
        k_ptr,
        rs_ptr,
        re_ptr,
        out_ptr,
        inv_scale,
        M,
        N,
        sq0,
        sq1,
        sq2,
        sk0,
        sk2,
        so0,
        so1,
        HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N

        row_starts = tl.load(rs_ptr + offs_m, mask=m_mask, other=0)
        row_ends = tl.load(re_ptr + offs_m, mask=m_mask, other=0)

        min_start = tl.min(tl.where(m_mask, row_starts, N), axis=0)
        max_end = tl.max(tl.where(m_mask, row_ends, 0), axis=0)
        if pid_n * BLOCK_N >= max_end or (pid_n + 1) * BLOCK_N <= min_start:
            tl.store(
                out_ptr
                + offs_m[:, None].to(tl.int64) * so0
                + offs_n[None, :].to(tl.int64) * so1,
                tl.full([BLOCK_M, BLOCK_N], -float("inf"), tl.float32),
                mask=m_mask[:, None] & n_mask[None, :],
            )
            return

        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < HEAD_DIM
        k_tile = tl.load(
            k_ptr + offs_n[:, None].to(tl.int64) * sk0 + offs_d[None, :] * sk2,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        k_t = tl.trans(k_tile)
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for h in tl.static_range(HEADS):
            q_h = tl.load(
                q_ptr
                + offs_m[:, None].to(tl.int64) * sq0
                + h * sq1
                + offs_d[None, :] * sq2,
                mask=m_mask[:, None] & d_mask[None, :],
                other=0.0,
            )
            s = tl.dot(q_h, k_t)
            acc += tl.maximum(s, 0.0)
        acc = acc * inv_scale
        valid = (
            m_mask[:, None]
            & n_mask[None, :]
            & (offs_n[None, :] >= row_starts[:, None])
            & (offs_n[None, :] < row_ends[:, None])
        )
        acc = tl.where(valid, acc, -float("inf"))
        tl.store(
            out_ptr
            + offs_m[:, None].to(tl.int64) * so0
            + offs_n[None, :].to(tl.int64) * so1,
            acc,
            mask=m_mask[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _triton_qsa_mqa_decode_kernel(
        q_ptr,
        k_cache_ptr,
        page_table_ptr,
        context_lens_ptr,
        logits_ptr,
        inv_scale,
        max_model_len,
        max_pages,
        min_scored_len,
        sq0,
        sq1,
        sq2,
        sk0,
        sk1,
        sk3,
        spt0,
        spt1,
        sl0,
        sl1,
        HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_D: tl.constexpr,
        NUM_CTAS_PER_ROW: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        cta_id = tl.program_id(1)
        ctx_len = tl.load(context_lens_ptr + b)
        if ctx_len <= min_scored_len:
            return
        limit_len = tl.minimum(ctx_len, max_model_len)
        num_pages_row = tl.minimum((limit_len + PAGE_SIZE - 1) // PAGE_SIZE, max_pages)
        if cta_id >= num_pages_row:
            return

        offs_d = tl.arange(0, BLOCK_D)
        offs_h = tl.arange(0, BLOCK_H)
        q_mask = (offs_d[:, None] < HEAD_DIM) & (offs_h[None, :] < HEADS)
        q_t = tl.load(
            q_ptr + b * sq0 + offs_h[None, :] * sq1 + offs_d[:, None] * sq2,
            mask=q_mask,
            other=0.0,
        )

        offs_p = tl.arange(0, BLOCK_P)
        k_mask = (offs_p[:, None] < PAGE_SIZE) & (offs_d[None, :] < HEAD_DIM)
        valid_p = offs_p < PAGE_SIZE

        p = cta_id
        while p < num_pages_row:
            page_id = tl.load(page_table_ptr + b * spt0 + p * spt1).to(tl.int64)
            page_id = tl.maximum(page_id, 0)
            k_tile = tl.load(
                k_cache_ptr + page_id * sk0 + offs_p[:, None] * sk1 + offs_d[None, :] * sk3,
                mask=k_mask,
                other=0.0,
            ).to(q_t.dtype)
            scores = tl.dot(k_tile, q_t)
            scores = tl.maximum(scores, 0.0)
            reduced = tl.sum(scores, axis=1) * inv_scale
            pos = p * PAGE_SIZE + offs_p
            valid_pos = pos < limit_len
            store_mask = valid_p & valid_pos
            tl.store(logits_ptr + b * sl0 + pos * sl1, reduced, mask=store_mask)
            p += NUM_CTAS_PER_ROW


def triton_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Pure Triton BF16 packed variable-length prefill MQA kernel."""
    if triton is None:
        raise RuntimeError("Triton is unavailable")
    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    m, heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    n = int(k.shape[0])
    out = torch.empty((m, n), dtype=torch.float32, device=q.device)
    if m == 0 or n == 0:
        return out

    scoring_dtype = _scoring_dtype(q, k)
    q_kernel = q if q.dtype == scoring_dtype else q.to(scoring_dtype)
    k_kernel = k if k.dtype == scoring_dtype else k.to(scoring_dtype)
    rs = (
        row_starts
        if (
            row_starts.device == q.device
            and row_starts.dtype == torch.int32
            and row_starts.is_contiguous()
        )
        else row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    )
    re = (
        row_ends
        if (
            row_ends.device == q.device
            and row_ends.dtype == torch.int32
            and row_ends.is_contiguous()
        )
        else row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    )
    block_m = 64
    block_n = 64
    block_d = max(16, triton.next_power_of_2(head_dim))
    inv_scale = 1.0 / float(score_scale or math.sqrt(head_dim))
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _triton_qsa_mqa_prefill_kernel[grid](
        q_kernel,
        k_kernel,
        rs,
        re,
        out,
        inv_scale,
        m,
        n,
        q_kernel.stride(0),
        q_kernel.stride(1),
        q_kernel.stride(2),
        k_kernel.stride(0),
        k_kernel.stride(2),
        out.stride(0),
        out.stride(1),
        HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_D=block_d,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=1,
    )
    return out


def triton_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
) -> torch.Tensor:
    """Pure Triton paged QSA decode MQA kernel (CUDA-Graph safe, zero host sync)."""
    if triton is None:
        raise RuntimeError("Triton is unavailable")
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    batch, heads, head_dim = q.shape
    page_size = int(k_cache.shape[1])
    if min_scored_len > 0:
        logits = torch.empty(
            (batch, max_model_len), dtype=torch.float32, device=q.device
        )
    else:
        logits = torch.full(
            (batch, max_model_len),
            -float("inf"),
            dtype=torch.float32,
            device=q.device,
        )
    if batch == 0 or max_model_len == 0 or page_table.shape[1] == 0:
        return logits

    scoring_dtype = _scoring_dtype(q, k_cache)
    q_kernel = q if q.dtype == scoring_dtype else q.to(scoring_dtype)
    pt = (
        page_table
        if page_table.device == q.device and page_table.dtype == torch.int32
        else page_table.to(device=q.device, dtype=torch.int32)
    )
    cl = (
        context_lens
        if context_lens.device == q.device and context_lens.dtype == torch.int32
        else context_lens.to(device=q.device, dtype=torch.int32)
    )
    ctas_per_row = _triton_decode_ctas_per_row(batch, q.device)
    block_h = max(16, triton.next_power_of_2(heads))
    block_p = max(16, triton.next_power_of_2(page_size))
    block_d = max(16, triton.next_power_of_2(head_dim))
    inv_scale = 1.0 / float(score_scale or math.sqrt(head_dim))

    _triton_qsa_mqa_decode_kernel[(batch, ctas_per_row)](
        q_kernel,
        k_cache,
        pt,
        cl,
        logits,
        inv_scale,
        int(max_model_len),
        int(pt.shape[1]),
        int(min_scored_len),
        q_kernel.stride(0),
        q_kernel.stride(1),
        q_kernel.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        pt.stride(0),
        pt.stride(1),
        logits.stride(0),
        logits.stride(1),
        HEADS=heads,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
        BLOCK_H=block_h,
        BLOCK_P=block_p,
        BLOCK_D=block_d,
        NUM_CTAS_PER_ROW=ctas_per_row,
        num_warps=4,
        num_stages=1,
    )
    return logits


def qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
) -> torch.Tensor:
    if _is_npu:
        if score_scale is not None:
            raise ValueError("Custom MQA scale is outside the model contract")
        from sgl_kernel_npu.operators.indexer import qsa_mqa_paged

        return qsa_mqa_paged(q, k_cache, page_table, context_lens, max_model_len)
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_decode(
            q,
            k_cache,
            page_table,
            context_lens,
            max_model_len,
            score_scale,
            min_scored_len=min_scored_len,
        )
    if q.is_cuda and _is_metax and triton is not None:
        return triton_qsa_mqa_decode(
            q,
            k_cache,
            page_table,
            context_lens,
            max_model_len,
            score_scale,
            min_scored_len=min_scored_len,
        )
    return torch_qsa_mqa_decode(
        q, k_cache, page_table, context_lens, max_model_len, score_scale
    )


__all__ = [
    "HAS_TILELANG",
    "qsa_mqa_decode",
    "qsa_mqa_prefill",
    "qsa_mqa_prefill_relative",
    "tilelang_qsa_mqa_decode",
    "tilelang_qsa_mqa_prefill",
    "tilelang_qsa_mqa_prefill_relative",
    "torch_qsa_mqa_decode",
    "torch_qsa_mqa_prefill",
    "torch_qsa_mqa_prefill_relative",
    "triton_qsa_mqa_decode",
    "triton_qsa_mqa_prefill",
]
