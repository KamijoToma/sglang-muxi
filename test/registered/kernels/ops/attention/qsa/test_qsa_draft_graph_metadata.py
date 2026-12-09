"""GPU tests for QSA multi-step draft CUDA-graph metadata refresh."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.qsa.graph_metadata import (
    launch_draft_graph_metadata,
    launch_graph_metadata,
    prepare_draft_graph_metadata,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _make_metadata(
    *,
    bs: int,
    max_pages: int,
    ratio: int,
    device: torch.device,
    state_dtype: torch.dtype = torch.int64,
    non_contiguous_page_table: bool = False,
):
    if non_contiguous_page_table:
        backing = torch.full(
            (bs, max_pages * 2), -1, dtype=torch.int32, device=device
        )
        page_table = backing[:, ::2]
    else:
        page_table = torch.full(
            (bs, max_pages), -1, dtype=torch.int32, device=device
        )
    idx = SimpleNamespace(
        compress_ratio=ratio,
        graph_compressed_lengths=torch.full((bs,), -1, dtype=torch.int32, device=device),
        graph_write_locs=torch.full((bs,), -1, dtype=torch.int32, device=device),
        graph_compressed_page_table=page_table,
        decode_logical_positions=torch.full((bs,), -1, dtype=torch.int32, device=device),
        pending_ring_slots=torch.full((bs,), -1, dtype=state_dtype, device=device),
        graph_ring_group_locs=torch.full(
            (bs, ratio), -1, dtype=torch.int32, device=device
        ),
        graph_prefix_lengths=torch.full((bs,), -1, dtype=torch.int32, device=device),
    )
    return SimpleNamespace(
        sequence_lengths=torch.full((bs,), -1, dtype=torch.int32, device=device),
        row_req_pool_indices=torch.full((bs,), -1, dtype=torch.int32, device=device),
        indexer_metadata=idx,
    )


def _buffer_tuple(m):
    idx = m.indexer_metadata
    return (
        m.sequence_lengths,
        m.row_req_pool_indices,
        idx.graph_compressed_lengths,
        idx.graph_write_locs,
        idx.graph_compressed_page_table,
        idx.decode_logical_positions,
        idx.pending_ring_slots,
        idx.graph_ring_group_locs,
        idx.graph_prefix_lengths,
    )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestQSADraftGraphMetadata(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda")
        self.ratio = 16
        self.compressed_page_size = 4
        self.full_page = self.ratio * self.compressed_page_size
        self.pool = SimpleNamespace(
            qsa_compress_ratio=self.ratio,
            qsa_compressed_page_size=self.compressed_page_size,
        )

    def _run_and_compare(
        self,
        *,
        steps: int,
        bs: int,
        max_pages: int,
        num_padding: int,
        state_dtype: torch.dtype = torch.int64,
        non_contiguous_page_table: bool = False,
    ) -> None:
        row_stride = max_pages * self.full_page
        req_to_token = torch.arange(
            12 * row_stride, dtype=torch.int32, device=self.device
        ).view(12, row_stride)
        # Ensure slot values map distinctly across pages so page-table indexing matters.
        req_to_token = req_to_token * 3 + 7
        seq_lens = torch.tensor(
            [15, 64, 127, 256, 31, 48][:bs], dtype=torch.int32, device=self.device
        )
        req_pool_indices = torch.arange(1, bs + 1, dtype=torch.int32, device=self.device)

        got_metas = tuple(
            _make_metadata(
                bs=bs,
                max_pages=max_pages,
                ratio=self.ratio,
                device=self.device,
                state_dtype=state_dtype,
                non_contiguous_page_table=non_contiguous_page_table,
            )
            for _ in range(steps)
        )
        ref_metas = tuple(
            _make_metadata(
                bs=bs,
                max_pages=max_pages,
                ratio=self.ratio,
                device=self.device,
                state_dtype=state_dtype,
                non_contiguous_page_table=non_contiguous_page_table,
            )
            for _ in range(steps)
        )

        args = prepare_draft_graph_metadata(got_metas, req_to_token, self.pool)
        self.assertIsNotNone(args[1])

        launch_draft_graph_metadata(
            args, seq_lens, req_pool_indices, bs, num_padding
        )
        for step, ref_m in enumerate(ref_metas):
            launch_graph_metadata(
                mode=0,
                bs=bs,
                num_rows=bs,
                seq_lens=seq_lens,
                req_pool_indices=req_pool_indices,
                extend_lens=None,
                extend_len=0,
                num_padding=num_padding,
                metadata=ref_m,
                req_to_token=req_to_token,
                pool=self.pool,
                seq_offset=step + 1,
            )
        torch.cuda.synchronize()

        for step in range(steps):
            for idx, (got_t, ref_t) in enumerate(
                zip(_buffer_tuple(got_metas[step]), _buffer_tuple(ref_metas[step]))
            ):
                self.assertEqual(got_t.dtype, ref_t.dtype)
                self.assertTrue(
                    torch.equal(got_t, ref_t),
                    f"Mismatch at steps={steps}, step={step}, buf={idx}, num_padding={num_padding}",
                )

    def test_multi_step_parity_including_multi_page_block(self) -> None:
        # max_pages=200 forces program_id(1) > 0 since PAGE_BLOCK=128.
        for steps in (1, 2, 3, 5):
            for num_padding in (0, 2):
                self._run_and_compare(
                    steps=steps,
                    bs=6,
                    max_pages=200,
                    num_padding=num_padding,
                    state_dtype=torch.int64,
                )

    def test_int32_state_slots_i64_mask_variant(self) -> None:
        self._run_and_compare(
            steps=3,
            bs=4,
            max_pages=16,
            num_padding=1,
            state_dtype=torch.int32,
        )

    def test_rejects_non_contiguous_cross_device_and_mismatched_dtype(self) -> None:
        req_to_token = torch.zeros((4, 1024), dtype=torch.int32, device=self.device)
        m_nc = _make_metadata(
            bs=4,
            max_pages=32,
            ratio=self.ratio,
            device=self.device,
            non_contiguous_page_table=True,
        )
        with self.assertRaisesRegex(ValueError, "must be contiguous"):
            prepare_draft_graph_metadata((m_nc,), req_to_token, self.pool)

        m_cpu = _make_metadata(bs=4, max_pages=8, ratio=self.ratio, device=self.device)
        m_cpu.sequence_lengths = m_cpu.sequence_lengths.cpu()
        with self.assertRaisesRegex(ValueError, "device"):
            prepare_draft_graph_metadata((m_cpu,), req_to_token, self.pool)

        m0 = _make_metadata(
            bs=4, max_pages=8, ratio=self.ratio, device=self.device, state_dtype=torch.int64
        )
        m1 = _make_metadata(
            bs=4, max_pages=8, ratio=self.ratio, device=self.device, state_dtype=torch.int32
        )
        with self.assertRaisesRegex(ValueError, "dtype"):
            prepare_draft_graph_metadata((m0, m1), req_to_token, self.pool)

        # Empty metadata sequence should prepare cleanly and return no-op on launch
        empty_args = prepare_draft_graph_metadata((), req_to_token, self.pool)
        self.assertIsNone(empty_args[1])
        launch_draft_graph_metadata(
            empty_args,
            torch.empty((0,), dtype=torch.int32, device=self.device),
            torch.empty((0,), dtype=torch.int32, device=self.device),
            0,
            0,
        )

    def test_zero_batch_size_noop(self) -> None:
        req_to_token = torch.zeros((2, 1024), dtype=torch.int32, device=self.device)
        metas = (_make_metadata(bs=2, max_pages=8, ratio=self.ratio, device=self.device),)
        args = prepare_draft_graph_metadata(metas, req_to_token, self.pool)
        seq_lens = torch.empty((0,), dtype=torch.int32, device=self.device)
        req_pool_indices = torch.empty((0,), dtype=torch.int32, device=self.device)
        launch_draft_graph_metadata(args, seq_lens, req_pool_indices, 0, 0)
        torch.cuda.synchronize()
        self.assertTrue(torch.all(metas[0].sequence_lengths == -1))

    def test_cuda_graph_capture_and_replay(self) -> None:
        bs, max_pages, steps = 4, 140, 3
        row_stride = max_pages * self.full_page
        req_to_token = torch.arange(
            10 * row_stride, dtype=torch.int32, device=self.device
        ).view(10, row_stride)
        seq_lens = torch.tensor([16, 32, 48, 64], dtype=torch.int32, device=self.device)
        req_pool_indices = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=self.device)

        got_metas = tuple(
            _make_metadata(bs=bs, max_pages=max_pages, ratio=self.ratio, device=self.device)
            for _ in range(steps)
        )
        args = prepare_draft_graph_metadata(got_metas, req_to_token, self.pool)
        # Warm up JIT compilation before CUDA graph capture.
        launch_draft_graph_metadata(args, seq_lens, req_pool_indices, bs, 1)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            launch_draft_graph_metadata(args, seq_lens, req_pool_indices, bs, 1)

        seq_lens.copy_(torch.tensor([63, 127, 191, 255], dtype=torch.int32, device=self.device))
        req_pool_indices.copy_(torch.tensor([5, 6, 7, 8], dtype=torch.int32, device=self.device))
        graph.replay()
        torch.cuda.synchronize()

        ref_metas = tuple(
            _make_metadata(bs=bs, max_pages=max_pages, ratio=self.ratio, device=self.device)
            for _ in range(steps)
        )
        for step, ref_m in enumerate(ref_metas):
            launch_graph_metadata(
                mode=0,
                bs=bs,
                num_rows=bs,
                seq_lens=seq_lens,
                req_pool_indices=req_pool_indices,
                extend_lens=None,
                extend_len=0,
                num_padding=1,
                metadata=ref_m,
                req_to_token=req_to_token,
                pool=self.pool,
                seq_offset=step + 1,
            )
        torch.cuda.synchronize()

        for step in range(steps):
            for idx, (got_t, ref_t) in enumerate(
                zip(_buffer_tuple(got_metas[step]), _buffer_tuple(ref_metas[step]))
            ):
                self.assertTrue(
                    torch.equal(got_t, ref_t),
                    f"CUDA Graph replay mismatch at step={step}, buf={idx}",
                )


if __name__ == "__main__":
    unittest.main()
