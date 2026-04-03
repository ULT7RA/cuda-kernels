"""Prototype Triton-backed sparse attention helpers.

This module currently implements a streaming Top-K attention path that
avoids materialising the full (seq_len x seq_len) score matrix. The
implementation still relies on PyTorch matmuls for block processing, but
it lays the groundwork for swapping in fused Triton kernels in follow-up
work.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch

try:  # pragma: no cover - availability check
    # Suppress triton compilation warnings about missing CUDA dev tools
    import os
    import warnings
    os.environ['TRITON_DISABLE_LINE_INFO'] = '1'
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
    
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="triton")
        import triton  # noqa: F401
        import triton.language as tl  # noqa: F401
    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - availability check
    TRITON_AVAILABLE = False

    class _TritonStub:
        def jit(self, fn=None, **kwargs):
            if fn is None:
                def decorator(inner_fn):
                    return inner_fn
                return decorator
            return fn

    class _TLStub:
        def __getattr__(self, name):
            raise RuntimeError("Triton is required for sparse attention kernels.")

    triton = _TritonStub()  # type: ignore[assignment]
    tl = _TLStub()  # type: ignore[assignment]

TOPK_MAX_EVENTS = 2048  # Safety cap to keep memory bounded (legacy)
BLOCK_K = 128           # Keys processed per streaming chunk (legacy)

# Block-sparse kernel parameters (to be tuned in follow-ups)
BLOCK_SIZE = 32  # Number of tokens per block along sequence dimension
THREADS_PER_BLOCK = 128  # Triton num_warps * block_size, placeholder
EVENT_PROBE_CAP = 16  # Max per-row token probes
BLOCK_CAP_FRACTION = 0.005
BLOCK_CAP_MAX = 2


def _ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


def _build_block_mask(
    keep_mask: torch.Tensor,
    block_size: int = BLOCK_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Construct block-sparse metadata from elementwise keep mask.

    Returns:
        block_indices: (B, H, num_blocks, <=seq_blocks) int32 tensor of kept block ids
        block_counts:  (B, H, num_blocks) number of blocks kept per query block
    """
    batch, heads, seq_len, _ = keep_mask.shape
    num_blocks = _ceil_div(seq_len, block_size)

    keep_mask_reshaped = keep_mask.view(
        batch,
        heads,
        num_blocks,
        block_size,
        num_blocks,
        block_size,
    )
    block_scores = keep_mask_reshaped.any(dim=-1).any(dim=-2)

    max_blocks = int(block_scores.sum(dim=-1).max().item())
    max_blocks = max(max_blocks, 1)
    block_indices = torch.full(
        (batch, heads, num_blocks, max_blocks),
        -1,
        dtype=torch.int32,
        device=keep_mask.device,
    )
    block_counts = block_scores.sum(dim=-1).to(torch.int32)

    for b in range(batch):
        for h in range(heads):
            for qb in range(num_blocks):
                kept = torch.nonzero(
                    block_scores[b, h, qb], as_tuple=False
                ).squeeze(-1)
                if kept.numel() == 0:
                    continue
                count = kept.numel()
                block_indices[b, h, qb, :count] = kept.to(torch.int32)

    return block_indices, block_counts


if TRITON_AVAILABLE:

    @triton.jit
    def _blocksparse_attention_kernel(
        Q,
        K,
        V,
        Out,
        BlockIndices,
        BlockCounts,
        seq_len,
        head_dim,
        num_heads,
        stride_q_batch,
        stride_q_head,
        stride_q_seq,
        stride_q_dim,
        stride_k_batch,
        stride_k_head,
        stride_k_seq,
        stride_k_dim,
        stride_v_batch,
        stride_v_head,
        stride_v_seq,
        stride_v_dim,
        stride_o_batch,
        stride_o_head,
        stride_o_seq,
        stride_o_dim,
        stride_idx_batch,
        stride_idx_head,
        stride_idx_qblock,
        stride_counts_batch,
        stride_counts_head,
        stride_counts_qblock,
        scale,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_qb = tl.program_id(1)

        head = pid_bh % num_heads
        batch = pid_bh // num_heads

        q_block_id = pid_qb
        q_start = q_block_id * BLOCK_SIZE

        rows = q_start + tl.arange(0, BLOCK_SIZE)
        cols = tl.arange(0, HEAD_DIM)

        q_ptr = (
            Q
            + batch * stride_q_batch
            + head * stride_q_head
            + rows[:, None] * stride_q_seq
            + cols[None, :] * stride_q_dim
        )
        q_mask = rows[:, None] < seq_len

        q = tl.where(q_mask, tl.load(q_ptr, mask=q_mask, other=0.0), 0.0).to(tl.float32)

        out_acc = tl.zeros((BLOCK_SIZE, HEAD_DIM), dtype=tl.float32)
        m_i = tl.full((BLOCK_SIZE,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        counts_ptr = (
            BlockCounts
            + batch * stride_counts_batch
            + head * stride_counts_head
            + q_block_id * stride_counts_qblock
        )
        block_count = tl.load(counts_ptr, mask=True, other=0).to(tl.int32)

        idx_ptr_base = (
            BlockIndices
            + batch * stride_idx_batch
            + head * stride_idx_head
            + q_block_id * stride_idx_qblock
        )

        for block_pos in range(MAX_BLOCKS):
            blk_in_range = block_pos < block_count
            block_id = tl.load(
                idx_ptr_base + block_pos,
                mask=blk_in_range,
                other=-1,
            )
            valid = blk_in_range & (block_id >= 0)

            k_rows = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            kv_mask = (k_rows >= 0) & (k_rows < seq_len) & valid

            k_ptr = (
                K
                + batch * stride_k_batch
                + head * stride_k_head
                + k_rows[None, :] * stride_k_seq
                + cols[:, None] * stride_k_dim
            )
            v_ptr = (
                V
                + batch * stride_v_batch
                + head * stride_v_head
                + k_rows[:, None] * stride_v_seq
                + cols[None, :] * stride_v_dim
            )

            k_block = tl.load(k_ptr, mask=kv_mask[None, :], other=0.0).to(tl.float32)
            v_block = tl.load(v_ptr, mask=kv_mask[:, None], other=0.0).to(tl.float32)

            scores = tl.dot(q, k_block) * scale
            scores = tl.where(kv_mask[None, :], scores, float("-inf"))
            scores = tl.where(q_mask, scores, float("-inf"))

            scores_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, scores_max)

            exp_scores = tl.exp(scores - m_new[:, None])
            exp_scores = tl.where(
                kv_mask[None, :],
                exp_scores,
                0.0,
            )

            l_new = l_i * tl.exp(m_i - m_new) + tl.sum(exp_scores, axis=1)

            contribution = tl.dot(exp_scores, v_block)
            out_acc = (
                out_acc * (l_i * tl.exp(m_i - m_new))[:, None] + contribution
            ) / tl.maximum(l_new, 1e-6)[:, None]

            m_i = m_new
            l_i = l_new

        out_ptr = (
            Out
            + batch * stride_o_batch
            + head * stride_o_head
            + rows[:, None] * stride_o_seq
            + cols[None, :] * stride_o_dim
        )
        out_mask = q_mask
        tl.store(out_ptr, out_acc, mask=out_mask)

    def _launch_block_sparse_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indices: torch.Tensor,
        block_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Run the Triton block-sparse kernel."""
        batch, heads, seq_len, head_dim = q.shape
        num_blocks = _ceil_div(seq_len, BLOCK_SIZE)
        max_blocks = block_indices.shape[-1]

        out_fp32 = torch.zeros(
            batch,
            heads,
            seq_len,
            head_dim,
            dtype=torch.float32,
            device=q.device,
        )

        grid = (batch * heads, num_blocks)

        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
        block_indices_c = block_indices.contiguous()
        block_counts_c = block_counts.contiguous()

        scale = 1.0 / math.sqrt(head_dim)

        _blocksparse_attention_kernel[grid](
            Q=q_c,
            K=k_c,
            V=v_c,
            Out=out_fp32,
            BlockIndices=block_indices_c,
            BlockCounts=block_counts_c,
            seq_len=seq_len,
            head_dim=head_dim,
            num_heads=heads,
            stride_q_batch=q_c.stride(0),
            stride_q_head=q_c.stride(1),
            stride_q_seq=q_c.stride(2),
            stride_q_dim=q_c.stride(3),
            stride_k_batch=k_c.stride(0),
            stride_k_head=k_c.stride(1),
            stride_k_seq=k_c.stride(2),
            stride_k_dim=k_c.stride(3),
            stride_v_batch=v_c.stride(0),
            stride_v_head=v_c.stride(1),
            stride_v_seq=v_c.stride(2),
            stride_v_dim=v_c.stride(3),
            stride_o_batch=out_fp32.stride(0),
            stride_o_head=out_fp32.stride(1),
            stride_o_seq=out_fp32.stride(2),
            stride_o_dim=out_fp32.stride(3),
            stride_idx_batch=block_indices_c.stride(0),
            stride_idx_head=block_indices_c.stride(1),
            stride_idx_qblock=block_indices_c.stride(2),
            stride_counts_batch=block_counts_c.stride(0),
            stride_counts_head=block_counts_c.stride(1),
            stride_counts_qblock=block_counts_c.stride(2),
            scale=scale,
            BLOCK_SIZE=BLOCK_SIZE,
            HEAD_DIM=head_dim,
            MAX_BLOCKS=max_blocks,
        )
        if q.dtype == torch.float32:
            return out_fp32
        return out_fp32.to(q.dtype)

else:

    def _launch_block_sparse_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        block_indices: torch.Tensor,
        block_counts: torch.Tensor,
    ) -> torch.Tensor:
        raise RuntimeError(
            "Triton is not available; cannot execute block-sparse attention kernel."
        )


def has_triton() -> bool:
    """Return True when Triton kernels can be used on this runtime."""
    return TRITON_AVAILABLE and torch.cuda.is_available()


def _allocate_topk_buffers(
    batch: int,
    heads: int,
    seq_len: int,
    event_slots: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    top_values = torch.full(
        (batch, heads, seq_len, event_slots),
        float("-inf"),
        dtype=dtype,
        device=device,
    )
    top_indices = torch.zeros(
        (batch, heads, seq_len, event_slots),
        dtype=torch.int64,
        device=device,
    )
    row_max = torch.full(
        (batch, heads, seq_len, 1),
        float("-inf"),
        dtype=dtype,
        device=device,
    )
    return top_values, top_indices, row_max


def _streaming_topk_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    event_slots: int,
    block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute streaming Top-K scores without materialising full matrix."""
    batch, heads, seq_len, head_dim = q.shape
    device = q.device
    dtype = q.dtype
    scale = head_dim ** -0.5

    top_values, top_indices, row_max = _allocate_topk_buffers(
        batch, heads, seq_len, event_slots, dtype, device
    )

    for start in range(0, seq_len, block_size):
        end = min(start + block_size, seq_len)
        k_block = k[..., start:end, :]  # [B, H, block, D]
        # [B, H, seq_len, block]
        scores_block = torch.matmul(q, k_block.transpose(-2, -1)) * scale
        block_max = scores_block.max(dim=-1, keepdim=True)[0]
        row_max = torch.maximum(row_max, block_max)

        indices_block = torch.arange(
            start,
            end,
            device=device,
            dtype=torch.int64,
        ).view(1, 1, 1, -1)
        indices_block = indices_block.expand_as(scores_block)

        merged_values = torch.cat([top_values, scores_block], dim=-1)
        merged_indices = torch.cat([top_indices, indices_block], dim=-1)

        top_values, top_pos = torch.topk(
            merged_values,
            k=event_slots,
            dim=-1,
        )
        top_indices = torch.gather(merged_indices, -1, top_pos)

    return top_values, top_indices, row_max


def attend_spike_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float,
    leak: float,
    event_cap_pct: float,
    state: Optional[Dict[str, torch.Tensor]] = None,
    roi_heads: Optional[torch.Tensor] = None,
    debug: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Streaming sparse attention with Top-K selection per query row."""
    batch, heads, seq_len, head_dim = q.shape
    device = q.device
    dtype = q.dtype

    if seq_len == 0:
        return torch.empty_like(q), {"telemetry": {"spike_events": 0}}

    if roi_heads is not None and bool(roi_heads.any()):
        from .FLUXATTENHUT import _attend_dense  # local import

        return _attend_dense(q, k, v)

    if not TRITON_AVAILABLE:
        from .FLUXATTENHUT import _attend_dense  # local import

        return _attend_dense(q, k, v)

    event_slots = 0  # legacy; gating uses block norms

    q_fp32 = q.to(torch.float32)
    k_fp32 = k.to(torch.float32)

    num_blocks = _ceil_div(seq_len, BLOCK_SIZE)
    
    # Use event_cap_pct parameter instead of hardcoded fraction
    # Convert event_cap_pct (per-row) to block_cap_fraction (per-block)
    events_per_block = BLOCK_SIZE
    target_events_per_row = int(seq_len * event_cap_pct)
    target_blocks_per_row = max(1, target_events_per_row // events_per_block)
    block_cap_fraction = target_blocks_per_row / num_blocks
    
    block_cap = max(1, min(num_blocks, int(num_blocks * block_cap_fraction)))
    
    # Debug: print(f"[TRITON DEBUG] event_cap_pct={event_cap_pct:.3f}, target_events_per_row={target_events_per_row}, block_cap={block_cap}/{num_blocks} = {100*block_cap/num_blocks:.1f}%")

    pad_tokens = num_blocks * BLOCK_SIZE - seq_len
    if pad_tokens > 0:
        q_fp32 = torch.nn.functional.pad(q_fp32, (0, 0, 0, pad_tokens))
        k_fp32 = torch.nn.functional.pad(k_fp32, (0, 0, 0, pad_tokens))

    # ── Block scoring via representative-query ACTUAL attention scores ──
    # OLD approach used q_norm * k_norm (L2 products) which is WRONG —
    # two blocks can have high norms but zero attention (orthogonal).
    # NEW: compute real dot-product scores between block representatives.
    scale = head_dim ** -0.5
    q_blocks = q_fp32.view(batch, heads, num_blocks, BLOCK_SIZE, head_dim)
    k_blocks = k_fp32.view(batch, heads, num_blocks, BLOCK_SIZE, head_dim)

    # Mean of each block as representative — stable and cheap
    q_rep = q_blocks.mean(dim=3)  # [B, H, Qblocks, head_dim]
    k_rep = k_blocks.mean(dim=3)  # [B, H, Kblocks, head_dim]

    # Actual attention scores between block representatives
    block_scores = torch.matmul(q_rep, k_rep.transpose(-2, -1)) * scale

    row_max = block_scores.max(dim=-1, keepdim=True)[0]
    threshold = tau * row_max
    block_scores = torch.where(
        block_scores >= threshold,
        block_scores,
        torch.full_like(block_scores, float('-inf')),
    )

    top_block_vals, top_block_idx = torch.topk(
        block_scores,
        k=block_cap,
        dim=-1,
    )
    valid_blocks = torch.isfinite(top_block_vals)
    block_counts = valid_blocks.sum(dim=-1).to(torch.int32)
    block_indices = torch.where(
        valid_blocks,
        top_block_idx,
        top_block_idx.new_full(top_block_idx.shape, -1),
    )
    output = _launch_block_sparse_attention(
        q,
        k,
        v,
        block_indices,
        block_counts,
    )

    avg_blocks = block_counts.float().mean().item()
    kept_blocks_pct = 100.0 * (avg_blocks / max(1.0, float(num_blocks)))
    approx_tok_pct = (avg_blocks * BLOCK_SIZE) / max(1.0, float(seq_len))
    flops_saved_pct = 100.0 * (1.0 - approx_tok_pct)

    telemetry = {
        "backend": "block-topk",
        "blocks_avg": avg_blocks,
        "blocks_pct": kept_blocks_pct,
        "block_cap": block_cap,
        "flops_saved_pct": flops_saved_pct,
        "kept_events_pct": approx_tok_pct * 100.0,
        "heads_kept": 8.0,
    }
    if debug is not None:
        debug["blocks_avg"] = avg_blocks
        debug["blocks_pct"] = kept_blocks_pct
        debug["approx_token_pct"] = approx_tok_pct * 100.0
        debug["flops_saved_pct"] = flops_saved_pct

    new_state = {
        "block_indices": block_indices.detach(),
        "block_counts": block_counts.detach(),
        "telemetry": telemetry,
    }

    return output, new_state


