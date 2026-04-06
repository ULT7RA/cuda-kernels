from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch

try:
    import os
    import warnings
    os.environ['TRITON_DISABLE_LINE_INFO'] = '1'
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="triton")
        import triton
        import triton.language as tl
    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False

    class _TritonStub:
        def jit(self, fn=None, **kwargs):
            if fn is None:
                return lambda inner_fn: inner_fn
            return fn

    class _TLStub:
        def __getattr__(self, name):
            raise RuntimeError("Triton is required for spike attention.")

    triton = _TritonStub()
    tl = _TLStub()

BLOCK_SIZE = 32


def _ceil_div(x: int, y: int) -> int:
    return (x + y - 1) // y


if TRITON_AVAILABLE:

    @triton.jit
    def _blocksparse_attention_kernel(
        Q, K, V, Out,
        BlockIndices, BlockCounts,
        seq_len, head_dim, num_heads,
        stride_q_batch, stride_q_head, stride_q_seq, stride_q_dim,
        stride_k_batch, stride_k_head, stride_k_seq, stride_k_dim,
        stride_v_batch, stride_v_head, stride_v_seq, stride_v_dim,
        stride_o_batch, stride_o_head, stride_o_seq, stride_o_dim,
        stride_idx_batch, stride_idx_head, stride_idx_qblock,
        stride_counts_batch, stride_counts_head, stride_counts_qblock,
        scale,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        MAX_BLOCKS: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_qb = tl.program_id(1)
        head = pid_bh % num_heads
        batch = pid_bh // num_heads
        q_start = pid_qb * BLOCK_SIZE
        rows = q_start + tl.arange(0, BLOCK_SIZE)
        cols = tl.arange(0, HEAD_DIM)

        q_ptr = Q + batch * stride_q_batch + head * stride_q_head + rows[:, None] * stride_q_seq + cols[None, :] * stride_q_dim
        q_mask = rows[:, None] < seq_len
        q = tl.where(q_mask, tl.load(q_ptr, mask=q_mask, other=0.0), 0.0).to(tl.float32)

        out_acc = tl.zeros((BLOCK_SIZE, HEAD_DIM), dtype=tl.float32)
        m_i = tl.full((BLOCK_SIZE,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        block_count = tl.load(BlockCounts + batch * stride_counts_batch + head * stride_counts_head + pid_qb * stride_counts_qblock, mask=True, other=0).to(tl.int32)
        idx_ptr_base = BlockIndices + batch * stride_idx_batch + head * stride_idx_head + pid_qb * stride_idx_qblock

        for block_pos in range(MAX_BLOCKS):
            blk_in_range = block_pos < block_count
            block_id = tl.load(idx_ptr_base + block_pos, mask=blk_in_range, other=-1)
            valid = blk_in_range & (block_id >= 0)
            k_rows = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            kv_mask = (k_rows >= 0) & (k_rows < seq_len) & valid

            k_ptr = K + batch * stride_k_batch + head * stride_k_head + k_rows[None, :] * stride_k_seq + cols[:, None] * stride_k_dim
            v_ptr = V + batch * stride_v_batch + head * stride_v_head + k_rows[:, None] * stride_v_seq + cols[None, :] * stride_v_dim

            k_block = tl.load(k_ptr, mask=kv_mask[None, :], other=0.0).to(tl.float32)
            v_block = tl.load(v_ptr, mask=kv_mask[:, None], other=0.0).to(tl.float32)

            scores = tl.dot(q, k_block) * scale
            scores = tl.where(kv_mask[None, :], scores, float("-inf"))
            scores = tl.where(q_mask, scores, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            exp_scores = tl.where(kv_mask[None, :], tl.exp(scores - m_new[:, None]), 0.0)
            l_new = l_i * tl.exp(m_i - m_new) + tl.sum(exp_scores, axis=1)
            out_acc = (out_acc * (l_i * tl.exp(m_i - m_new))[:, None] + tl.dot(exp_scores, v_block)) / tl.maximum(l_new, 1e-6)[:, None]
            m_i = m_new
            l_i = l_new

        out_ptr = Out + batch * stride_o_batch + head * stride_o_head + rows[:, None] * stride_o_seq + cols[None, :] * stride_o_dim
        tl.store(out_ptr, out_acc, mask=q_mask)

    def _launch_block_sparse_attention(q, k, v, block_indices, block_counts):
        batch, heads, seq_len, head_dim = q.shape
        num_blocks = _ceil_div(seq_len, BLOCK_SIZE)
        max_blocks = block_indices.shape[-1]
        out_fp32 = torch.zeros(batch, heads, seq_len, head_dim, dtype=torch.float32, device=q.device)
        q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
        bi_c, bc_c = block_indices.contiguous(), block_counts.contiguous()
        _blocksparse_attention_kernel[(batch * heads, num_blocks)](
            Q=q_c, K=k_c, V=v_c, Out=out_fp32,
            BlockIndices=bi_c, BlockCounts=bc_c,
            seq_len=seq_len, head_dim=head_dim, num_heads=heads,
            stride_q_batch=q_c.stride(0), stride_q_head=q_c.stride(1), stride_q_seq=q_c.stride(2), stride_q_dim=q_c.stride(3),
            stride_k_batch=k_c.stride(0), stride_k_head=k_c.stride(1), stride_k_seq=k_c.stride(2), stride_k_dim=k_c.stride(3),
            stride_v_batch=v_c.stride(0), stride_v_head=v_c.stride(1), stride_v_seq=v_c.stride(2), stride_v_dim=v_c.stride(3),
            stride_o_batch=out_fp32.stride(0), stride_o_head=out_fp32.stride(1), stride_o_seq=out_fp32.stride(2), stride_o_dim=out_fp32.stride(3),
            stride_idx_batch=bi_c.stride(0), stride_idx_head=bi_c.stride(1), stride_idx_qblock=bi_c.stride(2),
            stride_counts_batch=bc_c.stride(0), stride_counts_head=bc_c.stride(1), stride_counts_qblock=bc_c.stride(2),
            scale=1.0 / math.sqrt(head_dim),
            BLOCK_SIZE=BLOCK_SIZE, HEAD_DIM=head_dim, MAX_BLOCKS=max_blocks,
        )
        return out_fp32 if q.dtype == torch.float32 else out_fp32.to(q.dtype)

else:
    def _launch_block_sparse_attention(q, k, v, block_indices, block_counts):
        raise RuntimeError("Triton unavailable — cannot run block-sparse attention.")


def has_triton() -> bool:
    return TRITON_AVAILABLE and torch.cuda.is_available()


def attend_spike_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float,
    leak: float,
    event_cap_pct: float,
    state: Optional[Dict[str, torch.Tensor]] = None,
    debug: Optional[Dict[str, Any]] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    batch, heads, seq_len, head_dim = q.shape

    if seq_len == 0:
        return torch.empty_like(q), {"telemetry": {"spike_events": 0}}

    scale = head_dim ** -0.5
    q_fp32 = q.to(torch.float32)
    k_fp32 = k.to(torch.float32)

    num_blocks = _ceil_div(seq_len, BLOCK_SIZE)
    target_blocks = max(1, int(num_blocks * (int(seq_len * event_cap_pct) / max(1, seq_len))))
    block_cap = max(1, min(num_blocks, target_blocks))

    pad = num_blocks * BLOCK_SIZE - seq_len
    if pad > 0:
        q_fp32 = torch.nn.functional.pad(q_fp32, (0, 0, 0, pad))
        k_fp32 = torch.nn.functional.pad(k_fp32, (0, 0, 0, pad))

    q_blocks = q_fp32.view(batch, heads, num_blocks, BLOCK_SIZE, head_dim)
    k_blocks = k_fp32.view(batch, heads, num_blocks, BLOCK_SIZE, head_dim)
    q_rep = q_blocks.mean(dim=3)
    k_rep = k_blocks.mean(dim=3)

    block_scores = torch.matmul(q_rep, k_rep.transpose(-2, -1)) * scale
    row_max = block_scores.max(dim=-1, keepdim=True)[0]
    block_scores = torch.where(block_scores >= tau * row_max, block_scores, torch.full_like(block_scores, float('-inf')))

    top_vals, top_idx = torch.topk(block_scores, k=block_cap, dim=-1)
    valid = torch.isfinite(top_vals)
    block_counts = valid.sum(dim=-1).to(torch.int32)
    block_indices = torch.where(valid, top_idx, top_idx.new_full(top_idx.shape, -1))

    # Guard: if any head has 0 valid blocks, force at least 1 (the top scoring block)
    zero_mask = block_counts == 0
    if zero_mask.any():
        fallback_idx = block_scores.argmax(dim=-1)
        block_counts = torch.where(zero_mask, torch.ones_like(block_counts), block_counts)
        block_indices[..., 0] = torch.where(zero_mask, fallback_idx, block_indices[..., 0])

    output = _launch_block_sparse_attention(q, k, v, block_indices, block_counts)

    avg_blocks = block_counts.float().mean().item()
    kept_pct = 100.0 * (avg_blocks / max(1.0, float(num_blocks)))
    tok_pct = (avg_blocks * BLOCK_SIZE) / max(1.0, float(seq_len))

    return output, {
        "block_indices": block_indices.detach(),
        "block_counts": block_counts.detach(),
        "telemetry": {
            "backend": "block-topk",
            "blocks_avg": avg_blocks,
            "blocks_pct": kept_pct,
            "block_cap": block_cap,
            "flops_saved_pct": 100.0 * (1.0 - tok_pct),
            "kept_events_pct": tok_pct * 100.0,
        },
    }
