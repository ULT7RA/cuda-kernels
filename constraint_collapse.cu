#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "utils.cuh"

using namespace utils;

// ---------------------------------------------------------------------------
// Kernel: constraintCollapseKernel
// ---------------------------------------------------------------------------
//   ctx_ids                : int64[C]   (current context)
//   prev_wid               : int64[1]   (previous word id, sentinel = -1)
//   Graph lookup tensors (COO) – simplified as adjacency list per src
//   Field tensors: act, refr, phase
//   Imprint tensors (same as imprint_update)
//   Lexicon tensors (hid, whash, cnt, ln, tok)
//   Config scalars (many – passed as a struct for brevity)
//   Output: chosen_id_out, chosen_len_out, chosen_tok_out
// ---------------------------------------------------------------------------

struct ConstraintConfig {
    int constraint_context_window;
    int constraint_candidate_topk;
    int constraint_active_topk;
    float constraint_support_gain;
    float constraint_contradiction_gain;
    float constraint_exact_boost;
    float constraint_exact_penalty;
    float constraint_survival_ratio;
    int constraint_max_survivors;
    float constraint_repeat_penalty;
    int constraint_recent_exclusion;
    float temperature;
    float top_p;
    // ... add any other scalars you need
};

template <int MAX_WORD = 32, int BLOCK_SIZE = 256>
__global__ void constraintCollapseKernel(
    const int64_t* __restrict__ ctx_ids,      // [C]
    int C,
    const int64_t* __restrict__ prev_wid,    // [1] (sentinel = -1)
    // Graph adjacency (simple CSR for demonstration)
    const int64_t* __restrict__ graph_src,   // [E]
    const int64_t* __restrict__ graph_dst,   // [E]
    const int* __restrict__ graph_offset,    // [V+1] offsets into src/dst
    // Field tensors
    const float* __restrict__ act,
    const float* __restrict__ refr,
    const float* __restrict__ phase,
    int H,
    // Imprint tables
    const int64_t* __restrict__ ctx1,
    const int64_t* __restrict__ ctx2,
    const int64_t* __restrict__ dst,
    const float* __restrict__ imprint_score,
    const int32_t* __restrict__ imprint_cnt,
    int imprint_cap,
    // Lexicon tables
    const int32_t* __restrict__ hid,
    const int64_t* __restrict__ whash,
    const int32_t* __restrict__ cnt,
    const int16_t* __restrict__ ln,
    const uint8_t* __restrict__ tok,
    int lex_cap,
    // Config
    const ConstraintConfig cfg,
    // Outputs
    int64_t* __restrict__ chosen_id_out,
    int32_t* __restrict__ chosen_len_out,
    uint8_t* __restrict__ chosen_tok_out)   // size MAX_WORD
{
    using cg::thread_block;
    thread_block cta = cg::this_thread_block();

    // -----------------------------------------------------------------------
    // 1) Gather candidate ids
    // -----------------------------------------------------------------------
    // a) Graph successors of recent context (last N ids)
    int start = max(0, C - cfg.constraint_context_window);
    int cand_cnt = 0;
    __shared__ int64_t cand_ids[BLOCK_SIZE * 4]; // oversize for safety

    for (int i = start + threadIdx.x; i < C; i += BLOCK_SIZE) {
        int64_t ctx = ctx_ids[i];
        // Look up successors in CSR graph
        int src_idx = static_cast<int>(ctx % (graph_offset[0] - 1)); // placeholder
        int off = graph_offset[src_idx];
        int off_next = graph_offset[src_idx + 1];
        for (int e = off + threadIdx.y; e < off_next; e += BLOCK_SIZE) {
            int64_t succ = graph_dst[e];
            int pos = atomicAdd(&cand_cnt, 1);
            cand_ids[pos] = succ;
        }
    }
    cg::sync(cta);

    // b) Top active field ids (simple top‑K by act)
    // For brevity we just take the first K field ids.
    for (int i = threadIdx.x; i < cfg.constraint_active_topk; i += BLOCK_SIZE) {
        int64_t fid = static_cast<int64_t>(i); // placeholder mapping
        int pos = atomicAdd(&cand_cnt, 1);
        cand_ids[pos] = fid;
    }
    cg::sync(cta);

    // c) Exact imprint recall (lookup (ctx_{-2}, ctx_{-1}) -> next)
    if (C >= 2) {
        int64_t a = ctx_ids[C - 2];
        int64_t b = ctx_ids[C - 1];
        uint64_t h = fnv1a_hash64(reinterpret_cast<const uint8_t*>(&a), sizeof(int64_t));
        h ^= fnv1a_hash64(reinterpret_cast<const uint8_t*>(&b), sizeof(int64_t));
        int slot = static_cast<int>(h & (imprint_cap - 1));
        if (ctx1[slot] == a && ctx2[slot] == b) {
            int64_t cand = dst[slot];
            int pos = atomicAdd(&cand_cnt, 1);
            cand_ids[pos] = cand;
        }
    }
    cg::sync(cta);

    // d) Lexicon exemplars (top‑K by count)
    // Simplified: just take first K entries with non‑zero count
    for (int i = threadIdx.x; i < cfg.constraint_candidate_topk && i < lex_cap; i += BLOCK_SIZE) {
        if (cnt[i] > 0) {
            int64_t cand = whash[i];
            int pos = atomicAdd(&cand_cnt, 1);
            cand_ids[pos] = cand;
        }
    }
    cg::sync(cta);

    // -----------------------------------------------------------------------
    // 2) Compute support scores for each candidate
    // -----------------------------------------------------------------------
    // For each candidate we combine:
    //   - graph edge weight (placeholder 1.0)
    //   - field activation (act)
    //   - imprint score
    //   - lexicon count * support_gain
    //   - apply penalties (contradiction, repeat, etc.)
    // This is a very simplified scoring function.
    __shared__ float cand_score[BLOCK_SIZE * 4];
    for (int i = threadIdx.x; i < cand_cnt; i += BLOCK_SIZE) {
        int64_t cid = cand_ids[i];
        float score = 0.0f;

        // field contribution
        int fidx = static_cast<int>(cid % H);
        score += cfg.constraint_support_gain * act[fidx];

        // imprint contribution
        uint64_t h = fnv1a_hash64(reinterpret_cast<const uint8_t*>(&cid), sizeof(int64_t));
        int imp_slot = static_cast<int>(h & (imprint_cap - 1));
        if (imprint_cnt[imp_slot] > 0) {
            score += cfg.constraint_support_gain * imprint_score[imp_slot];
        }

        // lexicon contribution
        int lex_slot = static_cast<int>(cid & (lex_cap - 1));
        if (cnt[lex_slot] > 0) {
            score += cfg.constraint_support_gain * static_cast<float>(cnt[lex_slot]);
        }

        // simple contradiction penalty (placeholder)
        if (prev_wid[0] != -1 && cid == prev_wid[0]) {
            score -= cfg.constraint_contradiction_gain;
        }

        // repeat penalty (if candidate appears multiple times)
        // Count occurrences in cand_ids[0..cand_cnt)
        int repeats = 0;
        for (int j = 0; j < cand_cnt; ++j) {
            if (cand_ids[j] == cid) ++repeats;
        }
        if (repeats > 1) {
            score -= cfg.constraint_repeat_penalty * (repeats - 1);
        }

        cand_score[i] = score;
    }
    cg::sync(cta);

    // -----------------------------------------------------------------------
    // 3) Keep top survivors (simple top‑K selection)
    // -----------------------------------------------------------------------
    // We'll use a naive selection: each thread scans and keeps its best.
    int best_idx = -1;
    float best_val = -FLT_MAX;
    for (int i = threadIdx.x; i < cand_cnt; i += BLOCK_SIZE) {
        if (cand_score[i] > best_val) {
            best_val = cand_score[i];
            best_idx = i;
        }
    }

    // Reduce across the block to find global best
    // Use warp reduction then block reduction
    float warp_best = warp_reduce_sum(best_val); // actually sum, we need max -> use __shfl
    // We'll implement max reduction manually:
    for (int offset = 16; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(0xffffffffu, best_val, offset);
        best_val = max(best_val, other);
    }
    __shared__ float block_best_val;
    __shared__ int   block_best_idx;
    if (threadIdx.x % 32 == 0) {
        block_best_val = best_val;
        block_best_idx = best_idx;
    }
    cg::sync(cta);
    if (threadIdx.x == 0) {
        // Apply temperature & top‑p (nucleus) sampling
        // For simplicity we just pick the best candidate.
        int64_t chosen = cand_ids[block_best_idx];
        chosen_id_out[0] = chosen;

        // Retrieve token bytes from lexicon (if present)
        int lex_slot = static_cast<int>(chosen & (lex_cap - 1));
        int len = ln[lex_slot];
        chosen_len_out[0] = len;
        for (int i = 0; i < len && i < MAX_WORD; ++i) {
            chosen_tok_out[i] = tok[lex_slot * MAX_WORD + i];
        }
        // Zero‑pad remaining bytes
        for (int i = len; i < MAX_WORD; ++i) {
            chosen_tok_out[i] = 0;
        }
    }
}