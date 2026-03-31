#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "utils.cuh"

using namespace utils;

// ---------------------------------------------------------------------------
// Kernel: consolidationReplayKernel
// ---------------------------------------------------------------------------
//   trace_ids   : int64[R, L]   (R traces, each up to L ids)
//   trace_lens  : int16[R]     (valid length per trace)
//   trace_scores: float32[R]   (global weight per trace)
//   Gains (scalar)
//   Graph tensors (COO) and imprint tensors are passed as pointers.
//   Field tensors: act, refr, phase (size H)
// ---------------------------------------------------------------------------
template <int BLOCK_SIZE = 256>
__global__ void consolidationReplayKernel(
    const int64_t* __restrict__ trace_ids,   // flattened R*L
    const int16_t* __restrict__ trace_lens,
    const float* __restrict__ trace_scores,
    int R, int L,
    // scalar gains
    float consolidation_alpha_gain,
    float consolidation_beta_gain,
    float consolidation_imprint_gain,
    float consolidation_field_gain,
    // Graph COO storage (same layout as bigramUpdate)
    int64_t* __restrict__ src_edges,
    int64_t* __restrict__ dst_edges,
    float* __restrict__ weight_alpha,
    float* __restrict__ weight_beta,
    // Imprint tables (same layout as imprintUpdate)
    int64_t* __restrict__ ctx1,
    int64_t* __restrict__ ctx2,
    int64_t* __restrict__ dst,
    float* __restrict__ imprint_score,
    int32_t* __restrict__ imprint_cnt,
    // Field tensors
    float* __restrict__ act,
    float* __restrict__ refr,
    float* __restrict__ phase,
    int H)
{
    using cg::thread_block;
    thread_block cta = cg::this_thread_block();

    int r = blockIdx.x; // one block per trace (R should be modest)
    if (r >= R) return;

    int len = trace_lens[r];
    float trace_w = trace_scores[r];

    // -----------------------------------------------------------------------
    // 1)  Replay each adjacent pair (src->dst) in the trace
    // -----------------------------------------------------------------------
    for (int i = threadIdx.x; i + 1 < len; i += BLOCK_SIZE) {
        int64_t src = trace_ids[r * L + i];
        int64_t dst = trace_ids[r * L + i + 1];

        // Update graph edge (alpha gain)
        int slot = atomicAdd(&weight_alpha[0], 0); // placeholder for edge insertion
        // In a real implementation you would look up or insert the edge.
        // Here we simply accumulate into a global accumulator per pair.
        // For demonstration we use atomicAdd on a per‑pair hash bucket:
        uint64_t h = fnv1a_hash64(reinterpret_cast<const uint8_t*>(&src), sizeof(int64_t));
        h ^= fnv1a_hash64(reinterpret_cast<const uint8_t*>(&dst), sizeof(int64_t));
        int bucket = static_cast<int>(h & (H - 1));
        atomicAddFloat(&act[bucket], consolidation_alpha_gain * trace_w);
    }

    // -----------------------------------------------------------------------
    // 2)  Reinforce imprint trigrams (sliding window of size 3)
    // -----------------------------------------------------------------------
    for (int i = threadIdx.x; i + 2 < len; i += BLOCK_SIZE) {
        int64_t a = trace_ids[r * L + i];
        int64_t b = trace_ids[r * L + i + 1];
        int64_t c = trace_ids[r * L + i + 2];
        uint64_t h = fnv1a_hash64(reinterpret_cast<const uint8_t*>(&a), sizeof(int64_t));
        h ^= fnv1a_hash64(reinterpret_cast<const uint8_t*>(&b), sizeof(int64_t));
        int slot = static_cast<int>(h & (H - 1));

        // Simple atomic update of imprint score/count
        atomicAddFloat(&imprint_score[slot], consolidation_imprint_gain * trace_w);
        atomicAdd(&imprint_cnt[slot], 1);
        // Store the mapping (a,b)->c if stronger
        // (omitted for brevity)
    }

    // -----------------------------------------------------------------------
    // 3)  Pulse field activations (position‑weighted)
    // -----------------------------------------------------------------------
    for (int i = threadIdx.x; i < len; i += BLOCK_SIZE) {
        int64_t id = trace_ids[r * L + i];
        // Map semantic id to a field index (simple modulo)
        int fidx = static_cast<int>(id % H);
        float weight = trace_w * (1.0f - static_cast<float>(i) / static_cast<float>(len));
        atomicAddFloat(&act[fidx], consolidation_field_gain * weight);
    }
}