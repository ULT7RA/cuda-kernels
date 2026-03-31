#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "utils.cuh"

using namespace utils;

// ---------------------------------------------------------------------------
// Kernel: imprintUpdateKernel
// ---------------------------------------------------------------------------
//   sem_ids   : int64[K]   (semantic ids, ordered)
//   salience  : float32    (global salience for this batch)
//   cap       : int32      (size of imprint tables)
//   ctx1, ctx2, dst, score, count : imprint tensors (size = cap)
//   The imprint tables are simple open‑addressing hash tables.
// ---------------------------------------------------------------------------
template <int MAX_WORD = 32, int BLOCK_SIZE = 256>
__global__ void imprintUpdateKernel(
    const int64_t* __restrict__ sem_ids,   // [K]
    int K,
    float salience,
    int cap,                               // power‑of‑2
    int64_t* __restrict__ ctx1,            // [cap]
    int64_t* __restrict__ ctx2,            // [cap]
    int64_t* __restrict__ dst,             // [cap]
    float* __restrict__ score,             // [cap]
    int32_t* __restrict__ count)           // [cap]
{
    using cg::thread_block;
    thread_block cta = cg::this_thread_block();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx + 2 >= K) return; // need three consecutive ids

    // ---------------------------------------------------------------
    // Build a trigram (a,b) -> c
    // ---------------------------------------------------------------
    int64_t a = sem_ids[idx];
    int64_t b = sem_ids[idx + 1];
    int64_t c = sem_ids[idx + 2];

    // Compute a 64‑bit hash of the (a,b) pair
    uint64_t h = fnv1a_hash64(reinterpret_cast<const uint8_t*>(&a), sizeof(int64_t));
    h = fnv1a_hash64(reinterpret_cast<const uint8_t*>(&b), sizeof(int64_t)) ^ (h * 0x100000001b3ULL);

    // Open‑addressing probe (linear, max 8 steps)
    for (int probe = 0; probe < 8; ++probe) {
        int slot = static_cast<int>((h + probe) & (cap - 1));

        // Try to claim the slot if empty (ctx1 == 0 && ctx2 == 0)
        auto ctx1_u = reinterpret_cast<unsigned long long*>(&ctx1[slot]);
        auto ctx2_u = reinterpret_cast<unsigned long long*>(&ctx2[slot]);
        auto dst_u  = reinterpret_cast<unsigned long long*>(&dst[slot]);
        unsigned long long empty = 0ULL;
        unsigned long long old_a = atomicCAS(ctx1_u, empty, static_cast<unsigned long long>(a));
        if (old_a == empty) {
            // First writer – fill the rest
            atomicExch(ctx2_u, static_cast<unsigned long long>(b));
            atomicExch(dst_u,  static_cast<unsigned long long>(c));
            atomicExch(&score[slot], salience);
            atomicExch(&count[slot], 1);
            break;
        } else if (old_a == static_cast<unsigned long long>(a)) {
            // Same (a,b) pair – check ctx2
            unsigned long long old_b = atomicCAS(ctx2_u, empty, static_cast<unsigned long long>(b));
            if (old_b == empty || old_b == b) {
                // Update existing entry
                atomicAddFloat(&score[slot], salience);
                atomicAdd(&count[slot], 1);
                // Optionally replace dst if new c has higher salience
                // (simple max‑score rule)
                float cur_score = atomicAdd(&score[slot], 0.0f); // read
                if (salience > cur_score) {
                    atomicExch(dst_u, static_cast<unsigned long long>(c));
                }
                break;
            }
        }
        // else continue probing
    }
}
