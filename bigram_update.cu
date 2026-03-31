#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "utils.cuh"

using namespace utils;

// ---------------------------------------------------------------------------
// Simple COO‑style edge store (device arrays)
//   src_edges   : int64[edge_cap]
//   dst_edges   : int64[edge_cap]
//   weight_alpha: float[edge_cap]
//   weight_beta : float[edge_cap]
//   edge_cap    : total capacity (must be >= M)
//   edge_len    : current number of edges (atomic)
// ---------------------------------------------------------------------------

template <int BLOCK_SIZE = 256>
__global__ void bigramUpdateKernel(
    const int64_t* __restrict__ src_ids,   // [M-1]
    const int64_t* __restrict__ dst_ids,   // [M-1]
    const float* __restrict__ alpha_gain,  // scalar or per‑edge
    const float* __restrict__ beta_gain,   // scalar or per‑edge
    int M_minus_1,
    // COO storage (global)
    int64_t* __restrict__ src_edges,
    int64_t* __restrict__ dst_edges,
    float* __restrict__ weight_alpha,
    float* __restrict__ weight_beta,
    int edge_cap,
    int* __restrict__ edge_len)   // atomic counter
{
    using cg::thread_block;
    thread_block cta = cg::this_thread_block();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M_minus_1) return;

    // -----------------------------------------------------------------------
    // Positive observation: src -> dst (alpha gain)
    // -----------------------------------------------------------------------
    int64_t src = src_ids[idx];
    int64_t dst = dst_ids[idx];
    float a_gain = (alpha_gain == nullptr) ? 1.0f : alpha_gain[idx];
    float b_gain = (beta_gain  == nullptr) ? 1.0f : beta_gain[idx];

    // Reserve a slot atomically
    int slot = atomicAdd(edge_len, 1);
    if (slot < edge_cap) {
        src_edges[slot] = src;
        dst_edges[slot] = dst;
        weight_alpha[slot] = a_gain;
        weight_beta[slot] = 0.0f;   // no beta for positive edge
    }

    // -----------------------------------------------------------------------
    // Negative sampling: pick a random "alt" destination for the same src
    // -----------------------------------------------------------------------
    // Simple hash‑based RNG seeded by src and idx
    uint64_t rng = static_cast<uint64_t>(src) ^ (static_cast<uint64_t>(idx) << 32);
    int64_t alt_dst = static_cast<int64_t>(uniform01(rng) * 1e9); // placeholder range
    // In practice you would sample from the vocabulary distribution.

    // Reserve another slot for the negative edge
    int neg_slot = atomicAdd(edge_len, 1);
    if (neg_slot < edge_cap) {
        src_edges[neg_slot] = src;
        dst_edges[neg_slot] = alt_dst;
        weight_alpha[neg_slot] = 0.0f;
        weight_beta[neg_slot] = b_gain;
    }
}