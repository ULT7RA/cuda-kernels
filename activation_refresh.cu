#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "utils.cuh"

using namespace utils;

// ---------------------------------------------------------------------------
// Kernel: activationRefreshKernel
// ---------------------------------------------------------------------------
//   sem_ids               : int64[K]   (semantic ids to decay/pulse)
//   act, refr, phase      : float[H]   (field tensors)
//   decay, refractory_decay, phase_rate, activation_spread_gain
//   activation_prompt_window : int32 (how many recent ids to spread to)
//   Graph adjacency (COO) for successors
// ---------------------------------------------------------------------------
template <int BLOCK_SIZE = 256>
__global__ void activationRefreshKernel(
    const int64_t* __restrict__ sem_ids,
    int K,
    float* __restrict__ act,
    float* __restrict__ refr,
    float* __restrict__ phase,
    int H,
    float decay,
    float refractory_decay,
    float phase_rate,
    float activation_spread_gain,
    int activation_prompt_window,
    // Graph adjacency (simple CSR)
    const int64_t* __restrict__ graph_src,
    const int64_t* __restrict__ graph_dst,
    const int* __restrict__ graph_offset)
{
    using cg::thread_block;
    thread_block cta = cg::this_thread_block();

    // -----------------------------------------------------------------------
    // 1) Decay all fields (one thread per field)
    // -----------------------------------------------------------------------
    for (int f = threadIdx.x + blockIdx.x * blockDim.x; f < H; f += blockDim.x * gridDim.x) {
        act[f] *= decay;
        refr[f] *= refractory_decay;
        phase[f] = fmaxf(0.0f, phase[f] - phase_rate);
    }
    cg::sync(cta);

    // -----------------------------------------------------------------------
    // 2) Pulse recent semantic ids (last `activation_prompt_window` entries)
    // -----------------------------------------------------------------------
    int start = max(0, K - activation_prompt_window);
    for (int i = start + threadIdx.x; i < K; i += BLOCK_SIZE) {
        int64_t sid = sem_ids[i];
        int fidx = static_cast<int>(sid % H);
        atomicAddFloat(&act[fidx], activation_spread_gain);
    }
    cg::sync(cta);

    // -----------------------------------------------------------------------
    // 3) Pulse successors of the most recent semantic id (graph propagation)
    // -----------------------------------------------------------------------
    if (K > 0) {
        int64_t recent = sem_ids[K - 1];
        int src_idx = static_cast<int>(recent % (graph_offset[0] - 1)); // placeholder
        int off = graph_offset[src_idx];
        int off_next = graph_offset[src_idx + 1];
        for (int e = off + threadIdx.x; e < off_next; e += BLOCK_SIZE) {
            int64_t succ = graph_dst[e];
            int f = static_cast<int>(succ % H);
            atomicAddFloat(&act[f], activation_spread_gain * 0.5f);
        }
    }
}