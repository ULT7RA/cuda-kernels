#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "utils.cuh"

using namespace utils;

#if defined(_WIN32)
#define TFK_EXPORT extern "C" __declspec(dllexport)
#else
#define TFK_EXPORT extern "C"
#endif

// Tensor dimensions (fixed for this model)
constexpr int DIM = 256;

// ---------------------------------------------------------------------------
// Kernel: fusedByteStepKernel
// ---------------------------------------------------------------------------
//   batch_u8   : [B, T]   (uint8)
//   alpha3, beta3 : [DIM, DIM, DIM] (float)
//   scalar config values are passed as kernel arguments
//   mean_spike_out   : float[1]   (atomic accumulation)
//   update_count_out : int64[1]   (atomic accumulation)
// ---------------------------------------------------------------------------
template <int BLOCK_SIZE = 256>
__global__ void fusedByteStepKernel(
    const uint8_t* __restrict__ batch_u8,   // [B, T]
    int B, int T,
    float* __restrict__ alpha3,             // [DIM][DIM][DIM]
    float* __restrict__ beta3,              // [DIM][DIM][DIM]
    // scalar config
    float prior_alpha,
    float prior_beta,
    float spike_threshold,
    float beta_on_mispredict,
    float baseline_salience,
    float first_touch_boost,
    float habituation_power,
    float wilson_z,
    // outputs (single element)
    float* __restrict__ mean_spike_out,
    int64_t* __restrict__ update_count_out)
{
    using cg::thread_block;
    thread_block cta = cg::this_thread_block();

    // 1‑D grid: each thread processes one (batch, time) element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T) return;

    // Decode the 2‑D coordinates
    int b = idx / T;
    int t = idx % T;

    // -----------------------------------------------------------------------
    // 1)  Derive the three indices p2, p1, nxt from the byte stream.
    //     For this example we simply treat three consecutive bytes as the
    //     indices (wrapping at the end of the sequence).  Real models may
    //     use a more sophisticated mapping.
    // -----------------------------------------------------------------------
    uint8_t p2 = batch_u8[b * T + (t + 0) % T];
    uint8_t p1 = batch_u8[b * T + (t + 1) % T];
    uint8_t nxt = batch_u8[b * T + (t + 2) % T];

    // Linear index into the 3‑D tensors
    int linear_idx = (p2 * DIM + p1) * DIM + nxt;

    // -----------------------------------------------------------------------
    // 2)  Load current alpha / beta pseudo‑counts
    // -----------------------------------------------------------------------
    float a = alpha3[linear_idx];
    float bcnt = beta3[linear_idx];

    // -----------------------------------------------------------------------
    // 3)  Compute Wilson confidence, surprise, exposure, habituation, salience
    // -----------------------------------------------------------------------
    float conf = wilson_confidence(a, bcnt, wilson_z);
    float surprise = 1.0f - conf;

    float exposure = fmaxf((a + bcnt) - (prior_alpha + prior_beta), 0.0f);
    bool first_touch = exposure <= 1e-6f;
    float habituation = powf(1.0f + exposure, -habituation_power);
    float salience = surprise * habituation + baseline_salience
                     + (first_touch ? first_touch_boost : 0.0f);
    salience = clamp_min(salience, baseline_salience);

    // -----------------------------------------------------------------------
    // 4)  Update alpha3 (always) and beta3 (only on mis‑prediction)
    // -----------------------------------------------------------------------
    atomicAddFloat(&alpha3[linear_idx], salience);

    // Find the prediction (argmax of Wilson confidence over the 3rd dim)
    // We need to scan the slice alpha3[p2,p1,:] / beta3[p2,p1,:]
    // This is a small 256‑element loop – acceptable per‑thread.
    float best_conf = -1.0f;
    int pred = 0;
    #pragma unroll
    for (int k = 0; k < DIM; ++k) {
        int slice_idx = (p2 * DIM + p1) * DIM + k;
        float a_k = alpha3[slice_idx];
        float b_k = beta3[slice_idx];
        float conf_k = wilson_confidence(a_k, b_k, wilson_z);
        if (conf_k > best_conf) {
            best_conf = conf_k;
            pred = k;
        }
    }

    if (pred != nxt) {
        int pred_idx = (p2 * DIM + p1) * DIM + pred;
        atomicAddFloat(&beta3[pred_idx], beta_on_mispredict * salience);
    }

    // -----------------------------------------------------------------------
    // 5)  Reduce statistics: mean spike (average salience) and count of spikes
    // -----------------------------------------------------------------------
    // Use warp‑level reduction + block‑level atomic add
    float warp_sum = warp_reduce_sum(salience);
    int64_t warp_cnt = __popc(__ballot_sync(0xffffffffu, salience >= spike_threshold));

    // First lane of each warp writes its partial result to shared memory
    __shared__ float block_sum[BLOCK_SIZE / 32];
    __shared__ int64_t block_cnt[BLOCK_SIZE / 32];
    if (threadIdx.x % 32 == 0) {
        block_sum[threadIdx.x / 32] = warp_sum;
        block_cnt[threadIdx.x / 32] = warp_cnt;
    }
    cg::sync(cta);

    // Reduce across warps (single warp)
    if (threadIdx.x < 32) {
        float sum = 0.0f;
        int64_t cnt = 0;
        for (int i = threadIdx.x; i < BLOCK_SIZE / 32; i += 32) {
            sum += block_sum[i];
            cnt += block_cnt[i];
        }
        sum = warp_reduce_sum(sum);
        cnt = warp_reduce_sum(cnt);
        if (threadIdx.x == 0) {
            atomicAddFloat(mean_spike_out, sum);
            atomicAddInt64(update_count_out, cnt);
        }
    }
}

template <int BLOCK_SIZE = 256>
__global__ void fusedByteStepChunkKernel(
    const uint8_t* __restrict__ batch_chunk_u8,   // [S, B, T]
    int S, int B, int T,
    float* __restrict__ alpha3,
    float* __restrict__ beta3,
    float prior_alpha,
    float prior_beta,
    float spike_threshold,
    float beta_on_mispredict,
    float baseline_salience,
    float first_touch_boost,
    float habituation_power,
    float wilson_z,
    float* __restrict__ mean_spike_vec_out,
    int64_t* __restrict__ update_count_vec_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int span = B * T;
    int total = S * span;
    if (idx >= total) return;

    int s = idx / span;
    int rem = idx % span;
    int b = rem / T;
    int t = rem % T;

    const uint8_t* batch_u8 = batch_chunk_u8 + static_cast<size_t>(s) * span;

    uint8_t p2 = batch_u8[b * T + (t + 0) % T];
    uint8_t p1 = batch_u8[b * T + (t + 1) % T];
    uint8_t nxt = batch_u8[b * T + (t + 2) % T];

    int linear_idx = (p2 * DIM + p1) * DIM + nxt;
    float a = alpha3[linear_idx];
    float bcnt = beta3[linear_idx];
    float conf = wilson_confidence(a, bcnt, wilson_z);
    float surprise = 1.0f - conf;
    float exposure = fmaxf((a + bcnt) - (prior_alpha + prior_beta), 0.0f);
    bool first_touch = exposure <= 1e-6f;
    float habituation = powf(1.0f + exposure, -habituation_power);
    float salience = surprise * habituation + baseline_salience
                     + (first_touch ? first_touch_boost : 0.0f);
    salience = clamp_min(salience, baseline_salience);

    atomicAddFloat(&alpha3[linear_idx], salience);

    float best_conf = -1.0f;
    int pred = 0;
    #pragma unroll
    for (int k = 0; k < DIM; ++k) {
        int slice_idx = (p2 * DIM + p1) * DIM + k;
        float a_k = alpha3[slice_idx];
        float b_k = beta3[slice_idx];
        float conf_k = wilson_confidence(a_k, b_k, wilson_z);
        if (conf_k > best_conf) {
            best_conf = conf_k;
            pred = k;
        }
    }

    if (pred != nxt) {
        int pred_idx = (p2 * DIM + p1) * DIM + pred;
        atomicAddFloat(&beta3[pred_idx], beta_on_mispredict * salience);
    }

    atomicAddFloat(mean_spike_vec_out + s, salience);
    if (salience >= spike_threshold) {
        atomicAddInt64(update_count_vec_out + s, 1);
    }
}

__global__ void scaleScalarKernel(float* value, float scale) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        value[0] *= scale;
    }
}

__global__ void scaleVectorKernel(float* values, int n, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        values[idx] *= scale;
    }
}

TFK_EXPORT int tf_launch_fused_byte_step(
    const uint8_t* batch_u8,
    int B, int T,
    float* alpha3,
    float* beta3,
    float prior_alpha,
    float prior_beta,
    float spike_threshold,
    float beta_on_mispredict,
    float baseline_salience,
    float first_touch_boost,
    float habituation_power,
    float wilson_z,
    float* mean_spike_out,
    int64_t* update_count_out)
{
    cudaError_t err = cudaMemset(mean_spike_out, 0, sizeof(float));
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemset(update_count_out, 0, sizeof(int64_t));
    if (err != cudaSuccess) return static_cast<int>(err);

    dim3 block(256);
    dim3 grid((B * T + block.x - 1) / block.x);
    fusedByteStepKernel<256><<<grid, block>>>(
        batch_u8, B, T,
        alpha3, beta3,
        prior_alpha, prior_beta,
        spike_threshold,
        beta_on_mispredict,
        baseline_salience,
        first_touch_boost,
        habituation_power,
        wilson_z,
        mean_spike_out,
        update_count_out
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    scaleScalarKernel<<<1, 1>>>(mean_spike_out, 1.0f / fmaxf(1.0f, static_cast<float>(B * T)));
    err = cudaGetLastError();
    return static_cast<int>(err);
}

TFK_EXPORT int tf_launch_fused_byte_step_chunk(
    const uint8_t* batch_chunk_u8,
    int S, int B, int T,
    float* alpha3,
    float* beta3,
    float prior_alpha,
    float prior_beta,
    float spike_threshold,
    float beta_on_mispredict,
    float baseline_salience,
    float first_touch_boost,
    float habituation_power,
    float wilson_z,
    float* mean_spike_vec_out,
    int64_t* update_count_vec_out)
{
    cudaError_t err = cudaMemset(mean_spike_vec_out, 0, static_cast<size_t>(S) * sizeof(float));
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemset(update_count_vec_out, 0, static_cast<size_t>(S) * sizeof(int64_t));
    if (err != cudaSuccess) return static_cast<int>(err);

    dim3 block(256);
    dim3 grid((S * B * T + block.x - 1) / block.x);
    fusedByteStepChunkKernel<256><<<grid, block>>>(
        batch_chunk_u8, S, B, T,
        alpha3, beta3,
        prior_alpha, prior_beta,
        spike_threshold,
        beta_on_mispredict,
        baseline_salience,
        first_touch_boost,
        habituation_power,
        wilson_z,
        mean_spike_vec_out,
        update_count_vec_out
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    dim3 scale_block(256);
    dim3 scale_grid((S + scale_block.x - 1) / scale_block.x);
    scaleVectorKernel<<<scale_grid, scale_block>>>(mean_spike_vec_out, S, 1.0f / fmaxf(1.0f, static_cast<float>(B * T)));
    err = cudaGetLastError();
    return static_cast<int>(err);
}
