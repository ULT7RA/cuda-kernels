#include "FLUX_STREAM.H"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/layout/matrix.h"

namespace transformer {

using CutlassElementA = cutlass::float_e4m3_t;
using CutlassElementB = cutlass::float_e4m3_t;
using CutlassElementC = cutlass::bfloat16_t;   // bf16 output — matches FLUX model dtype
using CutlassElementAcc = float;
using CutlassLayoutA = cutlass::layout::RowMajor;
using CutlassLayoutB = cutlass::layout::ColumnMajor;
using CutlassLayoutC = cutlass::layout::RowMajor;
using CutlassEpilogueOp = cutlass::epilogue::thread::LinearCombination<
    CutlassElementC,
    128 / cutlass::sizeof_bits<CutlassElementC>::value,
    CutlassElementAcc,
    CutlassElementAcc>;
using CutlassThreadblockShape = cutlass::gemm::GemmShape<64, 128, 64>;
using CutlassWarpShape = cutlass::gemm::GemmShape<32, 64, 64>;
using CutlassInstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;
static int const kCutlassStages = 4;
static int const kCutlassAlignmentA = 16;
static int const kCutlassAlignmentB = 16;
static int const kKernelThreads = 256;
static_assert((kKernelThreads % 32) == 0, "kKernelThreads must be a multiple of 32.");

using CutlassGemm = cutlass::gemm::device::GemmUniversal<
    CutlassElementA, CutlassLayoutA,
    CutlassElementB, CutlassLayoutB,
    CutlassElementC, CutlassLayoutC,
    CutlassElementAcc,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm89,
    CutlassThreadblockShape,
    CutlassWarpShape,
    CutlassInstructionShape,
    CutlassEpilogueOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
    kCutlassStages,
    kCutlassAlignmentA,
    kCutlassAlignmentB>;

// Forward declarations
__global__ void bias_add_kernel(half* __restrict__ out,
                                const half* __restrict__ bias,
                                int rows,
                                int cols);
__global__ void bf16_to_fp16_bias_add_kernel(void* __restrict__ data,
                                             const half* __restrict__ bias,
                                             int rows,
                                             int cols);

static inline void linear_gemm(cublasHandle_t cub,
                               int m,
                               int n,
                               int k,
                               const half* x,
                               const half* w_torch,
                               half* y)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;
    BK(cublasGemmEx(
        cub,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n, m, k,
        &alpha,
        w_torch, CUDA_R_16F, k,
        x, CUDA_R_16F, k,
        &beta,
        y, CUDA_R_16F, n,
        CUBLAS_COMPUTE_32F_FAST_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

__forceinline__ __device__ float warp_reduce_sum(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__forceinline__ __device__ float warp_reduce_max(float v)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    return v;
}

__forceinline__ __device__ float block_reduce_sum(float v)
{
    constexpr int kWarps = kKernelThreads / 32;
    __shared__ float warp_vals[kWarps];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;

    v = warp_reduce_sum(v);
    if (lane == 0) {
        warp_vals[wid] = v;
    }
    __syncthreads();

    if (wid == 0) {
        float x = (lane < kWarps) ? warp_vals[lane] : 0.0f;
        x = warp_reduce_sum(x);
        if (lane == 0) {
            warp_vals[0] = x;
        }
    }
    __syncthreads();
    return warp_vals[0];
}

__forceinline__ __device__ float block_reduce_max(float v)
{
    constexpr int kWarps = kKernelThreads / 32;
    __shared__ float warp_vals[kWarps];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;

    v = warp_reduce_max(v);
    if (lane == 0) {
        warp_vals[wid] = v;
    }
    __syncthreads();

    if (wid == 0) {
        float x = (lane < kWarps) ? warp_vals[lane] : -FLT_MAX;
        x = warp_reduce_max(x);
        if (lane == 0) {
            warp_vals[0] = x;
        }
    }
    __syncthreads();
    return warp_vals[0];
}

__global__ void amax_abs_kernel(const half* __restrict__ in,
                                unsigned int* __restrict__ amax_uint,
                                int n)
{
    float local_max = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        local_max = fmaxf(local_max, fabsf(__half2float(in[i])));
    }
    float block_max = block_reduce_max(local_max);
    if (threadIdx.x == 0) {
        atomicMax(amax_uint, __float_as_uint(block_max));
    }
}

__global__ void quantize_act_fp8_kernel(const half* __restrict__ in,
                                        __nv_fp8_e4m3* __restrict__ out,
                                        const unsigned int* __restrict__ amax_uint,
                                        float* __restrict__ scale_out,
                                        int n)
{
    float amax = __uint_as_float(*amax_uint);
    float inv_scale = (amax < 1.0e-12f) ? 1.0f : (448.0f / amax);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *scale_out = (amax < 1.0e-12f) ? 1.0f : (amax / 448.0f);
    }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = __half2float(in[idx]) * inv_scale;
        v = fminf(fmaxf(v, -448.0f), 448.0f);
        out[idx] = __nv_fp8_e4m3(v);
    }
}

__global__ void write_combined_scale_kernel(const float* __restrict__ a_scale,
                                            const float* __restrict__ b_scale,
                                            float* __restrict__ ab_scale)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *ab_scale = (*a_scale) * (*b_scale);
    }
}

// BF16 FP8 GEMM: device-pointer alpha, split-K for small tiles, zero syncs.
static inline void linear_gemm_fp8_bf16(int m, int n, int k,
                                        const half* a_half,
                                        const __nv_fp8_e4m3* b_fp8,
                                        const float* b_scale,
                                        __nv_bfloat16* y_bf16,
                                        __nv_fp8_e4m3* act_fp8,
                                        unsigned int* act_amax,
                                        float* act_scale,
                                        float* d_alpha,
                                        void* workspace,
                                        size_t workspace_bytes,
                                        cudaStream_t stream)
{
    const int act_n = m * k;
    const int threads = kKernelThreads;
    const int amax_blocks = min((act_n + threads - 1) / threads, 4096);
    const int q_blocks = (act_n + threads - 1) / threads;

    CK(cudaMemsetAsync(act_amax, 0, sizeof(unsigned int), stream));
    amax_abs_kernel<<<amax_blocks, threads, 0, stream>>>(a_half, act_amax, act_n);
    quantize_act_fp8_kernel<<<q_blocks, threads, 0, stream>>>(a_half, act_fp8, act_amax, act_scale, act_n);

    // Compute alpha = act_scale * b_scale on device — zero host syncs
    write_combined_scale_kernel<<<1, 1, 0, stream>>>(act_scale, b_scale, d_alpha);

    // Split-K for small M (modulation GEMM: m=batch, often 1-2)
    constexpr int TILE_M = 128;
    int tiles_m = (m + TILE_M - 1) / TILE_M;
    int split_k = (tiles_m <= 2) ? 4 : 1;

    float beta = 0.0f;
    CutlassGemm gemm_op;
    CutlassGemm::Arguments args{
        (split_k > 1) ? cutlass::gemm::GemmUniversalMode::kGemmSplitKParallel
                      : cutlass::gemm::GemmUniversalMode::kGemm,
        {m, n, k},
        split_k,
        {1.0f, beta},  // alpha placeholder — overridden by alpha_ptr below
        reinterpret_cast<CutlassElementA const*>(act_fp8),
        reinterpret_cast<CutlassElementB const*>(b_fp8),
        reinterpret_cast<CutlassElementC const*>(y_bf16),
        reinterpret_cast<CutlassElementC*>(y_bf16),
        static_cast<int64_t>(m) * k,
        static_cast<int64_t>(k) * n,
        static_cast<int64_t>(m) * n,
        static_cast<int64_t>(m) * n,
        k,
        k,
        n,
        n
    };
    // Device-pointer alpha — CUTLASS reads from GPU memory, no host sync
    args.epilogue.alpha_ptr = reinterpret_cast<CutlassEpilogueOp::ElementCompute*>(d_alpha);

    cutlass::Status st = gemm_op.can_implement(args);
    if (st != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS FP8 bf16 can_implement failed");
    }

    // Zero workspace for split-K reduction (prevents stale partial sums)
    size_t ws_needed = gemm_op.get_workspace_size(args);
    if (ws_needed > workspace_bytes) {
        throw std::runtime_error("CUTLASS workspace too small: need " +
            std::to_string(ws_needed) + " got " + std::to_string(workspace_bytes));
    }
    if (ws_needed > 0) {
        CK(cudaMemsetAsync(workspace, 0, ws_needed, stream));
    }

    st = gemm_op.initialize(args, workspace, stream);
    if (st != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS FP8 bf16 initialize failed");
    }
    st = gemm_op(stream);
    if (st != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS FP8 bf16 run failed");
    }
    CK(cudaGetLastError());
}

// In-place bf16→fp16 conversion with bias add. Both types are 2 bytes so
// this overwrites each element in-place. Single pointer avoids __restrict__ aliasing UB.
__global__ void bf16_to_fp16_bias_add_kernel(void* __restrict__ data,
                                             const half* __restrict__ bias,
                                             int rows,
                                             int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int col = idx % cols;
        float v = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(data)[idx])
                + __half2float(bias[col]);
        reinterpret_cast<half*>(data)[idx] = __float2half_rn(v);
    }
}

static inline void qk_gemm(cublasHandle_t cub,
                           int batch,
                           int seq,
                           int d,
                           const half* k,
                           const half* q,
                           half* scores)
{
    const float alpha = ATT_SC;
    const float beta = 0.0f;
    const long long stride_qk = static_cast<long long>(seq) * d;
    const long long stride_sc = static_cast<long long>(seq) * seq;

    BK(cublasGemmStridedBatchedEx(
        cub,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        seq, seq, d,
        &alpha,
        k, CUDA_R_16F, d, stride_qk,
        q, CUDA_R_16F, d, stride_qk,
        &beta,
        scores, CUDA_R_16F, seq, stride_sc,
        batch,
        CUBLAS_COMPUTE_32F_FAST_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

static inline void sv_gemm(cublasHandle_t cub,
                           int batch,
                           int seq,
                           int d,
                           const half* v,
                           const half* scores,
                           half* out_heads)
{
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const long long stride_v = static_cast<long long>(seq) * d;
    const long long stride_sc = static_cast<long long>(seq) * seq;

    BK(cublasGemmStridedBatchedEx(
        cub,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        d, seq, seq,
        &alpha,
        v, CUDA_R_16F, d, stride_v,
        scores, CUDA_R_16F, seq, stride_sc,
        &beta,
        out_heads, CUDA_R_16F, d, stride_v,
        batch,
        CUBLAS_COMPUTE_32F_FAST_16F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}


__global__ void silu_kernel(const half* __restrict__ in,
                            half* __restrict__ out,
                            int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = __half2float(in[idx]);
        out[idx] = __float2half_rn(x / (1.0f + expf(-x)));
    }
}

__global__ void bias_add_kernel(half* __restrict__ out,
                                const half* __restrict__ bias,
                                int rows,
                                int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int col = idx % cols;
        float v = __half2float(out[idx]) + __half2float(bias[col]);
        out[idx] = __float2half_rn(v);
    }
}

// Input x is bf16 (model runs in bf16, values exceed fp16 max of 65504).
// Output stays fp16 — layernorm normalizes to small range.
__global__ void layernorm_mod_kernel(const __nv_bfloat16* __restrict__ x,
                                     const half* __restrict__ mod,
                                     half* __restrict__ out,
                                     int seq)
{
    int row = blockIdx.x;
    int b = row / seq;

    const __nv_bfloat16* x_row = x + static_cast<long long>(row) * HIDDEN;
    half* out_row = out + static_cast<long long>(row) * HIDDEN;
    const half* shift = mod + static_cast<long long>(b) * MODDIM;
    const half* scale = shift + HIDDEN;

    float sum = 0.0f;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        sum += v;
        sq += v * v;
    }
    float mean = block_reduce_sum(sum) / HIDDEN;
    float var = block_reduce_sum(sq) / HIDDEN - mean * mean;
    float inv = rsqrtf(var + LN_EPS);

    for (int i = threadIdx.x; i < HIDDEN; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        float nrm = (v - mean) * inv;
        float sc = __half2float(scale[i]);
        float sh = __half2float(shift[i]);
        out_row[i] = __float2half_rn(nrm * (1.0f + sc) + sh);
    }
}

__global__ void split_qkv_kernel(const half* __restrict__ l1o,
                                 half* __restrict__ q,
                                 half* __restrict__ k,
                                 half* __restrict__ v,
                                 int seq)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * HIDDEN; // one batch-token hidden slice per element, batched in row index
    int batch_total = gridDim.y;
    int linear = blockIdx.y * total + idx;
    int max_linear = batch_total * total;
    if (linear >= max_linear) {
        return;
    }

    int token = linear / HIDDEN;
    int h = linear % HIDDEN;
    int b = token / seq;
    int s = token % seq;
    int head = h / HDIM;
    int d = h % HDIM;

    long long base_l1 = static_cast<long long>(token) * LIN1DIM;
    long long dst = (((static_cast<long long>(b) * HEADS + head) * seq) + s) * HDIM + d;

    q[dst] = l1o[base_l1 + h];
    k[dst] = l1o[base_l1 + HIDDEN + h];
    v[dst] = l1o[base_l1 + 2 * HIDDEN + h];
}

__global__ void copy_mlp_kernel(const half* __restrict__ l1o,
                                half* __restrict__ mlp,
                                int rows)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * FFDIM;
    if (idx < total) {
        int row = idx / FFDIM;
        int col = idx % FFDIM;
        mlp[idx] = l1o[static_cast<long long>(row) * LIN1DIM + 3 * HIDDEN + col];
    }
}

__global__ void extract_gate_kernel(const half* __restrict__ mod,
                                    half* __restrict__ gate,
                                    int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * HIDDEN;
    if (idx < total) {
        int b = idx / HIDDEN;
        int h = idx % HIDDEN;
        gate[idx] = mod[static_cast<long long>(b) * MODDIM + 2 * HIDDEN + h];
    }
}

__global__ void rmsnorm_scale_kernel(half* __restrict__ data,
                                     const half* __restrict__ scale)
{
    int row = blockIdx.x;
    half* row_ptr = data + static_cast<long long>(row) * HDIM;

    float sq = 0.0f;
    for (int i = threadIdx.x; i < HDIM; i += blockDim.x) {
        float v = __half2float(row_ptr[i]);
        sq += v * v;
    }
    float inv = rsqrtf(block_reduce_sum(sq) / HDIM + RMS_EPS);
    for (int i = threadIdx.x; i < HDIM; i += blockDim.x) {
        float v = __half2float(row_ptr[i]) * inv * __half2float(scale[i]);
        row_ptr[i] = __float2half_rn(v);
    }
}

__global__ void rope_kernel(half* __restrict__ q,
                            half* __restrict__ k,
                            const half* __restrict__ pe,
                            int batch,
                            int seq)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * HEADS * seq * (HDIM / 2);
    if (idx >= total) {
        return;
    }

    int pair = idx % (HDIM / 2);
    int t0 = idx / (HDIM / 2);
    int s = t0 % seq;
    int t1 = t0 / seq;
    int h = t1 % HEADS;
    int b = t1 / HEADS;

    long long base = (((static_cast<long long>(b) * HEADS + h) * seq) + s) * HDIM + 2 * pair;
    long long pe_off = (static_cast<long long>(s) * (HDIM / 2) + pair) * 2;

    float c = __half2float(pe[pe_off]);
    float sn = __half2float(pe[pe_off + 1]);

    float q0 = __half2float(q[base]);
    float q1 = __half2float(q[base + 1]);
    q[base] = __float2half_rn(q0 * c - q1 * sn);
    q[base + 1] = __float2half_rn(q0 * sn + q1 * c);

    float k0 = __half2float(k[base]);
    float k1 = __half2float(k[base + 1]);
    k[base] = __float2half_rn(k0 * c - k1 * sn);
    k[base + 1] = __float2half_rn(k0 * sn + k1 * c);
}

__global__ void softmax_kernel(half* __restrict__ scores,
                               int seq)
{
    int row = blockIdx.x;
    half* row_ptr = scores + static_cast<long long>(row) * seq;

    float local_max = -1.0e30f;
    for (int i = threadIdx.x; i < seq; i += blockDim.x) {
        local_max = fmaxf(local_max, __half2float(row_ptr[i]));
    }
    float maxv = block_reduce_max(local_max);

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < seq; i += blockDim.x) {
        float v = expf(__half2float(row_ptr[i]) - maxv);
        row_ptr[i] = __float2half_rn(v);
        local_sum += v;
    }
    float inv = 1.0f / block_reduce_sum(local_sum);

    for (int i = threadIdx.x; i < seq; i += blockDim.x) {
        row_ptr[i] = __float2half_rn(__half2float(row_ptr[i]) * inv);
    }
}

__global__ void concat_heads_kernel(const half* __restrict__ heads,
                                    half* __restrict__ out,
                                    int batch,
                                    int seq)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * seq * HIDDEN;
    if (idx >= total) {
        return;
    }

    int h = idx % HIDDEN;
    int token = idx / HIDDEN;
    int s = token % seq;
    int b = token / seq;
    int head = h / HDIM;
    int d = h % HDIM;

    long long src = (((static_cast<long long>(b) * HEADS + head) * seq) + s) * HDIM + d;
    out[idx] = heads[src];
}

__global__ void gelu_tanh_kernel(half* __restrict__ data,
                                 int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = __half2float(data[idx]);
        float x3 = x * x * x;
        float y = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x3)));
        data[idx] = __float2half_rn(y);
    }
}

__global__ void concat_final_kernel(const half* __restrict__ attn,
                                    const half* __restrict__ mlp,
                                    half* __restrict__ out,
                                    int rows)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * LIN2DIM;
    if (idx < total) {
        int row = idx / LIN2DIM;
        int col = idx % LIN2DIM;
        if (col < HIDDEN) {
            out[idx] = attn[static_cast<long long>(row) * HIDDEN + col];
        } else {
            out[idx] = mlp[static_cast<long long>(row) * FFDIM + (col - HIDDEN)];
        }
    }
}

__global__ void gate_residual_kernel(const half* __restrict__ residual,
                                     const half* __restrict__ gate,
                                     half* __restrict__ out,
                                     int seq)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = gridDim.y * seq * HIDDEN;
    int linear = blockIdx.y * (seq * HIDDEN) + idx;
    if (linear >= total) {
        return;
    }

    int h = linear % HIDDEN;
    int token = linear / HIDDEN;
    int b = token / seq;
    float gate_v = __half2float(gate[static_cast<long long>(b) * HIDDEN + h]);
    float res = __half2float(residual[linear]);
    float v = __half2float(out[linear]);
    out[linear] = __float2half_rn(res + gate_v * v);
}

// (gate_residual_rescale_bias_kernel removed — Python handles gate+residual in bf16)

SSBEngine::SSBEngine(int batch, int seq, void* workspace_buf, size_t workspace_buf_size)
    : B_(batch),
      S_(seq),
      cub_(nullptr),
      workspace_(nullptr),
      workspace_bytes_(0),
      d_silu_(nullptr),
      d_mod_(nullptr),
      d_xmod_(nullptr),
      d_l1o_(nullptr),
      d_act_fp8_(nullptr),
      d_act_amax_(nullptr),
      d_act_scale_(nullptr),
      d_out_scale_(nullptr)
{
    BK(cublasCreate(&cub_));
    BK(cublasSetMathMode(cub_, CUBLAS_TENSOR_OP_MATH));

    size_t min_needed = ssb_workspace_bytes(B_, S_);
    if (workspace_buf_size < min_needed) {
        throw std::runtime_error("Workspace buffer too small: need " +
            std::to_string(min_needed) + " got " + std::to_string(workspace_buf_size));
    }

    // Carve the Python-allocated workspace into sub-buffers (zero cudaMalloc)
    char* p = static_cast<char*>(workspace_buf);
    size_t off = 0;
    size_t rows = static_cast<size_t>(B_) * S_;

    #define CARVE(ptr, type, count) \
        off = (off + 255) & ~size_t(255); \
        ptr = reinterpret_cast<type*>(p + off); \
        off += static_cast<size_t>(count) * sizeof(type);

    CARVE(d_silu_, half, B_ * HIDDEN)
    CARVE(d_mod_, half, static_cast<size_t>(B_) * MODDIM)
    CARVE(d_xmod_, half, rows * HIDDEN)
    CARVE(d_l1o_, half, rows * LIN1DIM)
    CARVE(d_act_fp8_, __nv_fp8_e4m3, rows * LIN2DIM)
    CARVE(d_act_amax_, unsigned int, 1)
    CARVE(d_act_scale_, float, 1)
    CARVE(d_out_scale_, float, 1)

    #undef CARVE

    off = (off + 255) & ~size_t(255);
    workspace_ = p + off;
    workspace_bytes_ = workspace_buf_size - off;
}

SSBEngine::~SSBEngine()
{
    // No cudaFree — all memory owned by Python tensors
    if (cub_) cublasDestroy(cub_);
}

void SSBEngine::prepare(const half* d_x,
                        const half* d_vec,
                        const half* d_pe,
                        const void* mod_w,
                        const float* mod_w_scale,
                        const half* mod_b,
                        const void* l1w,
                        const float* l1w_scale,
                        const half* l1b,
                        const half* qns,
                        const half* kns,
                        int fp8_mask,
                        half* d_q,
                        half* d_k,
                        half* d_v,
                        half* d_mlp,
                        half* d_gate,
                        cudaStream_t stream)
{
    BK(cublasSetStream(cub_, stream));

    int rows = B_ * S_;
    int threads = kKernelThreads;
    bool mod_fp8 = (fp8_mask & FP8_MOD_W) != 0;
    bool l1_fp8 = (fp8_mask & FP8_L1_W) != 0;

    silu_kernel<<<(B_ * HIDDEN + threads - 1) / threads, threads, 0, stream>>>(d_vec, d_silu_, B_ * HIDDEN);

    // Modulation GEMM: FP8→bf16 output, then bf16→fp16 with bias for downstream kernels
    if (mod_fp8) {
        // GEMM outputs bf16 into d_mod_ (same 2 bytes/element, reinterpret)
        linear_gemm_fp8_bf16(B_, MODDIM, HIDDEN,
            d_silu_, static_cast<const __nv_fp8_e4m3*>(mod_w), mod_w_scale,
            reinterpret_cast<__nv_bfloat16*>(d_mod_),
            d_act_fp8_, d_act_amax_, d_act_scale_, d_out_scale_, workspace_, workspace_bytes_, stream);
        // Convert bf16→fp16 + bias for downstream fp16 kernels
        int out_n = B_ * MODDIM;
        bf16_to_fp16_bias_add_kernel<<<(out_n + threads - 1) / threads, threads, 0, stream>>>(
            d_mod_, mod_b, B_, MODDIM);
    } else {
        linear_gemm(cub_, B_, MODDIM, HIDDEN, d_silu_, static_cast<const half*>(mod_w), d_mod_);
        int out_n = B_ * MODDIM;
        bias_add_kernel<<<(out_n + threads - 1) / threads, threads, 0, stream>>>(d_mod_, mod_b, B_, MODDIM);
    }

    // d_x contains bf16 bits (model runs in bf16). Kernel reads as bf16, outputs fp16.
    layernorm_mod_kernel<<<rows, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(d_x), d_mod_, d_xmod_, S_);

    // Linear1 GEMM: FP8→bf16 output, then bf16→fp16 with bias for split_qkv/copy_mlp
    if (l1_fp8) {
        linear_gemm_fp8_bf16(rows, LIN1DIM, HIDDEN,
            d_xmod_, static_cast<const __nv_fp8_e4m3*>(l1w), l1w_scale,
            reinterpret_cast<__nv_bfloat16*>(d_l1o_),
            d_act_fp8_, d_act_amax_, d_act_scale_, d_out_scale_, workspace_, workspace_bytes_, stream);
        int out_n = rows * LIN1DIM;
        bf16_to_fp16_bias_add_kernel<<<(out_n + threads - 1) / threads, threads, 0, stream>>>(
            d_l1o_, l1b, rows, LIN1DIM);
    } else {
        linear_gemm(cub_, rows, LIN1DIM, HIDDEN, d_xmod_, static_cast<const half*>(l1w), d_l1o_);
        int out_n = rows * LIN1DIM;
        bias_add_kernel<<<(out_n + threads - 1) / threads, threads, 0, stream>>>(d_l1o_, l1b, rows, LIN1DIM);
    }

    dim3 split_grid((S_ * HIDDEN + threads - 1) / threads, B_);
    split_qkv_kernel<<<split_grid, threads, 0, stream>>>(d_l1o_, d_q, d_k, d_v, S_);
    copy_mlp_kernel<<<(rows * FFDIM + threads - 1) / threads, threads, 0, stream>>>(d_l1o_, d_mlp, rows);
    extract_gate_kernel<<<(B_ * HIDDEN + threads - 1) / threads, threads, 0, stream>>>(d_mod_, d_gate, B_);

    int qk_rows = B_ * HEADS * S_;
    rmsnorm_scale_kernel<<<qk_rows, threads, 0, stream>>>(d_q, qns);
    rmsnorm_scale_kernel<<<qk_rows, threads, 0, stream>>>(d_k, kns);

    int rope_total = B_ * HEADS * S_ * (HDIM / 2);
    rope_kernel<<<(rope_total + threads - 1) / threads, threads, 0, stream>>>(d_q, d_k, d_pe, B_, S_);

    CK(cudaGetLastError());
}

void SSBEngine::finish(const half* d_x,
                       const half* d_attn,
                       half* d_mlp,
                       const half* d_gate,
                       half* d_out,
                       const void* l2w,
                       const float* l2w_scale,
                       const half* l2b,
                       int fp8_mask,
                       cudaStream_t stream)
{
    BK(cublasSetStream(cub_, stream));

    int rows = B_ * S_;
    int threads = kKernelThreads;
    bool l2_fp8 = (fp8_mask & FP8_L2_W) != 0;

    gelu_tanh_kernel<<<(rows * FFDIM + threads - 1) / threads, threads, 0, stream>>>(d_mlp, rows * FFDIM);
    concat_final_kernel<<<(rows * LIN2DIM + threads - 1) / threads, threads, 0, stream>>>(d_attn, d_mlp, d_l1o_, rows);

    if (l2_fp8) {
        // Linear2: bf16 output — Python handles bias + gate + residual in bf16/fp32
        linear_gemm_fp8_bf16(rows, HIDDEN, LIN2DIM,
            d_l1o_, static_cast<const __nv_fp8_e4m3*>(l2w), l2w_scale,
            reinterpret_cast<__nv_bfloat16*>(d_out),
            d_act_fp8_, d_act_amax_, d_act_scale_, d_out_scale_, workspace_, workspace_bytes_, stream);
        // d_out contains bf16 linear2 output (no bias, no gate, no residual).
        // ComfyUI path: Python reads as torch.bfloat16, handles gate+residual in fp32.
        // NOTE: ssb_forward test driver does NOT handle this — test driver is non-FP8 only.
    } else {
        linear_gemm(cub_, rows, HIDDEN, LIN2DIM, d_l1o_, static_cast<const half*>(l2w), d_out);
        int out_blocks = (rows * HIDDEN + threads - 1) / threads;
        bias_add_kernel<<<out_blocks, threads, 0, stream>>>(d_out, l2b, rows, HIDDEN);

        dim3 gate_grid((S_ * HIDDEN + threads - 1) / threads, B_);
        gate_residual_kernel<<<gate_grid, threads, 0, stream>>>(d_x, d_gate, d_out, S_);
    }

    CK(cudaGetLastError());
}

void SSBEngine::forward(const half* d_x,
                        const half* d_vec,
                        half* d_out,
                        const half* d_pe,
                        const void* mod_w,
                        const float* mod_w_scale,
                        const half* mod_b,
                        const void* l1w,
                        const float* l1w_scale,
                        const half* l1b,
                        const void* l2w,
                        const float* l2w_scale,
                        const half* l2b,
                        const half* qns,
                        const half* kns,
                        int fp8_mask,
                        cudaStream_t stream)
{
    size_t rows = static_cast<size_t>(B_) * S_;
    int threads = kKernelThreads;
    int qk_rows = B_ * HEADS * S_;
    size_t qkv_elems = static_cast<size_t>(B_) * HEADS * S_ * HDIM;

    // Temporary attention buffers (test driver only — not called from ComfyUI)
    half *t_q, *t_k, *t_v, *t_mlp, *t_gate, *t_scores, *t_attn;
    CK(cudaMalloc(&t_q, qkv_elems * sizeof(half)));
    CK(cudaMalloc(&t_k, qkv_elems * sizeof(half)));
    CK(cudaMalloc(&t_v, qkv_elems * sizeof(half)));
    CK(cudaMalloc(&t_mlp, rows * FFDIM * sizeof(half)));
    CK(cudaMalloc(&t_gate, static_cast<size_t>(B_) * HIDDEN * sizeof(half)));
    CK(cudaMalloc(&t_scores, static_cast<size_t>(B_) * HEADS * S_ * S_ * sizeof(half)));
    CK(cudaMalloc(&t_attn, rows * HIDDEN * sizeof(half)));

    prepare(d_x, d_vec, d_pe, mod_w, mod_w_scale, mod_b, l1w, l1w_scale, l1b, qns, kns, fp8_mask, t_q, t_k, t_v, t_mlp, t_gate, stream);
    qk_gemm(cub_, B_ * HEADS, S_, HDIM, t_k, t_q, t_scores);
    softmax_kernel<<<qk_rows, threads, 0, stream>>>(t_scores, S_);
    sv_gemm(cub_, B_ * HEADS, S_, HDIM, t_v, t_scores, t_q);
    concat_heads_kernel<<<(rows * HIDDEN + threads - 1) / threads, threads, 0, stream>>>(t_q, t_attn, B_, S_);
    finish(d_x, t_attn, t_mlp, t_gate, d_out, l2w, l2w_scale, l2b, fp8_mask, stream);

    cudaFree(t_attn);
    cudaFree(t_scores);
    cudaFree(t_gate);
    cudaFree(t_mlp);
    cudaFree(t_v);
    cudaFree(t_k);
    cudaFree(t_q);
    CK(cudaGetLastError());
}

} // namespace transformer

extern "C" {

using namespace transformer;

namespace {
thread_local std::string g_last_error;

void clear_last_error()
{
    g_last_error.clear();
}

void set_last_error(const std::string& message)
{
    g_last_error = message;
}
}

__declspec(dllexport) size_t ssb_workspace_size(int batch, int seq_len)
{
    return ssb_workspace_bytes(batch, seq_len);
}

__declspec(dllexport) void* ssb_create(int batch, int seq_len, void* workspace_buf, size_t workspace_buf_size)
{
    try {
        clear_last_error();
        return new SSBEngine(batch, seq_len, workspace_buf, workspace_buf_size);
    } catch (const std::exception& e) {
        set_last_error(e.what());
        fprintf(stderr, "[flux_cuda_kernel] ssb_create failed: %s\n", e.what());
        fflush(stderr);
        return nullptr;
    }
}

__declspec(dllexport) int ssb_destroy(void* engine)
{
    try {
        clear_last_error();
        delete static_cast<SSBEngine*>(engine);
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        fprintf(stderr, "[flux_cuda_kernel] ssb_destroy failed: %s\n", e.what());
        fflush(stderr);
        return -1;
    }
}

__declspec(dllexport) int ssb_prepare(void* engine,
                                      const half* d_x,
                                      const half* d_vec,
                                      const half* d_pe,
                                      const void* mod_w,
                                      const float* mod_w_scale,
                                      const half* mod_b,
                                      const void* l1w,
                                      const float* l1w_scale,
                                      const half* l1b,
                                      const half* qns,
                                      const half* kns,
                                      int fp8_mask,
                                      half* d_q,
                                      half* d_k,
                                      half* d_v,
                                      half* d_mlp,
                                      half* d_gate,
                                      void* stream_handle)
{
    try {
        clear_last_error();
        if (engine == nullptr) {
            set_last_error("SSBEngine handle is null");
            fprintf(stderr, "[flux_cuda_kernel] ssb_prepare failed: %s\n", g_last_error.c_str());
            fflush(stderr);
            return -1;
        }
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
        static_cast<SSBEngine*>(engine)->prepare(
            d_x, d_vec, d_pe,
            mod_w, mod_w_scale, mod_b,
            l1w, l1w_scale, l1b,
            qns, kns,
            fp8_mask,
            d_q, d_k, d_v, d_mlp, d_gate,
            stream);
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        fprintf(stderr, "[flux_cuda_kernel] ssb_prepare failed: %s\n", e.what());
        fflush(stderr);
        return -1;
    }
}

__declspec(dllexport) int ssb_finish(void* engine,
                                     const half* d_x,
                                     const half* d_attn,
                                     half* d_mlp,
                                     const half* d_gate,
                                     half* d_out,
                                     const void* l2w,
                                     const float* l2w_scale,
                                     const half* l2b,
                                     int fp8_mask,
                                     void* stream_handle)
{
    try {
        clear_last_error();
        if (engine == nullptr) {
            set_last_error("SSBEngine handle is null");
            fprintf(stderr, "[flux_cuda_kernel] ssb_finish failed: %s\n", g_last_error.c_str());
            fflush(stderr);
            return -1;
        }
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
        static_cast<SSBEngine*>(engine)->finish(
            d_x, d_attn, d_mlp, d_gate, d_out,
            l2w, l2w_scale, l2b,
            fp8_mask,
            stream);
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        fprintf(stderr, "[flux_cuda_kernel] ssb_finish failed: %s\n", e.what());
        fflush(stderr);
        return -1;
    }
}

__declspec(dllexport) int ssb_forward(void* engine,
                                      const half* d_x,
                                      const half* d_vec,
                                      half* d_out,
                                      const half* d_pe,
                                      const void* mod_w,
                                      const float* mod_w_scale,
                                      const half* mod_b,
                                      const void* l1w,
                                      const float* l1w_scale,
                                      const half* l1b,
                                      const void* l2w,
                                      const float* l2w_scale,
                                      const half* l2b,
                                      const half* qns,
                                      const half* kns,
                                      int fp8_mask,
                                      void* stream_handle)
{
    try {
        clear_last_error();
        if (engine == nullptr) {
            set_last_error("SSBEngine handle is null");
            fprintf(stderr, "[flux_cuda_kernel] ssb_forward failed: %s\n", g_last_error.c_str());
            fflush(stderr);
            return -1;
        }
        cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
        static_cast<SSBEngine*>(engine)->forward(
            d_x, d_vec, d_out,
            d_pe,
            mod_w, mod_w_scale, mod_b,
            l1w, l1w_scale, l1b,
            l2w, l2w_scale, l2b,
            qns, kns,
            fp8_mask,
            stream);
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e.what());
        fprintf(stderr, "[flux_cuda_kernel] ssb_forward failed: %s\n", e.what());
        fflush(stderr);
        return -1;
    }
}

__declspec(dllexport) const char* ssb_last_error()
{
    return g_last_error.empty() ? nullptr : g_last_error.c_str();
}

} // extern "C"
