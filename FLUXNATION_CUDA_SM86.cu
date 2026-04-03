#include "FLUX_STREAM.H"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>

// SM86 build: cuBLAS fp16 GEMM only, no FP8, no CUTLASS

namespace transformer {

static int const kKernelThreads = 256;
static_assert((kKernelThreads % 32) == 0, "kKernelThreads must be a multiple of 32.");

// Forward declarations
__global__ void bias_add_kernel(half* __restrict__ out,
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
    (void)fp8_mask; // SM86: FP8 not supported, always use cuBLAS fp16

    silu_kernel<<<(B_ * HIDDEN + threads - 1) / threads, threads, 0, stream>>>(d_vec, d_silu_, B_ * HIDDEN);

    // Modulation GEMM: cuBLAS fp16
    linear_gemm(cub_, B_, MODDIM, HIDDEN, d_silu_, static_cast<const half*>(mod_w), d_mod_);
    {
        int out_n = B_ * MODDIM;
        bias_add_kernel<<<(out_n + threads - 1) / threads, threads, 0, stream>>>(d_mod_, mod_b, B_, MODDIM);
    }

    // d_x contains bf16 bits (model runs in bf16). Kernel reads as bf16, outputs fp16.
    layernorm_mod_kernel<<<rows, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(d_x), d_mod_, d_xmod_, S_);

    // Linear1 GEMM: cuBLAS fp16
    linear_gemm(cub_, rows, LIN1DIM, HIDDEN, d_xmod_, static_cast<const half*>(l1w), d_l1o_);
    {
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
    (void)fp8_mask; // SM86: FP8 not supported

    gelu_tanh_kernel<<<(rows * FFDIM + threads - 1) / threads, threads, 0, stream>>>(d_mlp, rows * FFDIM);
    concat_final_kernel<<<(rows * LIN2DIM + threads - 1) / threads, threads, 0, stream>>>(d_attn, d_mlp, d_l1o_, rows);

    // Linear2: cuBLAS fp16, complete in-kernel (bias + gate + residual)
    linear_gemm(cub_, rows, HIDDEN, LIN2DIM, d_l1o_, static_cast<const half*>(l2w), d_out);
    {
        int out_blocks = (rows * HIDDEN + threads - 1) / threads;
        bias_add_kernel<<<out_blocks, threads, 0, stream>>>(d_out, l2b, rows, HIDDEN);
    }
    {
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
