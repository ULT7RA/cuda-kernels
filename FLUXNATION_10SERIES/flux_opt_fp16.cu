/*
 * flux_opt_fp16.cu — FP16-only SSBEngine for FLUXNATION
 *
 * Derived from flux_opt.cu. All FP8/CUTLASS code removed.
 * Uses cuBLAS FP16 tensor-op GEMMs only.
 * Compatible with SM 61+ (Pascal, Turing, Ampere).
 */

#include "SINGLE_STREAM_BLOCK_FP16.H"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>

namespace transformer {

// Vectorized load/store helpers — 128-bit (8 half elements) for max bandwidth
union VecHalf8 {
    float4 f4;
    half   h[8];
};
union VecHalf4 {
    float2 f2;
    half   h[4];
};
union VecHalf2 {
    unsigned int u;
    half h[2];
};
union VecBF16_4 {
    float2 f2;
    __nv_bfloat16 b[4];
};
union VecBF16_8 {
    float4 f4;
    __nv_bfloat16 b[8];
};

// FP16 GEMM via cuBLAS with tensor-op math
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

__global__ __launch_bounds__(256, 4)
void silu_kernel(const half* __restrict__ in,
                 half* __restrict__ out,
                 int n)
{
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (base + 7 < n) {
        VecHalf8 v;
        v.f4 = *reinterpret_cast<const float4*>(in + base);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float x = __half2float(v.h[j]);
            v.h[j] = __float2half_rn(x / (1.0f + expf(-x)));
        }
        *reinterpret_cast<float4*>(out + base) = v.f4;
    } else {
        for (int i = base; i < min(base + 8, n); i++) {
            float x = __half2float(in[i]);
            out[i] = __float2half_rn(x / (1.0f + expf(-x)));
        }
    }
}

__global__ __launch_bounds__(256, 4)
void bias_add_kernel(half* __restrict__ out,
                     const half* __restrict__ bias,
                     int rows,
                     int cols)
{
    int total = rows * cols;
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base + 3 < total) {
        int col = base % cols;
        if (col + 3 < cols) {
            VecHalf4 ov, bv;
            ov.f2 = *reinterpret_cast<const float2*>(out + base);
            bv.f2 = *reinterpret_cast<const float2*>(bias + col);
            #pragma unroll
            for (int j = 0; j < 4; j++)
                ov.h[j] = __float2half_rn(__half2float(ov.h[j]) + __half2float(bv.h[j]));
            *reinterpret_cast<float2*>(out + base) = ov.f2;
            return;
        }
    }
    for (int j = 0; j < 4 && base + j < total; j++) {
        int idx = base + j;
        int col = idx % cols;
        float v = __half2float(out[idx]) + __half2float(bias[col]);
        out[idx] = __float2half_rn(v);
    }
}

// Input x is bf16 (model runs in bf16). Output is fp16. BF16→FP16 conversion is
// software-emulated on SM < 80 but is IO-bound so negligible overhead.
__global__ __launch_bounds__(256, 2)
void layernorm_mod_kernel(const __nv_bfloat16* __restrict__ x,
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
    for (int i = threadIdx.x * 4; i < HIDDEN; i += blockDim.x * 4) {
        VecBF16_4 bv;
        bv.f2 = *reinterpret_cast<const float2*>(x_row + i);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float v = __bfloat162float(bv.b[j]);
            sum += v;
            sq += v * v;
        }
    }
    float mean = block_reduce_sum(sum) / HIDDEN;
    float var = block_reduce_sum(sq) / HIDDEN - mean * mean;
    float inv = rsqrtf(var + LN_EPS);

    for (int i = threadIdx.x * 4; i < HIDDEN; i += blockDim.x * 4) {
        VecBF16_4 xv;
        xv.f2 = *reinterpret_cast<const float2*>(x_row + i);
        VecHalf4 sc_v, sh_v, ov;
        sc_v.f2 = *reinterpret_cast<const float2*>(scale + i);
        sh_v.f2 = *reinterpret_cast<const float2*>(shift + i);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float v = __bfloat162float(xv.b[j]);
            float nrm = (v - mean) * inv;
            ov.h[j] = __float2half_rn(nrm * (1.0f + __half2float(sc_v.h[j])) + __half2float(sh_v.h[j]));
        }
        *reinterpret_cast<float2*>(out_row + i) = ov.f2;
    }
}

__global__ void split_qkv_kernel(const half* __restrict__ l1o,
                                 half* __restrict__ q,
                                 half* __restrict__ k,
                                 half* __restrict__ v,
                                 int seq)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * HIDDEN;
    int batch_total = gridDim.y;
    int linear = blockIdx.y * total + idx;
    int max_linear = batch_total * total;
    if (linear >= max_linear) return;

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

__global__ __launch_bounds__(256, 6)
void copy_mlp_kernel(const half* __restrict__ l1o,
                     half* __restrict__ mlp,
                     int rows)
{
    int total = rows * FFDIM;
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (base + 7 < total) {
        int row = base / FFDIM;
        int col = base % FFDIM;
        if (col + 7 < FFDIM) {
            float4 v = *reinterpret_cast<const float4*>(l1o + static_cast<long long>(row) * LIN1DIM + 3 * HIDDEN + col);
            *reinterpret_cast<float4*>(mlp + base) = v;
            return;
        }
    }
    for (int j = 0; j < 8 && base + j < total; j++) {
        int idx = base + j;
        int row = idx / FFDIM;
        int col = idx % FFDIM;
        mlp[idx] = l1o[static_cast<long long>(row) * LIN1DIM + 3 * HIDDEN + col];
    }
}

__global__ __launch_bounds__(256, 6)
void extract_gate_kernel(const half* __restrict__ mod,
                         half* __restrict__ gate,
                         int batch)
{
    int total = batch * HIDDEN;
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (base + 7 < total) {
        int b = base / HIDDEN;
        int h = base % HIDDEN;
        if (h + 7 < HIDDEN) {
            float4 v = *reinterpret_cast<const float4*>(mod + static_cast<long long>(b) * MODDIM + 2 * HIDDEN + h);
            *reinterpret_cast<float4*>(gate + base) = v;
            return;
        }
    }
    for (int j = 0; j < 8 && base + j < total; j++) {
        int idx = base + j;
        int b = idx / HIDDEN;
        int h = idx % HIDDEN;
        gate[idx] = mod[static_cast<long long>(b) * MODDIM + 2 * HIDDEN + h];
    }
}

__global__ __launch_bounds__(256, 2)
void rmsnorm_scale_kernel(half* __restrict__ data,
                          const half* __restrict__ scale)
{
    int row = blockIdx.x;
    half* row_ptr = data + static_cast<long long>(row) * HDIM;

    float sq = 0.0f;
    for (int i = threadIdx.x * 4; i < HDIM; i += blockDim.x * 4) {
        VecHalf4 v;
        v.f2 = *reinterpret_cast<const float2*>(row_ptr + i);
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float val = __half2float(v.h[j]);
            sq += val * val;
        }
    }
    float inv = rsqrtf(block_reduce_sum(sq) / HDIM + RMS_EPS);

    for (int i = threadIdx.x * 4; i < HDIM; i += blockDim.x * 4) {
        VecHalf4 v, sc;
        v.f2 = *reinterpret_cast<const float2*>(row_ptr + i);
        sc.f2 = *reinterpret_cast<const float2*>(scale + i);
        #pragma unroll
        for (int j = 0; j < 4; j++)
            v.h[j] = __float2half_rn(__half2float(v.h[j]) * inv * __half2float(sc.h[j]));
        *reinterpret_cast<float2*>(row_ptr + i) = v.f2;
    }
}

__global__ __launch_bounds__(256, 4)
void rope_kernel(half* __restrict__ q,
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

    VecHalf2 pe_v;
    pe_v.u = *reinterpret_cast<const unsigned int*>(pe + pe_off);
    float c = __half2float(pe_v.h[0]);
    float sn = __half2float(pe_v.h[1]);

    VecHalf2 qv;
    qv.u = *reinterpret_cast<const unsigned int*>(q + base);
    float q0 = __half2float(qv.h[0]);
    float q1 = __half2float(qv.h[1]);
    qv.h[0] = __float2half_rn(q0 * c - q1 * sn);
    qv.h[1] = __float2half_rn(q0 * sn + q1 * c);
    *reinterpret_cast<unsigned int*>(q + base) = qv.u;

    VecHalf2 kv;
    kv.u = *reinterpret_cast<const unsigned int*>(k + base);
    float k0 = __half2float(kv.h[0]);
    float k1 = __half2float(kv.h[1]);
    kv.h[0] = __float2half_rn(k0 * c - k1 * sn);
    kv.h[1] = __float2half_rn(k0 * sn + k1 * c);
    *reinterpret_cast<unsigned int*>(k + base) = kv.u;
}

__global__ __launch_bounds__(256, 4)
void gelu_tanh_kernel(half* __restrict__ data,
                      int n)
{
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (base + 7 < n) {
        VecHalf8 v;
        v.f4 = *reinterpret_cast<const float4*>(data + base);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float x = __half2float(v.h[j]);
            float x3 = x * x * x;
            v.h[j] = __float2half_rn(0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x3))));
        }
        *reinterpret_cast<float4*>(data + base) = v.f4;
    } else {
        for (int i = base; i < min(base + 8, n); i++) {
            float x = __half2float(data[i]);
            float x3 = x * x * x;
            data[i] = __float2half_rn(0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x3))));
        }
    }
}

__global__ __launch_bounds__(256, 6)
void concat_final_kernel(const half* __restrict__ attn,
                         const half* __restrict__ mlp,
                         half* __restrict__ out,
                         int rows)
{
    int total = rows * LIN2DIM;
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (base + 7 < total) {
        int row = base / LIN2DIM;
        int col = base % LIN2DIM;
        if (col + 7 < LIN2DIM) {
            float4 v;
            if (col + 7 < HIDDEN) {
                v = *reinterpret_cast<const float4*>(attn + static_cast<long long>(row) * HIDDEN + col);
            } else if (col >= HIDDEN) {
                v = *reinterpret_cast<const float4*>(mlp + static_cast<long long>(row) * FFDIM + (col - HIDDEN));
            } else {
                VecHalf8 vh;
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    int c = col + j;
                    if (c < HIDDEN)
                        vh.h[j] = attn[static_cast<long long>(row) * HIDDEN + c];
                    else
                        vh.h[j] = mlp[static_cast<long long>(row) * FFDIM + (c - HIDDEN)];
                }
                v = vh.f4;
            }
            *reinterpret_cast<float4*>(out + base) = v;
            return;
        }
    }
    for (int j = 0; j < 8 && base + j < total; j++) {
        int idx = base + j;
        int row = idx / LIN2DIM;
        int col = idx % LIN2DIM;
        if (col < HIDDEN)
            out[idx] = attn[static_cast<long long>(row) * HIDDEN + col];
        else
            out[idx] = mlp[static_cast<long long>(row) * FFDIM + (col - HIDDEN)];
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

// =========================================================================
// SSBEngine — FP16-only (no FP8, no CUTLASS)
// =========================================================================

SSBEngine::SSBEngine(int batch, int seq, void* workspace_buf, size_t workspace_buf_size)
    : B_(batch),
      S_(seq),
      cub_(nullptr),
      workspace_(nullptr),
      workspace_bytes_(0),
      d_silu_(nullptr),
      d_mod_(nullptr),
      d_xmod_(nullptr),
      d_l1o_(nullptr)
{
    BK(cublasCreate(&cub_));
    BK(cublasSetMathMode(cub_, CUBLAS_TENSOR_OP_MATH));

    size_t min_needed = ssb_workspace_bytes(B_, S_);
    if (workspace_buf_size < min_needed) {
        throw std::runtime_error("Workspace buffer too small: need " +
            std::to_string(min_needed) + " got " + std::to_string(workspace_buf_size));
    }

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

    #undef CARVE

    off = (off + 255) & ~size_t(255);
    workspace_ = p + off;
    workspace_bytes_ = workspace_buf_size - off;
}

SSBEngine::~SSBEngine()
{
    if (cub_) cublasDestroy(cub_);
}

void SSBEngine::prepare(const half* d_x,
                        const half* d_vec,
                        const half* d_pe,
                        const half* mod_w,
                        const half* mod_b,
                        const half* l1w,
                        const half* l1b,
                        const half* qns,
                        const half* kns,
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

    // SiLU on vec
    silu_kernel<<<(B_ * HIDDEN + threads * 8 - 1) / (threads * 8), threads, 0, stream>>>(d_vec, d_silu_, B_ * HIDDEN);

    // Modulation GEMM: FP16→FP16
    linear_gemm(cub_, B_, MODDIM, HIDDEN, d_silu_, mod_w, d_mod_);
    int out_n = B_ * MODDIM;
    bias_add_kernel<<<(out_n + threads * 4 - 1) / (threads * 4), threads, 0, stream>>>(d_mod_, mod_b, B_, MODDIM);

    // LayerNorm + Modulation (reads x as BF16, outputs FP16)
    layernorm_mod_kernel<<<rows, threads, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(d_x), d_mod_, d_xmod_, S_);

    // Linear1 GEMM: FP16→FP16
    linear_gemm(cub_, rows, LIN1DIM, HIDDEN, d_xmod_, l1w, d_l1o_);
    int l1_n = rows * LIN1DIM;
    bias_add_kernel<<<(l1_n + threads * 4 - 1) / (threads * 4), threads, 0, stream>>>(d_l1o_, l1b, rows, LIN1DIM);

    // Split Q/K/V from Linear1 output
    dim3 split_grid((S_ * HIDDEN + threads - 1) / threads, B_);
    split_qkv_kernel<<<split_grid, threads, 0, stream>>>(d_l1o_, d_q, d_k, d_v, S_);

    // Copy MLP portion
    copy_mlp_kernel<<<(rows * FFDIM + threads * 8 - 1) / (threads * 8), threads, 0, stream>>>(d_l1o_, d_mlp, rows);

    // Extract gate from modulation output
    extract_gate_kernel<<<(B_ * HIDDEN + threads * 8 - 1) / (threads * 8), threads, 0, stream>>>(d_mod_, d_gate, B_);

    // RMSNorm + scale on Q and K
    int qk_rows = B_ * HEADS * S_;
    rmsnorm_scale_kernel<<<qk_rows, threads, 0, stream>>>(d_q, qns);
    rmsnorm_scale_kernel<<<qk_rows, threads, 0, stream>>>(d_k, kns);

    // RoPE
    int rope_total = B_ * HEADS * S_ * (HDIM / 2);
    rope_kernel<<<(rope_total + threads - 1) / threads, threads, 0, stream>>>(d_q, d_k, d_pe, B_, S_);

    CK(cudaGetLastError());
}

void SSBEngine::finish(const half* d_x,
                       const half* d_attn,
                       half* d_mlp,
                       const half* d_gate,
                       half* d_out,
                       const half* l2w,
                       const half* l2b,
                       cudaStream_t stream)
{
    BK(cublasSetStream(cub_, stream));

    int rows = B_ * S_;
    int threads = kKernelThreads;

    // GELU on MLP
    gelu_tanh_kernel<<<(rows * FFDIM + threads * 8 - 1) / (threads * 8), threads, 0, stream>>>(d_mlp, rows * FFDIM);

    // Concat attention + MLP → d_l1o_ (reused as temp)
    concat_final_kernel<<<(rows * LIN2DIM + threads * 8 - 1) / (threads * 8), threads, 0, stream>>>(d_attn, d_mlp, d_l1o_, rows);

    // Linear2 GEMM: FP16→FP16
    linear_gemm(cub_, rows, HIDDEN, LIN2DIM, d_l1o_, l2w, d_out);

    // Bias add
    int out_blocks = (rows * HIDDEN + threads * 4 - 1) / (threads * 4);
    bias_add_kernel<<<out_blocks, threads, 0, stream>>>(d_out, l2b, rows, HIDDEN);

    // Gate + residual: out = x + gate * out
    dim3 gate_grid((S_ * HIDDEN + threads - 1) / threads, B_);
    gate_residual_kernel<<<gate_grid, threads, 0, stream>>>(d_x, d_gate, d_out, S_);

    CK(cudaGetLastError());
}

} // namespace transformer
