#ifndef SINGLE_STREAM_BLOCK_FP16_H
#define SINGLE_STREAM_BLOCK_FP16_H

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace transformer {

constexpr int HIDDEN  = 3072;
constexpr int HEADS   = 24;
constexpr int HDIM    = 128;
constexpr int FFDIM   = 12288;
constexpr int MODDIM  = 3 * HIDDEN;
constexpr int LIN1DIM = 3 * HIDDEN + FFDIM;
constexpr int LIN2DIM = HIDDEN + FFDIM;
constexpr float LN_EPS  = 1e-6f;
constexpr float RMS_EPS = 1e-6f;
constexpr float ATT_SC  = 0.0883883476f;

static int const kKernelThreads = 256;
static_assert((kKernelThreads % 32) == 0, "kKernelThreads must be a multiple of 32.");

#define CK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA ") + __FILE__ + ":" + std::to_string(__LINE__) + ": " + cudaGetErrorString(err__)); \
    } \
} while (0)

#define BK(call) do { \
    cublasStatus_t st__ = (call); \
    if (st__ != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error(std::string("cuBLAS ") + __FILE__ + ":" + std::to_string(__LINE__) + ": " + std::to_string((int)st__)); \
    } \
} while (0)

static inline size_t ssb_workspace_bytes(int batch, int seq) {
    size_t rows = static_cast<size_t>(batch) * seq;
    size_t b = static_cast<size_t>(batch);
    size_t sz = 0;
    #define ADDBUF(count, elem_size) \
        sz = (sz + 255) & ~size_t(255); sz += (count) * (elem_size);
    ADDBUF(b * HIDDEN, 2);              // d_silu_
    ADDBUF(b * MODDIM, 2);              // d_mod_
    ADDBUF(rows * HIDDEN, 2);           // d_xmod_
    ADDBUF(rows * LIN1DIM, 2);          // d_l1o_
    sz = (sz + 255) & ~size_t(255);
    sz += 32ull << 20;                  // 32MB cuBLAS workspace
    #undef ADDBUF
    return sz;
}

class SSBEngine {
public:
    SSBEngine(int batch, int seq, void* workspace_buf, size_t workspace_buf_size);
    ~SSBEngine();

    void prepare(const half* d_x,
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
                 cudaStream_t stream = 0);

    void finish(const half* d_x,
                const half* d_attn,
                half* d_mlp,
                const half* d_gate,
                half* d_out,
                const half* l2w,
                const half* l2b,
                cudaStream_t stream = 0);

    int batch() const { return B_; }
    int seq() const { return S_; }

private:
    int B_;
    int S_;
    cublasHandle_t cub_;
    void* workspace_;
    size_t workspace_bytes_;

    half* d_silu_;
    half* d_mod_;
    half* d_xmod_;
    half* d_l1o_;
};

} // namespace transformer

#endif // SINGLE_STREAM_BLOCK_FP16_H
