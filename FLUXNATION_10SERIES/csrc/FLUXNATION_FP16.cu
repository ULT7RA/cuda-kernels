/*
 * FLUXNATION_FP16.cu — PyTorch C++ extension for FLUXNATION (FP16-only)
 *
 * Wraps the FP16 SSBEngine as torch.ops custom operators.
 * All weights converted to FP16 internally — no FP8, no CUTLASS.
 * Compatible with SM 61+ (Pascal, Turing, Ampere).
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "SINGLE_STREAM_BLOCK_FP16.H"

#include <unordered_map>
#include <memory>
#include <mutex>

using namespace transformer;

// =========================================================================
// Global engine cache — keyed by (device, batch, seq_len)
// =========================================================================
struct EngineEntry {
    std::unique_ptr<SSBEngine> engine;
    at::Tensor workspace;
};

static std::unordered_map<int64_t, EngineEntry> g_engine_cache;
static std::mutex g_engine_mutex;

static int64_t make_engine_key(int device, int batch, int seq) {
    return (int64_t)device * 1000000000LL + (int64_t)batch * 1000000LL + seq;
}

static SSBEngine* get_or_create_engine(int batch, int seq, at::Device device) {
    int dev_idx = device.index();
    int64_t key = make_engine_key(dev_idx, batch, seq);

    std::lock_guard<std::mutex> lock(g_engine_mutex);
    auto it = g_engine_cache.find(key);
    if (it != g_engine_cache.end()) {
        return it->second.engine.get();
    }

    at::cuda::CUDAGuard guard(device);
    size_t ws_bytes = ssb_workspace_bytes(batch, seq);
    auto ws_tensor = at::empty({(int64_t)ws_bytes}, at::TensorOptions().dtype(at::kByte).device(device));

    auto engine = std::make_unique<SSBEngine>(batch, seq, ws_tensor.data_ptr(), ws_bytes);
    auto* ptr = engine.get();

    EngineEntry entry;
    entry.engine = std::move(engine);
    entry.workspace = ws_tensor;
    g_engine_cache[key] = std::move(entry);

    fprintf(stderr, "[flux_ext FP16] Created engine B=%d S=%d ws=%.1fMB dev=%d\n",
            batch, seq, ws_bytes / (1024.0 * 1024.0), dev_idx);
    fflush(stderr);

    return ptr;
}

// =========================================================================
// torch.ops implementation: ssb_prepare
//
// Same Python API as FP8 version — scale tensors are accepted but ignored.
// All weights converted to FP16 internally.
// =========================================================================
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
ssb_prepare_impl(
    at::Tensor x,            // [B, S, 3072] bf16
    at::Tensor vec,          // [B, 3072] or [B, 1, 3072] fp16
    at::Tensor pe,           // [S, 64, 2] fp16
    at::Tensor mod_w,        // weight (any dtype → converted to FP16)
    at::Tensor mod_w_scale,  // IGNORED in FP16 mode
    at::Tensor mod_b,        // fp16
    at::Tensor l1w,          // weight (any dtype → converted to FP16)
    at::Tensor l1w_scale,    // IGNORED in FP16 mode
    at::Tensor l1b,          // fp16
    at::Tensor qns,          // fp16
    at::Tensor kns)          // fp16
{
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(x.dim() == 3 && x.size(2) == HIDDEN, "x must be [B, S, 3072]");

    int B = x.size(0);
    int S = x.size(1);
    auto device = x.device();
    at::cuda::CUDAGuard guard(device);
    auto stream = at::cuda::getCurrentCUDAStream(device.index());

    // Ensure correct dtypes — x stays BF16 (layernorm kernel reads it as BF16)
    auto x_bf16 = x.to(at::kBFloat16).contiguous();
    auto vec_fp16 = vec.dim() == 3 ? vec.squeeze(1).to(at::kHalf).contiguous()
                                   : vec.to(at::kHalf).contiguous();
    auto pe_fp16 = pe.to(at::kHalf).contiguous();

    // Convert ALL weights to FP16 (no FP8 on this target)
    auto mod_w_fp16 = mod_w.to(at::kHalf).contiguous();
    auto mod_b_fp16 = mod_b.to(at::kHalf).contiguous();
    auto l1w_fp16 = l1w.to(at::kHalf).contiguous();
    auto l1b_fp16 = l1b.to(at::kHalf).contiguous();
    auto qns_fp16 = qns.to(at::kHalf).contiguous();
    auto kns_fp16 = kns.to(at::kHalf).contiguous();

    // Allocate output tensors
    auto opts_fp16 = at::TensorOptions().dtype(at::kHalf).device(device);
    auto q    = at::empty({B, HEADS, S, HDIM}, opts_fp16);
    auto k    = at::empty({B, HEADS, S, HDIM}, opts_fp16);
    auto v    = at::empty({B, HEADS, S, HDIM}, opts_fp16);
    auto mlp  = at::empty({B, S, FFDIM}, opts_fp16);
    auto gate = at::empty({B, HIDDEN}, opts_fp16);

    SSBEngine* engine = get_or_create_engine(B, S, device);

    engine->prepare(
        reinterpret_cast<const half*>(x_bf16.data_ptr()),
        reinterpret_cast<const half*>(vec_fp16.data_ptr()),
        reinterpret_cast<const half*>(pe_fp16.data_ptr()),
        reinterpret_cast<const half*>(mod_w_fp16.data_ptr()),
        reinterpret_cast<const half*>(mod_b_fp16.data_ptr()),
        reinterpret_cast<const half*>(l1w_fp16.data_ptr()),
        reinterpret_cast<const half*>(l1b_fp16.data_ptr()),
        reinterpret_cast<const half*>(qns_fp16.data_ptr()),
        reinterpret_cast<const half*>(kns_fp16.data_ptr()),
        reinterpret_cast<half*>(q.data_ptr()),
        reinterpret_cast<half*>(k.data_ptr()),
        reinterpret_cast<half*>(v.data_ptr()),
        reinterpret_cast<half*>(mlp.data_ptr()),
        reinterpret_cast<half*>(gate.data_ptr()),
        stream);

    return std::make_tuple(q, k, v, mlp, gate);
}

// =========================================================================
// torch.ops implementation: ssb_finish
//
// FP16 path: converts residual (x) from BF16→FP16, runs all-FP16 engine,
// converts result back to BF16 for model compatibility.
// =========================================================================
at::Tensor ssb_finish_impl(
    at::Tensor x,            // [B, S, 3072] bf16 — original input for residual
    at::Tensor attn,         // [B, S, 3072] fp16 — attention output
    at::Tensor mlp,          // [B, S, 12288] fp16 — MLP intermediate (pre-GELU)
    at::Tensor gate,         // [B, 3072] fp16 — gate values
    at::Tensor l2w,          // weight (any dtype → converted to FP16)
    at::Tensor l2w_scale,    // IGNORED in FP16 mode
    at::Tensor l2b)          // fp16 — L2 bias
{
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(x.dim() == 3 && x.size(2) == HIDDEN, "x must be [B, S, 3072]");

    int B = x.size(0);
    int S = x.size(1);
    auto device = x.device();
    at::cuda::CUDAGuard guard(device);
    auto stream = at::cuda::getCurrentCUDAStream(device.index());

    // Convert residual from BF16 to FP16 for the FP16 engine
    auto x_fp16 = x.to(at::kHalf).contiguous();
    auto attn_fp16 = attn.to(at::kHalf).contiguous();
    auto mlp_c = mlp.contiguous();
    auto gate_c = gate.contiguous();
    auto l2w_fp16 = l2w.to(at::kHalf).contiguous();
    auto l2b_fp16 = l2b.to(at::kHalf).contiguous();

    // Result in FP16 (engine is all-FP16)
    auto opts_fp16 = at::TensorOptions().dtype(at::kHalf).device(device);
    auto result_fp16 = at::empty({B, S, HIDDEN}, opts_fp16);

    SSBEngine* engine = get_or_create_engine(B, S, device);

    engine->finish(
        reinterpret_cast<const half*>(x_fp16.data_ptr()),
        reinterpret_cast<const half*>(attn_fp16.data_ptr()),
        reinterpret_cast<half*>(mlp_c.data_ptr()),
        reinterpret_cast<const half*>(gate_c.data_ptr()),
        reinterpret_cast<half*>(result_fp16.data_ptr()),
        reinterpret_cast<const half*>(l2w_fp16.data_ptr()),
        reinterpret_cast<const half*>(l2b_fp16.data_ptr()),
        stream);

    // Convert back to BF16 for model compatibility
    return result_fp16.to(at::kBFloat16);
}

// =========================================================================
// Cleanup — destroys all cached engines
// =========================================================================
void ssb_cleanup_impl() {
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    g_engine_cache.clear();
    fprintf(stderr, "[flux_ext FP16] All engines destroyed\n");
    fflush(stderr);
}
