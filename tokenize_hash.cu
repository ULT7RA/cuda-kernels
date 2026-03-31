#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "utils.cuh"

using namespace utils;

#if defined(_WIN32)
#define TFK_EXPORT extern "C" __declspec(dllexport)
#else
#define TFK_EXPORT extern "C"
#endif

// ---------------------------------------------------------------------------
// Kernel: tokenizeHashKernel
// ---------------------------------------------------------------------------
//   u8                : [N]          (input bytes)
//   include_structure : bool
//   max_word          : int32 (max token length)
//   wordhash_size     : int32 (modulus for token IDs)
//   Outputs:
//     token_count_out   : int32[1]   (atomic)
//     token_lens_out    : int32[M]  (length of each token)
//     token_bytes_out   : uint8[M, max_word] (token payload)
//     token_ids_out     : int64[M]  (hash % wordhash_size)
// ---------------------------------------------------------------------------
template <int MAX_WORD, int BLOCK_SIZE = 256>
__global__ void tokenizeHashKernel(
    const uint8_t* __restrict__ u8,
    int N,
    bool include_structure,
    int max_word,
    int32_t wordhash_size,
    // outputs
    int32_t* __restrict__ token_count_out,
    int32_t* __restrict__ token_lens_out,
    uint8_t* __restrict__ token_bytes_out,   // flattened: token_idx * MAX_WORD + offset
    int64_t* __restrict__ token_ids_out)
{
    using cg::thread_block;
    thread_block cta = cg::this_thread_block();

    // -----------------------------------------------------------------------
    // 1)  Classify each byte: 0 = whitespace/punct, 1 = word character
    // -----------------------------------------------------------------------
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    uint8_t ch = u8[idx];
    bool is_word = (ch >= 'a' && ch <= 'z') ||
                   (ch >= 'A' && ch <= 'Z') ||
                   (ch >= '0' && ch <= '9') ||
                   (ch == '_' );

    // -----------------------------------------------------------------------
    // 2)  Detect token starts.
    //    A token start occurs when a word character follows a non‑word
    //    character, or when include_structure && !is_word (punct/space).
    // -----------------------------------------------------------------------
    bool prev_is_word = false;
    if (idx > 0) {
        uint8_t prev_ch = u8[idx - 1];
        prev_is_word = (prev_ch >= 'a' && prev_ch <= 'z') ||
                       (prev_ch >= 'A' && prev_ch <= 'Z') ||
                       (prev_ch >= '0' && prev_ch <= '9') ||
                       (prev_ch == '_' );
    }

    bool start_word = (!prev_is_word && is_word);
    bool start_struct = include_structure && (!is_word);
    bool is_start = start_word || start_struct;

    // -----------------------------------------------------------------------
    // 3)  Allocate a token index atomically for each start.
    // -----------------------------------------------------------------------
    __shared__ int token_idx_shared;
    if (threadIdx.x == 0) token_idx_shared = 0;
    cg::sync(cta);

    int token_idx = -1;
    if (is_start) {
        token_idx = atomicAdd(token_count_out, 1);
    }

    // -----------------------------------------------------------------------
    // 4)  If this thread is inside a token, compute its offset.
    //    We walk forward until the next start (or end of input) to determine
    //    token length, but we cap at max_word.
    // -----------------------------------------------------------------------
    if (token_idx >= 0) {
        // Walk forward to compute length (bounded by max_word)
        int len = 0;
        for (int i = idx; i < N && len < max_word; ++i) {
            uint8_t c = u8[i];
            bool cur_is_word = (c >= 'a' && c <= 'z') ||
                               (c >= 'A' && c <= 'Z') ||
                               (c >= '0' && c <= '9') ||
                               (c == '_' );
            bool cur_is_start = false;
            if (i == idx) {
                cur_is_start = true; // this is the start we already know
            } else {
                // detect next start
                bool prev_is_word2 = (c >= 'a' && c <= 'z') ||
                                     (c >= 'A' && c <= 'Z') ||
                                     (c >= '0' && c <= '9') ||
                                     (c == '_' );
                bool next_is_word = false;
                if (i + 1 < N) {
                    uint8_t nxt = u8[i + 1];
                    next_is_word = (nxt >= 'a' && nxt <= 'z') ||
                                   (nxt >= 'A' && nxt <= 'Z') ||
                                   (nxt >= '0' && nxt <= '9') ||
                                   (nxt == '_' );
                }
                bool next_start_word = (!prev_is_word2 && next_is_word);
                bool next_start_struct = include_structure && (!next_is_word);
                cur_is_start = next_start_word || next_start_struct;
            }
            if (i != idx && cur_is_start) break;
            len++;
        }

        // Store length (capped)
        token_lens_out[token_idx] = len;

        // Store payload bytes (zero‑pad)
        for (int i = 0; i < len; ++i) {
            token_bytes_out[token_idx * MAX_WORD + i] = u8[idx + i];
        }
        for (int i = len; i < max_word; ++i) {
            token_bytes_out[token_idx * MAX_WORD + i] = 0;
        }

        // Compute hash and token ID
        uint64_t h = fnv1a_hash64(&u8[idx], len);
        token_ids_out[token_idx] = static_cast<int64_t>(h % static_cast<uint64_t>(wordhash_size));
    }
}

TFK_EXPORT int tf_launch_tokenize_hash_256(
    const uint8_t* u8,
    int N,
    int include_structure,
    int32_t wordhash_size,
    int32_t* token_count_out,
    int32_t* token_lens_out,
    uint8_t* token_bytes_out,
    int64_t* token_ids_out)
{
    cudaError_t err = cudaMemset(token_count_out, 0, sizeof(int32_t));
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemset(token_lens_out, 0, static_cast<size_t>(N) * sizeof(int32_t));
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemset(token_bytes_out, 0, static_cast<size_t>(N) * 256 * sizeof(uint8_t));
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMemset(token_ids_out, 0, static_cast<size_t>(N) * sizeof(int64_t));
    if (err != cudaSuccess) return static_cast<int>(err);

    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);
    tokenizeHashKernel<256, 256><<<grid, block>>>(
        u8,
        N,
        include_structure != 0,
        256,
        wordhash_size,
        token_count_out,
        token_lens_out,
        token_bytes_out,
        token_ids_out
    );
    return static_cast<int>(cudaGetLastError());
}
