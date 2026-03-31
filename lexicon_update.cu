#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include "utils.cuh"

using namespace utils;

// ---------------------------------------------------------------------------
// Kernel: lexiconUpdateKernel
// ---------------------------------------------------------------------------
//   token_ids   : int64[M]
//   token_lens  : int32[M]
//   token_bytes : uint8[M, MAX_WORD]
//   sample_rate : float32
//   lex_cap     : int32 (must be power‑of‑2)
//   h_size      : int32 (size of best_slot array)
//   hid, whash, cnt, ln, tok : lexicon tensors (size = lex_cap)
//   best_slot   : int64[h_size] (stores best token id per hidden unit)
// ---------------------------------------------------------------------------
template <int MAX_WORD, int BLOCK_SIZE = 256>
__global__ void lexiconUpdateKernel(
    const int64_t* __restrict__ token_ids,
    const int32_t* __restrict__ token_lens,
    const uint8_t* __restrict__ token_bytes,
    int M,
    float sample_rate,
    int lex_cap,               // power‑of‑2
    int h_size,
    int32_t* __restrict__ hid,    // hidden unit id per slot
    int64_t* __restrict__ whash,  // stored hash per slot
    int32_t* __restrict__ cnt,    // count per slot
    int32_t* __restrict__ ln,     // length per slot
    uint8_t* __restrict__ tok,    // payload per slot (flattened: slot*MAX_WORD)
    int64_t* __restrict__ best_slot) // per hidden unit
{
    using cg::thread_block;
    thread_block cta = cg::this_thread_block();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    // -----------------------------------------------------------------------
    // 1)  Random sampling (skip token with probability 1-sample_rate)
    // -----------------------------------------------------------------------
    uint64_t seed = static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ULL;
    float rnd = uniform01(seed);
    if (rnd > sample_rate) return;

    // -----------------------------------------------------------------------
    // 2)  Compute hash of the token payload (already available as token_ids)
    // -----------------------------------------------------------------------
    int64_t hash = token_ids[idx];
    int slot = static_cast<int>(hash & (lex_cap - 1));

    // -----------------------------------------------------------------------
    // 3)  Linear probing (max 4 steps) to find an empty or matching slot.
    // -----------------------------------------------------------------------
    for (int probe = 0; probe < 4; ++probe) {
        int cur = (slot + probe) & (lex_cap - 1);
        int64_t cur_hash = atomicCAS(reinterpret_cast<unsigned long long*>(&whash[cur]),
                                    0ULL,
                                    static_cast<unsigned long long>(hash));
        if (cur_hash == 0ULL || cur_hash == hash) {
            // ---------------------------------------------------------------
            // Matching slot (or newly claimed). Update count/length.
            // ---------------------------------------------------------------
            int32_t old_cnt = atomicAdd(&cnt[cur], 1);
            // Store token length (max of existing)
            int32_t tlen = token_lens[idx];
            atomicMax(&ln[cur], tlen);

            // Store payload (first occurrence wins)
            if (old_cnt == 0) {
                // copy up to MAX_WORD bytes
                for (int i = 0; i < tlen && i < MAX_WORD; ++i) {
                    tok[cur * MAX_WORD + i] = token_bytes[idx * MAX_WORD + i];
                }
                // zero‑pad remaining bytes
                for (int i = tlen; i < MAX_WORD; ++i) {
                    tok[cur * MAX_WORD + i] = 0;
                }
                // Store hidden id (for best_slot later)
                // For this example we just store the token id as hidden id.
                hid[cur] = static_cast<int32_t>(hash & 0x7fffffff);
            }

            // ---------------------------------------------------------------
            // 4)  Update best_slot for the hidden unit (if this token is
            //     stronger than the current best)
            // ---------------------------------------------------------------
            int hidden = hid[cur];
            int64_t* best_ptr = &best_slot[hidden % h_size];
            auto best_ptr_u = reinterpret_cast<unsigned long long*>(best_ptr);
            unsigned long long old_best = atomicCAS(best_ptr_u, 0ULL, static_cast<unsigned long long>(hash));
            if (old_best != 0LL) {
                // compare counts: if current slot count > best count, replace
                int best_idx = static_cast<int>(old_best & static_cast<unsigned long long>(lex_cap - 1));
                int32_t best_cnt = cnt[best_idx];
                int32_t cur_cnt = cnt[cur];
                if (cur_cnt > best_cnt) {
                    atomicExch(best_ptr_u, static_cast<unsigned long long>(hash));
                }
            }
            break; // done with this token
        }
    }
}
