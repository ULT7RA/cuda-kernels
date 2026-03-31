#include <cuda_runtime.h>
#include <cstdio>
#include "utils.cuh"

// Declarations of kernels (extern) – they are defined in the .cu files.
extern __global__ void fusedByteStepKernel(...);
extern __global__ void tokenizeHashKernel<32>(...);
extern __global__ void lexiconUpdateKernel<32>(...);
extern __global__ void bigramUpdateKernel(...);
extern __global__ void imprintUpdateKernel<32>(...);
extern __global__ void consolidationReplayKernel(...);
extern __global__ void constraintCollapseKernel<32>(...);
extern __global__ void activationRefreshKernel(...);

int main() {
    // Allocate a tiny dummy problem just to verify compilation.
    const int B = 1, T = 8;
    uint8_t h_batch_u8[B * T] = {0,1,2,3,4,5,6,7};
    uint8_t* d_batch_u8;
    cudaMalloc(&d_batch_u8, B * T);
    cudaMemcpy(d_batch_u8, h_batch_u8, B * T, cudaMemcpyHostToDevice);

    // Allocate alpha3 / beta3 (256^3 floats ≈ 64 MiB each)
    const int DIM = 256;
    size_t tensor_bytes = DIM * DIM * DIM * sizeof(float);
    float *d_alpha3, *d_beta3;
    cudaMalloc(&d_alpha3, tensor_bytes);
    cudaMalloc(&d_beta3, tensor_bytes);
    cudaMemset(d_alpha3, 0, tensor_bytes);
    cudaMemset(d_beta3, 0, tensor_bytes);

    // Output scalars
    float* d_mean_spike;   cudaMalloc(&d_mean_spike, sizeof(float));
    int64_t* d_update_cnt; cudaMalloc(&d_update_cnt, sizeof(int64_t));
    cudaMemset(d_mean_spike, 0, sizeof(float));
    cudaMemset(d_update_cnt, 0, sizeof(int64_t));

    // Launch the fused byte‑step kernel (SM 8.9)
    dim3 block(256);
    dim3 grid((B * T + block.x - 1) / block.x);
    fusedByteStepKernel<<<grid, block>>>(
        d_batch_u8, B, T,
        d_alpha3, d_beta3,
        1.0f, 1.0f,          // prior_alpha, prior_beta
        0.5f,                // spike_threshold
        0.1f,                // beta_on_mispredict
        0.01f,               // baseline_salience
        0.05f,               // first_touch_boost
        0.3f,                // habituation_power
        1.96f,               // wilson_z
        d_mean_spike,
        d_update_cnt);

    cudaDeviceSynchronize();

    // Retrieve and print results
    float h_mean_spike; int64_t h_update_cnt;
    cudaMemcpy(&h_mean_spike, d_mean_spike, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_update_cnt, d_update_cnt, sizeof(int64_t), cudaMemcpyDeviceToHost);
    printf("Mean spike sum = %f, update count = %lld\n", h_mean_spike, (long long)h_update_cnt);

    // Cleanup
    cudaFree(d_batch_u8);
    cudaFree(d_alpha3);
    cudaFree(d_beta3);
    cudaFree(d_mean_spike);
    cudaFree(d_update_cnt);
    return 0;
}