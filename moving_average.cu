//
// Created by hima on 2/23/26.
//

#include "moving_average.cuh"
#include "utils.cuh"

#include <cstdint>

#define BLOCK_SIZE 128
#define MAX_WINDOW_SIZE 32


__global__ void gpu_moving_average_kernel(float* output, const float* input, int n, int window_size) {
   extern __shared__ float tile[];

   float sum = 0;
   int tid = blockIdx.x * blockDim.x + threadIdx.x;
   tile[threadIdx.x+window_size - 1] = (tid > n) ? input[tid] : 0.0f;

   if (threadIdx.x < window_size - 1) {
      int halo_idx = tid - (window_size - 1);
      tile[threadIdx.x] = (halo_idx >= 0) ? input[halo_idx] : 0.0f;
   }

   __syncthreads();
   if (tid >= n) return;

   int x = window_size;
   if (tid < window_size) {
      x = tid + 1;
   }

   #pragma unroll
   for (int i = 0; i < x; i++) {
      sum += tile[threadIdx.x  + window_size- i - 1];
   }

   output[tid] = sum / x;
}

__global__ void gpu_naive_moving_average_kernel(float* output, const float* input, int n, int window_size) {
   float sum = 0;
   int tid = blockIdx.x * blockDim.x + threadIdx.x;
   if (tid >= n) return;

   int x = window_size;
   if (tid < window_size) {
      x = tid + 1;
   }

   for (int i = 0; i < x; i++) {
      sum += input[tid - i];
   }

   output[tid] = sum / x;
}

void cpu_moving_average(float* output, const float* input, int n, int window_size) {
   for (int i = 0; i < n; i++) {
      float sum = 0;

      int x = window_size;
      if (i < window_size) {
         x = i + 1;
      }

      for (int j = 0; j < x; j++) {
         sum += input[i - j];
      }
      output[i] = sum / x;
   }
}

void run_moving_average_test(const char* name, int n, int window_size) {
   float* h_input  = (float*)malloc(n * sizeof(float));
   float* h_ref    = (float*)malloc(n * sizeof(float));
   float* h_output = (float*)malloc(n * sizeof(float));

   fill_random(h_input, n, -1.0f, 1.0f);
   cpu_moving_average(h_ref, h_input, n, window_size);

   float *d_input, *d_output;
   CUDA_CHECK(cudaMalloc(&d_input,  n * sizeof(float)));
   CUDA_CHECK(cudaMalloc(&d_output, n * sizeof(float)));
   CUDA_CHECK(cudaMemcpy(d_input, h_input, n * sizeof(float), cudaMemcpyHostToDevice));

   int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
   int shared_bytes = (BLOCK_SIZE + window_size - 1) * sizeof(float);
   gpu_moving_average_kernel<<<blocks, BLOCK_SIZE, shared_bytes>>>(
       d_output, d_input, n, window_size);
   CUDA_CHECK(cudaDeviceSynchronize());
   CUDA_CHECK(cudaMemcpy(h_output, d_output, n * sizeof(float), cudaMemcpyDeviceToHost));

   float err = max_abs_error(h_ref, h_output, n);
   report(name, err < TOLERANCE, err);

   CUDA_CHECK(cudaFree(d_input));
   CUDA_CHECK(cudaFree(d_output));
   free(h_input); free(h_ref); free(h_output);
}

void test_moving_average() {

   // Basic correctness
   run_moving_average_test("small input, window=1 (passthrough)",     64,      1);
   run_moving_average_test("small input, window=4",                   64,      4);
   run_moving_average_test("small input, window=8",                   64,      8);

   // Boundary conditions
   run_moving_average_test("window larger than block size",           512,    32);
   run_moving_average_test("window == 1 (no averaging)",             1024,    1);
   run_moving_average_test("window == n (full average)",               64,   64);

   // Scale
   run_moving_average_test("large input, window=16",               1 << 20,  16);
   run_moving_average_test("large input, window=32",               1 << 20,  32);

   // Multi-block boundary (tests halo correctness)
   run_moving_average_test("n not multiple of block size, window=8",  999,    8);
   run_moving_average_test("n not multiple of block size, window=16", 777,   16);
}