//
// Created by hima on 2/23/26.
//

#include "convolution.cuh"

#include "utils.cuh"

#define MAX_KERNEL 128
#define TILE_SIZE 128

#define BLOCK_SIZE        256
#define MAX_WINDOW_SIZE   64
#define MAX_KERNEL_SIZE   64

__constant__ float c_kernel[MAX_KERNEL_SIZE];
__global__ void gpu_convolution_kernel(float *output, float *input, int n, int kernel_size) {
   extern __shared__ float tile[];
   int tid = threadIdx.x + blockIdx.x * blockDim.x;
   int id = threadIdx.x;

   tile[id + kernel_size - 1] = (tid < n) ? input[tid] : 0.0f;

   if (threadIdx.x < kernel_size - 1) {
      int halo_idx = tid - (kernel_size - 1);
      tile[threadIdx.x] = (halo_idx >= 0) ? input[halo_idx] : 0.0f;
   }

   __syncthreads();

   if (tid >= n) return;
   float result = 0.0f;

   #pragma unroll
   for (int i = 0; i < kernel_size; i++) {
      result += tile[threadIdx.x + kernel_size - 1 - i] * c_kernel[i];
   }

   output[tid] = result;
}

void cpu_convolution(float* output, float* input, int n, float* kernel, int kernel_size) {
   for (int i = 0; i < n; i++) {
      float sum = 0.0f;
      for (int j = 0; j < kernel_size; j++) {
         int input_idx = i - j;
         sum += input_idx >= 0 ? input[i - j]*kernel[j] : 0.0f;
      }
      output[i] = sum;
   }
}

void run_convolution_test(const char* name, int n, int kernel_size) {
   float* h_input  = (float*)malloc(n * sizeof(float));
   float* h_kernel = (float*)malloc(kernel_size * sizeof(float));
   float* h_ref    = (float*)malloc(n * sizeof(float));
   float* h_output = (float*)malloc(n * sizeof(float));

   fill_random(h_input,  n,           -1.0f, 1.0f);
   fill_random(h_kernel, kernel_size, -1.0f, 1.0f);
   cpu_convolution(h_ref, h_input, n, h_kernel, kernel_size);

   CUDA_CHECK(cudaMemcpyToSymbol(c_kernel, h_kernel, kernel_size * sizeof(float)));

   float *d_input, *d_output;
   CUDA_CHECK(cudaMalloc(&d_input,  n * sizeof(float)));
   CUDA_CHECK(cudaMalloc(&d_output, n * sizeof(float)));
   CUDA_CHECK(cudaMemcpy(d_input, h_input, n * sizeof(float), cudaMemcpyHostToDevice));

   int blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
   int shared_bytes = (BLOCK_SIZE + kernel_size - 1) * sizeof(float);
   gpu_convolution_kernel<<<blocks, BLOCK_SIZE, shared_bytes>>>(
       d_output, d_input, n, kernel_size);
   CUDA_CHECK(cudaDeviceSynchronize());
   CUDA_CHECK(cudaMemcpy(h_output, d_output, n * sizeof(float), cudaMemcpyDeviceToHost));

   float err = max_abs_error(h_ref, h_output, n);
   report(name, err < TOLERANCE, err);

   CUDA_CHECK(cudaFree(d_input));
   CUDA_CHECK(cudaFree(d_output));
   free(h_input); free(h_kernel); free(h_ref); free(h_output);
}

void test_convolution() {
   // Basic correctness
   run_convolution_test("small input, kernel_size=1 (identity-ish)",   64,   1);
   run_convolution_test("small input, kernel_size=4",                  64,   4);
   run_convolution_test("small input, kernel_size=8",                  64,   8);

   // Boundary conditions
   run_convolution_test("kernel larger than warp",                    512,  40);
   run_convolution_test("kernel_size=1 single weight",               1024,   1);

   // Scale
   run_convolution_test("large input, kernel_size=4",              1 << 20,  4);
   run_convolution_test("large input, kernel_size=16",             1 << 20, 16);
   run_convolution_test("large input, kernel_size=32",             1 << 20, 32);

   // Multi-block boundary (tests halo correctness across blocks)
   run_convolution_test("n not multiple of block size, kernel=8",     999,   8);
   run_convolution_test("n not multiple of block size, kernel=16",    777,  16);

   // Edge: kernel size == 1 should behave like elementwise multiply
   run_convolution_test("kernel_size == 1 elementwise",              2048,   1);
}