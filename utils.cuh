//
// Created by hima on 2/23/26.
//

#ifndef CUDA_PRACTICE_UTILS_CUH
#define CUDA_PRACTICE_UTILS_CUH

#include <cstdio>

#define TOLERANCE         1e-4f

#define CUDA_CHECK(call) do {                                               \
    cudaError_t err = (call);                                               \
    if (err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error at %s:%d — %s\n",                       \
                __FILE__, __LINE__, cudaGetErrorString(err));               \
        exit(EXIT_FAILURE);                                                 \
    }                                                                       \
} while(0)

void report(const char* name, bool passed, float max_err);
float max_abs_error(const float* a, const float* b, int n);
void fill_random(float* arr, int n, float lo, float hi);

inline int tests_passed = 0;
inline int tests_failed = 0;

#endif //CUDA_PRACTICE_UTILS_CUH