#include <cstdio>
#include <cuda_runtime.h>

#include "convolution.cuh"
#include "moving_average.cuh"
#include "utils.cuh"

int main() {
    srand(42);

    printf("\n=== Moving Average Tests ===\n");
    test_moving_average();

    printf("\n=== Convolution Tests ===\n");
    test_convolution();

    printf("\n=== Summary ===\n");
    printf("  Passed: %d\n", tests_passed);
    printf("  Failed: %d\n", tests_failed);
    printf("  Total:  %d\n", tests_passed + tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
