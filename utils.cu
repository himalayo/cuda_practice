//
// Created by hima on 2/23/26.
//

#include "utils.cuh"

#include <cstdio>

void report(const char* name, bool passed, float max_err) {
    if (passed) {
        printf("  PASS  %s  (max_err = %.2e)\n", name, max_err);
        tests_passed++;
    } else {
        printf("  FAIL  %s  (max_err = %.2e, tolerance = %.2e)\n",
               name, max_err, TOLERANCE);
        tests_failed++;
    }
}

float max_abs_error(const float* a, const float* b, int n) {
    float max_err = 0.0f;
    for (int i = 0; i < n; i++) {
        float err = fabsf(a[i] - b[i]);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

void fill_random(float* arr, int n, float lo, float hi) {
    for (int i = 0; i < n; i++) {
        arr[i] = lo + (hi - lo) * ((float)rand() / RAND_MAX);
    }
}
