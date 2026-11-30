
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

#include "common_constants.h"
#include "hittable.h"
#include "quartic.h"
#include "gpu_traversal.cuh"

struct QuarticTestCase {
    double a;
    double b;
    double c;
    double d;
    double e;
};

struct QuarticGPUResult {
    double roots[4];
    int count;
};

__global__ void gpu_quartic_solver_test_kernel(
    const QuarticTestCase* cases,
    QuarticGPUResult* results,
    int count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= count) {
        return;
    }

    const QuarticTestCase test = cases[index];

    GPUQuarticRoots roots{};

    gpu_solve_polynomial_degree_4(
        test.a,
        test.b,
        test.c,
        test.d,
        test.e,
        roots
    );

    results[index].count = roots.count;

    for (int i = 0; i < roots.count; i++) {
        results[index].roots[i] = roots.values[i];
    }
}

void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(
            stderr,
            "CUDA error during %s: %s\n",
            operation,
            cudaGetErrorString(error)
        );

        std::exit(EXIT_FAILURE);
    }
}

int main() {
    const QuarticTestCase cases[] = {
        // Linear degree reduction.
        {0.0, 0.0, 0.0, 2.0, -6.0},

        // Quadratic degree reduction: roots 2 and 3.
        {0.0, 0.0, 1.0, -5.0, 6.0},

        // Cubic degree reduction: roots 1, 2, and 3.
        {0.0, 1.0, -6.0, 11.0, -6.0},

        // Cubic with one real root.
        {0.0, 1.0, 0.0, 0.0, 1.0},

        // Four distinct real roots: 1, 2, 3, and 4.
        {1.0, -10.0, 35.0, -50.0, 24.0},

        // Two real roots, non-biquadratic.
        {1.0, 1.0, 0.0, -1.0, -1.0},

        // No real roots.
        {1.0, 0.0, 0.0, 1.0, 1.0},

        // Biquadratic with four real roots: -3, -1, 1, 3.
        {1.0, 0.0, -10.0, 0.0, 9.0},

        // Biquadratic with two real roots: -1 and 1.
        {1.0, 0.0, 0.0, 0.0, -1.0},

        // Repeated roots: -2, -2, 1, 1.
        {1.0, 2.0, -3.0, -4.0, 4.0},

        // Near-degenerate quartic: should reduce to a cubic.
        {1e-13, 1.0, -6.0, 11.0, -6.0}
    };

    constexpr int test_count =
        sizeof(cases) / sizeof(cases[0]);

    QuarticGPUResult gpu_results[test_count]{};

    QuarticTestCase* device_cases = nullptr;
    QuarticGPUResult* device_results = nullptr;

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_cases),
            sizeof(cases)
        ),
        "allocating test cases"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            sizeof(gpu_results)
        ),
        "allocating GPU results"
    );

    check_cuda(
        cudaMemcpy(
            device_cases,
            cases,
            sizeof(cases),
            cudaMemcpyHostToDevice
        ),
        "copying test cases"
    );

    constexpr int threads_per_block = 128;

    const int blocks =
        (test_count + threads_per_block - 1) /
        threads_per_block;

    gpu_quartic_solver_test_kernel<<<
        blocks,
        threads_per_block
    >>>(
        device_cases,
        device_results,
        test_count
    );

    check_cuda(
        cudaGetLastError(),
        "launching quartic solver kernel"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "executing quartic solver kernel"
    );

    check_cuda(
        cudaMemcpy(
            gpu_results,
            device_results,
            sizeof(gpu_results),
            cudaMemcpyDeviceToHost
        ),
        "copying GPU results"
    );

    int passed = 0;
    int failed = 0;

    for (int i = 0; i < test_count; i++) {
        std::vector<real> cpu_roots;

        solve_polynomial_degree_4(
            static_cast<real>(cases[i].a),
            static_cast<real>(cases[i].b),
            static_cast<real>(cases[i].c),
            static_cast<real>(cases[i].d),
            static_cast<real>(cases[i].e),
            cpu_roots
        );

        std::sort(cpu_roots.begin(), cpu_roots.end());

        QuarticGPUResult& gpu = gpu_results[i];

        std::sort(
            gpu.roots,
            gpu.roots + gpu.count
        );

        bool test_passed =
            static_cast<int>(cpu_roots.size()) == gpu.count;

        if (test_passed) {
            for (int j = 0; j < gpu.count; j++) {
                const double cpu_root =
                    static_cast<double>(cpu_roots[j]);

                const double gpu_root = gpu.roots[j];

                const double error =
                    std::fabs(cpu_root - gpu_root);

                const double tolerance =
                    1e-8 * fmax(1.0, std::fabs(cpu_root));

                if (error > tolerance) {
                    test_passed = false;
                    break;
                }
            }
        }

        std::printf(
            "Test %2d: %s | CPU roots: %zu | GPU roots: %d\n",
            i + 1,
            test_passed ? "PASS" : "FAIL",
            cpu_roots.size(),
            gpu.count
        );

        if (!test_passed) {
            std::printf("  CPU:");

            for (real root : cpu_roots) {
                std::printf(" %.15g", static_cast<double>(root));
            }

            std::printf("\n  GPU:");

            for (int j = 0; j < gpu.count; j++) {
                std::printf(" %.15g", gpu.roots[j]);
            }

            std::printf("\n");
            failed++;
        }
        else {
            passed++;
        }
    }

    std::printf("\nQuartic solver results: %d/%d passed\n",
        passed, test_count);

    std::printf("Failed: %d\n", failed);

    cudaFree(device_cases);
    cudaFree(device_results);

    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}