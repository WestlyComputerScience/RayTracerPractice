#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "common_constants.h"
#include "hittable.h"
#include "quartic.h"
#include "gpu_traversal.cuh"

struct TorusGPUResult {
    int hit;

    float t;

    float px;
    float py;
    float pz;

    float nx;
    float ny;
    float nz;
};

struct TorusTestCase {
    Point3 origin;
    Vec3 direction;

    real t_min;
    real t_max;

    const char* name;
};

__global__ void torus_intersection_test_kernel(
    GPUPrimitive primitive,
    const GPURay* rays,
    const float* t_min,
    const float* t_max,
    TorusGPUResult* results,
    int count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= count) {
        return;
    }

    TorusGPUResult result{};

    float hit_t;
    float hit_x;
    float hit_y;
    float hit_z;

    float normal_x;
    float normal_y;
    float normal_z;

    const bool hit = gpu_torus_hit(
        primitive,
        rays[index],
        t_min[index],
        t_max[index],
        hit_t,
        hit_x,
        hit_y,
        hit_z,
        normal_x,
        normal_y,
        normal_z
    );

    result.hit = hit ? 1 : 0;

    if (hit) {
        result.t = hit_t;

        result.px = hit_x;
        result.py = hit_y;
        result.pz = hit_z;

        result.nx = normal_x;
        result.ny = normal_y;
        result.nz = normal_z;
    }

    results[index] = result;
}

void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::cerr
            << "CUDA error during "
            << operation
            << ": "
            << cudaGetErrorString(error)
            << '\n';

        std::exit(EXIT_FAILURE);
    }
}

int main() {
    constexpr real major_radius = 2.0;
    constexpr real minor_radius = 0.5;

    const Point3 center(0.0, 0.0, 0.0);

    // A null material is sufficient for intersection testing.
    Torus torus(
        center,
        major_radius,
        minor_radius,
        nullptr
    );

    std::vector<TorusTestCase> tests = {
        {
            Point3(0.0, 0.0, -5.0),
            Vec3(0.0, 0.0, 1.0),
            0.0001,
            infinity,
            "Four intersections, nearest root"
        },
        {
            Point3(0.0, -5.0, 0.0),
            Vec3(0.0, 1.0, 0.0),
            0.0001,
            infinity,
            "Ray through torus hole"
        },
        {
            Point3(2.0, 0.0, -5.0),
            Vec3(0.0, 0.0, 1.0),
            0.0001,
            infinity,
            "Two intersections"
        },
        {
            Point3(0.0, 0.0, -5.0),
            Vec3(0.0, 0.0, 1.0),
            3.0,
            100.0,
            "Interval excludes nearest intersection"
        },
        {
            Point3(5.0, 5.0, -5.0),
            Vec3(0.0, 0.0, 1.0),
            0.0001,
            infinity,
            "Ray misses torus"
        }
    };

    const int count = static_cast<int>(tests.size());

    std::vector<GPURay> gpu_rays(count);
    std::vector<float> gpu_t_min(count);
    std::vector<float> gpu_t_max(count);

    std::vector<HitRecord> cpu_results(count);
    std::vector<bool> cpu_hits(count);

    for (int i = 0; i < count; i++) {
        const auto& test = tests[i];

        gpu_rays[i].origin_x =
            static_cast<float>(test.origin.x());

        gpu_rays[i].origin_y =
            static_cast<float>(test.origin.y());

        gpu_rays[i].origin_z =
            static_cast<float>(test.origin.z());

        gpu_rays[i].direction_x =
            static_cast<float>(test.direction.x());

        gpu_rays[i].direction_y =
            static_cast<float>(test.direction.y());

        gpu_rays[i].direction_z =
            static_cast<float>(test.direction.z());

        gpu_t_min[i] = static_cast<float>(test.t_min);
        gpu_t_max[i] = static_cast<float>(test.t_max);

        cpu_hits[i] = torus.hit(
            Ray(test.origin, test.direction),
            Interval(test.t_min, test.t_max),
            cpu_results[i]
        );
    }

    GPUPrimitive gpu_primitive{};

    gpu_primitive.parameters[0] =
        static_cast<float>(center.x());

    gpu_primitive.parameters[1] =
        static_cast<float>(center.y());

    gpu_primitive.parameters[2] =
        static_cast<float>(center.z());

    gpu_primitive.parameters[3] =
        static_cast<float>(major_radius);

    gpu_primitive.parameters[4] =
        static_cast<float>(minor_radius);

    GPURay* device_rays = nullptr;
    float* device_t_min = nullptr;
    float* device_t_max = nullptr;
    TorusGPUResult* device_results = nullptr;

    check_cuda(
        cudaMalloc(&device_rays, count * sizeof(GPURay)),
        "allocating rays"
    );

    check_cuda(
        cudaMalloc(&device_t_min, count * sizeof(float)),
        "allocating minimum intervals"
    );

    check_cuda(
        cudaMalloc(&device_t_max, count * sizeof(float)),
        "allocating maximum intervals"
    );

    check_cuda(
        cudaMalloc(&device_results, count * sizeof(TorusGPUResult)),
        "allocating results"
    );

    check_cuda(
        cudaMemcpy(
            device_rays,
            gpu_rays.data(),
            count * sizeof(GPURay),
            cudaMemcpyHostToDevice
        ),
        "copying rays"
    );

    check_cuda(
        cudaMemcpy(
            device_t_min,
            gpu_t_min.data(),
            count * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        "copying minimum intervals"
    );

    check_cuda(
        cudaMemcpy(
            device_t_max,
            gpu_t_max.data(),
            count * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        "copying maximum intervals"
    );

    torus_intersection_test_kernel<<<1, 32>>>(
        gpu_primitive,
        device_rays,
        device_t_min,
        device_t_max,
        device_results,
        count
    );

    check_cuda(cudaGetLastError(), "launching test kernel");
    check_cuda(cudaDeviceSynchronize(), "running test kernel");

    std::vector<TorusGPUResult> gpu_results(count);

    check_cuda(
        cudaMemcpy(
            gpu_results.data(),
            device_results,
            count * sizeof(TorusGPUResult),
            cudaMemcpyDeviceToHost
        ),
        "copying results back"
    );

    cudaFree(device_rays);
    cudaFree(device_t_min);
    cudaFree(device_t_max);
    cudaFree(device_results);

    constexpr double tolerance = 1e-4;

    int passed = 0;

    for (int i = 0; i < count; i++) {
        const auto& cpu = cpu_results[i];
        const auto& gpu = gpu_results[i];

        bool test_passed = true;

        if (cpu_hits[i] != (gpu.hit != 0)) {
            test_passed = false;
        }

        if (cpu_hits[i] && gpu.hit) {
            const double t_error =
                std::abs(static_cast<double>(cpu.t) - gpu.t);

            const double px_error =
                std::abs(static_cast<double>(cpu.p.x()) - gpu.px);

            const double py_error =
                std::abs(static_cast<double>(cpu.p.y()) - gpu.py);

            const double pz_error =
                std::abs(static_cast<double>(cpu.p.z()) - gpu.pz);

            const double nx_error =
                std::abs(static_cast<double>(cpu.normal.x()) - gpu.nx);

            const double ny_error =
                std::abs(static_cast<double>(cpu.normal.y()) - gpu.ny);

            const double nz_error =
                std::abs(static_cast<double>(cpu.normal.z()) - gpu.nz);

            if (
                t_error > tolerance ||
                px_error > tolerance ||
                py_error > tolerance ||
                pz_error > tolerance ||
                nx_error > tolerance ||
                ny_error > tolerance ||
                nz_error > tolerance
            ) {
                test_passed = false;
            }
        }

        std::cout
            << "Test " << (i + 1)
            << ": " << (test_passed ? "PASS" : "FAIL")
            << " | " << tests[i].name
            << " | CPU hit: " << cpu_hits[i]
            << " | GPU hit: " << gpu.hit;

        if (cpu_hits[i] && gpu.hit) {
            std::cout
                << " | CPU t: " << cpu.t
                << " | GPU t: " << gpu.t
                << " | CPU normal: "
                << cpu.normal.x() << ", "
                << cpu.normal.y() << ", "
                << cpu.normal.z()
                << " | GPU normal: "
                << gpu.nx << ", "
                << gpu.ny << ", "
                << gpu.nz;
        }

        std::cout << '\n';

        if (test_passed) {
            passed++;
        }
    }

    std::cout
        << "\nTorus intersection results: "
        << passed << "/" << count << " passed\n";

    std::cout
        << "Failed: " << (count - passed) << '\n';

    return passed == count ? EXIT_SUCCESS : EXIT_FAILURE;
}