#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common_constants.h"
#include "vec3.h"
#include "interval.h"
#include "ray.h"
#include "aabb.h"
#include "material.h"
#include "quad.h"
#include "sphere.h"
#include "quadrics.h"
#include "hittable_list.h"
#include "camera.h"

#include "gpu_scene_builder.h"
#include "gpu_scene.cuh"
#include "gpu_camera_builder.h"
#include "gpu_render.cuh"
#include "gpu_traversal.cuh"
#include "gpu_intersection.cuh"
#include "gpu_pdf.cuh"

void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " +
            cudaGetErrorString(error)
        );
    }
}

struct GPUSceneGraphTestResult {
    GPUTraversalResult hit;
    int light_sampled;
    float light_pdf;
};

struct GPUTextureTestResult {
    GPUVec3 checker;
    GPUVec3 image;
    GPUVec3 noise;
    GPUVec3 emission;
    GPUVec3 lambertian_checker;
    GPUVec3 lambertian_image;
    GPUVec3 lambertian_noise;
    GPUVec3 isotropic;
    GPUVec3 ggx;
    int lambertian_scatter_failures;
};

struct GPUSphereLightTestResult {
    int generation_failures;
    int sphere_samples;
    int quad_samples;
    float sphere_direction_pdf;
    float quad_direction_pdf;
    float miss_pdf;
};

__global__ void gpu_sphere_light_test_kernel(
    const GPUPrimitive* primitives,
    const int* light_indices,
    int light_count,
    GPUSphereLightTestResult* result
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    result->generation_failures = 0;
    result->sphere_samples = 0;
    result->quad_samples = 0;

    const GPUHittablePdf origin{0.0f, 0.0f, -3.0f};
    unsigned int seed = 391u;

    for (int i = 0; i < 2048; ++i) {
        float direction_x;
        float direction_y;
        float direction_z;

        if (!gpu_hittable_pdf_generate(
            primitives,
            light_indices,
            light_count,
            origin,
            seed,
            direction_x,
            direction_y,
            direction_z
        )) {
            result->generation_failures++;
            continue;
        }

        if (direction_x > 0.5f) {
            result->quad_samples++;
        } else {
            result->sphere_samples++;
        }
    }

    result->sphere_direction_pdf = gpu_hittable_pdf_value(
        primitives,
        light_indices,
        light_count,
        origin,
        0.0f,
        0.0f,
        1.0f
    );
    result->quad_direction_pdf = gpu_hittable_pdf_value(
        primitives,
        light_indices,
        light_count,
        origin,
        8.0f,
        0.0f,
        3.0f
    );
    result->miss_pdf = gpu_hittable_pdf_value(
        primitives,
        light_indices,
        light_count,
        origin,
        1.0f,
        0.0f,
        0.0f
    );
}

__global__ void gpu_texture_test_kernel(
    GPUTextureContext texture_context,
    const GPUMaterial* materials,
    GPUTextureTestResult* result,
    float u,
    float v,
    float x,
    float y,
    float z
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    result->checker = gpu_texture_value(
        texture_context,
        materials[0].albedo_texture_index,
        u,
        v,
        x,
        y,
        z
    );
    result->image = gpu_texture_value(
        texture_context,
        materials[1].emission_texture_index,
        u,
        v,
        x,
        y,
        z
    );
    result->noise = gpu_texture_value(
        texture_context,
        materials[2].albedo_texture_index,
        u,
        v,
        x,
        y,
        z
    );

    GPUTraversalResult hit{};
    hit.hit = 1;
    hit.u = u;
    hit.v = v;
    hit.position_x = x;
    hit.position_y = y;
    hit.position_z = z;
    hit.normal_z = -1.0f;

    result->emission = gpu_material_emitted(
        materials[1],
        true,
        hit,
        texture_context
    );

    GPURay incoming_ray{
        x, y, z,
        0.0f, 0.0f, 1.0f
    };
    unsigned int seed = 123u;
    GPUScatterRecord scatter{};

    result->lambertian_scatter_failures = 0;
    if (!gpu_material_scatter(
        materials[0],
        incoming_ray,
        hit,
        seed,
        scatter,
        texture_context
    )) {
        result->lambertian_scatter_failures++;
    }
    result->lambertian_checker = scatter.attenuation;

    if (!gpu_material_scatter(
        materials[4],
        incoming_ray,
        hit,
        seed,
        scatter,
        texture_context
    )) {
        result->lambertian_scatter_failures++;
    }
    result->lambertian_image = scatter.attenuation;

    if (!gpu_material_scatter(
        materials[5],
        incoming_ray,
        hit,
        seed,
        scatter,
        texture_context
    )) {
        result->lambertian_scatter_failures++;
    }
    result->lambertian_noise = scatter.attenuation;

    gpu_material_scatter(
        materials[2],
        incoming_ray,
        hit,
        seed,
        scatter,
        texture_context
    );
    result->isotropic = scatter.attenuation;

    gpu_material_scatter(
        materials[3],
        incoming_ray,
        hit,
        seed,
        scatter,
        texture_context
    );
    result->ggx = scatter.attenuation;
}

__global__ void gpu_scene_graph_test_kernel(
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    int node_count,
    int primitive_count,
    const int* light_indices,
    int light_count,
    GPUSceneGraphTestResult* result
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    result->hit = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        GPURay{11.0f, 2.2f, 2.8f, -1.0f, 0.0f, 0.0f},
        0.001f,
        100.0f
    );

    const GPUHittablePdf origin{0.0f, 0.5f, -100.5f};
    unsigned int seed = 321u;
    float direction_x;
    float direction_y;
    float direction_z;

    result->light_sampled = gpu_hittable_pdf_generate(
        primitives,
        light_indices,
        light_count,
        origin,
        seed,
        direction_x,
        direction_y,
        direction_z
    ) ? 1 : 0;

    result->light_pdf = gpu_hittable_pdf_value(
        primitives,
        light_indices,
        light_count,
        origin,
        direction_x,
        direction_y,
        direction_z
    );
}

void run_gpu_scene_graph_conversion_tests() {
    const auto material = make_shared<Lambertian>(
        Color(0.5, 0.5, 0.5)
    );
    const auto light = make_shared<DiffuseLight>(
        Color(4.0, 4.0, 4.0)
    );

    auto transformed_triangle = make_shared<Triangle>(
        Point3(0, 0, 0),
        Point3(1, 0, 0),
        Point3(0, 1, 0),
        material
    );

    HittableList singleton;
    singleton.add(transformed_triangle);

    shared_ptr<Hittable> nested_scene =
        make_shared<Translate>(
            make_shared<RotateY>(
                make_shared<BvhNode>(singleton),
                90.0
            ),
            Vec3(10, 2, 3)
        );

    HittableList mesh_objects;
    mesh_objects.add(make_shared<Triangle>(
        Point3(0, 0, 0),
        Point3(1, 0, 0),
        Point3(0, 1, 0),
        material
    ));
    mesh_objects.add(make_shared<Triangle>(
        Point3(2, 0, 0),
        Point3(3, 0, 0),
        Point3(2, 1, 0),
        material
    ));
    mesh_objects.add(make_shared<Quad>(
        Point3(0, 0, 2),
        Vec3(1, 0, 0),
        Vec3(0, 1, 0),
        light
    ));

    HittableList world;
    world.add(make_shared<HittableList>(nested_scene));
    world.add(make_shared<HittableList>(
        make_shared<RotateY>(
            make_shared<Translate>(
                make_shared<BvhNode>(mesh_objects),
                Vec3(100, 0, 0)
            ),
            90.0
        )
    ));

    const GPUScene scene = build_gpu_scene_from_list(world);
    if (scene.primitives.size() != 4) {
        throw std::runtime_error(
            "Nested lists and BVHs should flatten to four primitives."
        );
    }

    if (scene.light_indices.size() != 1) {
        throw std::runtime_error(
            "Flattening a transformed BVH should retain its light."
        );
    }

    const GPUPrimitive& converted_light =
        scene.primitives[scene.light_indices[0]];
    if (
        !converted_light.has_transform ||
        fabsf(converted_light.transform_sin_theta - 1.0f) > 1e-4f ||
        fabsf(converted_light.transform_offset_z + 100.0f) > 1e-4f
    ) {
        throw std::runtime_error(
            "The BVH light's nested Translate/RotateY transform is incorrect."
        );
    }

    const GPUPrimitive* converted_triangle = nullptr;
    for (const GPUPrimitive& primitive : scene.primitives) {
        if (
            primitive.type == GPUPrimitiveType::Triangle &&
            primitive.has_transform &&
            fabsf(primitive.transform_offset_x - 10.0f) < 1e-4f
        ) {
            converted_triangle = &primitive;
            break;
        }
    }

    if (converted_triangle == nullptr) {
        throw std::runtime_error(
            "The transformed triangle was not preserved in the GPU scene."
        );
    }

    float transformed_vertex_x = converted_triangle->parameters[3];
    float transformed_vertex_y = converted_triangle->parameters[4];
    float transformed_vertex_z = converted_triangle->parameters[5];
    gpu_primitive_point_to_world(
        *converted_triangle,
        transformed_vertex_x,
        transformed_vertex_y,
        transformed_vertex_z
    );

    if (
        fabsf(transformed_vertex_x - 10.0f) > 1e-4f ||
        fabsf(transformed_vertex_y - 2.0f) > 1e-4f ||
        fabsf(transformed_vertex_z - 2.0f) > 1e-4f
    ) {
        throw std::runtime_error(
            "Composed RotateY and Translate transforms are incorrect."
        );
    }

    HitRecord cpu_hit;
    if (!world.hit(
        Ray(
            Point3(11.0, 2.2, 2.8),
            Vec3(-1.0, 0.0, 0.0)
        ),
        Interval(0.001, 100.0),
        cpu_hit
    )) {
        throw std::runtime_error(
            "CPU reference ray missed the transformed triangle."
        );
    }

    if (
        std::fabs(cpu_hit.t - 1.0) > 1e-5 ||
        std::fabs(cpu_hit.p.x() - 10.0) > 1e-5 ||
        std::fabs(cpu_hit.p.y() - 2.2) > 1e-5 ||
        std::fabs(cpu_hit.p.z() - 2.8) > 1e-5 ||
        std::fabs(cpu_hit.u - 0.2) > 1e-5 ||
        std::fabs(cpu_hit.v - 0.2) > 1e-5
    ) {
        throw std::runtime_error(
            "CPU reference transform chain produced an unexpected hit."
        );
    }

    GPUDeviceScene device_scene = upload_gpu_scene(scene);
    GPUSceneGraphTestResult* device_result = nullptr;

    try {
        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&device_result),
                sizeof(GPUSceneGraphTestResult)
            ),
            "Allocating GPU scene graph test result"
        );

        gpu_scene_graph_test_kernel<<<1, 1>>>(
            device_scene.bvh_nodes,
            device_scene.primitives,
            static_cast<int>(device_scene.bvh_node_count),
            static_cast<int>(device_scene.primitive_count),
            device_scene.light_indices,
            static_cast<int>(device_scene.light_count),
            device_result
        );

        check_cuda(
            cudaGetLastError(),
            "Launching GPU scene graph test kernel"
        );
        check_cuda(
            cudaDeviceSynchronize(),
            "Running GPU scene graph test kernel"
        );

        GPUSceneGraphTestResult result{};
        check_cuda(
            cudaMemcpy(
                &result,
                device_result,
                sizeof(result),
                cudaMemcpyDeviceToHost
            ),
            "Copying GPU scene graph test result"
        );

        if (
            !result.hit.hit ||
            fabsf(result.hit.t - 1.0f) > 1e-4f ||
            fabsf(result.hit.position_x - 10.0f) > 1e-4f ||
            fabsf(result.hit.position_y - 2.2f) > 1e-4f ||
            fabsf(result.hit.position_z - 2.8f) > 1e-4f ||
            fabsf(result.hit.u - static_cast<float>(cpu_hit.u)) > 1e-4f ||
            fabsf(result.hit.v - static_cast<float>(cpu_hit.v)) > 1e-4f ||
            result.hit.normal_x < 0.99f
        ) {
            throw std::runtime_error(
                "GPU traversal did not hit the transformed triangle correctly."
            );
        }

        if (!result.light_sampled || result.light_pdf <= 0.0f) {
            throw std::runtime_error(
                "Transformed quad light sampling failed after BVH flattening."
            );
        }

        check_cuda(
            cudaFree(device_result),
            "Freeing GPU scene graph test result"
        );
        device_result = nullptr;
        free_gpu_scene(device_scene);
    } catch (...) {
        if (device_result != nullptr) {
            cudaFree(device_result);
        }
        free_gpu_scene(device_scene);
        throw;
    }

    std::cout
        << "[PASS] Nested lists/BVHs, transformed triangle, and quad light\n";
}

void run_gpu_texture_tests() {
    const auto nested_checker = make_shared<CheckerTexture>(
        0.5,
        make_shared<SolidColor>(Color(0.9, 0.1, 0.2)),
        make_shared<SolidColor>(Color(0.1, 0.8, 0.3))
    );
    const auto checker = make_shared<CheckerTexture>(
        2.0,
        nested_checker,
        make_shared<SolidColor>(Color(0.2, 0.3, 0.9))
    );
    const auto image =
        make_shared<ImageTexture>("earthmap.jpg");
    const auto noise = make_shared<NoiseTexture>(4.0);

    if (
        image->get_image().width() <= 0 ||
        image->get_image().height() <= 0
    ) {
        throw std::runtime_error(
            "Could not load earthmap.jpg for GPU image-texture testing."
        );
    }

    GPUScene scene;
    add_material_to_gpu_scene(
        scene,
        make_shared<Lambertian>(checker)
    );
    add_material_to_gpu_scene(
        scene,
        make_shared<DiffuseLight>(image)
    );
    add_material_to_gpu_scene(
        scene,
        make_shared<Isotropic>(noise)
    );
    add_material_to_gpu_scene(
        scene,
        make_shared<GGXMaterial>(checker, 0.35, 0.6)
    );
    add_material_to_gpu_scene(
        scene,
        make_shared<Lambertian>(image)
    );
    add_material_to_gpu_scene(
        scene,
        make_shared<Lambertian>(noise)
    );

    if (
        scene.materials.size() != 6 ||
        scene.materials[0].albedo_texture_index < 0 ||
        scene.materials[1].emission_texture_index < 0 ||
        scene.materials[2].albedo_texture_index < 0 ||
        scene.materials[3].albedo_texture_index < 0 ||
        scene.materials[4].albedo_texture_index < 0 ||
        scene.materials[5].albedo_texture_index < 0
    ) {
        throw std::runtime_error(
            "GPU material conversion did not retain texture references."
        );
    }

    constexpr float u = 0.27f;
    constexpr float v = 0.63f;
    constexpr float x = 0.18f;
    constexpr float y = 0.6f;
    constexpr float z = 0.31f;

    const Color expected_checker =
        checker->value(u, v, Point3(x, y, z));
    const Color expected_image =
        image->value(u, v, Point3(x, y, z));
    const Color expected_noise =
        noise->value(u, v, Point3(x, y, z));

    GPUDeviceScene device_scene = upload_gpu_scene(scene);
    GPUTextureTestResult* device_result = nullptr;

    try {
        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&device_result),
                sizeof(GPUTextureTestResult)
            ),
            "Allocating GPU texture test result"
        );

        const GPUTextureContext texture_context{
            device_scene.textures,
            static_cast<int>(device_scene.texture_count),
            device_scene.texture_pixels,
            static_cast<int>(device_scene.texture_pixel_count),
            device_scene.perlin_data,
            static_cast<int>(device_scene.perlin_count)
        };

        gpu_texture_test_kernel<<<1, 1>>>(
            texture_context,
            device_scene.materials,
            device_result,
            u,
            v,
            x,
            y,
            z
        );

        check_cuda(
            cudaGetLastError(),
            "Launching GPU texture test kernel"
        );
        check_cuda(
            cudaDeviceSynchronize(),
            "Running GPU texture test kernel"
        );

        GPUTextureTestResult result{};
        check_cuda(
            cudaMemcpy(
                &result,
                device_result,
                sizeof(result),
                cudaMemcpyDeviceToHost
            ),
            "Copying GPU texture test result"
        );

        const auto color_matches = [](const GPUVec3& actual, const Color& expected) {
            constexpr double tolerance = 2e-5;
            return
                std::fabs(actual.x - expected.r()) <= tolerance &&
                std::fabs(actual.y - expected.g()) <= tolerance &&
                std::fabs(actual.z - expected.b()) <= tolerance;
        };

        const Color expected_ggx =
            Color(0.04, 0.04, 0.04) * 0.4 +
            expected_checker * 0.6;

        if (
            !color_matches(result.checker, expected_checker) ||
            !color_matches(result.image, expected_image) ||
            !color_matches(result.noise, expected_noise) ||
            !color_matches(result.emission, expected_image) ||
            result.lambertian_scatter_failures != 0 ||
            !color_matches(result.lambertian_checker, expected_checker) ||
            !color_matches(result.lambertian_image, expected_image) ||
            !color_matches(result.lambertian_noise, expected_noise) ||
            !color_matches(result.isotropic, expected_noise) ||
            !color_matches(result.ggx, expected_ggx)
        ) {
            throw std::runtime_error(
                "GPU texture evaluation differs from the CPU texture values."
            );
        }

        check_cuda(
            cudaFree(device_result),
            "Freeing GPU texture test result"
        );
        device_result = nullptr;
        free_gpu_scene(device_scene);
    } catch (...) {
        if (device_result != nullptr) {
            cudaFree(device_result);
        }
        free_gpu_scene(device_scene);
        throw;
    }

    std::cout
        << "[PASS] Checker, image, and noise textures for Lambertian "
        << "surfaces, emission, volumes, and GGX\n";
}

void run_gpu_sphere_light_tests() {
    const Point3 origin(0, 0, -3);
    const auto sphere_light = make_shared<Sphere>(
        Point3(0, 0, 0),
        1.0,
        make_shared<DiffuseLight>(Color(4, 4, 4))
    );
    const auto quad_light = make_shared<Quad>(
        Point3(8, -2, -2),
        Vec3(0, 4, 0),
        Vec3(0, 0, 4),
        make_shared<DiffuseLight>(Color(5, 5, 5))
    );

    HittableList world;
    world.add(sphere_light);
    world.add(quad_light);

    const GPUScene scene = build_gpu_scene_from_list(world);
    if (scene.light_indices.size() != 2) {
        throw std::runtime_error(
            "GPU light conversion did not retain the sphere and quad lights."
        );
    }

    HittableList cpu_lights;
    cpu_lights.add(sphere_light);
    cpu_lights.add(quad_light);

    const Vec3 sphere_direction(0, 0, 1);
    const Vec3 quad_direction(8, 0, 3);
    const real expected_sphere_pdf =
        cpu_lights.pdf_value(origin, sphere_direction);
    const real expected_quad_pdf =
        cpu_lights.pdf_value(origin, quad_direction);

    HittableList unsupported_world;
    unsupported_world.add(make_shared<Triangle>(
        Point3(0, 0, 0),
        Point3(1, 0, 0),
        Point3(0, 1, 0),
        make_shared<DiffuseLight>(Color(3, 3, 3))
    ));

    bool unsupported_light_rejected = false;
    try {
        build_gpu_scene_from_list(unsupported_world);
    } catch (const std::runtime_error& error) {
        unsupported_light_rejected =
            std::string(error.what()).find(
                "quad and sphere emitters"
            ) != std::string::npos;
    }

    if (!unsupported_light_rejected) {
        throw std::runtime_error(
            "GPU scene conversion did not explicitly reject an unsupported light."
        );
    }

    GPUDeviceScene device_scene = upload_gpu_scene(scene);
    GPUSphereLightTestResult* device_result = nullptr;

    try {
        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&device_result),
                sizeof(GPUSphereLightTestResult)
            ),
            "Allocating GPU sphere-light test result"
        );

        gpu_sphere_light_test_kernel<<<1, 1>>>(
            device_scene.primitives,
            device_scene.light_indices,
            static_cast<int>(device_scene.light_count),
            device_result
        );

        check_cuda(
            cudaGetLastError(),
            "Launching GPU sphere-light test kernel"
        );
        check_cuda(
            cudaDeviceSynchronize(),
            "Running GPU sphere-light test kernel"
        );

        GPUSphereLightTestResult result{};
        check_cuda(
            cudaMemcpy(
                &result,
                device_result,
                sizeof(result),
                cudaMemcpyDeviceToHost
            ),
            "Copying GPU sphere-light test result"
        );

        const auto matches = [](float actual, real expected) {
            return std::fabs(actual - expected) <=
                1e-4 * std::fmax(1.0, std::fabs(expected));
        };

        if (
            result.generation_failures != 0 ||
            result.sphere_samples == 0 ||
            result.quad_samples == 0 ||
            !matches(
                result.sphere_direction_pdf,
                expected_sphere_pdf
            ) ||
            !matches(
                result.quad_direction_pdf,
                expected_quad_pdf
            ) ||
            result.miss_pdf != 0.0f
        ) {
            throw std::runtime_error(
                "GPU sphere/quad light PDFs or generation differ from CPU."
            );
        }

        check_cuda(
            cudaFree(device_result),
            "Freeing GPU sphere-light test result"
        );
        device_result = nullptr;
        free_gpu_scene(device_scene);
    } catch (...) {
        if (device_result != nullptr) {
            cudaFree(device_result);
        }
        free_gpu_scene(device_scene);
        throw;
    }

    std::cout
        << "[PASS] Sphere and quad light PDFs/generation; "
        << "unsupported emissive primitives rejected\n";
}

struct GPUHitComparison {
    int bvh_hit;
    int linear_hit;

    int bvh_primitive_index;
    int linear_primitive_index;

    float bvh_t;
    float linear_t;
};


struct GPUSphereTestInput {
    GPURay ray;
    float t_min;
    float t_max;
    int primitive_count;
};

struct GPUSphereTestResult {
    int hit;
    int primitive_index;

    float t;

    float position_x;
    float position_y;
    float position_z;

    float normal_x;
    float normal_y;
    float normal_z;
};

struct GPUTriangleTestInput {
    GPURay ray;
    float t_min;
    float t_max;
    int primitive_count;
};

struct GPUTriangleTestResult {
    int hit;
    int primitive_index;

    float t;

    float position_x;
    float position_y;
    float position_z;

    float normal_x;
    float normal_y;
    float normal_z;
};

struct GPUConeTestInput {
    GPURay ray;
    float t_min;
    float t_max;
    int primitive_count;
};

struct GPUConeTestResult {
    int hit;
    int primitive_index;

    float t;

    float position_x;
    float position_y;
    float position_z;

    float normal_x;
    float normal_y;
    float normal_z;
};

struct GPUQuadricTestInput {
    GPURay ray;
    float t_min;
    float t_max;
};

struct GPUQuadricTestResult {
    GPUTraversalResult direct;
    GPUTraversalResult bvh;
};

struct GPUQuadricTestCase {
    std::string name;
    GPURay ray;
    float t_min;
    float t_max;
};

struct GPUTorusBvhTestCase {
    std::string name;
    GPURay ray;
    float t_min;
    float t_max;
};

struct GPUQuarticBvhTestCase {
    GPURay ray;
    float t_min;
    float t_max;
};

struct GPUQuarticDiagnosticResult {
    double coefficients[5];
    double roots[4];
    int root_count;
};


__global__ void quartic_bvh_intersection_test_kernel(
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    int node_count,
    int primitive_count,
    const GPUQuarticBvhTestCase* tests,
    GPUTraversalResult* results,
    int test_count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= test_count) {
        return;
    }

    const GPUQuarticBvhTestCase& test = tests[index];

    results[index] = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        test.ray,
        test.t_min,
        test.t_max
    );
}

__global__ void roman_surface_quartic_diagnostic_kernel(
    const GPUPrimitive* primitives,
    const GPUQuarticBvhTestCase* tests,
    GPUQuarticDiagnosticResult* results,
    int test_count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= test_count) {
        return;
    }

    const GPUPrimitive& primitive = primitives[0];
    const GPUQuarticBvhTestCase& test = tests[index];

    const double center_x = primitive.parameters[0];
    const double center_y = primitive.parameters[1];
    const double center_z = primitive.parameters[2];
    const double scale = primitive.parameters[3];
    const double shape_mu = primitive.parameters[4];

    const double ox = (test.ray.origin_x - center_x) / scale;
    const double oy = (test.ray.origin_y - center_y) / scale;
    const double oz = (test.ray.origin_z - center_z) / scale;

    const double dx = test.ray.direction_x / scale;
    const double dy = test.ray.direction_y / scale;
    const double dz = test.ray.direction_z / scale;

    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    const double ox2 = ox * ox;
    const double oy2 = oy * oy;
    const double oz2 = oz * oz;

    const double c4 =
        dx2 * dy2 + dy2 * dz2 + dz2 * dx2;

    const double c3 =
        2.0 * (
            ox * dx * (dy2 + dz2)
            + oy * dy * (dx2 + dz2)
            + oz * dz * (dx2 + dy2)
        );

    const double c2 =
        ox2 * (dy2 + dz2)
        + oy2 * (dx2 + dz2)
        + oz2 * (dx2 + dy2)
        + 4.0 * (
            ox * dx * oy * dy
            + oy * dy * oz * dz
            + oz * dz * ox * dx
        );

    const double c1 =
        2.0 * (
            ox * dx * (oy2 + oz2)
            + oy * dy * (ox2 + oz2)
            + oz * dz * (ox2 + oy2)
        );

    const double c0 =
        ox2 * oy2 + oy2 * oz2 + oz2 * ox2;

    const double l3 = dx * dy * dz;
    const double l2 = ox * dy * dz + oy * dx * dz + oz * dx * dy;
    const double l1 = ox * oy * dz + ox * oz * dy + oy * oz * dx;
    const double l0 = ox * oy * oz;

    GPUQuarticDiagnosticResult result{};
    result.coefficients[0] = c4;
    result.coefficients[1] = c3 - shape_mu * l3;
    result.coefficients[2] = c2 - shape_mu * l2;
    result.coefficients[3] = c1 - shape_mu * l1;
    result.coefficients[4] = c0 - shape_mu * l0;

    GPUQuarticRoots roots{};
    result.root_count = gpu_solve_polynomial_degree_4(
        result.coefficients[0],
        result.coefficients[1],
        result.coefficients[2],
        result.coefficients[3],
        result.coefficients[4],
        roots
    );

    for (int i = 0; i < result.root_count; ++i) {
        result.roots[i] = roots.values[i];
    }

    results[index] = result;
}


void run_gpu_quartic_shape_bvh_tests(
    const char* shape_name,
    const std::shared_ptr<Hittable>& shape,
    const Point3& center,
    float ray_distance
) {
    constexpr int directions_per_axis = 3;
    constexpr float ray_t_min = 0.001f;
    constexpr float ray_t_max = 100000.0f;
    constexpr float tolerance = 1e-3f;

    // Build an isolated CPU scene containing this shape.
    HittableList world;
    world.add(shape);

    GPUScene gpu_scene = build_gpu_scene_from_list(world);

    if (gpu_scene.primitives.size() != 1 ||
        gpu_scene.bvh_nodes.empty()) {
        throw std::runtime_error(
            std::string(shape_name) +
            ": GPU scene did not contain exactly one primitive."
        );
    }

    const RomanSurface* roman_surface =
        dynamic_cast<const RomanSurface*>(shape.get());

    // Generate 26 deterministic rays directed through the shape center.
    std::vector<GPUQuarticBvhTestCase> tests;

    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            for (int z = -1; z <= 1; ++z) {
                if (x == 0 && y == 0 && z == 0) {
                    continue;
                }

                const double length = std::sqrt(
                    static_cast<double>(x * x + y * y + z * z)
                );

                const float direction_x =
                    static_cast<float>(x / length);

                const float direction_y =
                    static_cast<float>(y / length);

                const float direction_z =
                    static_cast<float>(z / length);

                GPURay ray{};

                ray.origin_x =
                    center.x() + direction_x * ray_distance;

                ray.origin_y =
                    center.y() + direction_y * ray_distance;

                ray.origin_z =
                    center.z() + direction_z * ray_distance;

                ray.direction_x = -direction_x;
                ray.direction_y = -direction_y;
                ray.direction_z = -direction_z;

                tests.push_back({
                    ray,
                    ray_t_min,
                    ray_t_max
                });
            }
        }
    }

    const int test_count = static_cast<int>(tests.size());

    GPUBvhNode* device_nodes = nullptr;
    GPUPrimitive* device_primitives = nullptr;
    GPUQuarticBvhTestCase* device_tests = nullptr;
    GPUTraversalResult* device_results = nullptr;

    auto check_cuda = [](cudaError_t error, const char* operation) {
        if (error != cudaSuccess) {
            throw std::runtime_error(
                std::string(operation) +
                ": " +
                cudaGetErrorString(error)
            );
        }
    };

    // Allocate GPU memory.
    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_nodes),
            gpu_scene.bvh_nodes.size() * sizeof(GPUBvhNode)
        ),
        "Allocating quartic BVH nodes"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_primitives),
            gpu_scene.primitives.size() * sizeof(GPUPrimitive)
        ),
        "Allocating quartic primitives"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_tests),
            test_count * sizeof(GPUQuarticBvhTestCase)
        ),
        "Allocating quartic test inputs"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            test_count * sizeof(GPUTraversalResult)
        ),
        "Allocating quartic test results"
    );

    // Upload scene and test data.
    check_cuda(
        cudaMemcpy(
            device_nodes,
            gpu_scene.bvh_nodes.data(),
            gpu_scene.bvh_nodes.size() * sizeof(GPUBvhNode),
            cudaMemcpyHostToDevice
        ),
        "Uploading quartic BVH nodes"
    );

    check_cuda(
        cudaMemcpy(
            device_primitives,
            gpu_scene.primitives.data(),
            gpu_scene.primitives.size() * sizeof(GPUPrimitive),
            cudaMemcpyHostToDevice
        ),
        "Uploading quartic primitives"
    );

    check_cuda(
        cudaMemcpy(
            device_tests,
            tests.data(),
            test_count * sizeof(GPUQuarticBvhTestCase),
            cudaMemcpyHostToDevice
        ),
        "Uploading quartic test inputs"
    );

    // Run GPU BVH intersections.
    quartic_bvh_intersection_test_kernel<<<
        (test_count + 127) / 128,
        128
    >>>(
        device_nodes,
        device_primitives,
        static_cast<int>(gpu_scene.bvh_nodes.size()),
        static_cast<int>(gpu_scene.primitives.size()),
        device_tests,
        device_results,
        test_count
    );

    check_cuda(
        cudaGetLastError(),
        "Launching quartic BVH intersection kernel"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Synchronizing quartic BVH intersection kernel"
    );

    std::vector<GPUTraversalResult> results(test_count);

    check_cuda(
        cudaMemcpy(
            results.data(),
            device_results,
            test_count * sizeof(GPUTraversalResult),
            cudaMemcpyDeviceToHost
        ),
        "Downloading quartic test results"
    );

    if (roman_surface != nullptr) {
        GPUQuarticDiagnosticResult* device_diagnostics = nullptr;

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&device_diagnostics),
                test_count * sizeof(GPUQuarticDiagnosticResult)
            ),
            "Allocating RomanSurface quartic diagnostics"
        );

        roman_surface_quartic_diagnostic_kernel<<<
            (test_count + 127) / 128,
            128
        >>>(
            device_primitives,
            device_tests,
            device_diagnostics,
            test_count
        );

        check_cuda(
            cudaGetLastError(),
            "Launching RomanSurface quartic diagnostic kernel"
        );

        check_cuda(
            cudaDeviceSynchronize(),
            "Synchronizing RomanSurface quartic diagnostic kernel"
        );

        std::vector<GPUQuarticDiagnosticResult> gpu_diagnostics(test_count);

        check_cuda(
            cudaMemcpy(
                gpu_diagnostics.data(),
                device_diagnostics,
                test_count * sizeof(GPUQuarticDiagnosticResult),
                cudaMemcpyDeviceToHost
            ),
            "Downloading RomanSurface quartic diagnostics"
        );

        cudaFree(device_diagnostics);

        const std::streamsize previous_precision = std::cout.precision();
        std::cout << std::setprecision(17)
                  << "\nRomanSurface quartic solver diagnostics ("
                  << test_count << " rays):\n";

        for (int i = 0; i < test_count; ++i) {
            const GPUQuarticBvhTestCase& test = tests[i];
            const Ray cpu_ray(
                Point3(
                    test.ray.origin_x,
                    test.ray.origin_y,
                    test.ray.origin_z
                ),
                Vec3(
                    test.ray.direction_x,
                    test.ray.direction_y,
                    test.ray.direction_z
                )
            );

            const Point3 local_origin =
                (cpu_ray.origin() - roman_surface->get_center()) /
                roman_surface->get_scale();
            const Vec3 local_direction =
                cpu_ray.direction() / roman_surface->get_scale();

            const real ox = local_origin.x();
            const real oy = local_origin.y();
            const real oz = local_origin.z();
            const real dx = local_direction.x();
            const real dy = local_direction.y();
            const real dz = local_direction.z();

            const real ox2 = ox * ox;
            const real oy2 = oy * oy;
            const real oz2 = oz * oz;
            const real dx2 = dx * dx;
            const real dy2 = dy * dy;
            const real dz2 = dz * dz;
            const real ox_dx = ox * dx;
            const real oy_dy = oy * dy;
            const real oz_dz = oz * dz;

            const real c4 =
                dx2 * dy2 + dy2 * dz2 + dz2 * dx2;
            const real c3 =
                2.0 * (
                    ox_dx * (dy2 + dz2)
                    + oy_dy * (dx2 + dz2)
                    + oz_dz * (dx2 + dy2)
                );
            const real c2 =
                ox2 * (dy2 + dz2)
                + oy2 * (dx2 + dz2)
                + oz2 * (dx2 + dy2)
                + 4.0 * (
                    ox_dx * oy_dy
                    + oy_dy * oz_dz
                    + oz_dz * ox_dx
                );
            const real c1 =
                2.0 * (
                    ox_dx * (oy2 + oz2)
                    + oy_dy * (ox2 + oz2)
                    + oz_dz * (ox2 + oy2)
                );
            const real c0 =
                ox2 * oy2 + oy2 * oz2 + oz2 * ox2;

            const real l3 = dx * dy * dz;
            const real l2 = ox * dy * dz + oy * dx * dz + oz * dx * dy;
            const real l1 = ox * oy * dz + ox * oz * dy + oy * oz * dx;
            const real l0 = ox * oy * oz;
            const real shape_mu = roman_surface->get_shape_mu();

            const real cpu_coefficients[5] = {
                c4,
                c3 - shape_mu * l3,
                c2 - shape_mu * l2,
                c1 - shape_mu * l1,
                c0 - shape_mu * l0
            };

            std::vector<real> cpu_roots;
            const int cpu_root_count = solve_polynomial_degree_4(
                cpu_coefficients[0],
                cpu_coefficients[1],
                cpu_coefficients[2],
                cpu_coefficients[3],
                cpu_coefficients[4],
                cpu_roots
            );

            if (i == 1) {
                double a = cpu_coefficients[0];
                double b = cpu_coefficients[1];
                double c = cpu_coefficients[2];
                double d = cpu_coefficients[3];
                double e = cpu_coefficients[4];

                b /= a;
                c /= a;
                d /= a;
                e /= a;

                const double b2 = b * b;

                const double p = c - 0.375 * b2;
                const double q = d - 0.5 * b * c + 0.125 * b2 * b;
                const double r =
                    e - 0.25 * b * d
                    + 0.0625 * b2 * c
                    - 0.01171875 * b2 * b2;

                const double rc_b = 2.0 * p;
                const double rc_c = p * p - 4.0 * r;
                const double rc_d = -q * q;

                const double pb = rc_c - rc_b * rc_b / 3.0;

                const double qb = (
                    2.0 * rc_b * rc_b * rc_b
                    - 9.0 * rc_b * rc_c
                    + 27.0 * rc_d
                ) / 27.0;

                double discriminant =
                    qb * qb / 4.0 + pb * pb * pb / 27.0;

                if (discriminant < 0.0 && discriminant > -1e-12) {
                    discriminant = 0.0;
                }

                double z;

                if (discriminant >= 0.0) {
                    const double sd = std::sqrt(discriminant);
                    z = std::cbrt(-qb / 2.0 + sd)
                    + std::cbrt(-qb / 2.0 - sd)
                    - rc_b / 3.0;
                }
                else {
                    const double safe_pb = std::min(0.0, pb);
                    const double sqrt_term = std::sqrt(-safe_pb / 3.0);
                    const double denom = 2.0 * sqrt_term * sqrt_term * sqrt_term;
                    const double ratio =
                        std::abs(denom) < 1e-12 ? 0.0 : -qb / denom;
                    const double phi = std::acos(std::clamp(ratio, -1.0, 1.0));

                    z = 2.0 * sqrt_term * std::cos(phi / 3.0) - rc_b / 3.0;
                }

                std::cout << std::setprecision(17)
                        << "\nCPU RAY 1 FERRARI:"
                        << "\np=" << p
                        << " q=" << q
                        << " r=" << r
                        << "\npb=" << pb
                        << " qb=" << qb
                        << "\ndiscriminant=" << discriminant
                        << " z=" << z
                        << '\n';

                if (z > 0.0) {
                    const double m = std::sqrt(z);
                    const double A = (p + z - q / m) / 2.0;
                    const double B = (p + z + q / m) / 2.0;

                    std::cout << "CPU d1=" << m * m - 4.0 * A
                            << " d2=" << m * m - 4.0 * B
                            << '\n';
                }
            }

            const GPUQuarticDiagnosticResult& gpu = gpu_diagnostics[i];
            std::cout
                << "  Ray " << i
                << " origin=(" << test.ray.origin_x << ", "
                << test.ray.origin_y << ", " << test.ray.origin_z << ")"
                << " direction=(" << test.ray.direction_x << ", "
                << test.ray.direction_y << ", " << test.ray.direction_z
                << ")\n"
                << "    CPU coefficients=("
                << cpu_coefficients[0] << ", " << cpu_coefficients[1]
                << ", " << cpu_coefficients[2] << ", "
                << cpu_coefficients[3] << ", " << cpu_coefficients[4]
                << ") root_count=" << cpu_root_count << '\n'
                << "    GPU coefficients=("
                << gpu.coefficients[0] << ", " << gpu.coefficients[1]
                << ", " << gpu.coefficients[2] << ", "
                << gpu.coefficients[3] << ", " << gpu.coefficients[4]
                << ") root_count=" << gpu.root_count << '\n';

            const Interval ray_interval(test.t_min, test.t_max);
            for (int root_index = 0; root_index < cpu_root_count; ++root_index) {
                const real root = cpu_roots[root_index];
                const Point3 local_point =
                    (cpu_ray.at(root) - roman_surface->get_center()) /
                    roman_surface->get_scale();
                const bool t_pass =
                    root > 0.0001 && ray_interval.surrounds(root);
                const bool clipping_pass =
                    std::abs(local_point.x()) <= 1.05 &&
                    std::abs(local_point.y()) <= 1.05 &&
                    std::abs(local_point.z()) <= 1.05;

                std::cout
                    << "      CPU root[" << root_index << "]=" << root
                    << " t/epsilon=" << (t_pass ? "PASS" : "FAIL")
                    << " clipping=" << (clipping_pass ? "PASS" : "FAIL")
                    << " accepted=" << (t_pass && clipping_pass ? "YES" : "NO")
                    << '\n';
            }

            const GPUPrimitive& gpu_primitive = gpu_scene.primitives[0];
            const double gpu_scale = gpu_primitive.parameters[3];
            const double gpu_ox =
                (test.ray.origin_x - gpu_primitive.parameters[0]) / gpu_scale;
            const double gpu_oy =
                (test.ray.origin_y - gpu_primitive.parameters[1]) / gpu_scale;
            const double gpu_oz =
                (test.ray.origin_z - gpu_primitive.parameters[2]) / gpu_scale;
            const double gpu_dx = test.ray.direction_x / gpu_scale;
            const double gpu_dy = test.ray.direction_y / gpu_scale;
            const double gpu_dz = test.ray.direction_z / gpu_scale;

            for (int root_index = 0; root_index < gpu.root_count; ++root_index) {
                const double root = gpu.roots[root_index];
                const double x = gpu_ox + root * gpu_dx;
                const double y = gpu_oy + root * gpu_dy;
                const double z = gpu_oz + root * gpu_dz;
                const bool t_pass =
                    root > 0.0001 &&
                    root > test.t_min &&
                    root < test.t_max;
                const bool clipping_pass =
                    std::fabs(x) <= 1.05 &&
                    std::fabs(y) <= 1.05 &&
                    std::fabs(z) <= 1.05;

                std::cout
                    << "      GPU root[" << root_index << "]=" << root
                    << " t/epsilon=" << (t_pass ? "PASS" : "FAIL")
                    << " clipping=" << (clipping_pass ? "PASS" : "FAIL")
                    << " accepted=" << (t_pass && clipping_pass ? "YES" : "NO")
                    << '\n';
            }
        }

        std::cout.precision(previous_precision);
    }

    // Compare CPU and GPU intersections.
    int passed = 0;
    int failed = 0;
    int cpu_hits = 0;
    int gpu_hits = 0;

    int hit_mismatches = 0;
    int primitive_mismatches = 0;
    int distance_mismatches = 0;
    int position_mismatches = 0;
    int normal_mismatches = 0;
    int stack_overflows = 0;

    for (int i = 0; i < test_count; ++i) {
        const GPUQuarticBvhTestCase& test = tests[i];
        const GPUTraversalResult& gpu_result = results[i];

        const Ray cpu_ray(
            Point3(
                test.ray.origin_x,
                test.ray.origin_y,
                test.ray.origin_z
            ),
            Vec3(
                test.ray.direction_x,
                test.ray.direction_y,
                test.ray.direction_z
            )
        );

        HitRecord cpu_record;

        const bool cpu_hit = world.hit(
            cpu_ray,
            Interval(test.t_min, test.t_max),
            cpu_record
        );

        const bool gpu_hit = gpu_result.hit != 0;

        if (cpu_hit) {
            ++cpu_hits;
        }

        if (gpu_hit) {
            ++gpu_hits;
        }

        bool test_passed = true;

        if (cpu_hit != gpu_hit) {
            ++hit_mismatches;
            test_passed = false;
        }

        if (gpu_result.stack_overflow != 0) {
            ++stack_overflows;
            test_passed = false;
        }

        if (cpu_hit && gpu_hit) {
            if (gpu_result.primitive_index != 0) {
                ++primitive_mismatches;
                test_passed = false;
            }

            if (std::fabs(cpu_record.t - gpu_result.t) > tolerance) {
                ++distance_mismatches;
                test_passed = false;
            }

            if (
                std::fabs(cpu_record.p.x() - gpu_result.position_x) > tolerance ||
                std::fabs(cpu_record.p.y() - gpu_result.position_y) > tolerance ||
                std::fabs(cpu_record.p.z() - gpu_result.position_z) > tolerance
            ) {
                ++position_mismatches;
                test_passed = false;
            }

            if (
                std::fabs(cpu_record.normal.x() - gpu_result.normal_x) > tolerance ||
                std::fabs(cpu_record.normal.y() - gpu_result.normal_y) > tolerance ||
                std::fabs(cpu_record.normal.z() - gpu_result.normal_z) > tolerance
            ) {
                ++normal_mismatches;
                test_passed = false;
            }
        }

        if (test_passed) {
            ++passed;
        }
        else {
            ++failed;

            std::cout
                << "  [FAIL] Ray " << i
                << " | CPU hit: " << cpu_hit
                << " | GPU hit: " << gpu_hit;

            if (cpu_hit && gpu_hit) {
                std::cout
                    << " | CPU t: " << cpu_record.t
                    << " | GPU t: " << gpu_result.t;
            }

            std::cout << '\n';
        }
    }

    // Release GPU memory.
    cudaFree(device_nodes);
    cudaFree(device_primitives);
    cudaFree(device_tests);
    cudaFree(device_results);

    std::cout
        << "\n" << shape_name << " BVH intersection tests:\n"
        << "  Passed: " << passed << "/" << test_count << '\n'
        << "  Failed: " << failed << '\n'
        << "  CPU hits: " << cpu_hits << '\n'
        << "  GPU hits: " << gpu_hits << '\n'
        << "  Hit mismatches: " << hit_mismatches << '\n'
        << "  Primitive mismatches: " << primitive_mismatches << '\n'
        << "  Distance mismatches: " << distance_mismatches << '\n'
        << "  Position mismatches: " << position_mismatches << '\n'
        << "  Normal mismatches: " << normal_mismatches << '\n'
        << "  Stack overflows: " << stack_overflows << '\n';

    if (cpu_hits == 0) {
        throw std::runtime_error(
            std::string(shape_name) +
            ": Test rays did not produce any CPU intersections."
        );
    }

    if (failed > 0) {
        throw std::runtime_error(
            std::string(shape_name) +
            ": CPU/GPU BVH intersection tests failed."
        );
    }

    std::cout << "  [PASS] " << shape_name << '\n';
}


void run_gpu_quartic_bvh_intersection_tests() {
    const auto material = make_shared<Lambertian>(
        Color(0.7, 0.7, 0.7)
    );

    const Point3 center(0, 0, 0);
    constexpr real scale = 40.0;

    std::cout << "\nTesting CPU/GPU ChairSurface BVH intersections...\n";

    run_gpu_quartic_shape_bvh_tests(
        "ChairSurface",
        make_shared<ChairSurface>(
            center,
            1.0,
            2.0,
            scale,
            material
        ),
        center,
        scale * 4.0
    );

    std::cout << "\nTesting CPU/GPU KummerSurface BVH intersections...\n";

    run_gpu_quartic_shape_bvh_tests(
        "KummerSurface",
        make_shared<KummerSurface>(
            center,
            1.0,
            scale,
            material
        ),
        center,
        scale * 4.0
    );

    std::cout << "\nTesting CPU/GPU RomanSurface BVH intersections...\n";

    run_gpu_quartic_shape_bvh_tests(
        "RomanSurface",
        make_shared<RomanSurface>(
            center,
            scale,
            material,
            1.0
        ),
        center,
        scale * 4.0
    );

    std::cout << "\nTesting CPU/GPU BohemianDome BVH intersections...\n";

    run_gpu_quartic_shape_bvh_tests(
        "BohemianDome",
        make_shared<BohemianDome>(
            center,
            scale,
            material
        ),
        center,
        scale * 4.0
    );

    std::cout << "\nTesting CPU/GPU GoursatSurface BVH intersections...\n";

    run_gpu_quartic_shape_bvh_tests(
        "GoursatSurface",
        make_shared<GoursatSurface>(
            center,
            1.0,
            0.0,
            -1.0,
            0.1,
            material
        ),
        center,
        4.0
    );

    std::cout << "\nTesting CPU/GPU TangleCube BVH intersections...\n";

    run_gpu_quartic_shape_bvh_tests(
        "TangleCube",
        make_shared<TangleCube>(
            center,
            scale,
            material
        ),
        center,
        scale * 4.0
    );
}

__global__ void cone_intersection_test_kernel(
    const GPUPrimitive* primitives,
    const GPUConeTestInput* tests,
    GPUConeTestResult* results,
    int test_count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= test_count) {
        return;
    }

    const GPUConeTestInput& test = tests[index];

    float closest_t = test.t_max;

    int hit = 0;
    int closest_primitive_index = -1;

    float closest_x = 0.0f;
    float closest_y = 0.0f;
    float closest_z = 0.0f;

    float closest_normal_x = 0.0f;
    float closest_normal_y = 0.0f;
    float closest_normal_z = 0.0f;

    for (int i = 0; i < test.primitive_count; i++) {
        const GPUPrimitive& primitive = primitives[i];

        float hit_t;
        float hit_x;
        float hit_y;
        float hit_z;

        float normal_x;
        float normal_y;
        float normal_z;

        const bool primitive_hit = gpu_cone_hit(
            primitive,
            test.ray,
            test.t_min,
            closest_t,
            hit_t,
            hit_x,
            hit_y,
            hit_z,
            normal_x,
            normal_y,
            normal_z
        );

        if (primitive_hit) {
            hit = 1;
            closest_t = hit_t;
            closest_primitive_index = i;

            closest_x = hit_x;
            closest_y = hit_y;
            closest_z = hit_z;

            closest_normal_x = normal_x;
            closest_normal_y = normal_y;
            closest_normal_z = normal_z;
        }
    }

    GPUConeTestResult result{};

    result.hit = hit;
    result.primitive_index = closest_primitive_index;
    result.t = closest_t;

    result.position_x = closest_x;
    result.position_y = closest_y;
    result.position_z = closest_z;

    result.normal_x = closest_normal_x;
    result.normal_y = closest_normal_y;
    result.normal_z = closest_normal_z;

    results[index] = result;
}

__global__ void sphere_intersection_test_kernel(
    const GPUPrimitive* primitives,
    const GPUSphereTestInput* tests,
    GPUSphereTestResult* results,
    int test_count
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= test_count) {
        return;
    }

    const GPUSphereTestInput& test = tests[index];

    float closest_t = test.t_max;

    int hit = 0;
    int closest_primitive_index = -1;

    float closest_x = 0.0f;
    float closest_y = 0.0f;
    float closest_z = 0.0f;

    float closest_normal_x = 0.0f;
    float closest_normal_y = 0.0f;
    float closest_normal_z = 0.0f;

    for (int i = 0; i < test.primitive_count; i++) {
        const GPUPrimitive& primitive = primitives[i];

        float hit_t;
        float hit_x;
        float hit_y;
        float hit_z;

        float normal_x;
        float normal_y;
        float normal_z;

        bool primitive_hit = gpu_sphere_hit(
            primitive,
            test.ray,
            test.t_min,
            closest_t,
            hit_t,
            hit_x,
            hit_y,
            hit_z,
            normal_x,
            normal_y,
            normal_z
        );

        if (primitive_hit) {
            hit = 1;
            closest_t = hit_t;
            closest_primitive_index = i;

            closest_x = hit_x;
            closest_y = hit_y;
            closest_z = hit_z;

            closest_normal_x = normal_x;
            closest_normal_y = normal_y;
            closest_normal_z = normal_z;
        }
    }

    GPUSphereTestResult result{};

    result.hit = hit;
    result.primitive_index = closest_primitive_index;
    result.t = closest_t;

    result.position_x = closest_x;
    result.position_y = closest_y;
    result.position_z = closest_z;

    result.normal_x = closest_normal_x;
    result.normal_y = closest_normal_y;
    result.normal_z = closest_normal_z;

    results[index] = result;
}

__global__ void moving_sphere_bvh_test_kernel(
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    int node_count,
    int primitive_count,
    const GPURay* rays,
    GPUTraversalResult* results,
    int ray_count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= ray_count) {
        return;
    }

    results[index] = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        rays[index],
        0.001f,
        100.0f
    );
}

__global__ void triangle_intersection_test_kernel(
    const GPUPrimitive* primitives,
    const GPUTriangleTestInput* tests,
    GPUTriangleTestResult* results,
    int test_count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= test_count) {
        return;
    }

    const GPUTriangleTestInput& test = tests[index];

    float closest_t = test.t_max;

    int hit = 0;
    int closest_primitive_index = -1;

    float closest_x = 0.0f;
    float closest_y = 0.0f;
    float closest_z = 0.0f;

    float closest_normal_x = 0.0f;
    float closest_normal_y = 0.0f;
    float closest_normal_z = 0.0f;

    for (int i = 0; i < test.primitive_count; i++) {
        const GPUPrimitive& primitive = primitives[i];

        float hit_t;
        float hit_x;
        float hit_y;
        float hit_z;

        float normal_x;
        float normal_y;
        float normal_z;

        const bool primitive_hit = gpu_triangle_hit(
            primitive,
            test.ray,
            test.t_min,
            closest_t,
            hit_t,
            hit_x,
            hit_y,
            hit_z,
            normal_x,
            normal_y,
            normal_z
        );

        if (primitive_hit) {
            hit = 1;
            closest_t = hit_t;
            closest_primitive_index = i;

            closest_x = hit_x;
            closest_y = hit_y;
            closest_z = hit_z;

            closest_normal_x = normal_x;
            closest_normal_y = normal_y;
            closest_normal_z = normal_z;
        }
    }

    GPUTriangleTestResult result{};

    result.hit = hit;
    result.primitive_index = closest_primitive_index;
    result.t = closest_t;

    result.position_x = closest_x;
    result.position_y = closest_y;
    result.position_z = closest_z;

    result.normal_x = closest_normal_x;
    result.normal_y = closest_normal_y;
    result.normal_z = closest_normal_z;

    results[index] = result;
}


__global__ void triangle_bvh_intersection_test_kernel(
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    int node_count,
    int primitive_count,
    const GPUTriangleTestInput* tests,
    GPUTraversalResult* results,
    int test_count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= test_count) {
        return;
    }

    const GPUTriangleTestInput& test = tests[index];

    results[index] = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        test.ray,
        test.t_min,
        test.t_max
    );
}

__global__ void cone_bvh_intersection_test_kernel(
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    int node_count,
    int primitive_count,
    const GPUConeTestInput* tests,
    GPUTraversalResult* results,
    int test_count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= test_count) {
        return;
    }

    const GPUConeTestInput& test = tests[index];

    results[index] = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        test.ray,
        test.t_min,
        test.t_max
    );
}

__global__ void torus_bvh_intersection_test_kernel(
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    int node_count,
    int primitive_count,
    const GPUTorusBvhTestCase* tests,
    GPUTraversalResult* results,
    int test_count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= test_count) {
        return;
    }

    const GPUTorusBvhTestCase& test = tests[index];

    results[index] = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        test.ray,
        test.t_min,
        test.t_max
    );
}

__global__ void quadric_intersection_test_kernel(
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    int node_count,
    int primitive_count,
    const GPUQuadricTestInput* tests,
    GPUQuadricTestResult* results,
    int test_count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= test_count) {
        return;
    }

    const GPUQuadricTestInput& test = tests[index];

    // --------------------------------------------------
    // 1. Direct GPU intersection.
    // --------------------------------------------------

    GPUQuadricTestResult result{};

    const GPUPrimitive& primitive = primitives[0];

    float hit_t = test.t_max;

    float hit_x = 0.0f;
    float hit_y = 0.0f;
    float hit_z = 0.0f;

    float normal_x = 0.0f;
    float normal_y = 0.0f;
    float normal_z = 0.0f;

    const bool direct_hit = gpu_quadric_hit(
        primitive,
        test.ray,
        test.t_min,
        test.t_max,
        hit_t,
        hit_x,
        hit_y,
        hit_z,
        normal_x,
        normal_y,
        normal_z
    );

    result.direct.hit = static_cast<int>(direct_hit);
    result.direct.primitive_index = direct_hit ? 0 : -1;
    result.direct.stack_overflow = 0;
    result.direct.t = direct_hit ? hit_t : test.t_max;

    result.direct.position_x = hit_x;
    result.direct.position_y = hit_y;
    result.direct.position_z = hit_z;

    result.direct.normal_x = normal_x;
    result.direct.normal_y = normal_y;
    result.direct.normal_z = normal_z;

    // --------------------------------------------------
    // 2. GPU BVH intersection.
    // --------------------------------------------------

    result.bvh = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        test.ray,
        test.t_min,
        test.t_max
    );

    results[index] = result;
}

__global__ void compare_bvh_and_linear_kernel(
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    int node_count,
    int primitive_count,
    const GPURay* rays,
    GPUHitComparison* results,
    int ray_count
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= ray_count) {
        return;
    }

    const GPURay& ray = rays[index];

    // 1. Intersect using the BVH.
    const GPUTraversalResult bvh_result = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        ray,
        0.001f,
        1e30f
    );

    // 2. Intersect by scanning every primitive.
    int linear_hit = 0;
    int linear_primitive_index = -1;

    float linear_t = 1e30f;

    for (int i = 0; i < primitive_count; i++) {
        const GPUPrimitive& primitive = primitives[i];

        float hit_t;
        float hit_x;
        float hit_y;
        float hit_z;

        float normal_x;
        float normal_y;
        float normal_z;

        bool primitive_hit = false;

        if (primitive.type == GPUPrimitiveType::Quad) {
            primitive_hit = gpu_quad_hit(
                primitive,
                ray,
                0.001f,
                linear_t,
                hit_t,
                hit_x,
                hit_y,
                hit_z
            );
        }
        else if (primitive.type == GPUPrimitiveType::Sphere) {
            primitive_hit = gpu_sphere_hit(
                primitive,
                ray,
                0.001f,
                linear_t,
                hit_t,
                hit_x,
                hit_y,
                hit_z,
                normal_x,
                normal_y,
                normal_z
            );
        }
        else if (primitive.type == GPUPrimitiveType::Cone) {
            primitive_hit = gpu_cone_hit(
                primitive,
                ray,
                0.001f,
                linear_t,
                hit_t,
                hit_x,
                hit_y,
                hit_z,
                normal_x,
                normal_y,
                normal_z
            );
        }
        else if (
            primitive.type == GPUPrimitiveType::Cylinder ||
            primitive.type == GPUPrimitiveType::Hyperboloid ||
            primitive.type == GPUPrimitiveType::HyperbolicParaboloid
        ) {
            primitive_hit = gpu_quadric_hit(
                primitive,
                ray,
                0.001f,
                linear_t,
                hit_t,
                hit_x,
                hit_y,
                hit_z,
                normal_x,
                normal_y,
                normal_z
            );
        }
        else if (primitive.type == GPUPrimitiveType::Torus) {
            primitive_hit = gpu_torus_hit(
                primitive,
                ray,
                0.001f,
                linear_t,
                hit_t,
                hit_x,
                hit_y,
                hit_z,
                normal_x,
                normal_y,
                normal_z
            );
        }

        if (primitive_hit) {
            linear_hit = 1;
            linear_t = hit_t;
            linear_primitive_index = i;
        }
    }

    // Store both results.
    GPUHitComparison comparison{};

    comparison.bvh_hit = bvh_result.hit;
    comparison.linear_hit = linear_hit;

    comparison.bvh_primitive_index =
        bvh_result.primitive_index;

    comparison.linear_primitive_index =
        linear_primitive_index;

    comparison.bvh_t = bvh_result.t;
    comparison.linear_t = linear_t;

    results[index] = comparison;
}

void render_gpu_scene(
    const GPUCamera& camera,
    const GPUDeviceScene& scene,
    GPUColor* device_pixels,
    int pixel_count
) {
    constexpr int threads_per_block = 256;

    const int blocks =
        (pixel_count + threads_per_block - 1) /
        threads_per_block;

    gpu_render_scene_multisample<<<blocks, threads_per_block>>>(
        camera,
        scene.bvh_nodes,
        scene.primitives,
        scene.media,
        scene.medium_boundary_primitives,
        scene.materials,
        scene.light_indices,
        scene.textures,
        scene.texture_pixels,
        scene.perlin_data,
        static_cast<int>(scene.bvh_node_count),
        static_cast<int>(scene.primitive_count),
        static_cast<int>(scene.medium_count),
        static_cast<int>(scene.medium_boundary_primitive_count),
        static_cast<int>(scene.material_count),
        static_cast<int>(scene.light_count),
        static_cast<int>(scene.texture_count),
        static_cast<int>(scene.texture_pixel_count),
        static_cast<int>(scene.perlin_count),
        device_pixels
    );

    check_cuda(
        cudaGetLastError(),
        "Launching GPU path-tracing kernel"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Executing GPU path-tracing kernel"
    );
}
void compare_gpu_bvh_to_linear(
    const GPUDeviceScene& scene
) {
    constexpr int grid_width = 64;
    constexpr int grid_height = 64;

    constexpr int ray_count =
        grid_width * grid_height;

    constexpr int threads_per_block = 256;

    std::vector<GPURay> host_rays;
    host_rays.reserve(ray_count);

    // Use the same origin for every ray.
    constexpr float origin_x = 278.0f;
    constexpr float origin_y = 278.0f;
    constexpr float origin_z = -800.0f;

    // Aim rays at a grid of points on the back wall.
    for (int y = 0; y < grid_height; y++) {
        for (int x = 0; x < grid_width; x++) {
            float target_x =
                (static_cast<float>(x) + 0.5f) *
                (555.0f / grid_width);

            float target_y =
                (static_cast<float>(y) + 0.5f) *
                (555.0f / grid_height);

            host_rays.push_back(GPURay{
                origin_x,
                origin_y,
                origin_z,

                target_x - origin_x,
                target_y - origin_y,
                555.0f - origin_z
            });
        }
    }

    GPURay* device_rays = nullptr;
    GPUHitComparison* device_results = nullptr;

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_rays),
            ray_count * sizeof(GPURay)
        ),
        "Allocating diagnostic rays"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            ray_count * sizeof(GPUHitComparison)
        ),
        "Allocating diagnostic results"
    );

    check_cuda(
        cudaMemcpy(
            device_rays,
            host_rays.data(),
            ray_count * sizeof(GPURay),
            cudaMemcpyHostToDevice
        ),
        "Copying diagnostic rays"
    );

    int blocks =
        (ray_count + threads_per_block - 1) /
        threads_per_block;

    compare_bvh_and_linear_kernel<<<
        blocks,
        threads_per_block
    >>>(
        scene.bvh_nodes,
        scene.primitives,
        static_cast<int>(scene.bvh_node_count),
        static_cast<int>(scene.primitive_count),
        device_rays,
        device_results,
        ray_count
    );

    check_cuda(
        cudaGetLastError(),
        "Launching BVH comparison kernel"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Executing BVH comparison kernel"
    );

    std::vector<GPUHitComparison> results(ray_count);

    check_cuda(
        cudaMemcpy(
            results.data(),
            device_results,
            ray_count * sizeof(GPUHitComparison),
            cudaMemcpyDeviceToHost
        ),
        "Copying BVH comparison results"
    );

    int hit_mismatches = 0;
    int distance_mismatches = 0;
    int primitive_mismatches = 0;
    int stack_overflows = 0;

    constexpr float distance_tolerance = 1e-4f;

    for (int i = 0; i < ray_count; i++) {
        const GPUHitComparison& result = results[i];

        if (result.bvh_hit != result.linear_hit) {
            hit_mismatches++;
        }

        if (result.bvh_hit && result.linear_hit) {
            if (
                std::fabs(result.bvh_t - result.linear_t) >
                distance_tolerance
            ) {
                distance_mismatches++;
            }

            if (
                result.bvh_primitive_index !=
                result.linear_primitive_index
            ) {
                primitive_mismatches++;
            }
        }

        if (
            !result.bvh_hit &&
            result.bvh_primitive_index != -1
        ) {
            stack_overflows++;
        }

        if (
            hit_mismatches <= 5 &&
            (
                result.bvh_hit != result.linear_hit ||
                result.bvh_primitive_index !=
                    result.linear_primitive_index ||
                (
                    result.bvh_hit &&
                    result.linear_hit &&
                    std::fabs(result.bvh_t - result.linear_t) >
                        distance_tolerance
                )
            )
        ) {
            std::cout
                << "\nRay " << i
                << "\n  BVH hit: " << result.bvh_hit
                << "\n  Linear hit: " << result.linear_hit
                << "\n  BVH t: " << result.bvh_t
                << "\n  Linear t: " << result.linear_t
                << "\n  BVH primitive: "
                << result.bvh_primitive_index
                << "\n  Linear primitive: "
                << result.linear_primitive_index
                << '\n';
        }
    }

    std::cout
        << "\n========================================\n"
        << "GPU BVH / LINEAR INTERSECTION TEST\n"
        << "========================================\n"
        << "Rays tested: " << ray_count << '\n'
        << "Hit/miss mismatches: " << hit_mismatches << '\n'
        << "Distance mismatches: " << distance_mismatches << '\n'
        << "Primitive mismatches: " << primitive_mismatches << '\n'
        << "BVH stack overflow indicators: " << stack_overflows << '\n';

    check_cuda(
        cudaFree(device_rays),
        "Freeing diagnostic rays"
    );

    check_cuda(
        cudaFree(device_results),
        "Freeing diagnostic results"
    );

    if (
        hit_mismatches != 0 ||
        distance_mismatches != 0 ||
        primitive_mismatches != 0 ||
        stack_overflows != 0
    ) {
        throw std::runtime_error(
            "GPU BVH and linear intersections do not agree."
        );
    }
}


void run_gpu_sphere_intersection_tests() {
    // --------------------------------------------------
    // 1. Construct two stationary CPU spheres.
    // --------------------------------------------------

    auto material_a = make_shared<Lambertian>(
        Color(0.05, 0.15, 0.65)
    );

    auto material_b = make_shared<Lambertian>(
        Color(0.65, 0.45, 0.05)
    );

    Sphere sphere_a(
        Point3(0, 0, 0),
        1.0,
        material_a
    );

    Sphere sphere_b(
        Point3(0, 0, 4),
        1.0,
        material_b
    );

    const Sphere* cpu_spheres[] = {
        &sphere_a,
        &sphere_b
    };

    // --------------------------------------------------
    // 2. Convert both spheres to GPU primitives.
    // --------------------------------------------------

    std::vector<GPUPrimitive> host_primitives;

    host_primitives.push_back(
        convert_sphere_to_gpu(sphere_a, 0)
    );

    host_primitives.push_back(
        convert_sphere_to_gpu(sphere_b, 1)
    );

    // --------------------------------------------------
    // 3. Construct the test rays.
    // --------------------------------------------------

    const std::vector<std::string> test_names = {
        "Front-facing intersection",
        "Far-side / back-face intersection",
        "Ray originating inside sphere",
        "Sphere miss",
        "Tangent intersection",
        "Closest hit between two spheres"
    };

    const std::vector<GPUSphereTestInput> tests = {
        // Front-facing:
        // Origin is outside the sphere, approaching its front.
        {
            GPURay{
                0, 0, -3,
                0, 0, 1
            },
            0.001f,
            100.0f,
            1
        },

        // Far-side:
        // The near root at t=2 is excluded.
        // The far root at t=4 must be selected.
        {
            GPURay{
                0, 0, -3,
                0, 0, 1
            },
            2.1f,
            100.0f,
            1
        },

        // Origin inside sphere:
        // The positive root must be selected.
        {
            GPURay{
                0, 0, 0,
                1, 0, 0
            },
            0.001f,
            100.0f,
            1
        },

        // Miss:
        // The ray passes outside the sphere.
        {
            GPURay{
                0, 0, -3,
                0, 2, 1
            },
            0.001f,
            100.0f,
            1
        },

        // Tangent:
        // The ray touches the sphere at x=1.
        {
            GPURay{
                1, 0, -3,
                0, 0, 1
            },
            0.001f,
            100.0f,
            1
        },

        // Closest hit:
        // Both spheres are tested.
        // Sphere A must be selected before sphere B.
        {
            GPURay{
                0, 0, -3,
                0, 0, 1
            },
            0.001f,
            100.0f,
            2
        }
    };

    const int test_count = static_cast<int>(tests.size());

    // --------------------------------------------------
    // 4. Allocate GPU memory.
    // --------------------------------------------------

    GPUPrimitive* device_primitives = nullptr;
    GPUSphereTestInput* device_tests = nullptr;
    GPUSphereTestResult* device_results = nullptr;

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_primitives),
            host_primitives.size() * sizeof(GPUPrimitive)
        ),
        "Allocating sphere test primitives"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_tests),
            test_count * sizeof(GPUSphereTestInput)
        ),
        "Allocating sphere test inputs"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            test_count * sizeof(GPUSphereTestResult)
        ),
        "Allocating sphere test results"
    );

    // --------------------------------------------------
    // 5. Copy test data to the GPU.
    // --------------------------------------------------

    check_cuda(
        cudaMemcpy(
            device_primitives,
            host_primitives.data(),
            host_primitives.size() * sizeof(GPUPrimitive),
            cudaMemcpyHostToDevice
        ),
        "Copying sphere test primitives"
    );

    check_cuda(
        cudaMemcpy(
            device_tests,
            tests.data(),
            test_count * sizeof(GPUSphereTestInput),
            cudaMemcpyHostToDevice
        ),
        "Copying sphere test inputs"
    );

    // --------------------------------------------------
    // 6. Execute GPU intersection tests.
    // --------------------------------------------------

    constexpr int threads_per_block = 32;

    const int blocks =
        (test_count + threads_per_block - 1) /
        threads_per_block;

    sphere_intersection_test_kernel<<<
        blocks,
        threads_per_block
    >>>(
        device_primitives,
        device_tests,
        device_results,
        test_count
    );

    check_cuda(
        cudaGetLastError(),
        "Launching sphere intersection test kernel"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Executing sphere intersection test kernel"
    );

    // --------------------------------------------------
    // 7. Copy GPU results back to the CPU.
    // --------------------------------------------------

    std::vector<GPUSphereTestResult> gpu_results(
        test_count
    );

    check_cuda(
        cudaMemcpy(
            gpu_results.data(),
            device_results,
            test_count * sizeof(GPUSphereTestResult),
            cudaMemcpyDeviceToHost
        ),
        "Copying sphere intersection results"
    );

    // --------------------------------------------------
    // 8. Compare GPU results against CPU intersections.
    // --------------------------------------------------

    constexpr double tolerance = 1e-4;

    int hit_mismatches = 0;
    int primitive_mismatches = 0;
    int distance_mismatches = 0;
    int position_mismatches = 0;
    int normal_mismatches = 0;

    std::cout
        << "\n========================================\n"
        << "CPU / GPU SPHERE INTERSECTION TEST\n"
        << "========================================\n";

    for (int i = 0; i < test_count; i++) {
        const GPUSphereTestInput& test = tests[i];
        const GPUSphereTestResult& gpu = gpu_results[i];

        // Reconstruct the CPU ray.
        Point3 origin(
            test.ray.origin_x,
            test.ray.origin_y,
            test.ray.origin_z
        );

        Vec3 direction(
            test.ray.direction_x,
            test.ray.direction_y,
            test.ray.direction_z
        );

        Ray cpu_ray(origin, direction);

        // Intersect every requested CPU sphere.
        bool cpu_hit = false;
        int cpu_primitive_index = -1;

        real cpu_closest_t = test.t_max;

        HitRecord cpu_record;

        for (int j = 0; j < test.primitive_count; j++) {
            HitRecord candidate_record;

            if (
                cpu_spheres[j]->hit(
                    cpu_ray,
                    Interval(test.t_min, cpu_closest_t),
                    candidate_record
                )
            ) {
                cpu_hit = true;
                cpu_closest_t = candidate_record.t;
                cpu_primitive_index = j;
                cpu_record = candidate_record;
            }
        }

        bool test_failed = false;

        // Compare hit/miss.
        if (static_cast<int>(cpu_hit) != gpu.hit) {
            hit_mismatches++;
            test_failed = true;
        }

        // Compare primitive selection.
        if (cpu_hit && gpu.hit) {
            if (cpu_primitive_index != gpu.primitive_index) {
                primitive_mismatches++;
                test_failed = true;
            }

            // Compare intersection distance.
            if (
                std::fabs(
                    static_cast<double>(cpu_closest_t) - gpu.t
                ) > tolerance
            ) {
                distance_mismatches++;
                test_failed = true;
            }

            // Compare intersection position.
            if (
                std::fabs(
                    static_cast<double>(cpu_record.p.x()) -
                    gpu.position_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.y()) -
                    gpu.position_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.z()) -
                    gpu.position_z
                ) > tolerance
            ) {
                position_mismatches++;
                test_failed = true;
            }

            // Compare oriented surface normals.
            if (
                std::fabs(
                    static_cast<double>(cpu_record.normal.x()) -
                    gpu.normal_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.y()) -
                    gpu.normal_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.z()) -
                    gpu.normal_z
                ) > tolerance
            ) {
                normal_mismatches++;
                test_failed = true;
            }
        }

        std::cout
            << (test_failed ? "[FAIL] " : "[PASS] ")
            << test_names[i]
            << '\n';

        if (test_failed) {
            std::cout
                << "  CPU hit: " << cpu_hit
                << "\n  GPU hit: " << gpu.hit
                << "\n  CPU primitive: "
                << cpu_primitive_index
                << "\n  GPU primitive: "
                << gpu.primitive_index
                << "\n  CPU t: " << cpu_closest_t
                << "\n  GPU t: " << gpu.t
                << '\n';
        }
    }

    // --------------------------------------------------
    // 9. Print comparison summary.
    // --------------------------------------------------

    const int total_mismatches =
        hit_mismatches +
        primitive_mismatches +
        distance_mismatches +
        position_mismatches +
        normal_mismatches;

    std::cout
        << "\nHit/miss mismatches: "
        << hit_mismatches
        << "\nPrimitive mismatches: "
        << primitive_mismatches
        << "\nDistance mismatches: "
        << distance_mismatches
        << "\nPosition mismatches: "
        << position_mismatches
        << "\nNormal mismatches: "
        << normal_mismatches
        << "\nTotal mismatches: "
        << total_mismatches
        << " / " << test_count
        << "\n";

    // --------------------------------------------------
    // 10. Release GPU memory.
    // --------------------------------------------------

    check_cuda(
        cudaFree(device_primitives),
        "Freeing sphere test primitives"
    );

    check_cuda(
        cudaFree(device_tests),
        "Freeing sphere test inputs"
    );

    check_cuda(
        cudaFree(device_results),
        "Freeing sphere test results"
    );

    if (total_mismatches != 0) {
        throw std::runtime_error(
            "CPU/GPU sphere intersection tests failed."
        );
    }
}

void run_gpu_moving_sphere_tests() {
    const auto material = make_shared<Lambertian>(
        Color(0.4, 0.6, 0.8)
    );

    shared_ptr<Hittable> moving_sphere = make_shared<Sphere>(
        Point3(0, 0, 0),
        Point3(2, 0, 0),
        0.5,
        material
    );
    moving_sphere = make_shared<RotateY>(
        moving_sphere,
        90.0
    );
    moving_sphere = make_shared<Translate>(
        moving_sphere,
        Vec3(10, 0, 0)
    );

    HittableList world;
    world.add(moving_sphere);

    const GPUScene scene = build_gpu_scene_from_list(world);
    if (scene.primitives.size() != 1) {
        throw std::runtime_error(
            "Moving-sphere test scene should contain one primitive."
        );
    }

    ConstantMedium moving_sphere_medium(
        moving_sphere,
        1000.0,
        Color(0.9, 0.95, 1.0)
    );
    GPUScene medium_scene{};
    const GPUMedium gpu_medium = add_medium_to_gpu_scene(
        medium_scene,
        moving_sphere_medium
    );

    if (
        std::fabs(gpu_medium.center_x - 10.0f) > 1e-4f ||
        std::fabs(gpu_medium.center_z) > 1e-4f ||
        std::fabs(gpu_medium.center_velocity_x) > 1e-4f ||
        std::fabs(gpu_medium.center_velocity_z + 2.0f) > 1e-4f
    ) {
        throw std::runtime_error(
            "Moving-sphere medium boundary lost its transform or velocity."
        );
    }

    const std::vector<GPURay> rays = {
        {10.0f, 0.0f, -3.0f, 0.0f, 0.0f, 1.0f, 0.0f},
        {10.0f, 0.0f, -3.0f, 0.0f, 0.0f, 1.0f, 0.5f},
        {10.0f, 0.0f, -3.0f, 0.0f, 0.0f, 1.0f, 1.0f}
    };

    GPUDeviceScene device_scene = upload_gpu_scene(scene);
    GPURay* device_rays = nullptr;
    GPUTraversalResult* device_results = nullptr;

    try {
        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&device_rays),
                rays.size() * sizeof(GPURay)
            ),
            "Allocating moving-sphere test rays"
        );
        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&device_results),
                rays.size() * sizeof(GPUTraversalResult)
            ),
            "Allocating moving-sphere test results"
        );
        check_cuda(
            cudaMemcpy(
                device_rays,
                rays.data(),
                rays.size() * sizeof(GPURay),
                cudaMemcpyHostToDevice
            ),
            "Copying moving-sphere test rays"
        );

        constexpr int threads_per_block = 32;
        const int ray_count = static_cast<int>(rays.size());
        const int blocks =
            (ray_count + threads_per_block - 1) /
            threads_per_block;

        moving_sphere_bvh_test_kernel<<<blocks, threads_per_block>>>(
            device_scene.bvh_nodes,
            device_scene.primitives,
            static_cast<int>(device_scene.bvh_node_count),
            static_cast<int>(device_scene.primitive_count),
            device_rays,
            device_results,
            ray_count
        );

        check_cuda(
            cudaGetLastError(),
            "Launching moving-sphere test kernel"
        );
        check_cuda(
            cudaDeviceSynchronize(),
            "Running moving-sphere test kernel"
        );

        std::vector<GPUTraversalResult> results(rays.size());
        check_cuda(
            cudaMemcpy(
                results.data(),
                device_results,
                results.size() * sizeof(GPUTraversalResult),
                cudaMemcpyDeviceToHost
            ),
            "Copying moving-sphere test results"
        );

        for (size_t i = 0; i < rays.size(); ++i) {
            const GPURay& gpu_ray = rays[i];
            const Ray cpu_ray(
                Point3(
                    gpu_ray.origin_x,
                    gpu_ray.origin_y,
                    gpu_ray.origin_z
                ),
                Vec3(
                    gpu_ray.direction_x,
                    gpu_ray.direction_y,
                    gpu_ray.direction_z
                ),
                gpu_ray.time
            );

            HitRecord cpu_hit;
            const bool cpu_did_hit = world.hit(
                cpu_ray,
                Interval(0.001, 100.0),
                cpu_hit
            );
            const GPUTraversalResult& gpu_hit = results[i];

            if (
                !cpu_did_hit ||
                !gpu_hit.hit ||
                std::fabs(cpu_hit.t - gpu_hit.t) > 1e-4 ||
                std::fabs(cpu_hit.p.x() - gpu_hit.position_x) > 1e-4 ||
                std::fabs(cpu_hit.p.y() - gpu_hit.position_y) > 1e-4 ||
                std::fabs(cpu_hit.p.z() - gpu_hit.position_z) > 1e-4
            ) {
                throw std::runtime_error(
                    "CPU/GPU moving-sphere intersection mismatch at ray time " +
                    std::to_string(gpu_ray.time) + "."
                );
            }
        }

        check_cuda(
            cudaFree(device_rays),
            "Freeing moving-sphere test rays"
        );
        device_rays = nullptr;
        check_cuda(
            cudaFree(device_results),
            "Freeing moving-sphere test results"
        );
        device_results = nullptr;
        free_gpu_scene(device_scene);
    } catch (...) {
        if (device_rays != nullptr) {
            cudaFree(device_rays);
        }
        if (device_results != nullptr) {
            cudaFree(device_results);
        }
        free_gpu_scene(device_scene);
        throw;
    }

    std::cout
        << "[PASS] Moving sphere at ray times 0, 0.5, and 1\n";
}

// --------------------------------------------------
// GPU constant-medium test structures.
// --------------------------------------------------

struct GPUMediumTestInput {
    GPURay ray;
    GPUMedium medium;

    float t_min;
    float t_max;

    unsigned int seed;

    int expected_hit;
    int expected_seed_change;
};

struct GPUMediumTestResult {
    int hit;
    int is_medium;
    int material_index;
    int primitive_index;

    float t;

    unsigned int final_seed;
};


// --------------------------------------------------
// GPU constant-medium test kernel.
// --------------------------------------------------

__global__ void gpu_medium_test_kernel(
    const GPUMediumTestInput* tests,
    const GPUPrimitive* boundary_primitives,
    int boundary_primitive_count,
    GPUMediumTestResult* results,
    int test_count
) {
    const int index =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= test_count) {
        return;
    }

    const GPUMediumTestInput& test = tests[index];

    unsigned int seed = test.seed;

    const GPUSceneHit scene_hit = gpu_scene_hit(
        nullptr,
        nullptr,
        &test.medium,
        boundary_primitives,
        0,
        0,
        1,
        boundary_primitive_count,
        test.ray,
        test.t_min,
        test.t_max,
        seed
    );

    GPUMediumTestResult result{};

    result.hit = scene_hit.hit.hit;
    result.is_medium = scene_hit.is_medium;
    result.material_index = scene_hit.material_index;
    result.primitive_index = scene_hit.hit.primitive_index;
    result.t = scene_hit.hit.t;
    result.final_seed = seed;

    results[index] = result;
}

void run_gpu_medium_boundary_conversion_tests() {
    const auto material = make_shared<Lambertian>(
        Color(0.8, 0.8, 0.8)
    );

    auto sphere_list = make_shared<HittableList>();
    sphere_list->add(make_shared<Sphere>(
        Point3(0, 0, 0),
        1.0,
        material
    ));

    const std::vector<shared_ptr<Hittable>> boundaries = {
        make_shared<Quad>(
            Point3(-1, -1, 0),
            Vec3(2, 0, 0),
            Vec3(0, 2, 0),
            material
        ),
        make_shared<Triangle>(
            Point3(-1, -1, 0),
            Point3(1, -1, 0),
            Point3(0, 1, 0),
            material
        ),
        make_shared<Sphere>(Point3(0, 0, 0), 1.0, material),
        sphere_list,
        make_shared<Cone>(Point3(0, 0, 0), 1.0, 2.0, material),
        make_shared<Cylinder>(Point3(0, 0, 0), 1.0, 2.0, material),
        make_shared<Hyperboloid>(Point3(0, 0, 0), 1.0, 2.0, material),
        make_shared<HyperbolicParaboloid>(
            Point3(0, 0, 0), 1.0, 2.0, material
        ),
        make_shared<Torus>(Point3(0, 0, 0), 1.0, 0.25, material),
        make_shared<BohemianDome>(Point3(0, 0, 0), 1.0, material),
        make_shared<ChairSurface>(
            Point3(0, 0, 0), 1.0, 1.0, 1.0, material
        ),
        make_shared<KummerSurface>(
            Point3(0, 0, 0), 1.0, 1.0, material
        ),
        make_shared<RomanSurface>(
            Point3(0, 0, 0), 1.0, material
        ),
        make_shared<GoursatSurface>(
            Point3(0, 0, 0), 1.0, 1.0, 1.0, 1.0, material
        ),
        make_shared<TangleCube>(Point3(0, 0, 0), 1.0, material)
    };

    const GPUPrimitiveType expected_types[] = {
        GPUPrimitiveType::Quad,
        GPUPrimitiveType::Triangle,
        GPUPrimitiveType::Sphere,
        GPUPrimitiveType::Sphere,
        GPUPrimitiveType::Cone,
        GPUPrimitiveType::Cylinder,
        GPUPrimitiveType::Hyperboloid,
        GPUPrimitiveType::HyperbolicParaboloid,
        GPUPrimitiveType::Torus,
        GPUPrimitiveType::BohemianDome,
        GPUPrimitiveType::ChairSurface,
        GPUPrimitiveType::KummerSurface,
        GPUPrimitiveType::RomanSurface,
        GPUPrimitiveType::GoursatSurface,
        GPUPrimitiveType::TangleCube
    };

    const int expected_boundary_counts[] = {
        1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    };

    for (size_t i = 0; i < boundaries.size(); ++i) {
        GPUScene scene;
        ConstantMedium medium(
            boundaries[i],
            1.0,
            Color(0.8, 0.8, 0.8)
        );

        const GPUMedium gpu_medium =
            add_medium_to_gpu_scene(scene, medium);

        if (
            gpu_medium.boundary_count !=
            expected_boundary_counts[i]
        ) {
            throw std::runtime_error(
                "GPU medium boundary conversion produced an "
                "unexpected primitive count."
            );
        }

        if (gpu_medium.boundary_count > 0) {
            if (
                scene.medium_boundary_primitives.size() !=
                    static_cast<size_t>(gpu_medium.boundary_count) ||
                scene.medium_boundary_primitives[0].type !=
                    expected_types[i]
            ) {
                throw std::runtime_error(
                    "GPU medium boundary conversion changed the "
                    "primitive type."
                );
            }
        } else if (gpu_medium.radius != 1.0f) {
            throw std::runtime_error(
                "GPU sphere medium boundary conversion failed."
            );
        }
    }

    std::cout
        << "[PASS] All built-in primitive types convert as medium boundaries\n";
}


// --------------------------------------------------
// GPU constant-medium tests.
// --------------------------------------------------

void run_gpu_medium_tests() {
    run_gpu_medium_boundary_conversion_tests();

    constexpr unsigned int initial_seed = 12345u;

    constexpr float high_density_neg_inverse = -0.001f;
    constexpr float low_density_neg_inverse = -10000.0f;

    constexpr int medium_material_index = 7;

    const GPUMedium high_density_medium{
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        0,
        0,
        high_density_neg_inverse,
        medium_material_index
    };

    const GPUMedium low_density_medium{
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        0,
        0,
        low_density_neg_inverse,
        medium_material_index
    };

    GPUMedium moving_sphere_medium = high_density_medium;
    moving_sphere_medium.center_velocity_x = 2.0f;

    auto box_material = make_shared<Lambertian>(
        Color(0.8, 0.8, 0.8)
    );

    shared_ptr<Hittable> transformed_box = make_shared<BvhNode>(
        *box(
            Point3(-1, -1, -1),
            Point3(1, 1, 1),
            box_material
        )
    );

    transformed_box = make_shared<RotateY>(
        transformed_box,
        30.0
    );

    transformed_box = make_shared<Translate>(
        transformed_box,
        Vec3(4, 0, 0)
    );

    ConstantMedium box_medium_object(
        transformed_box,
        1000.0,
        Color(0.9, 0.95, 1.0)
    );

    GPUScene box_medium_scene{};
    GPUMedium box_medium = add_medium_to_gpu_scene(
        box_medium_scene,
        box_medium_object
    );

    if (box_medium.boundary_count != 6) {
        throw std::runtime_error(
            "Transformed GPU box medium should contain six faces."
        );
    }

    box_medium.material_index = medium_material_index;

    auto cylinder_boundary = make_shared<Cylinder>(
        Point3(0, 0, 0),
        1.0,
        2.0,
        box_material
    );
    ConstantMedium cylinder_medium_object(
        cylinder_boundary,
        1000.0,
        Color(0.9, 0.95, 1.0)
    );
    GPUMedium cylinder_medium = add_medium_to_gpu_scene(
        box_medium_scene,
        cylinder_medium_object
    );
    cylinder_medium.material_index = medium_material_index;

    auto torus_boundary = make_shared<Torus>(
        Point3(0, 0, 0),
        1.0,
        0.25,
        box_material
    );
    ConstantMedium torus_medium_object(
        torus_boundary,
        1000.0,
        Color(0.9, 0.95, 1.0)
    );
    GPUMedium torus_medium = add_medium_to_gpu_scene(
        box_medium_scene,
        torus_medium_object
    );
    torus_medium.material_index = medium_material_index;

    shared_ptr<Hittable> rotated_sphere = make_shared<Sphere>(
        Point3(1, 0, 0),
        1.0,
        box_material
    );

    rotated_sphere = make_shared<RotateY>(
        rotated_sphere,
        90.0
    );

    rotated_sphere = make_shared<Translate>(
        rotated_sphere,
        Vec3(4, 0, 0)
    );

    ConstantMedium sphere_medium_object(
        rotated_sphere,
        1000.0,
        Color(0.9, 0.95, 1.0)
    );

    GPUScene sphere_medium_scene{};
    GPUMedium sphere_medium = add_medium_to_gpu_scene(
        sphere_medium_scene,
        sphere_medium_object
    );

    sphere_medium.material_index = medium_material_index;

    const std::vector<std::string> test_names = {
        "Medium event from outside sphere",
        "Medium event from inside sphere",
        "Ray misses medium boundary",
        "Ray interval ends before medium",
        "Medium event inside clipped ray interval",
        "Free-flight distance exceeds medium",
        "Medium event inside transformed box",
        "Medium event inside cylinder boundary",
        "Medium event inside torus boundary",
        "Medium event inside transformed sphere",
        "Moving-sphere medium boundary at ray time 1"
    };

    const std::vector<GPUMediumTestInput> tests = {
        // 1. Outside sphere.
        // Sphere entry is at t=2. High density makes an event
        // overwhelmingly likely before the ray exits.
        {
            GPURay{
                0.0f, 0.0f, -3.0f,
                0.0f, 0.0f, 1.0f
            },
            high_density_medium,
            0.001f,
            100.0f,
            initial_seed,
            1,
            1
        },

        // 2. Ray begins inside the sphere.
        // The available volume extends from t=0 to t=1.
        {
            GPURay{
                0.0f, 0.0f, 0.0f,
                1.0f, 0.0f, 0.0f
            },
            high_density_medium,
            0.001f,
            100.0f,
            initial_seed,
            1,
            1
        },

        // 3. Ray misses the sphere entirely.
        // No free-flight sample should be consumed.
        {
            GPURay{
                0.0f, 0.0f, -3.0f,
                0.0f, 2.0f, 1.0f
            },
            high_density_medium,
            0.001f,
            100.0f,
            initial_seed,
            0,
            0
        },

        // 4. Ray interval ends before reaching the sphere.
        // The medium must not produce an event.
        {
            GPURay{
                0.0f, 0.0f, -3.0f,
                0.0f, 0.0f, 1.0f
            },
            high_density_medium,
            0.001f,
            1.5f,
            initial_seed,
            0,
            0
        },

        // 5. Ray interval begins before the sphere and ends
        // inside it. A high-density event should occur within
        // the clipped interval.
        {
            GPURay{
                0.0f, 0.0f, -3.0f,
                0.0f, 0.0f, 1.0f
            },
            high_density_medium,
            0.001f,
            2.5f,
            initial_seed,
            1,
            1
        },

        // 6. Low density makes the sampled free-flight distance
        // much larger than the sphere's available path length.
        {
            GPURay{
                0.0f, 0.0f, -3.0f,
                0.0f, 0.0f, 1.0f
            },
            low_density_medium,
            0.001f,
            100.0f,
            initial_seed,
            0,
            1
        },

        // The ray passes through the center of the rotated and translated box.
        {
            GPURay{
                4.0f, 0.0f, -3.0f,
                0.0f, 0.0f, 1.0f
            },
            box_medium,
            0.001f,
            100.0f,
            initial_seed,
            1,
            1
        },
        {
            GPURay{
                0.0f, 1.0f, -3.0f,
                0.0f, 0.0f, 1.0f
            },
            cylinder_medium,
            0.001f,
            100.0f,
            initial_seed,
            1,
            1
        },
        {
            GPURay{
                -3.0f, 0.0f, 0.0f,
                1.0f, 0.0f, 0.0f
            },
            torus_medium,
            0.001f,
            100.0f,
            initial_seed,
            1,
            1
        },

        // The rotated sphere center is (0, 0, -1), then translated to (4, 0, -1).
        {
            GPURay{
                4.0f, 0.0f, -4.0f,
                0.0f, 0.0f, 1.0f
            },
            sphere_medium,
            0.001f,
            100.0f,
            initial_seed,
            1,
            1
        },

        // The sphere center has moved two units along x at ray time 1.
        {
            GPURay{
                2.0f, 0.0f, -3.0f,
                0.0f, 0.0f, 1.0f,
                1.0f
            },
            moving_sphere_medium,
            0.001f,
            100.0f,
            initial_seed,
            1,
            1
        }
    };

    const int test_count = static_cast<int>(tests.size());

    GPUMediumTestInput* device_tests = nullptr;
    GPUPrimitive* device_boundary_primitives = nullptr;
    GPUMediumTestResult* device_results = nullptr;

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_tests),
            test_count * sizeof(GPUMediumTestInput)
        ),
        "Allocating medium test inputs"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_boundary_primitives),
            box_medium_scene.medium_boundary_primitives.size() *
                sizeof(GPUPrimitive)
        ),
        "Allocating medium boundary primitives"
    );

    check_cuda(
        cudaMemcpy(
            device_boundary_primitives,
            box_medium_scene.medium_boundary_primitives.data(),
            box_medium_scene.medium_boundary_primitives.size() *
                sizeof(GPUPrimitive),
            cudaMemcpyHostToDevice
        ),
        "Copying medium boundary primitives"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            test_count * sizeof(GPUMediumTestResult)
        ),
        "Allocating medium test results"
    );

    check_cuda(
        cudaMemcpy(
            device_tests,
            tests.data(),
            test_count * sizeof(GPUMediumTestInput),
            cudaMemcpyHostToDevice
        ),
        "Copying medium test inputs"
    );

    constexpr int threads_per_block = 32;

    const int blocks =
        (test_count + threads_per_block - 1) /
        threads_per_block;

    gpu_medium_test_kernel<<<blocks, threads_per_block>>>(
        device_tests,
        device_boundary_primitives,
        static_cast<int>(
            box_medium_scene.medium_boundary_primitives.size()
        ),
        device_results,
        test_count
    );

    check_cuda(
        cudaGetLastError(),
        "Launching medium test kernel"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Synchronizing medium test kernel"
    );

    std::vector<GPUMediumTestResult> results(test_count);

    check_cuda(
        cudaMemcpy(
            results.data(),
            device_results,
            test_count * sizeof(GPUMediumTestResult),
            cudaMemcpyDeviceToHost
        ),
        "Copying medium test results"
    );

    bool all_passed = true;

    for (int i = 0; i < test_count; i++) {
        const GPUMediumTestResult& result = results[i];
        const GPUMediumTestInput& test = tests[i];

        const bool hit_matches =
            result.hit == test.expected_hit;

        const bool medium_matches =
            !test.expected_hit ||
            result.is_medium == 1;

        const bool material_matches =
            !test.expected_hit ||
            result.material_index == medium_material_index;

        const bool seed_changed =
            result.final_seed != test.seed;

        const bool seed_matches =
            static_cast<int>(seed_changed) ==
            test.expected_seed_change;

        const bool finite_t =
            !test.expected_hit ||
            std::isfinite(result.t);

        const bool passed =
            hit_matches &&
            medium_matches &&
            material_matches &&
            seed_matches &&
            finite_t;

        if (!passed) {
            all_passed = false;

            std::cout
                << "[FAIL] " << test_names[i]
                << " | hit=" << result.hit
                << " expected=" << test.expected_hit
                << " | is_medium=" << result.is_medium
                << " | material_index=" << result.material_index
                << " | t=" << result.t
                << " | seed_changed=" << seed_changed
                << " expected=" << test.expected_seed_change
                << '\n';
        } else {
            std::cout
                << "[PASS] " << test_names[i]
                << " | t=" << result.t
                << '\n';
        }
    }

    check_cuda(
        cudaFree(device_tests),
        "Freeing medium test inputs"
    );

    check_cuda(
        cudaFree(device_boundary_primitives),
        "Freeing medium boundary primitives"
    );

    check_cuda(
        cudaFree(device_results),
        "Freeing medium test results"
    );

    if (!all_passed) {
        throw std::runtime_error(
            "One or more GPU constant-medium tests failed."
        );
    }

    std::cout << "All GPU constant-medium tests passed.\n";
}

void run_gpu_triangle_intersection_tests() {
    // --------------------------------------------------
    // 1. Construct two CPU triangles.
    // --------------------------------------------------

    auto material_a = make_shared<Lambertian>(
        Color(0.05, 0.65, 0.25)
    );

    auto material_b = make_shared<Lambertian>(
        Color(0.65, 0.15, 0.05)
    );

    Triangle triangle_a(
        Point3(140, 60, 300),
        Point3(220, 60, 300),
        Point3(180, 140, 300),
        material_a
    );

    Triangle triangle_b(
        Point3(140, 60, 350),
        Point3(220, 60, 350),
        Point3(180, 140, 350),
        material_b
    );

    const Triangle* cpu_triangles[] = {
        &triangle_a,
        &triangle_b
    };

    // --------------------------------------------------
    // 2. Convert triangles to GPU primitives.
    // --------------------------------------------------

    std::vector<GPUPrimitive> host_primitives;

    host_primitives.push_back(
        convert_triangle_to_gpu(triangle_a, 0)
    );

    host_primitives.push_back(
        convert_triangle_to_gpu(triangle_b, 1)
    );

    // --------------------------------------------------
    // 3. Construct test rays.
    // --------------------------------------------------

    const std::vector<std::string> test_names = {
        "Front-facing intersection",
        "Back-face intersection",
        "Triangle edge intersection",
        "Outside-triangle miss",
        "Parallel-ray miss",
        "Closest hit between two triangles"
    };

    const std::vector<GPUTriangleTestInput> tests = {
        // Front-facing:
        {
            GPURay{
                180, 100, 200,
                0, 0, 1
            },
            0.001f,
            1000.0f,
            1
        },

        // Back-face:
        {
            GPURay{
                180, 100, 400,
                0, 0, -1
            },
            0.001f,
            1000.0f,
            1
        },

        // Edge:
        {
            GPURay{
                180, 60, 200,
                0, 0, 1
            },
            0.001f,
            1000.0f,
            1
        },

        // Inside the triangle's bounding box,
        // but outside the actual triangle.
        {
            GPURay{
                145, 130, 200,
                0, 0, 1
            },
            0.001f,
            1000.0f,
            1
        },

        // Parallel to the triangle's plane.
        {
            GPURay{
                180, 100, 200,
                1, 0, 0
            },
            0.001f,
            1000.0f,
            1
        },

        // Both triangles intersect the ray.
        // Triangle A must be selected.
        {
            GPURay{
                180, 100, 200,
                0, 0, 1
            },
            0.001f,
            1000.0f,
            2
        }
    };

    const int test_count = static_cast<int>(tests.size());

    // --------------------------------------------------
    // 4. Allocate GPU memory.
    // --------------------------------------------------

    GPUPrimitive* device_primitives = nullptr;
    GPUTriangleTestInput* device_tests = nullptr;
    GPUTriangleTestResult* device_results = nullptr;

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_primitives),
            host_primitives.size() * sizeof(GPUPrimitive)
        ),
        "Allocating Triangle test primitives"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_tests),
            test_count * sizeof(GPUTriangleTestInput)
        ),
        "Allocating Triangle test inputs"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            test_count * sizeof(GPUTriangleTestResult)
        ),
        "Allocating Triangle test results"
    );

    // --------------------------------------------------
    // 5. Copy test data to the GPU.
    // --------------------------------------------------

    check_cuda(
        cudaMemcpy(
            device_primitives,
            host_primitives.data(),
            host_primitives.size() * sizeof(GPUPrimitive),
            cudaMemcpyHostToDevice
        ),
        "Copying Triangle test primitives"
    );

    check_cuda(
        cudaMemcpy(
            device_tests,
            tests.data(),
            test_count * sizeof(GPUTriangleTestInput),
            cudaMemcpyHostToDevice
        ),
        "Copying Triangle test inputs"
    );

    // --------------------------------------------------
    // 6. Execute GPU intersection tests.
    // --------------------------------------------------

    constexpr int threads_per_block = 32;

    const int blocks =
        (test_count + threads_per_block - 1) /
        threads_per_block;

    triangle_intersection_test_kernel<<<
        blocks,
        threads_per_block
    >>>(
        device_primitives,
        device_tests,
        device_results,
        test_count
    );

    check_cuda(
        cudaGetLastError(),
        "Launching Triangle intersection test kernel"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Executing Triangle intersection test kernel"
    );

    // --------------------------------------------------
    // 7. Copy GPU results back to CPU.
    // --------------------------------------------------

    std::vector<GPUTriangleTestResult> gpu_results(
        test_count
    );

    check_cuda(
        cudaMemcpy(
            gpu_results.data(),
            device_results,
            test_count * sizeof(GPUTriangleTestResult),
            cudaMemcpyDeviceToHost
        ),
        "Copying Triangle intersection results"
    );

    // --------------------------------------------------
    // 8. Compare GPU results against CPU intersections.
    // --------------------------------------------------

    constexpr double tolerance = 1e-4;

    int hit_mismatches = 0;
    int primitive_mismatches = 0;
    int distance_mismatches = 0;
    int position_mismatches = 0;
    int normal_mismatches = 0;

    std::cout
        << "\n========================================\n"
        << "CPU / GPU TRIANGLE INTERSECTION TEST\n"
        << "========================================\n";

    for (int i = 0; i < test_count; i++) {
        const GPUTriangleTestInput& test = tests[i];
        const GPUTriangleTestResult& gpu = gpu_results[i];

        Point3 origin(
            test.ray.origin_x,
            test.ray.origin_y,
            test.ray.origin_z
        );

        Vec3 direction(
            test.ray.direction_x,
            test.ray.direction_y,
            test.ray.direction_z
        );

        Ray cpu_ray(origin, direction);

        bool cpu_hit = false;
        int cpu_primitive_index = -1;

        real cpu_closest_t = test.t_max;

        HitRecord cpu_record;

        for (int j = 0; j < test.primitive_count; j++) {
            HitRecord candidate_record;

            if (
                cpu_triangles[j]->hit(
                    cpu_ray,
                    Interval(test.t_min, cpu_closest_t),
                    candidate_record
                )
            ) {
                cpu_hit = true;
                cpu_closest_t = candidate_record.t;
                cpu_primitive_index = j;
                cpu_record = candidate_record;
            }
        }

        bool test_failed = false;

        if (static_cast<int>(cpu_hit) != gpu.hit) {
            hit_mismatches++;
            test_failed = true;
        }

        if (cpu_hit && gpu.hit) {
            if (cpu_primitive_index != gpu.primitive_index) {
                primitive_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_closest_t) - gpu.t
                ) > tolerance
            ) {
                distance_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.p.x()) -
                    gpu.position_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.y()) -
                    gpu.position_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.z()) -
                    gpu.position_z
                ) > tolerance
            ) {
                position_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.normal.x()) -
                    gpu.normal_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.y()) -
                    gpu.normal_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.z()) -
                    gpu.normal_z
                ) > tolerance
            ) {
                normal_mismatches++;
                test_failed = true;
            }
        }

        std::cout
            << (test_failed ? "[FAIL] " : "[PASS] ")
            << test_names[i]
            << '\n';

        if (test_failed) {
            std::cout
                << "  CPU hit: " << cpu_hit
                << "\n  GPU hit: " << gpu.hit
                << "\n  CPU primitive: "
                << cpu_primitive_index
                << "\n  GPU primitive: "
                << gpu.primitive_index
                << "\n  CPU t: " << cpu_closest_t
                << "\n  GPU t: " << gpu.t
                << '\n';
        }
    }

    // --------------------------------------------------
    // 9. Print comparison summary.
    // --------------------------------------------------

    const int total_mismatches =
        hit_mismatches +
        primitive_mismatches +
        distance_mismatches +
        position_mismatches +
        normal_mismatches;

    std::cout
        << "\nHit/miss mismatches: " << hit_mismatches
        << "\nPrimitive mismatches: " << primitive_mismatches
        << "\nDistance mismatches: " << distance_mismatches
        << "\nPosition mismatches: " << position_mismatches
        << "\nNormal mismatches: " << normal_mismatches
        << "\nTotal mismatches: "
        << total_mismatches << " / " << test_count
        << '\n';

    // --------------------------------------------------
    // 10. Release GPU memory.
    // --------------------------------------------------

    check_cuda(
        cudaFree(device_primitives),
        "Freeing Triangle test primitives"
    );

    check_cuda(
        cudaFree(device_tests),
        "Freeing Triangle test inputs"
    );

    check_cuda(
        cudaFree(device_results),
        "Freeing Triangle test results"
    );

    if (total_mismatches != 0) {
        throw std::runtime_error(
            "CPU/GPU Triangle intersection tests failed."
        );
    }
}

void run_gpu_cone_intersection_tests() {
    // --------------------------------------------------
    // 1. Construct a CPU Cone.
    // --------------------------------------------------

    auto cone_material = make_shared<Lambertian>(
        Color(0.65, 0.15, 0.05)
    );

    Cone cone(
        Point3(0, 0, 0),
        1.0,
        2.0,
        cone_material
    );

    const Cone* cpu_cones[] = {
        &cone
    };

    // --------------------------------------------------
    // 2. Convert the Cone to a GPU primitive.
    // --------------------------------------------------

    std::vector<GPUPrimitive> host_primitives;

    host_primitives.push_back(
        convert_cone_to_gpu(cone, 0)
    );

    // --------------------------------------------------
    // 3. Construct the test rays.
    // --------------------------------------------------

    const std::vector<std::string> test_names = {
        "Front-facing intersection",
        "Far-side / back-face intersection",
        "Near root clipped, farther root valid",
        "Cone miss",
        "Tangent intersection",
        "Linear-degenerate intersection"
    };

    const std::vector<GPUConeTestInput> tests = {
        // Front-facing:
        // Cone equation: x^2 + z^2 - 0.25*y^2 = 0.
        // At y=1 and x=0.5, z = +/-0.5.
        {
            GPURay{
                0.5f, 1.0f, -3.0f,
                0.0f, 0.0f, 1.0f
            },
            0.001f,
            100.0f,
            1
        },

        // Far-side:
        // Exclude the near root at t=2.5.
        // The farther root at t=3.5 must be selected.
        {
            GPURay{
                0.5f, 1.0f, -3.0f,
                0.0f, 0.0f, 1.0f
            },
            3.1f,
            100.0f,
            1
        },

        // Clipping:
        // The nearer root is below the Cone's base.
        // The farther root is at the top boundary y=2.
        {
            GPURay{
                0.0f, -3.0f, -1.0f,
                0.0f, 1.0f, 0.4f
            },
            0.001f,
            100.0f,
            1
        },

        // Miss:
        // The ray passes outside the Cone.
        {
            GPURay{
                2.0f, 1.0f, -3.0f,
                0.0f, 0.0f, 1.0f
            },
            0.001f,
            100.0f,
            1
        },

        // Tangent:
        // At x=1 and y=2, the ray touches the Cone at z=0.
        {
            GPURay{
                1.0f, 2.0f, -3.0f,
                0.0f, 0.0f, 1.0f
            },
            0.001f,
            100.0f,
            1
        },

        // Linear-degenerate:
        // a = dx^2 + dz^2 - 0.25*dy^2
        //   = 0.25 - 0.25
        //   = 0
        //
        // The resulting linear equation has t=1.5.
        {
            GPURay{
                -1.0f, -1.0f, 0.0f,
                0.5f, 1.0f, 0.0f
            },
            0.001f,
            100.0f,
            1
        }
    };

    const int test_count = static_cast<int>(tests.size());

    // --------------------------------------------------
    // 4. Allocate GPU memory.
    // --------------------------------------------------

    GPUPrimitive* device_primitives = nullptr;
    GPUConeTestInput* device_tests = nullptr;
    GPUConeTestResult* device_results = nullptr;

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_primitives),
            host_primitives.size() * sizeof(GPUPrimitive)
        ),
        "Allocating Cone test primitives"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_tests),
            test_count * sizeof(GPUConeTestInput)
        ),
        "Allocating Cone test inputs"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            test_count * sizeof(GPUConeTestResult)
        ),
        "Allocating Cone test results"
    );

    // --------------------------------------------------
    // 5. Copy test data to the GPU.
    // --------------------------------------------------

    check_cuda(
        cudaMemcpy(
            device_primitives,
            host_primitives.data(),
            host_primitives.size() * sizeof(GPUPrimitive),
            cudaMemcpyHostToDevice
        ),
        "Copying Cone test primitives"
    );

    check_cuda(
        cudaMemcpy(
            device_tests,
            tests.data(),
            test_count * sizeof(GPUConeTestInput),
            cudaMemcpyHostToDevice
        ),
        "Copying Cone test inputs"
    );

    // --------------------------------------------------
    // 6. Execute GPU intersection tests.
    // --------------------------------------------------

    constexpr int threads_per_block = 32;

    const int blocks =
        (test_count + threads_per_block - 1) /
        threads_per_block;

    cone_intersection_test_kernel<<<
        blocks,
        threads_per_block
    >>>(
        device_primitives,
        device_tests,
        device_results,
        test_count
    );

    check_cuda(
        cudaGetLastError(),
        "Launching Cone intersection test kernel"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Executing Cone intersection test kernel"
    );

    // --------------------------------------------------
    // 7. Copy GPU results back to the CPU.
    // --------------------------------------------------

    std::vector<GPUConeTestResult> gpu_results(
        test_count
    );

    check_cuda(
        cudaMemcpy(
            gpu_results.data(),
            device_results,
            test_count * sizeof(GPUConeTestResult),
            cudaMemcpyDeviceToHost
        ),
        "Copying Cone intersection results"
    );

    // --------------------------------------------------
    // 8. Compare GPU results against CPU intersections.
    // --------------------------------------------------

    constexpr double tolerance = 1e-4;

    int hit_mismatches = 0;
    int primitive_mismatches = 0;
    int distance_mismatches = 0;
    int position_mismatches = 0;
    int normal_mismatches = 0;

    std::cout
        << "\n========================================\n"
        << "CPU / GPU CONE INTERSECTION TEST\n"
        << "========================================\n";

    for (int i = 0; i < test_count; i++) {
        const GPUConeTestInput& test = tests[i];
        const GPUConeTestResult& gpu = gpu_results[i];

        Point3 origin(
            test.ray.origin_x,
            test.ray.origin_y,
            test.ray.origin_z
        );

        Vec3 direction(
            test.ray.direction_x,
            test.ray.direction_y,
            test.ray.direction_z
        );

        Ray cpu_ray(origin, direction);

        bool cpu_hit = false;
        int cpu_primitive_index = -1;

        real cpu_closest_t = test.t_max;

        HitRecord cpu_record;

        for (int j = 0; j < test.primitive_count; j++) {
            HitRecord candidate_record;

            if (
                cpu_cones[j]->hit(
                    cpu_ray,
                    Interval(test.t_min, cpu_closest_t),
                    candidate_record
                )
            ) {
                cpu_hit = true;
                cpu_closest_t = candidate_record.t;
                cpu_primitive_index = j;
                cpu_record = candidate_record;
            }
        }

        bool test_failed = false;

        if (static_cast<int>(cpu_hit) != gpu.hit) {
            hit_mismatches++;
            test_failed = true;
        }

        if (cpu_hit && gpu.hit) {
            if (cpu_primitive_index != gpu.primitive_index) {
                primitive_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_closest_t) - gpu.t
                ) > tolerance
            ) {
                distance_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.p.x()) -
                    gpu.position_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.y()) -
                    gpu.position_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.z()) -
                    gpu.position_z
                ) > tolerance
            ) {
                position_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.normal.x()) -
                    gpu.normal_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.y()) -
                    gpu.normal_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.z()) -
                    gpu.normal_z
                ) > tolerance
            ) {
                normal_mismatches++;
                test_failed = true;
            }
        }

        std::cout
            << (test_failed ? "[FAIL] " : "[PASS] ")
            << test_names[i]
            << '\n';

        if (test_failed) {
            std::cout
                << "  CPU hit: " << cpu_hit
                << "\n  GPU hit: " << gpu.hit
                << "\n  CPU primitive: "
                << cpu_primitive_index
                << "\n  GPU primitive: "
                << gpu.primitive_index
                << "\n  CPU t: " << cpu_closest_t
                << "\n  GPU t: " << gpu.t
                << '\n';

            if (cpu_hit && gpu.hit) {
                std::cout
                    << "  CPU position: "
                    << cpu_record.p.x() << ", "
                    << cpu_record.p.y() << ", "
                    << cpu_record.p.z()
                    << "\n  GPU position: "
                    << gpu.position_x << ", "
                    << gpu.position_y << ", "
                    << gpu.position_z
                    << "\n  CPU normal: "
                    << cpu_record.normal.x() << ", "
                    << cpu_record.normal.y() << ", "
                    << cpu_record.normal.z()
                    << "\n  GPU normal: "
                    << gpu.normal_x << ", "
                    << gpu.normal_y << ", "
                    << gpu.normal_z
                    << '\n';
            }
        }
    }

    // --------------------------------------------------
    // 9. Print comparison summary.
    // --------------------------------------------------

    const int total_mismatches =
        hit_mismatches +
        primitive_mismatches +
        distance_mismatches +
        position_mismatches +
        normal_mismatches;

    std::cout
        << "\nHit/miss mismatches: "
        << hit_mismatches
        << "\nPrimitive mismatches: "
        << primitive_mismatches
        << "\nDistance mismatches: "
        << distance_mismatches
        << "\nPosition mismatches: "
        << position_mismatches
        << "\nNormal mismatches: "
        << normal_mismatches
        << "\nTotal mismatches: "
        << total_mismatches
        << " / " << test_count
        << '\n';

    // --------------------------------------------------
    // 10. Release GPU memory.
    // --------------------------------------------------

    check_cuda(
        cudaFree(device_primitives),
        "Freeing Cone test primitives"
    );

    check_cuda(
        cudaFree(device_tests),
        "Freeing Cone test inputs"
    );

    check_cuda(
        cudaFree(device_results),
        "Freeing Cone test results"
    );

    if (total_mismatches != 0) {
        throw std::runtime_error(
            "CPU/GPU Cone intersection tests failed."
        );
    }
}

void run_gpu_cone_bvh_intersection_tests() {
    // --------------------------------------------------
    // 1. Construct an isolated CPU Cone scene.
    // --------------------------------------------------

    auto cone_material = make_shared<Lambertian>(
        Color(0.65, 0.15, 0.05)
    );

    auto cone = make_shared<Cone>(
        Point3(180, 0, 300),
        60.0,
        120.0,
        cone_material
    );

    HittableList cone_world;
    cone_world.add(cone);

    // --------------------------------------------------
    // 2. Build a GPU BVH containing only this Cone.
    // --------------------------------------------------

    GPUScene host_scene = build_gpu_scene_from_list(cone_world);

    if (host_scene.primitives.size() != 1) {
        throw std::runtime_error(
            "Expected exactly one Cone in the isolated BVH test scene."
        );
    }

    GPUDeviceScene device_scene = upload_gpu_scene(host_scene);

    // --------------------------------------------------
    // 3. Construct targeted rays.
    //
    // The original direct-test rays are scaled by 60
    // and translated to the Cone's world-space position.
    // --------------------------------------------------

    const std::vector<std::string> test_names = {
        "Front-facing intersection through BVH",
        "Far-side intersection through BVH",
        "Near root clipped, farther root valid through BVH",
        "Cone miss through BVH",
        "Tangent intersection through BVH",
        "Linear-degenerate intersection through BVH"
    };

    const std::vector<GPUConeTestInput> tests = {
        // Front-facing:
        {
            GPURay{
                210.0f, 60.0f, 120.0f,
                0.0f, 0.0f, 1.0f
            },
            0.001f,
            1000.0f,
            1
        },

        // Far-side:
        // Near intersection is t=150.
        // Far intersection is t=210.
        {
            GPURay{
                210.0f, 60.0f, 120.0f,
                0.0f, 0.0f, 1.0f
            },
            186.0f,
            1000.0f,
            1
        },

        // Near root is below the Cone's base.
        // Far root is at the Cone's top boundary.
        {
            GPURay{
                180.0f, -180.0f, 240.0f,
                0.0f, 1.0f, 0.4f
            },
            0.001f,
            1000.0f,
            1
        },

        // Miss:
        // This ray is outside the Cone's bounding box.
        {
            GPURay{
                300.0f, 60.0f, 120.0f,
                0.0f, 0.0f, 1.0f
            },
            0.001f,
            1000.0f,
            1
        },

        // Tangent intersection at the upper edge.
        {
            GPURay{
                240.0f, 120.0f, 120.0f,
                0.0f, 0.0f, 1.0f
            },
            0.001f,
            1000.0f,
            1
        },

        // Linear-degenerate intersection.
        {
            GPURay{
                120.0f, -60.0f, 300.0f,
                0.5f, 1.0f, 0.0f
            },
            0.001f,
            1000.0f,
            1
        }
    };

    const int test_count = static_cast<int>(tests.size());

    // --------------------------------------------------
    // 4. Allocate GPU test memory.
    // --------------------------------------------------

    GPUConeTestInput* device_tests = nullptr;
    GPUTraversalResult* device_results = nullptr;

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_tests),
            test_count * sizeof(GPUConeTestInput)
        ),
        "Allocating Cone BVH test inputs"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            test_count * sizeof(GPUTraversalResult)
        ),
        "Allocating Cone BVH test results"
    );

    // --------------------------------------------------
    // 5. Copy test inputs to the GPU.
    // --------------------------------------------------

    check_cuda(
        cudaMemcpy(
            device_tests,
            tests.data(),
            test_count * sizeof(GPUConeTestInput),
            cudaMemcpyHostToDevice
        ),
        "Copying Cone BVH test inputs"
    );

    // --------------------------------------------------
    // 6. Execute the GPU BVH tests.
    // --------------------------------------------------

    constexpr int threads_per_block = 32;

    const int blocks =
        (test_count + threads_per_block - 1) /
        threads_per_block;

    cone_bvh_intersection_test_kernel<<<
        blocks,
        threads_per_block
    >>>(
        device_scene.bvh_nodes,
        device_scene.primitives,
        static_cast<int>(device_scene.bvh_node_count),
        static_cast<int>(device_scene.primitive_count),
        device_tests,
        device_results,
        test_count
    );

    check_cuda(
        cudaGetLastError(),
        "Launching Cone BVH intersection tests"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Executing Cone BVH intersection tests"
    );

    // --------------------------------------------------
    // 7. Copy GPU results back to the CPU.
    // --------------------------------------------------

    std::vector<GPUTraversalResult> gpu_results(test_count);

    check_cuda(
        cudaMemcpy(
            gpu_results.data(),
            device_results,
            test_count * sizeof(GPUTraversalResult),
            cudaMemcpyDeviceToHost
        ),
        "Copying Cone BVH test results"
    );

    // --------------------------------------------------
    // 8. Compare BVH results against CPU intersections.
    // --------------------------------------------------

    constexpr double tolerance = 1e-4;

    int hit_mismatches = 0;
    int primitive_mismatches = 0;
    int distance_mismatches = 0;
    int position_mismatches = 0;
    int normal_mismatches = 0;
    int stack_overflows = 0;

    std::cout
        << "\n========================================\n"
        << "CPU / GPU CONE BVH INTERSECTION TEST\n"
        << "========================================\n";

    for (int i = 0; i < test_count; i++) {
        const GPUConeTestInput& test = tests[i];
        const GPUTraversalResult& gpu = gpu_results[i];

        Point3 origin(
            test.ray.origin_x,
            test.ray.origin_y,
            test.ray.origin_z
        );

        Vec3 direction(
            test.ray.direction_x,
            test.ray.direction_y,
            test.ray.direction_z
        );

        Ray cpu_ray(origin, direction);

        HitRecord cpu_record;

        const bool cpu_hit = cone_world.hit(
            cpu_ray,
            Interval(test.t_min, test.t_max),
            cpu_record
        );

        bool test_failed = false;

        if (static_cast<int>(cpu_hit) != gpu.hit) {
            hit_mismatches++;
            test_failed = true;
        }

        if (gpu.stack_overflow) {
            stack_overflows++;
            test_failed = true;
        }

        if (cpu_hit && gpu.hit) {
            // The isolated BVH contains exactly one primitive.
            if (gpu.primitive_index < 0) {
                primitive_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.t) - gpu.t
                ) > tolerance
            ) {
                distance_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.p.x()) -
                    gpu.position_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.y()) -
                    gpu.position_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.z()) -
                    gpu.position_z
                ) > tolerance
            ) {
                position_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.normal.x()) -
                    gpu.normal_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.y()) -
                    gpu.normal_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.z()) -
                    gpu.normal_z
                ) > tolerance
            ) {
                normal_mismatches++;
                test_failed = true;
            }
        }

        std::cout
            << (test_failed ? "[FAIL] " : "[PASS] ")
            << test_names[i]
            << '\n';

        if (test_failed) {
            std::cout
                << "  CPU hit: " << cpu_hit
                << "\n  GPU hit: " << gpu.hit
                << "\n  GPU primitive: " << gpu.primitive_index
                << "\n  CPU t: "
                << (cpu_hit ? cpu_record.t : -1.0)
                << "\n  GPU t: " << gpu.t
                << "\n  Stack overflow: " << gpu.stack_overflow
                << '\n';
        }
    }

    // --------------------------------------------------
    // 9. Print test summary.
    // --------------------------------------------------

    const int total_mismatches =
        hit_mismatches +
        primitive_mismatches +
        distance_mismatches +
        position_mismatches +
        normal_mismatches +
        stack_overflows;

    std::cout
        << "\nHit/miss mismatches: " << hit_mismatches
        << "\nPrimitive mismatches: " << primitive_mismatches
        << "\nDistance mismatches: " << distance_mismatches
        << "\nPosition mismatches: " << position_mismatches
        << "\nNormal mismatches: " << normal_mismatches
        << "\nBVH stack overflows: " << stack_overflows
        << "\nTotal mismatches: "
        << total_mismatches << " / " << test_count
        << '\n';

    // --------------------------------------------------
    // 10. Release GPU resources.
    // --------------------------------------------------

    check_cuda(
        cudaFree(device_tests),
        "Freeing Cone BVH test inputs"
    );

    check_cuda(
        cudaFree(device_results),
        "Freeing Cone BVH test results"
    );

    free_gpu_scene(device_scene);

    if (total_mismatches != 0) {
        throw std::runtime_error(
            "CPU/GPU Cone BVH intersection tests failed."
        );
    }
}

void run_gpu_triangle_bvh_intersection_tests() {
    // --------------------------------------------------
    // 1. Construct an isolated CPU Triangle scene.
    // --------------------------------------------------

    auto triangle_material = make_shared<Lambertian>(
        Color(0.05, 0.65, 0.25)
    );

    auto triangle = make_shared<Triangle>(
        Point3(140, 60, 300),
        Point3(220, 60, 300),
        Point3(180, 140, 300),
        triangle_material
    );

    HittableList triangle_world;
    triangle_world.add(triangle);

    // --------------------------------------------------
    // 2. Build a GPU BVH containing the Triangle.
    // --------------------------------------------------

    GPUScene host_scene = build_gpu_scene_from_list(
        triangle_world
    );

    if (host_scene.primitives.size() != 1) {
        throw std::runtime_error(
            "Expected exactly one Triangle in the isolated BVH test scene."
        );
    }

    GPUDeviceScene device_scene = upload_gpu_scene(host_scene);

    // --------------------------------------------------
    // 3. Construct targeted rays.
    // --------------------------------------------------

    const std::vector<std::string> test_names = {
        "Front-facing intersection through BVH",
        "Back-face intersection through BVH",
        "Triangle edge intersection through BVH",
        "Outside-triangle miss through BVH",
        "Parallel-ray miss through BVH"
    };

    const std::vector<GPUTriangleTestInput> tests = {
        // Front-facing:
        {
            GPURay{
                180, 100, 200,
                0, 0, 1
            },
            0.001f,
            1000.0f,
            1
        },

        // Back-face:
        {
            GPURay{
                180, 100, 400,
                0, 0, -1
            },
            0.001f,
            1000.0f,
            1
        },

        // Edge:
        {
            GPURay{
                180, 60, 200,
                0, 0, 1
            },
            0.001f,
            1000.0f,
            1
        },

        // Within the bounding box, outside the triangle.
        {
            GPURay{
                145, 130, 200,
                0, 0, 1
            },
            0.001f,
            1000.0f,
            1
        },

        // Parallel to the triangle's plane.
        {
            GPURay{
                180, 100, 200,
                1, 0, 0
            },
            0.001f,
            1000.0f,
            1
        }
    };

    const int test_count = static_cast<int>(tests.size());

    // --------------------------------------------------
    // 4. Allocate GPU test memory.
    // --------------------------------------------------

    GPUTriangleTestInput* device_tests = nullptr;
    GPUTraversalResult* device_results = nullptr;

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_tests),
            test_count * sizeof(GPUTriangleTestInput)
        ),
        "Allocating Triangle BVH test inputs"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            test_count * sizeof(GPUTraversalResult)
        ),
        "Allocating Triangle BVH test results"
    );

    // --------------------------------------------------
    // 5. Copy test inputs to GPU.
    // --------------------------------------------------

    check_cuda(
        cudaMemcpy(
            device_tests,
            tests.data(),
            test_count * sizeof(GPUTriangleTestInput),
            cudaMemcpyHostToDevice
        ),
        "Copying Triangle BVH test inputs"
    );

    // --------------------------------------------------
    // 6. Execute GPU BVH tests.
    // --------------------------------------------------

    constexpr int threads_per_block = 32;

    const int blocks =
        (test_count + threads_per_block - 1) /
        threads_per_block;

    triangle_bvh_intersection_test_kernel<<<
        blocks,
        threads_per_block
    >>>(
        device_scene.bvh_nodes,
        device_scene.primitives,
        static_cast<int>(device_scene.bvh_node_count),
        static_cast<int>(device_scene.primitive_count),
        device_tests,
        device_results,
        test_count
    );

    check_cuda(
        cudaGetLastError(),
        "Launching Triangle BVH intersection tests"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Executing Triangle BVH intersection tests"
    );

    // --------------------------------------------------
    // 7. Copy results back to CPU.
    // --------------------------------------------------

    std::vector<GPUTraversalResult> gpu_results(test_count);

    check_cuda(
        cudaMemcpy(
            gpu_results.data(),
            device_results,
            test_count * sizeof(GPUTraversalResult),
            cudaMemcpyDeviceToHost
        ),
        "Copying Triangle BVH test results"
    );

    // --------------------------------------------------
    // 8. Compare BVH results against CPU intersections.
    // --------------------------------------------------

    constexpr double tolerance = 1e-4;

    int hit_mismatches = 0;
    int primitive_mismatches = 0;
    int distance_mismatches = 0;
    int position_mismatches = 0;
    int normal_mismatches = 0;
    int stack_overflows = 0;

    std::cout
        << "\n========================================\n"
        << "CPU / GPU TRIANGLE BVH INTERSECTION TEST\n"
        << "========================================\n";

    for (int i = 0; i < test_count; i++) {
        const GPUTriangleTestInput& test = tests[i];
        const GPUTraversalResult& gpu = gpu_results[i];

        Point3 origin(
            test.ray.origin_x,
            test.ray.origin_y,
            test.ray.origin_z
        );

        Vec3 direction(
            test.ray.direction_x,
            test.ray.direction_y,
            test.ray.direction_z
        );

        Ray cpu_ray(origin, direction);

        HitRecord cpu_record;

        const bool cpu_hit = triangle_world.hit(
            cpu_ray,
            Interval(test.t_min, test.t_max),
            cpu_record
        );

        bool test_failed = false;

        if (static_cast<int>(cpu_hit) != gpu.hit) {
            hit_mismatches++;
            test_failed = true;
        }

        if (gpu.stack_overflow) {
            stack_overflows++;
            test_failed = true;
        }

        if (cpu_hit && gpu.hit) {
            if (gpu.primitive_index < 0) {
                primitive_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.t) - gpu.t
                ) > tolerance
            ) {
                distance_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.p.x()) -
                    gpu.position_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.y()) -
                    gpu.position_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.z()) -
                    gpu.position_z
                ) > tolerance
            ) {
                position_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.normal.x()) -
                    gpu.normal_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.y()) -
                    gpu.normal_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.z()) -
                    gpu.normal_z
                ) > tolerance
            ) {
                normal_mismatches++;
                test_failed = true;
            }
        }

        std::cout
            << (test_failed ? "[FAIL] " : "[PASS] ")
            << test_names[i]
            << '\n';

        if (test_failed) {
            std::cout
                << "  CPU hit: " << cpu_hit
                << "\n  GPU hit: " << gpu.hit
                << "\n  GPU primitive: " << gpu.primitive_index
                << "\n  CPU t: "
                << (cpu_hit ? cpu_record.t : -1.0)
                << "\n  GPU t: " << gpu.t
                << "\n  Stack overflow: " << gpu.stack_overflow
                << '\n';
        }
    }

    // --------------------------------------------------
    // 9. Print comparison summary.
    // --------------------------------------------------

    const int total_mismatches =
        hit_mismatches +
        primitive_mismatches +
        distance_mismatches +
        position_mismatches +
        normal_mismatches +
        stack_overflows;

    std::cout
        << "\nHit/miss mismatches: " << hit_mismatches
        << "\nPrimitive mismatches: " << primitive_mismatches
        << "\nDistance mismatches: " << distance_mismatches
        << "\nPosition mismatches: " << position_mismatches
        << "\nNormal mismatches: " << normal_mismatches
        << "\nBVH stack overflows: " << stack_overflows
        << "\nTotal mismatches: "
        << total_mismatches << " / " << test_count
        << '\n';

    // --------------------------------------------------
    // 10. Release GPU resources.
    // --------------------------------------------------

    check_cuda(
        cudaFree(device_tests),
        "Freeing Triangle BVH test inputs"
    );

    check_cuda(
        cudaFree(device_results),
        "Freeing Triangle BVH test results"
    );

    free_gpu_scene(device_scene);

    if (total_mismatches != 0) {
        throw std::runtime_error(
            "CPU/GPU Triangle BVH intersection tests failed."
        );
    }
}

void run_gpu_torus_bvh_intersection_tests() {
    // --------------------------------------------------
    // 1. Construct an isolated CPU Torus scene.
    // --------------------------------------------------

    constexpr real major_radius = 40.0;
    constexpr real minor_radius = 10.0;

    const Point3 center(180, 100, 300);

    auto torus_material = make_shared<Lambertian>(
        Color(0.15, 0.55, 0.75)
    );

    auto torus = make_shared<Torus>(
        center,
        major_radius,
        minor_radius,
        torus_material
    );

    HittableList torus_world;
    torus_world.add(torus);

    // --------------------------------------------------
    // 2. Build and upload an isolated GPU BVH.
    // --------------------------------------------------

    GPUScene host_scene = build_gpu_scene_from_list(torus_world);

    if (host_scene.primitives.size() != 1) {
        throw std::runtime_error(
            "Expected exactly one Torus in the isolated BVH test scene."
        );
    }

    GPUDeviceScene device_scene = upload_gpu_scene(host_scene);

    // --------------------------------------------------
    // 3. Construct targeted rays.
    //
    // These reproduce the five direct Torus tests,
    // scaled by 20 and translated to the Torus center.
    //
    // Directions remain unchanged, so t values and
    // interval limits are scaled by 20.
    // --------------------------------------------------

    const std::vector<GPUTorusBvhTestCase> tests = {
        {
            "Four intersections, nearest root through BVH",
            GPURay{
                180.0f, 100.0f, 200.0f,
                0.0f, 0.0f, 1.0f
            },
            0.002f,
            2000.0f
        },
        {
            "Ray through Torus hole through BVH",
            GPURay{
                180.0f, 0.0f, 300.0f,
                0.0f, 1.0f, 0.0f
            },
            0.002f,
            2000.0f
        },
        {
            "Two intersections through BVH",
            GPURay{
                220.0f, 100.0f, 200.0f,
                0.0f, 0.0f, 1.0f
            },
            0.002f,
            2000.0f
        },
        {
            "Interval excludes nearest intersection through BVH",
            GPURay{
                180.0f, 100.0f, 200.0f,
                0.0f, 0.0f, 1.0f
            },
            60.0f,
            2000.0f
        },
        {
            "Ray misses Torus through BVH",
            GPURay{
                280.0f, 200.0f, 200.0f,
                0.0f, 0.0f, 1.0f
            },
            0.002f,
            2000.0f
        }
    };

    const int test_count = static_cast<int>(tests.size());

    // --------------------------------------------------
    // 4. Allocate GPU test memory.
    // --------------------------------------------------

    GPUTorusBvhTestCase* device_tests = nullptr;
    GPUTraversalResult* device_results = nullptr;

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_tests),
            test_count * sizeof(GPUTorusBvhTestCase)
        ),
        "Allocating Torus BVH test inputs"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            test_count * sizeof(GPUTraversalResult)
        ),
        "Allocating Torus BVH test results"
    );

    // --------------------------------------------------
    // 5. Copy test inputs to the GPU.
    // --------------------------------------------------

    check_cuda(
        cudaMemcpy(
            device_tests,
            tests.data(),
            test_count * sizeof(GPUTorusBvhTestCase),
            cudaMemcpyHostToDevice
        ),
        "Copying Torus BVH test inputs"
    );

    // --------------------------------------------------
    // 6. Execute GPU BVH tests.
    // --------------------------------------------------

    constexpr int threads_per_block = 32;

    const int blocks =
        (test_count + threads_per_block - 1) /
        threads_per_block;

    torus_bvh_intersection_test_kernel<<<
        blocks,
        threads_per_block
    >>>(
        device_scene.bvh_nodes,
        device_scene.primitives,
        static_cast<int>(device_scene.bvh_node_count),
        static_cast<int>(device_scene.primitive_count),
        device_tests,
        device_results,
        test_count
    );

    check_cuda(
        cudaGetLastError(),
        "Launching Torus BVH intersection tests"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Executing Torus BVH intersection tests"
    );

    // --------------------------------------------------
    // 7. Copy GPU results back to the CPU.
    // --------------------------------------------------

    std::vector<GPUTraversalResult> gpu_results(test_count);

    check_cuda(
        cudaMemcpy(
            gpu_results.data(),
            device_results,
            test_count * sizeof(GPUTraversalResult),
            cudaMemcpyDeviceToHost
        ),
        "Copying Torus BVH test results"
    );

    // --------------------------------------------------
    // 8. Compare GPU BVH results against CPU Torus hits.
    // --------------------------------------------------

    constexpr double tolerance = 1e-4;

    int hit_mismatches = 0;
    int primitive_mismatches = 0;
    int distance_mismatches = 0;
    int position_mismatches = 0;
    int normal_mismatches = 0;
    int stack_overflows = 0;

    std::cout
        << "\n========================================\n"
        << "CPU / GPU TORUS BVH INTERSECTION TEST\n"
        << "========================================\n";

    for (int i = 0; i < test_count; i++) {
        const GPUTorusBvhTestCase& test = tests[i];
        const GPUTraversalResult& gpu = gpu_results[i];

        const Point3 origin(
            test.ray.origin_x,
            test.ray.origin_y,
            test.ray.origin_z
        );

        const Vec3 direction(
            test.ray.direction_x,
            test.ray.direction_y,
            test.ray.direction_z
        );

        const Ray cpu_ray(origin, direction);

        HitRecord cpu_record;

        const bool cpu_hit = torus_world.hit(
            cpu_ray,
            Interval(test.t_min, test.t_max),
            cpu_record
        );

        bool test_failed = false;

        if (static_cast<int>(cpu_hit) != gpu.hit) {
            hit_mismatches++;
            test_failed = true;
        }

        if (gpu.stack_overflow) {
            stack_overflows++;
            test_failed = true;
        }

        if (cpu_hit && gpu.hit) {
            if (gpu.primitive_index != 0) {
                primitive_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.t) - gpu.t
                ) > tolerance
            ) {
                distance_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.p.x()) -
                    gpu.position_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.y()) -
                    gpu.position_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.p.z()) -
                    gpu.position_z
                ) > tolerance
            ) {
                position_mismatches++;
                test_failed = true;
            }

            if (
                std::fabs(
                    static_cast<double>(cpu_record.normal.x()) -
                    gpu.normal_x
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.y()) -
                    gpu.normal_y
                ) > tolerance ||
                std::fabs(
                    static_cast<double>(cpu_record.normal.z()) -
                    gpu.normal_z
                ) > tolerance
            ) {
                normal_mismatches++;
                test_failed = true;
            }
        }

        std::cout
            << (test_failed ? "[FAIL] " : "[PASS] ")
            << test.name
            << '\n';

        if (test_failed) {
            std::cout
                << "  CPU hit: " << cpu_hit
                << "\n  GPU hit: " << gpu.hit
                << "\n  GPU primitive: " << gpu.primitive_index
                << "\n  CPU t: "
                << (cpu_hit ? cpu_record.t : -1.0)
                << "\n  GPU t: " << gpu.t
                << "\n  Stack overflow: " << gpu.stack_overflow
                << '\n';
        }
    }

    // --------------------------------------------------
    // 9. Print test summary.
    // --------------------------------------------------

    const int total_mismatches =
        hit_mismatches +
        primitive_mismatches +
        distance_mismatches +
        position_mismatches +
        normal_mismatches +
        stack_overflows;

    std::cout
        << "\nHit/miss mismatches: " << hit_mismatches
        << "\nPrimitive mismatches: " << primitive_mismatches
        << "\nDistance mismatches: " << distance_mismatches
        << "\nPosition mismatches: " << position_mismatches
        << "\nNormal mismatches: " << normal_mismatches
        << "\nBVH stack overflows: " << stack_overflows
        << "\nTotal mismatches: "
        << total_mismatches << " / " << test_count
        << '\n';

    // --------------------------------------------------
    // 10. Release GPU resources.
    // --------------------------------------------------

    check_cuda(
        cudaFree(device_tests),
        "Freeing Torus BVH test inputs"
    );

    check_cuda(
        cudaFree(device_results),
        "Freeing Torus BVH test results"
    );

    free_gpu_scene(device_scene);

    if (total_mismatches != 0) {
        throw std::runtime_error(
            "CPU/GPU Torus BVH intersection tests failed."
        );
    }
}

void run_gpu_quadric_shape_tests(
    const std::string& shape_name,
    const shared_ptr<Quadric>& shape,
    const std::vector<GPUQuadricTestCase>& test_cases
) {
    // --------------------------------------------------
    // 1. Construct an isolated CPU scene.
    // --------------------------------------------------

    HittableList world;
    world.add(shape);

    // --------------------------------------------------
    // 2. Build a GPU scene containing this one quadric.
    // --------------------------------------------------

    GPUScene host_scene = build_gpu_scene_from_list(world);

    if (host_scene.primitives.size() != 1) {
        throw std::runtime_error(
            shape_name +
            ": Expected exactly one GPU primitive."
        );
    }

    GPUDeviceScene device_scene = upload_gpu_scene(host_scene);

    const int test_count = static_cast<int>(test_cases.size());

    if (test_count == 0) {
        free_gpu_scene(device_scene);

        throw std::runtime_error(
            shape_name + ": No intersection tests supplied."
        );
    }

    // --------------------------------------------------
    // 3. Construct GPU test inputs.
    // --------------------------------------------------

    std::vector<GPUQuadricTestInput> host_tests;

    host_tests.reserve(test_count);

    for (const GPUQuadricTestCase& test : test_cases) {
        host_tests.push_back(GPUQuadricTestInput{
            test.ray,
            test.t_min,
            test.t_max
        });
    }

    // --------------------------------------------------
    // 4. Allocate GPU test memory.
    // --------------------------------------------------

    GPUQuadricTestInput* device_tests = nullptr;
    GPUQuadricTestResult* device_results = nullptr;

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_tests),
            test_count * sizeof(GPUQuadricTestInput)
        ),
        "Allocating quadric test inputs"
    );

    check_cuda(
        cudaMalloc(
            reinterpret_cast<void**>(&device_results),
            test_count * sizeof(GPUQuadricTestResult)
        ),
        "Allocating quadric test results"
    );

    // --------------------------------------------------
    // 5. Copy test inputs to the GPU.
    // --------------------------------------------------

    check_cuda(
        cudaMemcpy(
            device_tests,
            host_tests.data(),
            test_count * sizeof(GPUQuadricTestInput),
            cudaMemcpyHostToDevice
        ),
        "Copying quadric test inputs"
    );

    // --------------------------------------------------
    // 6. Execute direct and BVH GPU tests.
    // --------------------------------------------------

    constexpr int threads_per_block = 32;

    const int blocks =
        (test_count + threads_per_block - 1) /
        threads_per_block;

    quadric_intersection_test_kernel<<<
        blocks,
        threads_per_block
    >>>(
        device_scene.bvh_nodes,
        device_scene.primitives,
        static_cast<int>(device_scene.bvh_node_count),
        static_cast<int>(device_scene.primitive_count),
        device_tests,
        device_results,
        test_count
    );

    check_cuda(
        cudaGetLastError(),
        "Launching quadric intersection test kernel"
    );

    check_cuda(
        cudaDeviceSynchronize(),
        "Executing quadric intersection test kernel"
    );

    // --------------------------------------------------
    // 7. Copy GPU results back to the CPU.
    // --------------------------------------------------

    std::vector<GPUQuadricTestResult> gpu_results(test_count);

    check_cuda(
        cudaMemcpy(
            gpu_results.data(),
            device_results,
            test_count * sizeof(GPUQuadricTestResult),
            cudaMemcpyDeviceToHost
        ),
        "Copying quadric intersection results"
    );

    // --------------------------------------------------
    // 8. Compare CPU, direct GPU, and GPU BVH results.
    // --------------------------------------------------

    constexpr double tolerance = 1e-4;

    int direct_mismatches = 0;
    int bvh_mismatches = 0;
    int stack_overflows = 0;

    std::cout
        << "\n========================================\n"
        << "CPU / GPU " << shape_name << " TESTS\n"
        << "========================================\n";

    for (int i = 0; i < test_count; i++) {
        const GPUQuadricTestCase& test = test_cases[i];
        const GPUQuadricTestResult& gpu = gpu_results[i];

        Point3 origin(
            test.ray.origin_x,
            test.ray.origin_y,
            test.ray.origin_z
        );

        Vec3 direction(
            test.ray.direction_x,
            test.ray.direction_y,
            test.ray.direction_z
        );

        Ray cpu_ray(origin, direction);

        HitRecord cpu_record;

        const bool cpu_hit = shape->hit(
            cpu_ray,
            Interval(test.t_min, test.t_max),
            cpu_record
        );

        // Compare one GPU result against the CPU result.
        auto compare_result = [&](const GPUTraversalResult& result) {
            bool failed = false;

            if (static_cast<int>(cpu_hit) != result.hit) {
                failed = true;
            }

            if (result.stack_overflow) {
                stack_overflows++;
                failed = true;
            }

            if (cpu_hit && result.hit) {
                if (result.primitive_index != 0) {
                    failed = true;
                }

                if (
                    std::fabs(
                        static_cast<double>(cpu_record.t) - result.t
                    ) > tolerance
                ) {
                    failed = true;
                }

                if (
                    std::fabs(
                        static_cast<double>(cpu_record.p.x()) -
                        result.position_x
                    ) > tolerance ||
                    std::fabs(
                        static_cast<double>(cpu_record.p.y()) -
                        result.position_y
                    ) > tolerance ||
                    std::fabs(
                        static_cast<double>(cpu_record.p.z()) -
                        result.position_z
                    ) > tolerance
                ) {
                    failed = true;
                }

                if (
                    std::fabs(
                        static_cast<double>(cpu_record.normal.x()) -
                        result.normal_x
                    ) > tolerance ||
                    std::fabs(
                        static_cast<double>(cpu_record.normal.y()) -
                        result.normal_y
                    ) > tolerance ||
                    std::fabs(
                        static_cast<double>(cpu_record.normal.z()) -
                        result.normal_z
                    ) > tolerance
                ) {
                    failed = true;
                }
            }
            else if (!cpu_hit && result.primitive_index != -1) {
                failed = true;
            }

            return failed;
        };

        const bool direct_failed =
            compare_result(gpu.direct);

        const bool bvh_failed =
            compare_result(gpu.bvh);

        if (direct_failed) {
            direct_mismatches++;
        }

        if (bvh_failed) {
            bvh_mismatches++;
        }

        std::cout
            << (direct_failed || bvh_failed ? "[FAIL] " : "[PASS] ")
            << test.name
            << "\n  Direct GPU: "
            << (direct_failed ? "FAIL" : "PASS")
            << "\n  BVH GPU: "
            << (bvh_failed ? "FAIL" : "PASS")
            << '\n';

        if (direct_failed || bvh_failed) {
            std::cout
                << "  CPU hit: " << cpu_hit
                << "\n  Direct GPU hit: " << gpu.direct.hit
                << "\n  BVH GPU hit: " << gpu.bvh.hit
                << "\n  CPU t: "
                << (cpu_hit ? cpu_record.t : -1.0)
                << "\n  Direct GPU t: " << gpu.direct.t
                << "\n  BVH GPU t: " << gpu.bvh.t
                << "\n  Direct primitive: "
                << gpu.direct.primitive_index
                << "\n  BVH primitive: "
                << gpu.bvh.primitive_index
                << "\n  BVH stack overflow: "
                << gpu.bvh.stack_overflow
                << '\n';

            if (cpu_hit && gpu.direct.hit) {
                std::cout
                    << "  CPU position: "
                    << cpu_record.p.x() << ", "
                    << cpu_record.p.y() << ", "
                    << cpu_record.p.z()
                    << "\n  Direct GPU position: "
                    << gpu.direct.position_x << ", "
                    << gpu.direct.position_y << ", "
                    << gpu.direct.position_z
                    << "\n  CPU normal: "
                    << cpu_record.normal.x() << ", "
                    << cpu_record.normal.y() << ", "
                    << cpu_record.normal.z()
                    << "\n  Direct GPU normal: "
                    << gpu.direct.normal_x << ", "
                    << gpu.direct.normal_y << ", "
                    << gpu.direct.normal_z
                    << '\n';
            }
        }
    }

    // --------------------------------------------------
    // 9. Print summary.
    // --------------------------------------------------

    std::cout
        << "\nDirect GPU mismatches: "
        << direct_mismatches
        << "\nBVH GPU mismatches: "
        << bvh_mismatches
        << "\nBVH stack overflows: "
        << stack_overflows
        << "\nTotal tests: "
        << test_count
        << '\n';

    // --------------------------------------------------
    // 10. Release GPU resources.
    // --------------------------------------------------

    check_cuda(
        cudaFree(device_tests),
        "Freeing quadric test inputs"
    );

    check_cuda(
        cudaFree(device_results),
        "Freeing quadric test results"
    );

    free_gpu_scene(device_scene);

    if (
        direct_mismatches != 0 ||
        bvh_mismatches != 0 ||
        stack_overflows != 0
    ) {
        throw std::runtime_error(
            "CPU/GPU " + shape_name +
            " intersection tests failed."
        );
    }
}

void run_gpu_quadric_intersection_tests() {
    auto material = make_shared<Lambertian>(
        Color(0.65, 0.15, 0.05)
    );

    // ==================================================
    // CYLINDER
    // ==================================================

    auto cylinder = make_shared<Cylinder>(
        Point3(0, 0, 0),
        1.0,
        2.0,
        material
    );

    const std::vector<GPUQuadricTestCase> cylinder_tests = {
        {
            "Cylinder front-facing intersection",
            GPURay{0, 1, -3, 0, 0, 1},
            0.001f,
            100.0f
        },
        {
            "Cylinder far-side intersection",
            GPURay{0, 1, -3, 0, 0, 1},
            2.1f,
            100.0f
        },
        {
            "Cylinder near root clipped, farther root valid",
            GPURay{0, -3, -3, 0, 1, 1},
            0.001f,
            100.0f
        },
        {
            "Cylinder miss",
            GPURay{2, 1, -3, 0, 0, 1},
            0.001f,
            100.0f
        },
        {
            "Cylinder tangent intersection",
            GPURay{1, 1, -3, 0, 0, 1},
            0.001f,
            100.0f
        }
    };

    run_gpu_quadric_shape_tests(
        "CYLINDER",
        cylinder,
        cylinder_tests
    );

    // ==================================================
    // HYPERBOLOID
    // ==================================================

    auto hyperboloid = make_shared<Hyperboloid>(
        Point3(0, 0, 0),
        1.0,
        4.0,
        1.0,
        material
    );

    const std::vector<GPUQuadricTestCase> hyperboloid_tests = {
        {
            "Hyperboloid front-facing intersection",
            GPURay{0, 0, -3, 0, 0, 1},
            0.001f,
            100.0f
        },
        {
            "Hyperboloid far-side intersection",
            GPURay{0, 0, -3, 0, 0, 1},
            2.1f,
            100.0f
        },
        {
            "Hyperboloid miss",
            GPURay{3, 0, -3, 0, 0, 1},
            0.001f,
            100.0f
        },
        {
            "Hyperboloid tangent intersection",
            GPURay{1, 0, -3, 0, 0, 1},
            0.001f,
            100.0f
        },
        {
            "Hyperboloid linear-degenerate intersection",
            GPURay{-3, 0, 0, 1, 1, 0},
            0.001f,
            100.0f
        }
    };

    run_gpu_quadric_shape_tests(
        "HYPERBOLOID",
        hyperboloid,
        hyperboloid_tests
    );

    // ==================================================
    // HYPERBOLIC PARABOLOID
    // ==================================================

    auto hyperbolic_paraboloid =
        make_shared<HyperbolicParaboloid>(
            Point3(0, 0, 0),
            2.0,
            4.0,
            material
        );

    const std::vector<GPUQuadricTestCase> paraboloid_tests = {
        {
            "Hyperbolic paraboloid front-facing intersection",
            GPURay{0, -1, -1.5f, 0, 0, 1},
            0.001f,
            100.0f
        },
        {
            "Hyperbolic paraboloid farther root",
            GPURay{0, -1, -1.5f, 0, 0, 1},
            0.6f,
            100.0f
        },
        {
            "Hyperbolic paraboloid miss",
            GPURay{3, -1, -1.5f, 0, 0, 1},
            0.001f,
            100.0f
        },
        {
            "Hyperbolic paraboloid tangent intersection",
            GPURay{0, 0, -3, 0, 0, 1},
            0.001f,
            100.0f
        },
        {
            "Hyperbolic paraboloid linear-degenerate intersection",
            GPURay{-1, 0, 0, 1, 0, 1},
            0.001f,
            100.0f
        }
    };

    run_gpu_quadric_shape_tests(
        "HYPERBOLIC PARABOLOID",
        hyperbolic_paraboloid,
        paraboloid_tests
    );
}

void run_specular_path_parity_case(
    const std::string& name,
    const HittableList& world,
    const HittableList& lights,
    Camera& camera,
    const Color& expected
) {
    GPUDeviceScene device_scene{};
    GPUColor* device_pixel = nullptr;
    float* cpu_pixel = nullptr;

    try {
        camera.render_initialized(world, lights);

        int width = 0;
        int height = 0;
        int channels = 0;
        cpu_pixel = stbi_loadf(
            "cool.hdr",
            &width,
            &height,
            &channels,
            3
        );

        if (cpu_pixel == nullptr || width != 1 || height != 1) {
            throw std::runtime_error(
                "Could not read the CPU specular-path test pixel."
            );
        }

        const GPUScene host_scene =
            build_gpu_scene_from_list(world);
        device_scene = upload_gpu_scene(host_scene);

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&device_pixel),
                sizeof(GPUColor)
            ),
            "Allocating specular-path test pixel"
        );

        const GPUCamera gpu_camera = build_gpu_camera(camera);
        render_gpu_scene(gpu_camera, device_scene, device_pixel, 1);

        GPUColor gpu_pixel{};
        check_cuda(
            cudaMemcpy(
                &gpu_pixel,
                device_pixel,
                sizeof(GPUColor),
                cudaMemcpyDeviceToHost
            ),
            "Copying specular-path test pixel"
        );

        constexpr float tolerance = 4e-3f;
        const float expected_channels[3] = {
            static_cast<float>(expected.r()),
            static_cast<float>(expected.g()),
            static_cast<float>(expected.b())
        };
        const float gpu_channels[3] = {
            gpu_pixel.r,
            gpu_pixel.g,
            gpu_pixel.b
        };

        for (int channel = 0; channel < 3; ++channel) {
            if (
                !std::isfinite(cpu_pixel[channel]) ||
                !std::isfinite(gpu_channels[channel]) ||
                std::fabs(cpu_pixel[channel] - expected_channels[channel]) >
                    tolerance ||
                std::fabs(gpu_channels[channel] - expected_channels[channel]) >
                    tolerance
            ) {
                throw std::runtime_error(
                    "CPU/GPU specular path mismatch in " + name + "."
                );
            }
        }

        stbi_image_free(cpu_pixel);
        cpu_pixel = nullptr;

        check_cuda(
            cudaFree(device_pixel),
            "Freeing specular-path test pixel"
        );
        device_pixel = nullptr;

        free_gpu_scene(device_scene);
    } catch (...) {
        if (cpu_pixel != nullptr) {
            stbi_image_free(cpu_pixel);
        }
        if (device_pixel != nullptr) {
            cudaFree(device_pixel);
        }
        free_gpu_scene(device_scene);
        throw;
    }
}

void run_specular_path_parity_tests() {
    Camera camera;
    camera.config.aspect_ratio = 1.0;
    camera.config.image_width = 1;
    camera.config.samples_per_pixel = 1;
    camera.config.max_ray_bounces = 4;
    camera.config.vfov = 0.0;
    camera.config.lookfrom = Point3(0, 0, -3);
    camera.config.lookat = Point3(0, 0, 0);
    camera.config.background = Color(0.8, 0.6, 0.4);
    camera.initialize();

    HittableList lights;

    HittableList metal_world;
    const Color metal_albedo(0.25, 0.5, 0.75);
    metal_world.add(make_shared<Quad>(
        Point3(-10, -10, 0),
        Vec3(20, 0, 0),
        Vec3(0, 20, 0),
        make_shared<Metal>(metal_albedo, 0.0)
    ));

    run_specular_path_parity_case(
        "metal attenuation",
        metal_world,
        lights,
        camera,
        Color(
            metal_albedo.r() * camera.config.background.r(),
            metal_albedo.g() * camera.config.background.g(),
            metal_albedo.b() * camera.config.background.b()
        )
    );

    HittableList dielectric_world;
    dielectric_world.add(make_shared<Sphere>(
        Point3(0, 0, 0),
        1.0,
        make_shared<Dielectric>(1.0)
    ));

    run_specular_path_parity_case(
        "dielectric continuation through both boundaries",
        dielectric_world,
        lights,
        camera,
        camera.config.background
    );

    std::cout
        << "[PASS] CPU/GPU metal attenuation and dielectric path continuation\n";
}

void run_constant_medium_render_comparison() {
    constexpr int image_width = 128;
    constexpr int image_height = 128;
    constexpr int pixel_count = image_width * image_height;

    constexpr int samples_per_pixel = 256;
    constexpr int max_bounces = 8;

    GPUDeviceScene device_scene{};
    GPUColor* device_pixels = nullptr;
    float* cpu_pixels = nullptr;

    try {
        std::cout
            << "\n========================================\n"
            << "CONSTANT MEDIUM CPU / GPU COMPARISON\n"
            << "========================================\n";

        auto white = make_shared<Lambertian>(
            Color(0.73, 0.73, 0.73)
        );

        auto light = make_shared<DiffuseLight>(
            Color(20, 20, 20)
        );

        HittableList world;
        HittableList lights;

        // --------------------------------------------------
        // 1. Add the spherical medium.
        // --------------------------------------------------

        auto boundary = make_shared<Sphere>(
            Point3(0, 0, 0),
            2.0,
            white
        );

        world.add(make_shared<ConstantMedium>(
            boundary,
            0.8,
            Color(0.9, 0.95, 1.0)
        ));

        // --------------------------------------------------
        // 2. Add an area light behind the medium.
        // --------------------------------------------------

        const Point3 light_corner(-3, 3, 4);
        const Vec3 light_u(6, 0, 0);
        const Vec3 light_v(0, -6, 0);

        world.add(make_shared<Quad>(
            light_corner,
            light_u,
            light_v,
            light
        ));

        shared_ptr<Material> empty_material;

        lights.add(make_shared<Quad>(
            light_corner,
            light_u,
            light_v,
            empty_material
        ));

        // --------------------------------------------------
        // 3. Configure the CPU camera.
        // --------------------------------------------------

        Camera camera;

        camera.config.aspect_ratio = 1.0;
        camera.config.image_width = image_width;
        camera.config.samples_per_pixel = samples_per_pixel;
        camera.config.max_ray_bounces = max_bounces;

        camera.config.background = Color(0, 0, 0);

        camera.config.vfov = 40;

        camera.config.lookfrom = Point3(0, 0, -8);
        camera.config.lookat = Point3(0, 0, 0);
        camera.config.vup = Vec3(0, 1, 0);

        camera.config.defocus_angle = 0;

        camera.initialize();

        // --------------------------------------------------
        // 4. Build and upload the GPU scene.
        // --------------------------------------------------

        GPUScene host_scene =
            build_gpu_scene_from_list(world);

        if (host_scene.primitives.size() != 1 ||
            host_scene.media.size() != 1) {
            throw std::runtime_error(
                "Medium test scene should contain one light "
                "primitive and one medium."
            );
        }

        device_scene = upload_gpu_scene(host_scene);

        GPUCamera gpu_camera =
            build_gpu_camera(camera);

        std::cout
            << "GPU primitives: "
            << host_scene.primitives.size() << '\n'
            << "GPU media: "
            << host_scene.media.size() << '\n';

        // --------------------------------------------------
        // 5. Render the CPU reference.
        // --------------------------------------------------

        std::cout << "\nRendering CPU medium reference...\n";

        camera.render_initialized(world, lights);

        int cpu_width = 0;
        int cpu_height = 0;
        int cpu_channels = 0;

        cpu_pixels = stbi_loadf(
            "cool.hdr",
            &cpu_width,
            &cpu_height,
            &cpu_channels,
            3
        );

        if (cpu_pixels == nullptr) {
            throw std::runtime_error(
                "Could not load CPU medium HDR output."
            );
        }

        if (cpu_width != image_width ||
            cpu_height != image_height) {
            throw std::runtime_error(
                "CPU medium HDR dimensions are incorrect."
            );
        }

        // --------------------------------------------------
        // 6. Render the GPU image.
        // --------------------------------------------------

        std::cout << "\nRendering GPU medium comparison...\n";

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&device_pixels),
                pixel_count * sizeof(GPUColor)
            ),
            "Allocating medium comparison pixels"
        );

        std::vector<GPUColor> gpu_pixels(pixel_count);

        render_gpu_scene(
            gpu_camera,
            device_scene,
            device_pixels,
            pixel_count
        );

        check_cuda(
            cudaMemcpy(
                gpu_pixels.data(),
                device_pixels,
                pixel_count * sizeof(GPUColor),
                cudaMemcpyDeviceToHost
            ),
            "Copying medium comparison pixels"
        );

        // --------------------------------------------------
        // 7. Compare CPU and GPU images.
        // --------------------------------------------------

        double cpu_sum[3] = {0.0, 0.0, 0.0};
        double gpu_sum[3] = {0.0, 0.0, 0.0};

        double absolute_error_sum = 0.0;
        double squared_error_sum = 0.0;
        double max_absolute_error = 0.0;

        int invalid_pixels = 0;

        for (int i = 0; i < pixel_count; i++) {
            const float* cpu = &cpu_pixels[i * 3];

            const GPUColor& gpu = gpu_pixels[i];

            const float gpu_channels[3] = {
                gpu.r,
                gpu.g,
                gpu.b
            };

            bool valid = true;

            for (int channel = 0; channel < 3; channel++) {
                if (!std::isfinite(cpu[channel]) ||
                    !std::isfinite(gpu_channels[channel])) {
                    valid = false;
                    break;
                }
            }

            if (!valid) {
                invalid_pixels++;
                continue;
            }

            for (int channel = 0; channel < 3; channel++) {
                const double difference = std::fabs(
                    static_cast<double>(cpu[channel]) -
                    gpu_channels[channel]
                );

                cpu_sum[channel] += cpu[channel];
                gpu_sum[channel] += gpu_channels[channel];

                absolute_error_sum += difference;
                squared_error_sum += difference * difference;

                max_absolute_error =
                    std::max(max_absolute_error, difference);
            }
        }

        const int valid_pixels =
            pixel_count - invalid_pixels;

        if (valid_pixels == 0) {
            throw std::runtime_error(
                "Medium comparison produced no valid pixels."
            );
        }

        const int valid_channel_count = valid_pixels * 3;

        std::cout << std::fixed << std::setprecision(6);

        std::cout << "\nMedium comparison results:\n";

        std::cout
            << "Resolution: "
            << image_width << " x " << image_height << '\n';

        std::cout
            << "Samples per pixel: "
            << samples_per_pixel << '\n';

        std::cout << "\nAverage RGB:\n";

        std::cout
            << "CPU: "
            << cpu_sum[0] / valid_pixels << ", "
            << cpu_sum[1] / valid_pixels << ", "
            << cpu_sum[2] / valid_pixels << '\n';

        std::cout
            << "GPU: "
            << gpu_sum[0] / valid_pixels << ", "
            << gpu_sum[1] / valid_pixels << ", "
            << gpu_sum[2] / valid_pixels << '\n';

        std::cout << "\nImage-wide error:\n";

        std::cout
            << "Mean absolute error: "
            << absolute_error_sum / valid_channel_count << '\n';

        std::cout
            << "Root mean squared error: "
            << std::sqrt(
                squared_error_sum / valid_channel_count
            ) << '\n';

        std::cout
            << "Maximum absolute error: "
            << max_absolute_error << '\n';

        std::cout
            << "Invalid pixels: "
            << invalid_pixels << '\n';

        std::cout
            << "Valid pixels: "
            << valid_pixels << " / " << pixel_count << '\n';

        std::cout
            << "\nConstant-medium comparison completed.\n";

        // --------------------------------------------------
        // 8. Release resources.
        // --------------------------------------------------

        stbi_image_free(cpu_pixels);
        cpu_pixels = nullptr;

        check_cuda(
            cudaFree(device_pixels),
            "Freeing medium comparison pixels"
        );

        device_pixels = nullptr;

        free_gpu_scene(device_scene);
    }
    catch (...) {
        if (cpu_pixels != nullptr) {
            stbi_image_free(cpu_pixels);
        }

        if (device_pixels != nullptr) {
            cudaFree(device_pixels);
        }

        free_gpu_scene(device_scene);

        throw;
    }
}

int main(int argc, char* argv[]) {
    if (
        argc > 2 ||
        (argc == 2 && std::string(argv[1]) != "--medium-only")
    ) {
        std::cerr
            << "Usage: gpu_cpu_path_tracing_comparison_test "
            << "[--medium-only]\n";
        return 2;
    }

    GPUDeviceScene device_scene{};
    GPUColor* device_pixels = nullptr;
    float* cpu_pixels = nullptr;

    try {
        run_gpu_scene_graph_conversion_tests();
        run_gpu_texture_tests();
        run_gpu_sphere_light_tests();
        run_gpu_moving_sphere_tests();
        run_specular_path_parity_tests();

        if (argc == 2) {
            run_gpu_medium_tests();
            run_constant_medium_render_comparison();
            return 0;
        }

        constexpr int image_width = 256;
        constexpr int image_height = 256;
        constexpr int pixel_count = image_width * image_height;

        constexpr int samples_per_pixel = 1024;
        constexpr int max_bounces = 5;

        // --------------------------------------------------
        // 1. Construct the Cornell scene.
        // --------------------------------------------------

        auto red = make_shared<Lambertian>(
            Color(0.65, 0.05, 0.05)
        );

        auto white = make_shared<Lambertian>(
            Color(0.73, 0.73, 0.73)
        );

        auto green = make_shared<Lambertian>(
            Color(0.12, 0.45, 0.15)
        );

        auto light = make_shared<DiffuseLight>(
            Color(15, 15, 15)
        );

        HittableList world;
        HittableList lights;

        // --------------------------------------------------
        // Add all supported complex shapes to the scene.
        // --------------------------------------------------

        auto cone_material = make_shared<Lambertian>(
            Color(0.65, 0.15, 0.05)
        );

        auto cylinder_material = make_shared<Lambertian>(
            Color(0.05, 0.55, 0.65)
        );

        auto hyperboloid_material = make_shared<Lambertian>(
            Color(0.65, 0.35, 0.05)
        );

        auto hyperbolic_paraboloid_material =
            make_shared<Lambertian>(
                Color(0.45, 0.15, 0.65)
            );

        auto blue = make_shared<Lambertian>(
            Color(0.05, 0.15, 0.65)
        );

        auto yellow = make_shared<Lambertian>(
            Color(0.65, 0.45, 0.05)
        );

        world.add(make_shared<Cone>(
            Point3(140, 0, 220),
            45.0,
            100.0,
            cone_material
        ));

        world.add(make_shared<Cylinder>(
            Point3(415, 0, 220),
            35.0,
            110.0,
            cylinder_material
        ));

        world.add(make_shared<Hyperboloid>(
            Point3(280, 110, 310),
            30.0,
            140.0,
            0.7,
            hyperboloid_material
        ));

        world.add(make_shared<HyperbolicParaboloid>(
            Point3(280, 277, 470),
            15.0,
            400.0,
            hyperbolic_paraboloid_material
        ));

        world.add(make_shared<Sphere>(
            Point3(100, 50, 420),
            50,
            blue
        ));

        world.add(make_shared<Sphere>(
            Point3(455, 50, 420),
            50,
            yellow
        ));

        world.add(make_shared<Torus>(
            Point3(180, 100, 300),
            40.0,
            10.0,
            blue
        ));

        world.add(make_shared<Quad>(
            Point3(555, 0, 0),
            Vec3(0, 555, 0),
            Vec3(0, 0, 555),
            green
        ));

        world.add(make_shared<Quad>(
            Point3(0, 0, 0),
            Vec3(0, 555, 0),
            Vec3(0, 0, 555),
            red
        ));

        world.add(make_shared<Quad>(
            Point3(343, 554, 332),
            Vec3(-130, 0, 0),
            Vec3(0, 0, -105),
            light
        ));

        world.add(make_shared<Quad>(
            Point3(0, 0, 0),
            Vec3(555, 0, 0),
            Vec3(0, 0, 555),
            white
        ));

        world.add(make_shared<Quad>(
            Point3(555, 555, 555),
            Vec3(-555, 0, 0),
            Vec3(0, 0, -555),
            white
        ));

        world.add(make_shared<Quad>(
            Point3(0, 0, 555),
            Vec3(555, 0, 0),
            Vec3(0, 555, 0),
            white
        ));

        // The CPU light list contains the same light geometry.

        // Its material is intentionally null.
        shared_ptr<Material> empty_material;

        lights.add(make_shared<Quad>(
            Point3(343, 554, 332),
            Vec3(-130, 0, 0),
            Vec3(0, 0, -105),
            empty_material
        ));

        // --------------------------------------------------
        // 2. Configure the CPU camera.
        // --------------------------------------------------

        Camera camera;

        camera.config.aspect_ratio = 1.0;
        camera.config.image_width = image_width;
        camera.config.samples_per_pixel = samples_per_pixel;
        camera.config.max_ray_bounces = max_bounces;

        camera.config.background = Color(0, 0, 0);

        camera.config.vfov = 40;

        camera.config.lookfrom = Point3(278, 278, -800);
        camera.config.lookat = Point3(278, 278, 0);
        camera.config.vup = Vec3(0, 1, 0);

        camera.config.defocus_angle = 0;

        // Initialize once so both renderers use the same
        // initialized camera geometry.
        camera.initialize();

        // --------------------------------------------------
        // 3. Build and upload the GPU scene.
        // --------------------------------------------------

        GPUScene host_scene =
            build_gpu_scene_from_list(world);

       if (host_scene.primitives.size() != 13) {
            throw std::runtime_error(
                "Expected exactly thirteen GPU primitives."
            );
        }

        if (!host_scene.media.empty()) {
            throw std::runtime_error(
                "Cornell baseline should not contain constant media."
            );
        }

        device_scene = upload_gpu_scene(host_scene);

        const GPUBvhNode& root = host_scene.bvh_nodes[0];

        std::cout << "\nBVH ROOT BOUNDS:\n"
                << "Min: "
                << root.min_x << ", "
                << root.min_y << ", "
                << root.min_z << '\n'
                << "Max: "
                << root.max_x << ", "
                << root.max_y << ", "
                << root.max_z << '\n';

        std::cout << "\nGPU PRIMITIVE DATA:\n";

        for (size_t i = 0; i < host_scene.primitives.size(); i++) {
            const GPUPrimitive& p = host_scene.primitives[i];

            std::cout << "Primitive " << i
                    << ": type=" << static_cast<int>(p.type)
                    << ", bounds min=("
                    << p.min_x << ", "
                    << p.min_y << ", "
                    << p.min_z << "), max=("
                    << p.max_x << ", "
                    << p.max_y << ", "
                    << p.max_z << ")"
                    << ", parameters=[";

            for (int j = 0; j < 5; j++) {
                std::cout << p.parameters[j];

                if (j < 4) {
                    std::cout << ", ";
                }
            }

            std::cout << "]\n";
        }
        std::cout << "\nGPU BVH NODES:\n";

        for (size_t i = 0; i < host_scene.bvh_nodes.size(); i++) {
            const GPUBvhNode& node = host_scene.bvh_nodes[i];

            std::cout << "Node " << i
                    << ": min=("
                    << node.min_x << ", "
                    << node.min_y << ", "
                    << node.min_z << "), max=("
                    << node.max_x << ", "
                    << node.max_y << ", "
                    << node.max_z << ")"
                    << ", left=" << node.left_child
                    << ", right=" << node.right_child
                    << ", primitive_start=" << node.primitive_start
                    << ", primitive_count=" << node.primitive_count
                    << '\n';
        }

        std::cout << "\nTesting GPU BVH against linear intersection...\n";

        compare_gpu_bvh_to_linear(device_scene);

        std::cout << "\nTesting CPU/GPU sphere intersections...\n";

        run_gpu_sphere_intersection_tests();

        std::cout << "\nTesting GPU constant-medium intersections...\n";

        run_gpu_medium_tests();

        std::cout << "\nTesting CPU/GPU Triangle intersections...\n";

        run_gpu_triangle_intersection_tests();
        
        std::cout << "\nTesting CPU/GPU Cone intersections...\n";

        run_gpu_cone_intersection_tests();

        std::cout << "\nTesting CPU/GPU Cone BVH intersections...\n";

        run_gpu_cone_bvh_intersection_tests();

        std::cout << "\nTesting CPU/GPU Triangle BVH intersections...\n";

        run_gpu_triangle_bvh_intersection_tests();

        std::cout << "\nTesting CPU/GPU Torus BVH intersections...\n";

        run_gpu_torus_bvh_intersection_tests();

        std::cout << "\nTesting all remaining quartic BVH intersections...\n";
        run_gpu_quartic_bvh_intersection_tests();

        std::cout << "\nTesting CPU/GPU Cylinder, Hyperboloid, "
                << "and Hyperbolic Paraboloid intersections...\n";

        run_gpu_quadric_intersection_tests();

        GPUCamera gpu_camera =
            build_gpu_camera(camera);

        // --------------------------------------------------
        // 4. Render the CPU reference image.
        // --------------------------------------------------

        std::cout << "\nRendering CPU reference...\n";

        camera.render_initialized(world, lights);

        int cpu_width = 0;
        int cpu_height = 0;
        int cpu_channels = 0;

        cpu_pixels = stbi_loadf(
            "cool.hdr",
            &cpu_width,
            &cpu_height,
            &cpu_channels,
            3
        );

        if (cpu_pixels == nullptr) {
            throw std::runtime_error(
                "Could not load CPU HDR output: cool.hdr"
            );
        }

        if (
            cpu_width != image_width ||
            cpu_height != image_height
        ) {
            throw std::runtime_error(
                "CPU HDR dimensions do not match the test dimensions."
            );
        }

        // --------------------------------------------------
        // 5. Render the GPU image.
        // --------------------------------------------------

        std::cout << "\nRendering GPU comparison image...\n";

        check_cuda(
            cudaMalloc(
                reinterpret_cast<void**>(&device_pixels),
                pixel_count * sizeof(GPUColor)
            ),
            "Allocating GPU pixels"
        );

        std::vector<GPUColor> gpu_pixels(pixel_count);

        render_gpu_scene(
            gpu_camera,
            device_scene,
            device_pixels,
            pixel_count
        );

        check_cuda(
            cudaMemcpy(
                gpu_pixels.data(),
                device_pixels,
                pixel_count * sizeof(GPUColor),
                cudaMemcpyDeviceToHost
            ),
            "Copying GPU pixels"
        );

        // --------------------------------------------------
        // 6. Compare CPU and GPU floating-point results.
        // --------------------------------------------------

        double cpu_sum[3] = {0.0, 0.0, 0.0};
        double gpu_sum[3] = {0.0, 0.0, 0.0};

        double absolute_error_sum = 0.0;
        double squared_error_sum = 0.0;

        double max_absolute_error = 0.0;

        double cpu_luminance_sum = 0.0;
        double gpu_luminance_sum = 0.0;

        int invalid_pixels = 0;

        for (int i = 0; i < pixel_count; i++) {
            const float* cpu = &cpu_pixels[i * 3];
            const GPUColor& gpu = gpu_pixels[i];

            const float gpu_channels[3] = {
                gpu.r,
                gpu.g,
                gpu.b
            };

            bool valid = true;

            for (int channel = 0; channel < 3; channel++) {
                if (
                    !std::isfinite(cpu[channel]) ||
                    !std::isfinite(gpu_channels[channel])
                ) {
                    valid = false;
                    break;
                }
            }

            if (!valid) {
                invalid_pixels++;
                continue;
            }

            for (int channel = 0; channel < 3; channel++) {
                const double difference =
                    std::fabs(
                        static_cast<double>(cpu[channel]) -
                        gpu_channels[channel]
                    );

                cpu_sum[channel] += cpu[channel];
                gpu_sum[channel] += gpu_channels[channel];

                absolute_error_sum += difference;
                squared_error_sum += difference * difference;

                max_absolute_error =
                    std::max(max_absolute_error, difference);
            }

            cpu_luminance_sum +=
                0.2126 * cpu[0] +
                0.7152 * cpu[1] +
                0.0722 * cpu[2];

            gpu_luminance_sum +=
                0.2126 * gpu.r +
                0.7152 * gpu.g +
                0.0722 * gpu.b;
        }

        const int valid_channel_count =
            (pixel_count - invalid_pixels) * 3;

        if (valid_channel_count == 0) {
            throw std::runtime_error(
                "No valid pixels available for comparison."
            );
        }

        const double mean_absolute_error =
            absolute_error_sum / valid_channel_count;

        const double root_mean_squared_error =
            std::sqrt(
                squared_error_sum / valid_channel_count
            );

        std::cout << std::fixed << std::setprecision(6);

        std::cout << "\n========================================\n";
        std::cout << "CPU / GPU PATH-TRACING COMPARISON\n";
        std::cout << "========================================\n";

        std::cout
            << "Resolution: "
            << image_width << " x " << image_height << '\n';

        std::cout
            << "Samples per pixel: "
            << samples_per_pixel << '\n';

        std::cout
            << "Maximum bounces: "
            << max_bounces << '\n';

        std::cout << "\nAverage RGB:\n";

        std::cout
            << "CPU: "
            << cpu_sum[0] / pixel_count << ", "
            << cpu_sum[1] / pixel_count << ", "
            << cpu_sum[2] / pixel_count << '\n';

        std::cout
            << "GPU: "
            << gpu_sum[0] / pixel_count << ", "
            << gpu_sum[1] / pixel_count << ", "
            << gpu_sum[2] / pixel_count << '\n';

        std::cout << "\nAverage luminance:\n";

        std::cout
            << "CPU: "
            << cpu_luminance_sum / pixel_count << '\n';

        std::cout
            << "GPU: "
            << gpu_luminance_sum / pixel_count << '\n';

        std::cout << "\nImage-wide error:\n";

        std::cout
            << "Mean absolute error: "
            << mean_absolute_error << '\n';

        std::cout
            << "Root mean squared error: "
            << root_mean_squared_error << '\n';

        std::cout
            << "Maximum absolute error: "
            << max_absolute_error << '\n';

        std::cout
            << "Invalid pixels: "
            << invalid_pixels << '\n';

        std::cout
            << "Valid pixels: "
            << pixel_count - invalid_pixels
            << " / " << pixel_count << '\n';

        std::cout
            << "\nComparison completed. "
            << "CPU and GPU use independent random streams.\n";
        
        run_constant_medium_render_comparison();

        // --------------------------------------------------
        // 7. Release resources.
        // --------------------------------------------------

        stbi_image_free(cpu_pixels);
        cpu_pixels = nullptr;

        check_cuda(
            cudaFree(device_pixels),
            "Freeing GPU pixels"
        );

        device_pixels = nullptr;

        free_gpu_scene(device_scene);

        return invalid_pixels == 0 ? 0 : 1;
    }
    catch (const std::exception& error) {
        if (cpu_pixels != nullptr) {
            stbi_image_free(cpu_pixels);
        }

        if (device_pixels != nullptr) {
            cudaFree(device_pixels);
        }

        free_gpu_scene(device_scene);

        std::cerr << "\nERROR: " << error.what() << '\n';

        return 1;
    }
}

#include "triangle_mesh.cpp"