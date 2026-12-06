#include "gpu_renderer.h"

#include <cuda_runtime.h>

#include <limits>
#include <stdexcept>
#include <string>

#include "gpu_render.cuh"
#include "gpu_scene.cuh"

namespace {
    /**
     * Checks CUDA runtime status code and checks if it needs to through an error.
     */
    void check_cuda_error(cudaError_t error, const char* operation) {
        if (error != cudaSuccess) {
            throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
        }
    }

    /**
     * Narrows size_t buffer/element count to int for kernel params.
     */
    int checked_count(size_t count, const char* name) {
        if (count > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error(std::string("GPU scene has too many ") + name + ".");
        }

        return static_cast<int>(count);
    }
}

/**
 * Uploads a GPU scene to GPU memory, launches a bunch of render scene multisample CUDA kernel over all image pixels, 
 * copies the rendered frame buffer back to host, cleans up GPU allocations, and returns flat RGB.
 */
std::vector<float> render_gpu_scene(const GPUScene& scene, const GPUCamera& camera) {
    if (camera.image_width <= 0 || camera.image_height <= 0) {
        throw std::invalid_argument("GPU camera dimensions must be positive.");
    }

    const size_t pixel_count = static_cast<size_t>(camera.image_width) * static_cast<size_t>(camera.image_height);
    std::vector<GPUColor> pixels(pixel_count);

    GPUDeviceScene device_scene = upload_gpu_scene(scene);
    GPUColor* device_pixels = nullptr;

    try {
        check_cuda_error(cudaMalloc(reinterpret_cast<void**>(&device_pixels), pixel_count * sizeof(GPUColor)), "cudaMalloc for GPU framebuffer failed");

        constexpr int threads_per_block = 256;
        const int block_count = static_cast<int>((pixel_count + threads_per_block - 1) / threads_per_block);

        gpu_render_scene_multisample<<<block_count, threads_per_block>>>(
            camera,
            device_scene.bvh_nodes,
            device_scene.primitives,
            device_scene.media,
            device_scene.medium_boundary_primitives,
            device_scene.materials,
            device_scene.light_indices,
            device_scene.textures,
            device_scene.texture_pixels,
            device_scene.perlin_data,
            checked_count(device_scene.bvh_node_count, "BVH nodes"),
            checked_count(device_scene.primitive_count, "primitives"),
            checked_count(device_scene.medium_count, "media"),
            checked_count(device_scene.medium_boundary_primitive_count, "medium boundaries"),
            checked_count(device_scene.material_count, "materials"),
            checked_count(device_scene.light_count, "lights"),
            checked_count(device_scene.texture_count, "textures"),
            checked_count(device_scene.texture_pixel_count, "texture pixels"),
            checked_count(device_scene.perlin_count, "Perlin textures"),
            device_pixels);

        check_cuda_error(cudaGetLastError(), "GPU render kernel launch failed");
        check_cuda_error(cudaDeviceSynchronize(), "GPU render kernel execution failed");
        check_cuda_error(cudaMemcpy(pixels.data(), device_pixels, pixel_count * sizeof(GPUColor), cudaMemcpyDeviceToHost), "GPU framebuffer copy failed");
        cudaError_t framebuffer_release_error = cudaFree(device_pixels);
        device_pixels = nullptr;
        check_cuda_error(framebuffer_release_error, "GPU framebuffer release failed");
        free_gpu_scene(device_scene);
    } catch (...) {
        if (device_pixels != nullptr) {
            cudaFree(device_pixels);
        }
        free_gpu_scene(device_scene);
        throw;
    }

    std::vector<float> hdr_pixels(pixel_count * 3);

    for (size_t i = 0; i < pixel_count; ++i) {
        hdr_pixels[3 * i] = pixels[i].r;
        hdr_pixels[3 * i + 1] = pixels[i].g;
        hdr_pixels[3 * i + 2] = pixels[i].b;
    }

    return hdr_pixels;
}
