#ifndef GPU_TEXTURE_CUH
#define GPU_TEXTURE_CUH

#include <cmath>

#include "gpu_camera.h"
#include "gpu_scene.h"

struct GPUTextureContext {
    const GPUTexture* textures;
    int texture_count;

    const GPUTexturePixel* texture_pixels;
    int texture_pixel_count;

    const GPUPerlin* perlin_data;
    int perlin_count;
};

__device__ inline float gpu_perlin_interp(
    const GPUPerlin& perlin,
    float u,
    float v,
    float w,
    int i,
    int j,
    int k
) {
    const float uu = u * u * (3.0f - 2.0f * u);
    const float vv = v * v * (3.0f - 2.0f * v);
    const float ww = w * w * (3.0f - 2.0f * w);

    float accum = 0.0f;

    for (int di = 0; di < 2; ++di) {
        for (int dj = 0; dj < 2; ++dj) {
            for (int dk = 0; dk < 2; ++dk) {
                const int ix = perlin.perm_x[(i + di) & 255];
                const int iy = perlin.perm_y[(j + dj) & 255];
                const int iz = perlin.perm_z[(k + dk) & 255];
                const int vector_index = (ix ^ iy ^ iz) * 3;

                const float weight_x = u - di;
                const float weight_y = v - dj;
                const float weight_z = w - dk;

                const float blend_x =
                    di ? uu : 1.0f - uu;
                const float blend_y =
                    dj ? vv : 1.0f - vv;
                const float blend_z =
                    dk ? ww : 1.0f - ww;

                const float dot =
                    perlin.random_vectors[vector_index] * weight_x +
                    perlin.random_vectors[vector_index + 1] * weight_y +
                    perlin.random_vectors[vector_index + 2] * weight_z;

                accum += blend_x * blend_y * blend_z * dot;
            }
        }
    }

    return accum;
}

__device__ inline float gpu_perlin_noise(
    const GPUPerlin& perlin,
    float x,
    float y,
    float z
) {
    const int i = static_cast<int>(floorf(x));
    const int j = static_cast<int>(floorf(y));
    const int k = static_cast<int>(floorf(z));

    return gpu_perlin_interp(
        perlin,
        x - floorf(x),
        y - floorf(y),
        z - floorf(z),
        i,
        j,
        k
    );
}

__device__ inline float gpu_perlin_turbulence(
    const GPUPerlin& perlin,
    float x,
    float y,
    float z,
    int depth
) {
    float accum = 0.0f;
    float weight = 1.0f;

    for (int i = 0; i < depth; ++i) {
        accum += weight * gpu_perlin_noise(perlin, x, y, z);
        weight *= 0.5f;
        x *= 2.0f;
        y *= 2.0f;
        z *= 2.0f;
    }

    return fabsf(accum);
}

__device__ inline GPUVec3 gpu_texture_value(
    const GPUTextureContext& context,
    int texture_index,
    float u,
    float v,
    float x,
    float y,
    float z
) {
    for (int depth = 0; depth < context.texture_count; ++depth) {
        if (
            texture_index < 0 ||
            texture_index >= context.texture_count ||
            context.textures == nullptr
        ) {
            return GPUVec3{1.0f, 0.0f, 1.0f};
        }

        const GPUTexture& texture = context.textures[texture_index];

        if (texture.type == GPUTextureType::Checker) {
            const int cell_x =
                static_cast<int>(floorf(texture.scale * x));
            const int cell_y =
                static_cast<int>(floorf(texture.scale * y));
            const int cell_z =
                static_cast<int>(floorf(texture.scale * z));

            texture_index =
                ((cell_x + cell_y + cell_z) % 2 == 0)
                    ? texture.even_texture_index
                    : texture.odd_texture_index;
            continue;
        }

        if (texture.type == GPUTextureType::SolidColor) {
            return GPUVec3{
                texture.red,
                texture.green,
                texture.blue
            };
        }

        if (texture.type == GPUTextureType::Image) {
            if (
                texture.image_width <= 0 ||
                texture.image_height <= 0
            ) {
                return GPUVec3{0.0f, 1.0f, 1.0f};
            }

            const long long pixel_end =
                static_cast<long long>(texture.image_pixel_start) +
                static_cast<long long>(texture.image_width) *
                    texture.image_height;

            if (
                context.texture_pixels == nullptr ||
                texture.image_pixel_start < 0 ||
                pixel_end > context.texture_pixel_count
            ) {
                return GPUVec3{1.0f, 0.0f, 1.0f};
            }

            const float clamped_u = fminf(fmaxf(u, 0.0f), 1.0f);
            const float clamped_v =
                1.0f - fminf(fmaxf(v, 0.0f), 1.0f);

            int pixel_x = static_cast<int>(
                clamped_u * texture.image_width
            );
            int pixel_y = static_cast<int>(
                clamped_v * texture.image_height
            );

            pixel_x = pixel_x < 0
                ? 0
                : pixel_x >= texture.image_width
                    ? texture.image_width - 1
                    : pixel_x;
            pixel_y = pixel_y < 0
                ? 0
                : pixel_y >= texture.image_height
                    ? texture.image_height - 1
                    : pixel_y;

            const int pixel_index =
                texture.image_pixel_start +
                pixel_y * texture.image_width +
                pixel_x;

            const GPUTexturePixel& pixel =
                context.texture_pixels[pixel_index];

            return GPUVec3{
                pixel.red / 255.0f,
                pixel.green / 255.0f,
                pixel.blue / 255.0f
            };
        }

        if (texture.type == GPUTextureType::Noise) {
            if (
                context.perlin_data == nullptr ||
                texture.perlin_index < 0 ||
                texture.perlin_index >= context.perlin_count
            ) {
                return GPUVec3{1.0f, 0.0f, 1.0f};
            }

            const float noise = gpu_perlin_turbulence(
                context.perlin_data[texture.perlin_index],
                x,
                y,
                z,
                7
            );

            const float value =
                0.5f * (
                    1.0f +
                    sinf(texture.scale * z + 10.0f * noise)
                );

            return GPUVec3{value, value, value};
        }

        return GPUVec3{1.0f, 0.0f, 1.0f};
    }

    return GPUVec3{1.0f, 0.0f, 1.0f};
}

#endif
