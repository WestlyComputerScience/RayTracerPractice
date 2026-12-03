
#ifndef GPU_RENDER_CUH
#define GPU_RENDER_CUH

#include "gpu_camera.h"
#include "gpu_camera.cuh"
#include "gpu_traversal.cuh"
#include "gpu_material.cuh"
#include "gpu_random.cuh"

constexpr int GPU_MAX_PATH_DEPTH = 64;

// GPU-compatible pixel color.
struct GPUColor {
    float r;
    float g;
    float b;
};

struct GPUSceneHit {
    GPUTraversalResult hit;
    int material_index;
    int is_medium;
};

__device__ inline GPUTraversalResult gpu_medium_boundary_hit(
    const GPUPrimitive* primitives,
    int primitive_count,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max
) {
    GPUTraversalResult result{};
    result.t = ray_t_max;
    result.primitive_index = -1;
    result.stack_overflow = 0;

    if (primitives == nullptr || primitive_count <= 0) {
        return result;
    }

    for (int i = 0; i < primitive_count; ++i) {
        const GPUPrimitive& primitive = primitives[i];
        const GPURay local_ray =
            gpu_primitive_to_local_ray(primitive, ray);

        float hit_t;
        float hit_x;
        float hit_y;
        float hit_z;
        float normal_x;
        float normal_y;
        float normal_z;

        if (!gpu_primitive_hit(
            primitive,
            local_ray,
            ray_t_min,
            result.t,
            hit_t,
            hit_x,
            hit_y,
            hit_z,
            normal_x,
            normal_y,
            normal_z
        )) {
            continue;
        }

        gpu_primitive_point_to_world(
            primitive,
            hit_x,
            hit_y,
            hit_z
        );
        gpu_primitive_vector_to_world(
            primitive,
            normal_x,
            normal_z
        );

        result.t = hit_t;
        result.primitive_index = i;
        result.hit = 1;
        result.position_x = hit_x;
        result.position_y = hit_y;
        result.position_z = hit_z;
        result.normal_x = normal_x;
        result.normal_y = normal_y;
        result.normal_z = normal_z;
    }

    return result;
}

// Finds the nearest surface or constant-medium scattering event.
__device__ inline GPUSceneHit gpu_scene_hit(
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    const GPUMedium* media,
    const GPUPrimitive* medium_boundary_primitives,
    int node_count,
    int primitive_count,
    int medium_count,
    int medium_boundary_primitive_count,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    unsigned int& seed
) {
    GPUSceneHit result{};

    result.hit = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        ray,
        ray_t_min,
        ray_t_max
    );

    result.material_index = -1;
    result.is_medium = 0;

    if (result.hit.stack_overflow) {
        return result;
    }

    float closest_t = result.hit.hit
        ? result.hit.t
        : ray_t_max;

    if (result.hit.hit) {
        if (
            result.hit.primitive_index < 0 ||
            result.hit.primitive_index >= primitive_count
        ) {
            return result;
        }

        result.material_index =
            primitives[result.hit.primitive_index].material_index;
    }

    const float dx = ray.direction_x;
    const float dy = ray.direction_y;
    const float dz = ray.direction_z;

    const float ray_length_squared =
        dx * dx + dy * dy + dz * dz;

    if (ray_length_squared <= 1e-20f) {
        return result;
    }

    const float ray_length = sqrtf(ray_length_squared);

    for (int medium_index = 0;
         medium_index < medium_count;
         medium_index++) {

        const GPUMedium& medium = media[medium_index];

        float sampled_distance = 0.0f;
        float available_distance = 0.0f;
        float medium_t = -1.0f;

        // --------------------------------------------------
        // Analytic sphere boundary.
        // --------------------------------------------------
        if (medium.boundary_count == 0) {
            const float center_x =
                medium.center_x +
                ray.time * medium.center_velocity_x;
            const float center_y =
                medium.center_y +
                ray.time * medium.center_velocity_y;
            const float center_z =
                medium.center_z +
                ray.time * medium.center_velocity_z;

            const float oc_x =
                ray.origin_x - center_x;

            const float oc_y =
                ray.origin_y - center_y;

            const float oc_z =
                ray.origin_z - center_z;

            const float half_b =
                oc_x * dx +
                oc_y * dy +
                oc_z * dz;

            const float c =
                oc_x * oc_x +
                oc_y * oc_y +
                oc_z * oc_z -
                medium.radius * medium.radius;

            const float discriminant =
                half_b * half_b -
                ray_length_squared * c;

            if (discriminant < 0.0f) {
                continue;
            }

            const float root = sqrtf(discriminant);

            float entry_t =
                (-half_b - root) / ray_length_squared;

            float exit_t =
                (-half_b + root) / ray_length_squared;

            if (exit_t <= entry_t + 0.0001f) {
                continue;
            }

            if (entry_t < ray_t_min) {
                entry_t = ray_t_min;
            }

            if (entry_t < 0.0f) {
                entry_t = 0.0f;
            }

            if (exit_t > closest_t) {
                exit_t = closest_t;
            }

            if (entry_t >= exit_t) {
                continue;
            }

            available_distance =
                (exit_t - entry_t) * ray_length;

            float random_value = gpu_random_float(seed);

            if (random_value <= 0.0f) {
                random_value = 1e-7f;
            }

            sampled_distance =
                medium.neg_inv_density * logf(random_value);

            if (sampled_distance > available_distance) {
                continue;
            }

            medium_t =
                entry_t + sampled_distance / ray_length;
        }

        // --------------------------------------------------
        // General primitive boundary.
        // --------------------------------------------------
        else {
            if (
                medium_boundary_primitives == nullptr ||
                medium.boundary_start < 0 ||
                medium.boundary_count <= 0 ||
                medium.boundary_start >
                    medium_boundary_primitive_count ||
                medium.boundary_count >
                    medium_boundary_primitive_count -
                        medium.boundary_start
            ) {
                continue;
            }

            const GPUPrimitive* boundary_primitives =
                medium_boundary_primitives +
                medium.boundary_start;

            const GPUTraversalResult first_hit =
                gpu_medium_boundary_hit(
                    boundary_primitives,
                    medium.boundary_count,
                    ray,
                    -1.0e30f,
                    1.0e30f
                );

            if (!first_hit.hit) {
                continue;
            }

            const float second_hit_t_min =
                nextafterf(first_hit.t + 0.0001f, 1.0e30f);
            const GPUTraversalResult second_hit =
                gpu_medium_boundary_hit(
                    boundary_primitives,
                    medium.boundary_count,
                    ray,
                    second_hit_t_min,
                    1.0e30f
                );

            if (!second_hit.hit) {
                continue;
            }

            float entry_t = first_hit.t;
            float exit_t = second_hit.t;

            if (entry_t < ray_t_min) {
                entry_t = ray_t_min;
            }

            if (exit_t > closest_t) {
                exit_t = closest_t;
            }

            if (entry_t < 0.0f) {
                entry_t = 0.0f;
            }

            if (entry_t >= exit_t) {
                continue;
            }

            // Match ConstantMedium::hit(): integrate between its first two hits.
            available_distance =
                (exit_t - entry_t) * ray_length;

            float random_value = gpu_random_float(seed);
            if (random_value <= 0.0f) {
                random_value = 1e-7f;
            }

            sampled_distance =
                medium.neg_inv_density * logf(random_value);

            if (sampled_distance > available_distance) {
                continue;
            }

            medium_t =
                entry_t + sampled_distance / ray_length;
        }

        if (medium_t >= closest_t) {
            continue;
        }

        closest_t = medium_t;

        result.hit.t = medium_t;
        result.hit.primitive_index = -1;
        result.hit.hit = 1;
        result.hit.stack_overflow = 0;

        result.hit.position_x =
            ray.origin_x + medium_t * dx;

        result.hit.position_y =
            ray.origin_y + medium_t * dy;

        result.hit.position_z =
            ray.origin_z + medium_t * dz;

        result.hit.normal_x = 1.0f;
        result.hit.normal_y = 0.0f;
        result.hit.normal_z = 0.0f;
        result.hit.u = 0.0f;
        result.hit.v = 0.0f;

        result.material_index = medium.material_index;
        result.is_medium = 1;
    }

    return result;
}

// Traces one path through the scene.
__device__ inline GPUVec3 gpu_trace_path(
    const GPUCamera& camera,
    GPURay ray,
    int max_depth,
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    const GPUMedium* media,
    const GPUPrimitive* medium_boundary_primitives,
    const GPUMaterial* materials,
    const int* light_indices,
    int node_count,
    int primitive_count,
    int medium_count,
    int medium_boundary_primitive_count,
    int material_count,
    int light_count,
    const GPUTextureContext& texture_context,
    unsigned int& seed
) {
    GPUVec3 emission_stack[GPU_MAX_PATH_DEPTH];
    GPUVec3 scattering_factor_stack[GPU_MAX_PATH_DEPTH];

    int stack_size = 0;

    GPUVec3 result{0.0f, 0.0f, 0.0f};

    if (max_depth <= 0) {
        return result;
    }

    int depth_limit = max_depth;

    if (depth_limit > GPU_MAX_PATH_DEPTH) {
        depth_limit = GPU_MAX_PATH_DEPTH;
    }

    for (int depth = 0; depth < depth_limit; depth++) {
        GPUSceneHit scene_hit = gpu_scene_hit(
            nodes,
            primitives,
            media,
            medium_boundary_primitives,
            node_count,
            primitive_count,
            medium_count,
            medium_boundary_primitive_count,
            ray,
            0.001f,
            1.0e30f,
            seed
        );

        GPUTraversalResult hit = scene_hit.hit;

        if (hit.stack_overflow) {
            return GPUVec3{1.0f, 0.0f, 1.0f};
        }

        if (!hit.hit) {
            result = GPUVec3{
                camera.background_r,
                camera.background_g,
                camera.background_b
            };

            break;
        }

        int material_index = scene_hit.material_index;

        if (
            material_index < 0 ||
            material_index >= material_count
        ) {
            return GPUVec3{1.0f, 0.0f, 1.0f};
        }

        const GPUMaterial& material =
            materials[material_index];

        bool front_face = false;

        gpu_orient_normal(
            ray,
            hit,
            front_face
        );

        GPUVec3 emitted = gpu_material_emitted(
            material,
            front_face,
            hit,
            texture_context
        );

        GPUScatterRecord scatter{};

        bool did_scatter = gpu_material_scatter(
            material,
            ray,
            hit,
            seed,
            scatter,
            texture_context
        );

        // Metal and dielectric rays skip PDF sampling.
        // Continue tracing them through the same iterative path
        // so they can encounter surfaces and constant media.
        if (did_scatter && scatter.skip_pdf) {
            emission_stack[stack_size] = emitted;

            scattering_factor_stack[stack_size] =
                scatter.attenuation;

            stack_size++;

            if (depth == depth_limit - 1) {
                result = GPUVec3{0.0f, 0.0f, 0.0f};
                break;
            }

            ray = scatter.skip_pdf_ray;

            continue;
        }

        if (!did_scatter) {
            result = emitted;
            break;
        }

        GPUVec3 hit_position = gpu_hit_position(hit);

        GPUHittablePdf hittable_pdf{
            hit_position.x,
            hit_position.y,
            hit_position.z
        };

        GPUMixturePdf mixture{};

        float direction_x = 0.0f;
        float direction_y = 0.0f;
        float direction_z = 0.0f;

        bool generated = gpu_mixture_pdf_generate(
            mixture,
            primitives,
            light_indices,
            light_count,
            hittable_pdf,
            scatter,
            seed,
            direction_x,
            direction_y,
            direction_z
        );

        if (!generated) {
            result = emitted;
            break;
        }

        float pdf_value = gpu_mixture_pdf_value(
            mixture,
            primitives,
            light_indices,
            light_count,
            hittable_pdf,
            scatter,
            direction_x,
            direction_y,
            direction_z
        );

        if (pdf_value <= 1e-8f) {
            result = emitted;
            break;
        }

        GPUVec3 scattered_direction{
            direction_x,
            direction_y,
            direction_z
        };

        GPUVec3 scattering_value =
            gpu_material_scattering_value(
                material,
                scatter,
                ray,
                hit,
                scattered_direction
            );

        GPUVec3 scattering_factor =
            scattering_value * (1.0f / pdf_value);

        emission_stack[stack_size] = emitted;

        scattering_factor_stack[stack_size] =
            scattering_factor;

        stack_size++;

        if (depth == depth_limit - 1) {
            result = GPUVec3{0.0f, 0.0f, 0.0f};
            break;
        }

        ray = gpu_make_ray(
            hit_position,
            scattered_direction,
            ray.time
        );
    }

    // Unwind the iterative path stack.
    for (int i = stack_size - 1; i >= 0; i--) {
        result =
            emission_stack[i] +
            scattering_factor_stack[i] * result;
    }

    return result;
}

// Renders a scene using multiple stratified camera samples per pixel.
// Supports thin-lens depth of field through aperture sampling.
// One CUDA thread handles one pixel.
__global__ void gpu_render_scene_multisample(
    GPUCamera camera,
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    const GPUMedium* media,
    const GPUPrimitive* medium_boundary_primitives,
    const GPUMaterial* materials,
    const int* light_indices,
    const GPUTexture* textures,
    const GPUTexturePixel* texture_pixels,
    const GPUPerlin* perlin_data,
    int node_count,
    int primitive_count,
    int medium_count,
    int medium_boundary_primitive_count,
    int material_count,
    int light_count,
    int texture_count,
    int texture_pixel_count,
    int perlin_count,
    GPUColor* pixels
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    int pixel_count =
        camera.image_width * camera.image_height;

    if (index >= pixel_count) {
        return;
    }

    if (camera.sqrt_spp <= 0 || camera.max_ray_bounces < 0) {
        pixels[index] = GPUColor{1.0f, 0.0f, 1.0f};
        return;
    }

    int i = index % camera.image_width;
    int j = index / camera.image_width;

    int sample_count =
        camera.sqrt_spp * camera.sqrt_spp;

    const GPUTextureContext texture_context{
        textures,
        texture_count,
        texture_pixels,
        texture_pixel_count,
        perlin_data,
        perlin_count
    };

    GPUVec3 accumulated{0.0f, 0.0f, 0.0f};

    for (int s_j = 0; s_j < camera.sqrt_spp; s_j++) {
        for (int s_i = 0; s_i < camera.sqrt_spp; s_i++) {
            int sample_index =
                s_j * camera.sqrt_spp + s_i;

            unsigned int seed = gpu_hash_seed(
                static_cast<unsigned int>(
                    index * sample_count + sample_index + 1
                )
            );

            float offset_x;
            float offset_y;

            gpu_sample_square_stratified(
                camera,
                s_i,
                s_j,
                seed,
                offset_x,
                offset_y
            );

            GPUVec3 pixel_position =
                camera.pixel00_loc +
                (i + offset_x) * camera.pixel_delta_u +
                (j + offset_y) * camera.pixel_delta_v;

            GPUVec3 ray_origin = camera.center;

            if (camera.defocus_angle > 0.0f) {
                ray_origin = gpu_defocus_disk_sample(
                    camera,
                    seed
                );
            }

            GPUVec3 ray_direction =
                pixel_position - ray_origin;

            unsigned int time_seed = gpu_hash_seed(
                seed ^ 0xA511E9B3u
            );
            const float ray_time = gpu_random_float(time_seed);

            GPURay ray = gpu_make_ray(
                ray_origin,
                ray_direction,
                ray_time
            );

            GPUVec3 sample_color = gpu_trace_path(
                camera,
                ray,
                camera.max_ray_bounces,
                nodes,
                primitives,
                media,
                medium_boundary_primitives,
                materials,
                light_indices,
                node_count,
                primitive_count,
                medium_count,
                medium_boundary_primitive_count,
                material_count,
                light_count,
                texture_context,
                seed
            );

            accumulated = accumulated + sample_color;
        }
    }

    float reciprocal_samples =
        1.0f / static_cast<float>(sample_count);

    accumulated = accumulated * reciprocal_samples;

    pixels[index] = GPUColor{
        accumulated.x,
        accumulated.y,
        accumulated.z
    };
}

// Generates a camera ray and calculates its background color.
// One CUDA thread handles one pixel.
__global__ void gpu_render_background(
    GPUCamera camera,
    GPUColor* pixels
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    int pixel_count = camera.image_width * camera.image_height;

    if (index >= pixel_count) {
        return;
    }

    pixels[index] = GPUColor{
        camera.background_r,
        camera.background_g,
        camera.background_b
    };
}

// Generates camera rays and renders a scene using flat material colors.
__global__ void gpu_render_scene(
    GPUCamera camera,
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    const GPUMaterial* materials,
    const GPUTexture* textures,
    const GPUTexturePixel* texture_pixels,
    const GPUPerlin* perlin_data,
    int node_count,
    int primitive_count,
    int material_count,
    int texture_count,
    int texture_pixel_count,
    int perlin_count,
    GPUColor* pixels
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    int pixel_count = camera.image_width * camera.image_height;

    if (index >= pixel_count) {
        return;
    }

    int i = index % camera.image_width;
    int j = index / camera.image_width;

    float pixel_x =
        camera.pixel00_loc.x +
        i * camera.pixel_delta_u.x +
        j * camera.pixel_delta_v.x;

    float pixel_y =
        camera.pixel00_loc.y +
        i * camera.pixel_delta_u.y +
        j * camera.pixel_delta_v.y;

    float pixel_z =
        camera.pixel00_loc.z +
        i * camera.pixel_delta_u.z +
        j * camera.pixel_delta_v.z;

    GPURay ray{
        camera.center.x,
        camera.center.y,
        camera.center.z,
        pixel_x - camera.center.x,
        pixel_y - camera.center.y,
        pixel_z - camera.center.z
    };

    GPUTraversalResult hit = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        ray,
        0.001f,
        1.0e30f
    );

    if (hit.stack_overflow) {
        pixels[index] = GPUColor{1.0f, 0.0f, 1.0f};
        return;
    }

    if (!hit.hit) {
        pixels[index] = GPUColor{
            camera.background_r,
            camera.background_g,
            camera.background_b
        };
        return;
    }

    if (hit.primitive_index < 0 ||
        hit.primitive_index >= primitive_count) {
        pixels[index] = GPUColor{1.0f, 0.0f, 1.0f};
        return;
    }

    const GPUPrimitive& primitive =
        primitives[hit.primitive_index];

    int material_index = primitive.material_index;

    if (material_index < 0 ||
        material_index >= material_count) {
        pixels[index] = GPUColor{1.0f, 0.0f, 1.0f};
        return;
    }

    const GPUMaterial& material = materials[material_index];

    const GPUTextureContext texture_context{
        textures,
        texture_count,
        texture_pixels,
        texture_pixel_count,
        perlin_data,
        perlin_count
    };

    if (material.type == GPUMaterialType::DiffuseLight) {
        const GPUVec3 emission =
            material.emission_texture_index >= 0
                ? gpu_texture_value(
                    texture_context,
                    material.emission_texture_index,
                    hit.u,
                    hit.v,
                    hit.position_x,
                    hit.position_y,
                    hit.position_z
                )
                : GPUVec3{
                    material.emission_r,
                    material.emission_g,
                    material.emission_b
                };

        pixels[index] = GPUColor{
            emission.x,
            emission.y,
            emission.z
        };
    }
    else {
        const GPUVec3 albedo =
            material.albedo_texture_index >= 0
                ? gpu_texture_value(
                    texture_context,
                    material.albedo_texture_index,
                    hit.u,
                    hit.v,
                    hit.position_x,
                    hit.position_y,
                    hit.position_z
                )
                : GPUVec3{
                    material.albedo_r,
                    material.albedo_g,
                    material.albedo_b
                };

        pixels[index] = GPUColor{
            albedo.x,
            albedo.y,
            albedo.z
        };
    }
}

// Renders surface normals as RGB colors.
// One CUDA thread handles one pixel.
__global__ void gpu_render_normals(
    GPUCamera camera,
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    int node_count,
    int primitive_count,
    GPUColor* pixels
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    int pixel_count = camera.image_width * camera.image_height;

    if (index >= pixel_count) {
        return;
    }

    int i = index % camera.image_width;
    int j = index / camera.image_width;

    float pixel_x =
        camera.pixel00_loc.x +
        i * camera.pixel_delta_u.x +
        j * camera.pixel_delta_v.x;

    float pixel_y =
        camera.pixel00_loc.y +
        i * camera.pixel_delta_u.y +
        j * camera.pixel_delta_v.y;

    float pixel_z =
        camera.pixel00_loc.z +
        i * camera.pixel_delta_u.z +
        j * camera.pixel_delta_v.z;

    GPURay ray{
        camera.center.x,
        camera.center.y,
        camera.center.z,
        pixel_x - camera.center.x,
        pixel_y - camera.center.y,
        pixel_z - camera.center.z
    };

    GPUTraversalResult hit = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        ray,
        0.001f,
        1.0e30f
    );

    if (hit.stack_overflow) {
        pixels[index] = GPUColor{1.0f, 0.0f, 1.0f};
        return;
    }

    if (!hit.hit) {
        pixels[index] = GPUColor{
            camera.background_r,
            camera.background_g,
            camera.background_b
        };
        return;
    }

    pixels[index] = GPUColor{
        0.5f * (hit.normal_x + 1.0f),
        0.5f * (hit.normal_y + 1.0f),
        0.5f * (hit.normal_z + 1.0f)
    };
}

// Renders Lambertian materials using a directional light.
// Surface normals are oriented against the incoming camera ray.
__global__ void gpu_render_diffuse(
    GPUCamera camera,
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    const GPUMaterial* materials,
    const GPUTexture* textures,
    const GPUTexturePixel* texture_pixels,
    const GPUPerlin* perlin_data,
    int node_count,
    int primitive_count,
    int material_count,
    int texture_count,
    int texture_pixel_count,
    int perlin_count,
    GPUColor* pixels
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    int pixel_count = camera.image_width * camera.image_height;

    if (index >= pixel_count) {
        return;
    }

    int i = index % camera.image_width;
    int j = index / camera.image_width;

    float pixel_x =
        camera.pixel00_loc.x +
        i * camera.pixel_delta_u.x +
        j * camera.pixel_delta_v.x;

    float pixel_y =
        camera.pixel00_loc.y +
        i * camera.pixel_delta_u.y +
        j * camera.pixel_delta_v.y;

    float pixel_z =
        camera.pixel00_loc.z +
        i * camera.pixel_delta_u.z +
        j * camera.pixel_delta_v.z;

    GPURay ray{
        camera.center.x,
        camera.center.y,
        camera.center.z,
        pixel_x - camera.center.x,
        pixel_y - camera.center.y,
        pixel_z - camera.center.z
    };

    GPUTraversalResult hit = gpu_bvh_hit(
        nodes,
        primitives,
        node_count,
        primitive_count,
        ray,
        0.001f,
        1.0e30f
    );

    if (hit.stack_overflow) {
        pixels[index] = GPUColor{1.0f, 0.0f, 1.0f};
        return;
    }

    if (!hit.hit) {
        pixels[index] = GPUColor{
            camera.background_r,
            camera.background_g,
            camera.background_b
        };
        return;
    }

    if (hit.primitive_index < 0 ||
        hit.primitive_index >= primitive_count) {
        pixels[index] = GPUColor{1.0f, 0.0f, 1.0f};
        return;
    }

    const GPUPrimitive& primitive =
        primitives[hit.primitive_index];

    int material_index = primitive.material_index;

    if (material_index < 0 ||
        material_index >= material_count) {
        pixels[index] = GPUColor{1.0f, 0.0f, 1.0f};
        return;
    }

    const GPUMaterial& material = materials[material_index];

    const GPUTextureContext texture_context{
        textures,
        texture_count,
        texture_pixels,
        texture_pixel_count,
        perlin_data,
        perlin_count
    };

    // Emissive surfaces return their emitted radiance.
    if (material.type == GPUMaterialType::DiffuseLight) {
        const GPUVec3 emission =
            material.emission_texture_index >= 0
                ? gpu_texture_value(
                    texture_context,
                    material.emission_texture_index,
                    hit.u,
                    hit.v,
                    hit.position_x,
                    hit.position_y,
                    hit.position_z
                )
                : GPUVec3{
                    material.emission_r,
                    material.emission_g,
                    material.emission_b
                };

        pixels[index] = GPUColor{
            emission.x,
            emission.y,
            emission.z
        };
        return;
    }

    // This diffuse implementation supports Lambertian materials.
    if (material.type != GPUMaterialType::Lambertian) {
        pixels[index] = GPUColor{1.0f, 0.0f, 1.0f};
        return;
    }

    // Retrieve the surface normal.
    float nx = hit.normal_x;
    float ny = hit.normal_y;
    float nz = hit.normal_z;

    // Orient the normal against the incoming ray.
    float normal_dot_ray =
        nx * ray.direction_x +
        ny * ray.direction_y +
        nz * ray.direction_z;

    if (normal_dot_ray > 0.0f) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }

    // Direction from the surface toward the directional light.
    // This vector is normalized.
    constexpr float light_x = -0.40824829f;
    constexpr float light_y =  0.40824829f;
    constexpr float light_z = -0.81649658f;

    // Lambertian diffuse intensity.
    float diffuse_intensity =
        nx * light_x +
        ny * light_y +
        nz * light_z;

    // A surface facing away from the light receives no direct light.
    if (diffuse_intensity < 0.0f) {
        diffuse_intensity = 0.0f;
    }

    const GPUVec3 albedo =
        material.albedo_texture_index >= 0
            ? gpu_texture_value(
                texture_context,
                material.albedo_texture_index,
                hit.u,
                hit.v,
                hit.position_x,
                hit.position_y,
                hit.position_z
            )
            : GPUVec3{
                material.albedo_r,
                material.albedo_g,
                material.albedo_b
            };

    pixels[index] = GPUColor{
        albedo.x * diffuse_intensity,
        albedo.y * diffuse_intensity,
        albedo.z * diffuse_intensity
    };
}

#endif
