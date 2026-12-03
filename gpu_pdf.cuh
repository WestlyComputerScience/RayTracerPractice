#ifndef GPU_PDF_CUH
#define GPU_PDF_CUH

#include "gpu_scene.h"
#include "gpu_intersection.cuh"
#include "gpu_random.cuh"
#include "gpu_vec3.cuh"
#include "gpu_sampling.cuh"

// GPU equivalent of CosinePdf.
struct GPUCosinePdf {
    float normal_x;
    float normal_y;
    float normal_z;
};

// GPU equivalent of MixturePdf.
struct GPUMixturePdf {
    bool sample_hittable;
};

// GPU equivalent of GGXPdf.
struct GPUGGXPdf {
    float normal_x;
    float normal_y;
    float normal_z;

    float view_x;
    float view_y;
    float view_z;

    float tangent_x;
    float tangent_y;
    float tangent_z;

    float bitangent_x;
    float bitangent_y;
    float bitangent_z;

    float roughness;
};

struct GPUSpherePdf {
};

__device__ inline float gpu_cosine_pdf_value(
    const GPUCosinePdf& pdf,
    float direction_x,
    float direction_y,
    float direction_z
) {
    float length = sqrtf(
        direction_x * direction_x +
        direction_y * direction_y +
        direction_z * direction_z
    );

    if (length <= 1e-8f) {
        return 0.0f;
    }

    float unit_x = direction_x / length;
    float unit_y = direction_y / length;
    float unit_z = direction_z / length;

    float cosine_theta =
        unit_x * pdf.normal_x +
        unit_y * pdf.normal_y +
        unit_z * pdf.normal_z;

    return fmaxf(0.0f, cosine_theta / 3.14159265358979323846f);
}

__device__ inline void gpu_cosine_pdf_generate(
    const GPUCosinePdf& pdf,
    unsigned int& seed,
    float& direction_x,
    float& direction_y,
    float& direction_z
) {
    constexpr float pi = 3.14159265358979323846f;

    // Generate two uniform random values in [0, 1).
    float r1 = gpu_random_float(seed);
    float r2 = gpu_random_float(seed);

    // Match CPU random_cosine_direction().
    float phi = 2.0f * pi * r1;

    float x = cosf(phi) * sqrtf(r2);
    float y = sinf(phi) * sqrtf(r2);
    float z = sqrtf(1.0f - r2);

    // Reconstruct the CPU Onb coordinate system.
    float w_x = pdf.normal_x;
    float w_y = pdf.normal_y;
    float w_z = pdf.normal_z;

    float a_x = fabsf(w_x) > 0.9f ? 0.0f : 1.0f;
    float a_y = fabsf(w_x) > 0.9f ? 1.0f : 0.0f;
    float a_z = 0.0f;

    // v = unit_vector(cross(w, a))
    float v_x = w_y * a_z - w_z * a_y;
    float v_y = w_z * a_x - w_x * a_z;
    float v_z = w_x * a_y - w_y * a_x;

    float v_length = sqrtf(
        v_x * v_x + v_y * v_y + v_z * v_z
    );

    v_x /= v_length;
    v_y /= v_length;
    v_z /= v_length;

    // u = cross(w, v)
    float u_x = w_y * v_z - w_z * v_y;
    float u_y = w_z * v_x - w_x * v_z;
    float u_z = w_x * v_y - w_y * v_x;

    // Transform the local cosine-weighted direction.
    direction_x = x * u_x + y * v_x + z * w_x;
    direction_y = x * u_y + y * v_y + z * w_y;
    direction_z = x * u_z + y * v_z + z * w_z;
}

__device__ inline float gpu_sphere_pdf_value() {
    return 1.0f / (4.0f * 3.14159265358979323846f);
}

__device__ inline void gpu_sphere_pdf_generate(
    unsigned int& seed,
    float& direction_x,
    float& direction_y,
    float& direction_z
) {
    GPUVec3 direction = gpu_random_unit_vector(seed);

    direction_x = direction.x;
    direction_y = direction.y;
    direction_z = direction.z;
}

// GPU equivalent of HittablePdf.
struct GPUHittablePdf {
    float origin_x;
    float origin_y;
    float origin_z;
};

__device__ inline float gpu_quad_pdf_value_local(
    const GPUPrimitive& primitive,
    const GPUHittablePdf& pdf,
    float direction_x,
    float direction_y,
    float direction_z
) {
    constexpr float epsilon = 1e-8f;

    // Read the quad's stored normal and plane constant.
    float normal_x = primitive.parameters[9];
    float normal_y = primitive.parameters[10];
    float normal_z = primitive.parameters[11];

    float D = primitive.parameters[12];
    float area = primitive.parameters[13];

    if (area < epsilon) {
        return 0.0f;
    }

    // Calculate the ray-plane denominator.
    float denominator =
        normal_x * direction_x +
        normal_y * direction_y +
        normal_z * direction_z;

    if (fabsf(denominator) < epsilon) {
        return 0.0f;
    }

    // Calculate the intersection distance.
    float origin_dot_normal =
        normal_x * pdf.origin_x +
        normal_y * pdf.origin_y +
        normal_z * pdf.origin_z;

    float t = (D - origin_dot_normal) / denominator;

    if (t <= 0.001f) {
        return 0.0f;
    }

    // Calculate the intersection point.
    float hit_x = pdf.origin_x + t * direction_x;
    float hit_y = pdf.origin_y + t * direction_y;
    float hit_z = pdf.origin_z + t * direction_z;

    // Calculate the planar coordinates.
    float q_x = primitive.parameters[0];
    float q_y = primitive.parameters[1];
    float q_z = primitive.parameters[2];

    float u_x = primitive.parameters[3];
    float u_y = primitive.parameters[4];
    float u_z = primitive.parameters[5];

    float v_x = primitive.parameters[6];
    float v_y = primitive.parameters[7];
    float v_z = primitive.parameters[8];

    float planar_x = hit_x - q_x;
    float planar_y = hit_y - q_y;
    float planar_z = hit_z - q_z;

    // w = cross(u, v) / |cross(u, v)|^2.
    float cross_x = u_y * v_z - u_z * v_y;
    float cross_y = u_z * v_x - u_x * v_z;
    float cross_z = u_x * v_y - u_y * v_x;

    float cross_length_squared =
        cross_x * cross_x +
        cross_y * cross_y +
        cross_z * cross_z;

    if (cross_length_squared < epsilon) {
        return 0.0f;
    }

    float w_x = cross_x / cross_length_squared;
    float w_y = cross_y / cross_length_squared;
    float w_z = cross_z / cross_length_squared;

    // alpha = dot(w, cross(planar_hit, v)).
    float alpha_cross_x =
        planar_y * v_z - planar_z * v_y;

    float alpha_cross_y =
        planar_z * v_x - planar_x * v_z;

    float alpha_cross_z =
        planar_x * v_y - planar_y * v_x;

    float alpha =
        w_x * alpha_cross_x +
        w_y * alpha_cross_y +
        w_z * alpha_cross_z;

    // beta = dot(w, cross(u, planar_hit)).
    float beta_cross_x =
        u_y * planar_z - u_z * planar_y;

    float beta_cross_y =
        u_z * planar_x - u_x * planar_z;

    float beta_cross_z =
        u_x * planar_y - u_y * planar_x;

    float beta =
        w_x * beta_cross_x +
        w_y * beta_cross_y +
        w_z * beta_cross_z;

    // The intersection must lie inside the parallelogram.
    if (
        alpha < 0.0f || alpha > 1.0f ||
        beta < 0.0f || beta > 1.0f
    ) {
        return 0.0f;
    }

    // Match Quad::pdf_value().
    float distance_squared =
        t * t * (
            direction_x * direction_x +
            direction_y * direction_y +
            direction_z * direction_z
        );

    float direction_length = sqrtf(
        direction_x * direction_x +
        direction_y * direction_y +
        direction_z * direction_z
    );

    if (direction_length < epsilon) {
        return 0.0f;
    }

    float cosine = fabsf(denominator / direction_length);

    if (cosine < epsilon) {
        return 0.0f;
    }

    return distance_squared / (cosine * area);
}

__device__ inline float gpu_quad_pdf_value(
    const GPUPrimitive& primitive,
    const GPUHittablePdf& pdf,
    float direction_x,
    float direction_y,
    float direction_z
) {
    const GPURay local_ray = gpu_primitive_to_local_ray(
        primitive,
        GPURay{
            pdf.origin_x,
            pdf.origin_y,
            pdf.origin_z,
            direction_x,
            direction_y,
            direction_z
        }
    );

    return gpu_quad_pdf_value_local(
        primitive,
        GPUHittablePdf{
            local_ray.origin_x,
            local_ray.origin_y,
            local_ray.origin_z
        },
        local_ray.direction_x,
        local_ray.direction_y,
        local_ray.direction_z
    );
}

__device__ inline void gpu_quad_pdf_generate_local(
    const GPUPrimitive& primitive,
    const GPUHittablePdf& pdf,
    unsigned int& seed,
    float& direction_x,
    float& direction_y,
    float& direction_z
) {
    // Sample a random point on the quad.
    float r1 = gpu_random_float(seed);
    float r2 = gpu_random_float(seed);

    float point_x =
        primitive.parameters[0] +
        r1 * primitive.parameters[3] +
        r2 * primitive.parameters[6];

    float point_y =
        primitive.parameters[1] +
        r1 * primitive.parameters[4] +
        r2 * primitive.parameters[7];

    float point_z =
        primitive.parameters[2] +
        r1 * primitive.parameters[5] +
        r2 * primitive.parameters[8];

    // Return the direction from the sampling origin.
    direction_x = point_x - pdf.origin_x;
    direction_y = point_y - pdf.origin_y;
    direction_z = point_z - pdf.origin_z;
}

__device__ inline void gpu_quad_pdf_generate(
    const GPUPrimitive& primitive,
    const GPUHittablePdf& pdf,
    unsigned int& seed,
    float& direction_x,
    float& direction_y,
    float& direction_z
) {
    const GPURay local_ray = gpu_primitive_to_local_ray(
        primitive,
        GPURay{
            pdf.origin_x,
            pdf.origin_y,
            pdf.origin_z,
            0.0f,
            0.0f,
            0.0f
        }
    );

    float local_direction_x;
    float local_direction_y;
    float local_direction_z;

    gpu_quad_pdf_generate_local(
        primitive,
        GPUHittablePdf{
            local_ray.origin_x,
            local_ray.origin_y,
            local_ray.origin_z
        },
        seed,
        local_direction_x,
        local_direction_y,
        local_direction_z
    );

    float point_x = local_ray.origin_x + local_direction_x;
    float point_y = local_ray.origin_y + local_direction_y;
    float point_z = local_ray.origin_z + local_direction_z;

    gpu_primitive_point_to_world(
        primitive,
        point_x,
        point_y,
        point_z
    );

    direction_x = point_x - pdf.origin_x;
    direction_y = point_y - pdf.origin_y;
    direction_z = point_z - pdf.origin_z;
}

__device__ inline bool gpu_is_sampleable_light(
    const GPUPrimitive& primitive
) {
    return
        primitive.type == GPUPrimitiveType::Quad ||
        primitive.type == GPUPrimitiveType::Sphere;
}

__device__ inline float gpu_sphere_light_pdf_value_local(
    const GPUPrimitive& primitive,
    const GPUHittablePdf& pdf,
    float direction_x,
    float direction_y,
    float direction_z
) {
    constexpr float epsilon = 1e-8f;
    constexpr float pi = 3.14159265358979323846f;

    const float radius = primitive.parameters[3];
    if (radius <= 0.0f) {
        return 0.0f;
    }

    const float center_x = primitive.parameters[0];
    const float center_y = primitive.parameters[1];
    const float center_z = primitive.parameters[2];

    const float to_center_x = center_x - pdf.origin_x;
    const float to_center_y = center_y - pdf.origin_y;
    const float to_center_z = center_z - pdf.origin_z;

    const float direction_length_squared =
        direction_x * direction_x +
        direction_y * direction_y +
        direction_z * direction_z;

    if (direction_length_squared <= epsilon * epsilon) {
        return 0.0f;
    }

    const float half_b =
        direction_x * to_center_x +
        direction_y * to_center_y +
        direction_z * to_center_z;

    const float center_distance_squared =
        to_center_x * to_center_x +
        to_center_y * to_center_y +
        to_center_z * to_center_z;

    const float c =
        center_distance_squared - radius * radius;
    const float discriminant =
        half_b * half_b - direction_length_squared * c;

    if (discriminant < 0.0f) {
        return 0.0f;
    }

    const float root = sqrtf(discriminant);
    const float near_t =
        (half_b - root) / direction_length_squared;
    const float far_t =
        (half_b + root) / direction_length_squared;

    if (near_t <= 0.001f && far_t <= 0.001f) {
        return 0.0f;
    }

    if (center_distance_squared < radius * radius) {
        return 1.0f / (4.0f * pi);
    }

    const float cos_theta_max = sqrtf(fmaxf(
        0.0f,
        1.0f - radius * radius / center_distance_squared
    ));
    const float solid_angle =
        2.0f * pi * (1.0f - cos_theta_max);

    return solid_angle > epsilon ? 1.0f / solid_angle : 0.0f;
}

__device__ inline float gpu_sphere_light_pdf_value(
    const GPUPrimitive& primitive,
    const GPUHittablePdf& pdf,
    float direction_x,
    float direction_y,
    float direction_z
) {
    if (primitive.type != GPUPrimitiveType::Sphere) {
        return 0.0f;
    }

    const GPURay local_ray = gpu_primitive_to_local_ray(
        primitive,
        GPURay{
            pdf.origin_x,
            pdf.origin_y,
            pdf.origin_z,
            direction_x,
            direction_y,
            direction_z,
            0.0f
        }
    );

    return gpu_sphere_light_pdf_value_local(
        primitive,
        GPUHittablePdf{
            local_ray.origin_x,
            local_ray.origin_y,
            local_ray.origin_z
        },
        local_ray.direction_x,
        local_ray.direction_y,
        local_ray.direction_z
    );
}

__device__ inline bool gpu_sphere_light_pdf_generate(
    const GPUPrimitive& primitive,
    const GPUHittablePdf& pdf,
    unsigned int& seed,
    float& direction_x,
    float& direction_y,
    float& direction_z
) {
    constexpr float pi = 3.14159265358979323846f;

    direction_x = 0.0f;
    direction_y = 0.0f;
    direction_z = 0.0f;

    if (
        primitive.type != GPUPrimitiveType::Sphere ||
        primitive.parameters[3] <= 0.0f
    ) {
        return false;
    }

    const GPURay local_ray = gpu_primitive_to_local_ray(
        primitive,
        GPURay{
            pdf.origin_x,
            pdf.origin_y,
            pdf.origin_z,
            0.0f,
            0.0f,
            0.0f,
            0.0f
        }
    );

    const float to_center_x =
        primitive.parameters[0] - local_ray.origin_x;
    const float to_center_y =
        primitive.parameters[1] - local_ray.origin_y;
    const float to_center_z =
        primitive.parameters[2] - local_ray.origin_z;

    const float center_distance_squared =
        to_center_x * to_center_x +
        to_center_y * to_center_y +
        to_center_z * to_center_z;
    const float radius = primitive.parameters[3];
    const float radius_squared = radius * radius;

    GPUVec3 local_direction{};

    if (center_distance_squared < radius_squared) {
        local_direction = gpu_random_unit_vector(seed);
    } else {
        const float cos_theta_max = sqrtf(fmaxf(
            0.0f,
            1.0f - radius_squared / center_distance_squared
        ));
        const float r1 = gpu_random_float(seed);
        const float r2 = gpu_random_float(seed);
        const float z =
            1.0f + r2 * (cos_theta_max - 1.0f);
        const float phi = 2.0f * pi * r1;
        const float radial = sqrtf(fmaxf(0.0f, 1.0f - z * z));

        const GPUOnb basis(GPUVec3{
            to_center_x,
            to_center_y,
            to_center_z
        });

        local_direction = basis.transform(GPUVec3{
            cosf(phi) * radial,
            sinf(phi) * radial,
            z
        });
    }

    direction_x = local_direction.x;
    direction_y = local_direction.y;
    direction_z = local_direction.z;

    gpu_primitive_vector_to_world(
        primitive,
        direction_x,
        direction_z
    );

    return true;
}


__device__ inline float gpu_hittable_pdf_value(
    const GPUPrimitive* primitives,
    const int* light_indices,
    int light_count,
    const GPUHittablePdf& pdf,
    float direction_x,
    float direction_y,
    float direction_z
) {
    if (
        light_count <= 0 ||
        primitives == nullptr ||
        light_indices == nullptr
    ) {
        return 0.0f;
    }

    float total_pdf = 0.0f;
    int sampleable_light_count = 0;

    for (int i = 0; i < light_count; i++) {
        int primitive_index = light_indices[i];

        if (primitive_index < 0) {
            continue;
        }

        const GPUPrimitive& primitive =
            primitives[primitive_index];

        if (!gpu_is_sampleable_light(primitive)) {
            continue;
        }

        sampleable_light_count++;

        if (primitive.type == GPUPrimitiveType::Quad) {
            total_pdf += gpu_quad_pdf_value(
                primitive,
                pdf,
                direction_x,
                direction_y,
                direction_z
            );
        } else {
            total_pdf += gpu_sphere_light_pdf_value(
                primitive,
                pdf,
                direction_x,
                direction_y,
                direction_z
            );
        }
    }

    return sampleable_light_count > 0
        ? total_pdf / static_cast<float>(sampleable_light_count)
        : 0.0f;
}

__device__ inline bool gpu_hittable_pdf_generate(
    const GPUPrimitive* primitives,
    const int* light_indices,
    int light_count,
    const GPUHittablePdf& pdf,
    unsigned int& seed,
    float& direction_x,
    float& direction_y,
    float& direction_z
) {
    if (
        light_count <= 0 ||
        primitives == nullptr ||
        light_indices == nullptr
    ) {
        direction_x = 0.0f;
        direction_y = 0.0f;
        direction_z = 0.0f;
        return false;
    }

    int sampleable_light_count = 0;
    for (int i = 0; i < light_count; ++i) {
        const int primitive_index = light_indices[i];
        if (
            primitive_index >= 0 &&
            gpu_is_sampleable_light(primitives[primitive_index])
        ) {
            sampleable_light_count++;
        }
    }

    if (sampleable_light_count == 0) {
        direction_x = 0.0f;
        direction_y = 0.0f;
        direction_z = 0.0f;
        return false;
    }

    const int selected_light = static_cast<int>(
        gpu_random_float(seed) * sampleable_light_count
    );
    int sampleable_index = 0;

    for (int i = 0; i < light_count; ++i) {
        const int primitive_index = light_indices[i];
        if (
            primitive_index < 0 ||
            !gpu_is_sampleable_light(primitives[primitive_index])
        ) {
            continue;
        }

        if (sampleable_index == selected_light) {
            const GPUPrimitive& primitive =
                primitives[primitive_index];

            if (primitive.type == GPUPrimitiveType::Quad) {
                gpu_quad_pdf_generate(
                    primitive,
                    pdf,
                    seed,
                    direction_x,
                    direction_y,
                    direction_z
                );
                return true;
            }

            return gpu_sphere_light_pdf_generate(
                primitive,
                pdf,
                seed,
                direction_x,
                direction_y,
                direction_z
            );
        }

        sampleable_index++;
    }

    direction_x = 0.0f;
    direction_y = 0.0f;
    direction_z = 0.0f;
    return false;
}

__device__ inline float gpu_ggx_distribution(
    const GPUGGXPdf& pdf,
    float hx,
    float hy,
    float hz
) {
    float alpha = pdf.roughness * pdf.roughness;
    float alpha2 = alpha * alpha;

    float n_dot_h =
        pdf.normal_x * hx +
        pdf.normal_y * hy +
        pdf.normal_z * hz;

    n_dot_h = fmaxf(n_dot_h, 0.0f);

    float n_dot_h2 = n_dot_h * n_dot_h;

    float denominator =
        n_dot_h2 * (alpha2 - 1.0f) + 1.0f;

    return alpha2 /
        (3.14159265358979323846f *
         denominator * denominator);
}

__device__ inline float gpu_ggx_geometry_smith_g1(
    const GPUGGXPdf& pdf,
    float n_dot_v
) {
    float alpha = pdf.roughness * pdf.roughness;
    float alpha2 = alpha * alpha;

    float denominator = n_dot_v + sqrtf(
        alpha2 +
        (1.0f - alpha2) * n_dot_v * n_dot_v
    );

    return (2.0f * n_dot_v) /
        fmaxf(denominator, 1e-8f);
}

// GPU equivalent of sample_ggx_vndf().

__device__ inline GPUVec3 gpu_sample_ggx_vndf(
    const GPUVec3& view_local,
    float roughness,
    float r1,
    float r2
) {
    float alpha = roughness * roughness;

    // Stretch the view direction.
    GPUVec3 v = gpu_unit_vector(GPUVec3{
        alpha * view_local.x,
        alpha * view_local.y,
        view_local.z
    });

    // Construct an orthonormal basis around the stretched view.
    float lensq = v.x * v.x + v.y * v.y;

    GPUVec3 t1 = lensq > 1e-8f
        ? GPUVec3{
            -v.y / sqrtf(lensq),
             v.x / sqrtf(lensq),
             0.0f
        }
        : GPUVec3{1.0f, 0.0f, 0.0f};

    GPUVec3 t2 = gpu_cross(v, t1);

    // Sample a point on the projected disk.
    float radius = sqrtf(r1);
    float phi = 2.0f * 3.14159265358979323846f * r2;

    float p1 = radius * cosf(phi);
    float p2 = radius * sinf(phi);

    // Warp the second coordinate.
    float s = 0.5f * (1.0f + v.z);

    p2 = (1.0f - s) *
         sqrtf(fmaxf(0.0f, 1.0f - p1 * p1))
         + s * p2;

    // Reconstruct the visible normal.
    float p3 = sqrtf(
        fmaxf(0.0f, 1.0f - p1 * p1 - p2 * p2)
    );

    GPUVec3 normal =
        t1 * p1 +
        t2 * p2 +
        v * p3;

    // Unstretch the normal.
    return gpu_unit_vector(GPUVec3{
        alpha * normal.x,
        alpha * normal.y,
        fmaxf(0.0f, normal.z)
    });
}

// GPU equivalent of GGXPdf::value().
__device__ inline float gpu_ggx_pdf_value(
    const GPUGGXPdf& pdf,
    float direction_x,
    float direction_y,
    float direction_z
) {
    GPUVec3 direction{
        direction_x,
        direction_y,
        direction_z
    };

    float direction_length = gpu_length(direction);

    if (direction_length <= 1e-8f) {
        return 0.0f;
    }

    GPUVec3 l = direction / direction_length;

    float n_dot_v =
        pdf.normal_x * pdf.view_x +
        pdf.normal_y * pdf.view_y +
        pdf.normal_z * pdf.view_z;

    float n_dot_l =
        pdf.normal_x * l.x +
        pdf.normal_y * l.y +
        pdf.normal_z * l.z;

    if (n_dot_v <= 1e-8f || n_dot_l <= 0.0f) {
        return 0.0f;
    }

    GPUVec3 view{
        pdf.view_x,
        pdf.view_y,
        pdf.view_z
    };

    GPUVec3 h = gpu_unit_vector(view + l);

    float v_dot_h = gpu_dot(view, h);

    if (v_dot_h <= 1e-8f) {
        return 0.0f;
    }

    float D = gpu_ggx_distribution(
        pdf,
        h.x,
        h.y,
        h.z
    );

    float G1 = gpu_ggx_geometry_smith_g1(
        pdf,
        n_dot_v
    );

    return D * G1 / (4.0f * n_dot_v);
}

// GPU equivalent of GGXPdf::generate().
__device__ inline void gpu_ggx_pdf_generate(
    const GPUGGXPdf& pdf,
    unsigned int& seed,
    float& direction_x,
    float& direction_y,
    float& direction_z
) {
    GPUVec3 normal{
        pdf.normal_x,
        pdf.normal_y,
        pdf.normal_z
    };

    GPUVec3 view{
        pdf.view_x,
        pdf.view_y,
        pdf.view_z
    };

    GPUVec3 tangent{
        pdf.tangent_x,
        pdf.tangent_y,
        pdf.tangent_z
    };

    GPUVec3 bitangent{
        pdf.bitangent_x,
        pdf.bitangent_y,
        pdf.bitangent_z
    };

    // Transform the view direction into local coordinates.
    GPUVec3 view_local{
        gpu_dot(view, tangent),
        gpu_dot(view, bitangent),
        gpu_dot(view, normal)
    };

    // Sample a visible microfacet normal.
    GPUVec3 h_local = gpu_sample_ggx_vndf(
        view_local,
        pdf.roughness,
        gpu_random_float(seed),
        gpu_random_float(seed)
    );

    // Transform the sampled normal into world coordinates.
    GPUVec3 h = gpu_unit_vector(
        tangent * h_local.x +
        bitangent * h_local.y +
        normal * h_local.z
    );

    // Reflect the incoming direction around the microfacet normal.
    GPUVec3 direction = gpu_reflect(-view, h);

    direction_x = direction.x;
    direction_y = direction.y;
    direction_z = direction.z;
}

#endif