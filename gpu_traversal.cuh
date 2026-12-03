
#ifndef GPU_TRAVERSAL_CUH
#define GPU_TRAVERSAL_CUH

#include "gpu_scene.h"
#include "gpu_intersection.cuh"

struct GPUTraversalResult {
    float t;

    int primitive_index;
    int hit;
    int stack_overflow;

    // World-space hit position.
    float position_x;
    float position_y;
    float position_z;

    // Surface normal.
    float normal_x;
    float normal_y;
    float normal_z;

    float u;
    float v;
};

constexpr int GPU_BVH_STACK_SIZE = 64;

// Intersects a ray with a GPU quad.
__device__ bool gpu_quad_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z
) {
    const float qx = primitive.parameters[0];
    const float qy = primitive.parameters[1];
    const float qz = primitive.parameters[2];

    const float ux = primitive.parameters[3];
    const float uy = primitive.parameters[4];
    const float uz = primitive.parameters[5];

    const float vx = primitive.parameters[6];
    const float vy = primitive.parameters[7];
    const float vz = primitive.parameters[8];

    const float nx = primitive.parameters[9];
    const float ny = primitive.parameters[10];
    const float nz = primitive.parameters[11];

    const float D = primitive.parameters[12];

    float denom =
        nx * ray.direction_x +
        ny * ray.direction_y +
        nz * ray.direction_z;

    if (fabsf(denom) < 1e-8f) {
        return false;
    }

    float t = (
        D -
        nx * ray.origin_x -
        ny * ray.origin_y -
        nz * ray.origin_z
    ) / denom;

    if (t < ray_t_min || t > ray_t_max) {
        return false;
    }

    float px = ray.origin_x + t * ray.direction_x;
    float py = ray.origin_y + t * ray.direction_y;
    float pz = ray.origin_z + t * ray.direction_z;

    float hx = px - qx;
    float hy = py - qy;
    float hz = pz - qz;

    float cross_uv_x = uy * vz - uz * vy;
    float cross_uv_y = uz * vx - ux * vz;
    float cross_uv_z = ux * vy - uy * vx;

    float n_squared =
        cross_uv_x * cross_uv_x +
        cross_uv_y * cross_uv_y +
        cross_uv_z * cross_uv_z;

    if (n_squared == 0.0f) {
        return false;
    }

    float wx = cross_uv_x / n_squared;
    float wy = cross_uv_y / n_squared;
    float wz = cross_uv_z / n_squared;

    float cross_hv_x = hy * vz - hz * vy;
    float cross_hv_y = hz * vx - hx * vz;
    float cross_hv_z = hx * vy - hy * vx;

    float alpha =
        wx * cross_hv_x +
        wy * cross_hv_y +
        wz * cross_hv_z;

    float cross_uh_x = uy * hz - uz * hy;
    float cross_uh_y = uz * hx - ux * hz;
    float cross_uh_z = ux * hy - uy * hx;

    float beta =
        wx * cross_uh_x +
        wy * cross_uh_y +
        wz * cross_uh_z;

    if (alpha < 0.0f || alpha > 1.0f ||
        beta < 0.0f || beta > 1.0f) {
        return false;
    }

    hit_t = t;

    hit_x = px;
    hit_y = py;
    hit_z = pz;

    return true;
}

// Intersects a ray with a GPU sphere.
__device__ bool gpu_sphere_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    const float center_x =
        primitive.parameters[0] +
        ray.time * primitive.parameters[4];
    const float center_y =
        primitive.parameters[1] +
        ray.time * primitive.parameters[5];
    const float center_z =
        primitive.parameters[2] +
        ray.time * primitive.parameters[6];

    const float radius = primitive.parameters[3];

    if (radius <= 0.0f) {
        return false;
    }

    const float oc_x = center_x - ray.origin_x;
    const float oc_y = center_y - ray.origin_y;
    const float oc_z = center_z - ray.origin_z;

    const float a =
        ray.direction_x * ray.direction_x +
        ray.direction_y * ray.direction_y +
        ray.direction_z * ray.direction_z;

    if (a <= 0.0f) {
        return false;
    }

    const float h =
        ray.direction_x * oc_x +
        ray.direction_y * oc_y +
        ray.direction_z * oc_z;

    const float c =
        oc_x * oc_x +
        oc_y * oc_y +
        oc_z * oc_z -
        radius * radius;

    const float discriminant = h * h - a * c;

    if (discriminant < 0.0f) {
        return false;
    }

    const float sqrt_discriminant = sqrtf(discriminant);

    // Try the closer intersection first.
    float t = (h - sqrt_discriminant) / a;

    // Match CPU Interval::surrounds(): endpoints are excluded.
    if (t <= ray_t_min || t >= ray_t_max) {
        // Try the farther intersection.
        t = (h + sqrt_discriminant) / a;

        if (t <= ray_t_min || t >= ray_t_max) {
            return false;
        }
    }

    const float px =
        ray.origin_x + t * ray.direction_x;

    const float py =
        ray.origin_y + t * ray.direction_y;

    const float pz =
        ray.origin_z + t * ray.direction_z;

    // Calculate the outward surface normal.
    float nx = (px - center_x) / radius;
    float ny = (py - center_y) / radius;
    float nz = (pz - center_z) / radius;

    // Match HitRecord::set_face_normal().
    const float direction_dot_normal =
        ray.direction_x * nx +
        ray.direction_y * ny +
        ray.direction_z * nz;

    if (direction_dot_normal >= 0.0f) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }

    hit_t = t;

    hit_x = px;
    hit_y = py;
    hit_z = pz;

    normal_x = nx;
    normal_y = ny;
    normal_z = nz;

    return true;
}

// Intersects a ray with a triangle using the PBRT-style
// shear transformation used by the CPU Triangle implementation.
__device__ bool gpu_triangle_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    // Load the triangle vertices.
    const float v1_x = primitive.parameters[0];
    const float v1_y = primitive.parameters[1];
    const float v1_z = primitive.parameters[2];

    const float v2_x = primitive.parameters[3];
    const float v2_y = primitive.parameters[4];
    const float v2_z = primitive.parameters[5];

    const float v3_x = primitive.parameters[6];
    const float v3_y = primitive.parameters[7];
    const float v3_z = primitive.parameters[8];

    // Calculate the outward normal.
    const float e1_x = v2_x - v1_x;
    const float e1_y = v2_y - v1_y;
    const float e1_z = v2_z - v1_z;

    const float e2_x = v3_x - v1_x;
    const float e2_y = v3_y - v1_y;
    const float e2_z = v3_z - v1_z;

    float nx = e1_y * e2_z - e1_z * e2_y;
    float ny = e1_z * e2_x - e1_x * e2_z;
    float nz = e1_x * e2_y - e1_y * e2_x;

    const float normal_length_squared =
        nx * nx + ny * ny + nz * nz;

    // Reject degenerate triangles.
    if (normal_length_squared == 0.0f) {
        return false;
    }

    // Translate vertices relative to the ray origin.
    float p1_x = v1_x - ray.origin_x;
    float p1_y = v1_y - ray.origin_y;
    float p1_z = v1_z - ray.origin_z;

    float p2_x = v2_x - ray.origin_x;
    float p2_y = v2_y - ray.origin_y;
    float p2_z = v2_z - ray.origin_z;

    float p3_x = v3_x - ray.origin_x;
    float p3_y = v3_y - ray.origin_y;
    float p3_z = v3_z - ray.origin_z;

    // Select the dominant ray direction axis.
    const float abs_dx = fabsf(ray.direction_x);
    const float abs_dy = fabsf(ray.direction_y);
    const float abs_dz = fabsf(ray.direction_z);

    int kz = 0;

    if (abs_dy > abs_dx) {
        kz = 1;
    }

    if (
        (kz == 0 && abs_dz > abs_dx) ||
        (kz == 1 && abs_dz > abs_dy)
    ) {
        kz = 2;
    }

    const int kx = (kz + 1) % 3;
    const int ky = (kx + 1) % 3;

    float d[3] = {
        ray.direction_x,
        ray.direction_y,
        ray.direction_z
    };

    float p1[3] = {p1_x, p1_y, p1_z};
    float p2[3] = {p2_x, p2_y, p2_z};
    float p3[3] = {p3_x, p3_y, p3_z};

    // Reject a zero-length ray direction.
    if (d[kz] == 0.0f) {
        return false;
    }

    // Permute coordinates.
    const float d_kz = d[kz];

    // Apply the shear transformation.
    const float sx = -d[kx] / d_kz;
    const float sy = -d[ky] / d_kz;
    const float sz = 1.0f / d_kz;

    p1[kx] += sx * p1[kz];
    p1[ky] += sy * p1[kz];

    p2[kx] += sx * p2[kz];
    p2[ky] += sy * p2[kz];

    p3[kx] += sx * p3[kz];
    p3[ky] += sy * p3[kz];

    // Calculate the edge functions.
    const float e0 =
        p2[kx] * p3[ky] -
        p2[ky] * p3[kx];

    const float e1 =
        p3[kx] * p1[ky] -
        p3[ky] * p1[kx];

    const float e2 =
        p1[kx] * p2[ky] -
        p1[ky] * p2[kx];

    // Reject if edge functions have mixed signs.
    if (
        (e0 < 0.0f || e1 < 0.0f || e2 < 0.0f) &&
        (e0 > 0.0f || e1 > 0.0f || e2 > 0.0f)
    ) {
        return false;
    }

    const float determinant = e0 + e1 + e2;

    if (determinant == 0.0f) {
        return false;
    }

    // Scale the vertex depths.
    p1[kz] *= sz;
    p2[kz] *= sz;
    p3[kz] *= sz;

    const float t_scaled =
        e0 * p1[kz] +
        e1 * p2[kz] +
        e2 * p3[kz];

    // Match CPU Interval::surrounds(): exclude endpoints.
    if (determinant < 0.0f) {
        if (
            t_scaled >= ray_t_min * determinant ||
            t_scaled <= ray_t_max * determinant
        ) {
            return false;
        }
    }
    else {
        if (
            t_scaled <= ray_t_min * determinant ||
            t_scaled >= ray_t_max * determinant
        ) {
            return false;
        }
    }

    // Calculate the intersection distance.
    const float inverse_determinant = 1.0f / determinant;

    const float t = t_scaled * inverse_determinant;

    // Calculate the intersection position.
    const float px =
        ray.origin_x + t * ray.direction_x;

    const float py =
        ray.origin_y + t * ray.direction_y;

    const float pz =
        ray.origin_z + t * ray.direction_z;

    // Normalize the outward normal.
    const float inverse_normal_length =
        rsqrtf(normal_length_squared);

    nx *= inverse_normal_length;
    ny *= inverse_normal_length;
    nz *= inverse_normal_length;

    // Match HitRecord::set_face_normal().
    const float direction_dot_normal =
        ray.direction_x * nx +
        ray.direction_y * ny +
        ray.direction_z * nz;

    if (direction_dot_normal >= 0.0f) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }

    hit_t = t;

    hit_x = px;
    hit_y = py;
    hit_z = pz;

    normal_x = nx;
    normal_y = ny;
    normal_z = nz;

    return true;
}

// Tests a candidate Cone intersection root, including clipping
// and the oriented surface normal.
__device__ bool gpu_cone_test_root(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float t,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    // Match CPU Interval::surrounds(): exclude both endpoints.
    if (t <= ray_t_min || t >= ray_t_max) {
        return false;
    }

    const float center_x = primitive.parameters[0];
    const float center_y = primitive.parameters[1];
    const float center_z = primitive.parameters[2];

    const float height = primitive.parameters[4];
    const float k = primitive.parameters[5];

    const float px =
        ray.origin_x + t * ray.direction_x;

    const float py =
        ray.origin_y + t * ray.direction_y;

    const float pz =
        ray.origin_z + t * ray.direction_z;

    // Cone clipping is performed in local coordinates.
    const float local_x = px - center_x;
    const float local_y = py - center_y;
    const float local_z = pz - center_z;

    if (local_y < 0.0f || local_y > height) {
        return false;
    }

    // Compute the outward normal.
    const float radial_length = sqrtf(
        local_x * local_x +
        local_z * local_z
    );

    float nx;
    float ny;
    float nz;

    // Match the CPU Cone apex normal.
    if (radial_length == 0.0f) {
        nx = 0.0f;
        ny = 1.0f;
        nz = 0.0f;
    } else {
        nx = local_x;
        ny = -k * radial_length;
        nz = local_z;

        const float normal_length = sqrtf(
            nx * nx +
            ny * ny +
            nz * nz
        );

        if (normal_length == 0.0f) {
            return false;
        }

        const float inverse_length = 1.0f / normal_length;

        nx *= inverse_length;
        ny *= inverse_length;
        nz *= inverse_length;
    }

    // Match HitRecord::set_face_normal().
    const float direction_dot_normal =
        ray.direction_x * nx +
        ray.direction_y * ny +
        ray.direction_z * nz;

    if (direction_dot_normal >= 0.0f) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }

    hit_t = t;

    hit_x = px;
    hit_y = py;
    hit_z = pz;

    normal_x = nx;
    normal_y = ny;
    normal_z = nz;

    return true;
}

// Intersects a ray with a GPU Cone.
__device__ bool gpu_cone_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    const float center_x = primitive.parameters[0];
    const float center_y = primitive.parameters[1];
    const float center_z = primitive.parameters[2];

    const float k = primitive.parameters[5];
    const float k_squared = k * k;

    // Ray origin relative to the Cone's center.
    const float ox = ray.origin_x - center_x;
    const float oy = ray.origin_y - center_y;
    const float oz = ray.origin_z - center_z;

    const float dx = ray.direction_x;
    const float dy = ray.direction_y;
    const float dz = ray.direction_z;

    // Solve:
    //
    // x^2 + z^2 - k^2*y^2 = 0
    //
    // after substituting the ray equation.
    const float a =
        dx * dx +
        dz * dz -
        k_squared * dy * dy;

    const float b = 2.0f * (
        ox * dx +
        oz * dz -
        k_squared * oy * dy
    );

    const float c =
        ox * ox +
        oz * oz -
        k_squared * oy * oy;

    // Handle the linear-degenerate case.
    if (a == 0.0f) {
        if (b == 0.0f) {
            return false;
        }

        const float t = -c / b;

        return gpu_cone_test_root(
            primitive,
            ray,
            ray_t_min,
            ray_t_max,
            t,
            hit_t,
            hit_x,
            hit_y,
            hit_z,
            normal_x,
            normal_y,
            normal_z
        );
    }

    const float discriminant = b * b - 4.0f * a * c;

    if (discriminant < 0.0f) {
        return false;
    }

    const float sqrt_discriminant = sqrtf(discriminant);

    // Try the nearer root first.
    const float first_root =
        (-b - sqrt_discriminant) / (2.0f * a);

    if (gpu_cone_test_root(
        primitive,
        ray,
        ray_t_min,
        ray_t_max,
        first_root,
        hit_t,
        hit_x,
        hit_y,
        hit_z,
        normal_x,
        normal_y,
        normal_z
    )) {
        return true;
    }

    // The nearer root may be outside the clipped Cone.
    // Try the farther root.
    const float second_root =
        (-b + sqrt_discriminant) / (2.0f * a);

    return gpu_cone_test_root(
        primitive,
        ray,
        ray_t_min,
        ray_t_max,
        second_root,
        hit_t,
        hit_x,
        hit_y,
        hit_z,
        normal_x,
        normal_y,
        normal_z
    );
}

__device__ bool gpu_quadric_test_root(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float t,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    if (t <= ray_t_min || t >= ray_t_max) {
        return false;
    }

    const float center_x = primitive.parameters[0];
    const float center_y = primitive.parameters[1];
    const float center_z = primitive.parameters[2];

    const float px = ray.origin_x + t * ray.direction_x;
    const float py = ray.origin_y + t * ray.direction_y;
    const float pz = ray.origin_z + t * ray.direction_z;

    const float local_x = px - center_x;
    const float local_y = py - center_y;
    const float local_z = pz - center_z;

    float nx = 0.0f;
    float ny = 0.0f;
    float nz = 0.0f;

    if (primitive.type == GPUPrimitiveType::Cylinder) {
        const float height = primitive.parameters[4];

        if (local_y < 0.0f || local_y > height) {
            return false;
        }

        nx = local_x;
        ny = 0.0f;
        nz = local_z;
    }
    else if (primitive.type == GPUPrimitiveType::Hyperboloid) {
        const float height = primitive.parameters[4];
        const float flare = primitive.parameters[5];

        const float half_height = height / 2.0f;

        if (
            local_y < -half_height ||
            local_y > half_height
        ) {
            return false;
        }

        const float flare_squared = flare * flare;

        nx = local_x;
        ny = -flare_squared * local_y;
        nz = local_z;
    }
    else if (
        primitive.type ==
        GPUPrimitiveType::HyperbolicParaboloid
    ) {
        const float size = primitive.parameters[3];
        const float height = primitive.parameters[4];

        const float radius_squared =
            local_x * local_x +
            local_z * local_z;

        const float half_height = height / 2.0f;

        if (
            radius_squared > size * size ||
            local_y < -half_height ||
            local_y > half_height
        ) {
            return false;
        }

        nx = 2.0f * local_x;
        ny = -1.0f;
        nz = -2.0f * local_z;
    }
    else {
        return false;
    }

    const float normal_length = sqrtf(
        nx * nx +
        ny * ny +
        nz * nz
    );

    if (normal_length == 0.0f) {
        return false;
    }

    const float inverse_length = 1.0f / normal_length;

    nx *= inverse_length;
    ny *= inverse_length;
    nz *= inverse_length;

    // Match CPU HitRecord::set_face_normal().
    const float direction_dot_normal =
        ray.direction_x * nx +
        ray.direction_y * ny +
        ray.direction_z * nz;

    if (direction_dot_normal >= 0.0f) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }

    hit_t = t;

    hit_x = px;
    hit_y = py;
    hit_z = pz;

    normal_x = nx;
    normal_y = ny;
    normal_z = nz;

    return true;
}


__device__ bool gpu_quadric_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    const float center_x = primitive.parameters[0];
    const float center_y = primitive.parameters[1];
    const float center_z = primitive.parameters[2];

    const float ox = ray.origin_x - center_x;
    const float oy = ray.origin_y - center_y;
    const float oz = ray.origin_z - center_z;

    const float dx = ray.direction_x;
    const float dy = ray.direction_y;
    const float dz = ray.direction_z;

    float a;
    float b;
    float c;

    if (primitive.type == GPUPrimitiveType::Cylinder) {
        const float radius = primitive.parameters[3];

        a = dx * dx + dz * dz;

        b = 2.0f * (
            ox * dx +
            oz * dz
        );

        c =
            ox * ox +
            oz * oz -
            radius * radius;
    }
    else if (primitive.type == GPUPrimitiveType::Hyperboloid) {
        const float flare = primitive.parameters[5];
        const float flare_squared = flare * flare;

        a =
            dx * dx +
            dz * dz -
            flare_squared * dy * dy;

        b = 2.0f * (
            ox * dx +
            oz * dz -
            flare_squared * oy * dy
        );

        c =
            ox * ox +
            oz * oz -
            flare_squared * oy * oy -
            primitive.parameters[3] * primitive.parameters[3];
    }
    else if (
        primitive.type ==
        GPUPrimitiveType::HyperbolicParaboloid
    ) {
        a = dx * dx - dz * dz;

        b = 2.0f * (
            ox * dx -
            oz * dz
        ) - dy;

        c =
            ox * ox -
            oz * oz -
            oy;
    }
    else {
        return false;
    }

    // Handle the linear-degenerate case.
    if (a == 0.0f) {
        if (b == 0.0f) {
            return false;
        }

        const float t = -c / b;

        return gpu_quadric_test_root(
            primitive,
            ray,
            ray_t_min,
            ray_t_max,
            t,
            hit_t,
            hit_x,
            hit_y,
            hit_z,
            normal_x,
            normal_y,
            normal_z
        );
    }

    const float discriminant = b * b - 4.0f * a * c;

    if (discriminant < 0.0f) {
        return false;
    }

    const float sqrt_discriminant = sqrtf(discriminant);

    const float first_root =
        (-b - sqrt_discriminant) / (2.0f * a);

    if (gpu_quadric_test_root(
        primitive,
        ray,
        ray_t_min,
        ray_t_max,
        first_root,
        hit_t,
        hit_x,
        hit_y,
        hit_z,
        normal_x,
        normal_y,
        normal_z
    )) {
        return true;
    }

    const float second_root =
        (-b + sqrt_discriminant) / (2.0f * a);

    return gpu_quadric_test_root(
        primitive,
        ray,
        ray_t_min,
        ray_t_max,
        second_root,
        hit_t,
        hit_x,
        hit_y,
        hit_z,
        normal_x,
        normal_y,
        normal_z
    );
}

// Stores the real roots of a polynomial of degree at most four.
struct GPUQuarticRoots {
    double values[4];
    int count;
};

// Appends a root without exceeding the fixed array capacity.
__device__ void gpu_quartic_push_root(
    GPUQuarticRoots& roots,
    double root
) {
    if (roots.count < 4) {
        roots.values[roots.count++] = root;
    }
}

// Solves a linear polynomial: ax + b = 0.
__device__ int gpu_solve_linear(
    double a,
    double b,
    GPUQuarticRoots& roots
) {
    if (fabs(a) < 1e-12) {
        return roots.count;
    }

    gpu_quartic_push_root(roots, -b / a);

    return roots.count;
}

// Solves a quadratic polynomial: ax^2 + bx + c = 0.
__device__ int gpu_solve_quadratic(
    double a,
    double b,
    double c,
    GPUQuarticRoots& roots
) {
    if (fabs(a) < 1e-12) {
        return gpu_solve_linear(b, c, roots);
    }

    const double discriminant = b * b - 4.0 * a * c;

    if (discriminant < 0.0) {
        return roots.count;
    }

    const double sqrt_discriminant = sqrt(discriminant);

    if (sqrt_discriminant == 0.0) {
        gpu_quartic_push_root(roots, -b / (2.0 * a));
        return roots.count;
    }

    // Use the numerically stable quadratic formula.
    const double q = -0.5 * (
        b + copysign(sqrt_discriminant, b)
    );

    gpu_quartic_push_root(roots, q / a);
    gpu_quartic_push_root(roots, c / q);

    return roots.count;
}

// Solves a cubic polynomial: ax^3 + bx^2 + cx + d = 0.
__device__ int gpu_solve_cubic(
    double a,
    double b,
    double c,
    double d,
    GPUQuarticRoots& roots
) {
    if (fabs(a) < 1e-12) {
        return gpu_solve_quadratic(b, c, d, roots);
    }

    // Normalize the polynomial.
    const double A = b / a;
    const double B = c / a;
    const double C = d / a;

    // Convert to depressed cubic: y^3 + py + q = 0.
    const double p = B - A * A / 3.0;

    const double q =
        2.0 * A * A * A / 27.0 -
        A * B / 3.0 +
        C;

    const double discriminant =
        q * q / 4.0 +
        p * p * p / 27.0;

    const double shift = A / 3.0;

    if (discriminant > 0.0) {
        const double sqrt_discriminant = sqrt(discriminant);

        const double u = cbrt(
            -q / 2.0 + sqrt_discriminant
        );

        const double v = cbrt(
            -q / 2.0 - sqrt_discriminant
        );

        gpu_quartic_push_root(
            roots,
            u + v - shift
        );
    }
    else if (discriminant == 0.0) {
        const double u = cbrt(-q / 2.0);

        gpu_quartic_push_root(
            roots,
            2.0 * u - shift
        );

        gpu_quartic_push_root(
            roots,
            -u - shift
        );
    }
    else {
        const double radius = 2.0 * sqrt(-p / 3.0);

        double ratio =
            (3.0 * q / (2.0 * p)) *
            sqrt(-3.0 / p);

        ratio = fmin(1.0, fmax(-1.0, ratio));

        const double theta = acos(ratio);

        const double pi_value =
            3.1415926535897932384626433832795;

        for (int k = 0; k < 3; k++) {
            const double angle =
                (theta + 2.0 * pi_value * k) / 3.0;

            gpu_quartic_push_root(
                roots,
                radius * cos(angle) - shift
            );
        }
    }

    return roots.count;
}

// Solves a quartic polynomial:
// ax^4 + bx^3 + cx^2 + dx + e = 0.
__device__ int gpu_solve_polynomial_degree_4(
    double a,
    double b,
    double c,
    double d,
    double e,
    GPUQuarticRoots& roots
) {
    // Match CPU degree reduction.
    if (fabs(a) < 1e-12) {
        if (fabs(b) < 1e-12) {
            if (fabs(c) < 1e-12) {
                return gpu_solve_linear(d, e, roots);
            }

            return gpu_solve_quadratic(c, d, e, roots);
        }

        return gpu_solve_cubic(b, c, d, e, roots);
    }

    // Normalize coefficients.
    b /= a;
    c /= a;
    d /= a;
    e /= a;

    // Convert to depressed quartic:
    // y^4 + p*y^2 + q*y + r = 0.
    const double b2 = b * b;

    const double p = c - 0.375 * b2;

    const double q =
        d - 0.5 * b * c + 0.125 * b2 * b;

    const double r =
        e - 0.25 * b * d
        + 0.0625 * b2 * c
        - 0.01171875 * b2 * b2;

    // Special case: biquadratic equation.
    if (fabs(q) < 1e-12) {
        const double disc = p * p - 4.0 * r;

        if (disc >= 0.0) {
            const double sq_disc = sqrt(disc);

            const double y1 = (-p - sq_disc) * 0.5;
            const double y2 = (-p + sq_disc) * 0.5;

            if (y1 >= 0.0) {
                const double sy = sqrt(y1);

                gpu_quartic_push_root(
                    roots,
                    sy - 0.25 * b
                );

                gpu_quartic_push_root(
                    roots,
                    -sy - 0.25 * b
                );
            }

            if (y2 >= 0.0 && y2 != y1) {
                const double sy = sqrt(y2);

                gpu_quartic_push_root(
                    roots,
                    sy - 0.25 * b
                );

                gpu_quartic_push_root(
                    roots,
                    -sy - 0.25 * b
                );
            }
        }

        return roots.count;
    }

    // Solve Ferrari's resolvent cubic.
    const double rc_b = 2.0 * p;
    const double rc_c = p * p - 4.0 * r;
    const double rc_d = -q * q;

    const double pb =
        rc_c - rc_b * rc_b / 3.0;

    const double qb = (
        2.0 * rc_b * rc_b * rc_b
        - 9.0 * rc_b * rc_c
        + 27.0 * rc_d
    ) / 27.0;

    double discriminant =
        qb * qb / 4.0 +
        pb * pb * pb / 27.0;

    if (discriminant < 0.0 &&
        discriminant > -1e-12) {
        discriminant = 0.0;
    }

    double z;

    if (discriminant >= 0.0) {
        const double sd = sqrt(discriminant);

        const double u = cbrt(-qb / 2.0 + sd);
        const double v = cbrt(-qb / 2.0 - sd);

        z = u + v - rc_b / 3.0;
    }
    else {
        const double safe_pb = fmin(0.0, pb);
        const double sqrt_term = sqrt(-safe_pb / 3.0);

        const double denom =
            2.0 * sqrt_term * sqrt_term * sqrt_term;

        const double ratio =
            (fabs(denom) < 1e-12)
                ? 0.0
                : -qb / denom;

        const double clamped_ratio =
            fmin(1.0, fmax(-1.0, ratio));

        const double phi = acos(clamped_ratio);

        z =
            2.0 * sqrt_term * cos(phi / 3.0)
            - rc_b / 3.0;
    }

    if (z <= 0.0) {
        return 0;
    }

    const double m = sqrt(z);

    const double factor_a =
        (p + z - q / m) / 2.0;

    const double factor_b =
        (p + z + q / m) / 2.0;

    const double d1 =
        m * m - 4.0 * factor_a;

    if (d1 >= 0.0) {
        const double sd1 = sqrt(d1);

        gpu_quartic_push_root(
            roots,
            (-m - sd1) * 0.5 - 0.25 * b
        );

        gpu_quartic_push_root(
            roots,
            (-m + sd1) * 0.5 - 0.25 * b
        );
    }

    const double d2 =
        m * m - 4.0 * factor_b;

    if (d2 >= 0.0) {
        const double sd2 = sqrt(d2);

        gpu_quartic_push_root(
            roots,
            (m - sd2) * 0.5 - 0.25 * b
        );

        gpu_quartic_push_root(
            roots,
            (m + sd2) * 0.5 - 0.25 * b
        );
    }

    return roots.count;
}

__device__ bool gpu_torus_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    const double center_x = primitive.parameters[0];
    const double center_y = primitive.parameters[1];
    const double center_z = primitive.parameters[2];

    const double major_radius = primitive.parameters[3];
    const double minor_radius = primitive.parameters[4];

    const double ox = ray.origin_x - center_x;
    const double oy = ray.origin_y - center_y;
    const double oz = ray.origin_z - center_z;

    const double dx = ray.direction_x;
    const double dy = ray.direction_y;
    const double dz = ray.direction_z;

    const double sum_d_sq =
        dx * dx + dy * dy + dz * dz;

    const double oc_dot_d =
        ox * dx + oy * dy + oz * dz;

    const double oc_sq =
        ox * ox + oy * oy + oz * oz;

    const double sum_d_xz_sq =
        dx * dx + dz * dz;

    const double oc_dot_d_xz =
        ox * dx + oz * dz;

    const double oc_xz_sq =
        ox * ox + oz * oz;

    const double m =
        oc_sq +
        major_radius * major_radius -
        minor_radius * minor_radius;

    const double a =
        sum_d_sq * sum_d_sq;

    const double b =
        4.0 * sum_d_sq * oc_dot_d;

    const double c =
        2.0 * sum_d_sq * m +
        4.0 * oc_dot_d * oc_dot_d -
        4.0 * major_radius * major_radius *
            sum_d_xz_sq;

    const double d =
        4.0 * oc_dot_d * m -
        8.0 * major_radius * major_radius *
            oc_dot_d_xz;

    const double e =
        m * m -
        4.0 * major_radius * major_radius *
            oc_xz_sq;

    GPUQuarticRoots roots{};

    if (gpu_solve_polynomial_degree_4(
        a, b, c, d, e, roots
    ) == 0) {
        return false;
    }

    // Match CPU Quartic::hit(): sort roots in ascending order.
    for (int i = 1; i < roots.count; i++) {
        const double value = roots.values[i];
        int j = i - 1;

        while (j >= 0 && roots.values[j] > value) {
            roots.values[j + 1] = roots.values[j];
            j--;
        }

        roots.values[j + 1] = value;
    }

    // Match CPU Interval::surrounds(): exclude both endpoints.
    for (int i = 0; i < roots.count; i++) {
        const double t = roots.values[i];

        if (
            t <= static_cast<double>(ray_t_min) ||
            t >= static_cast<double>(ray_t_max)
        ) {
            continue;
        }

        const double px =
            ray.origin_x + t * ray.direction_x;

        const double py =
            ray.origin_y + t * ray.direction_y;

        const double pz =
            ray.origin_z + t * ray.direction_z;

        const double x = px - center_x;
        const double y = py - center_y;
        const double z = pz - center_z;

        const double sum_sq =
            x * x + y * y + z * z;

        const double ring_term =
            sum_sq +
            major_radius * major_radius -
            minor_radius * minor_radius;
        const double tube_term =
            4.0 * major_radius * major_radius *
            (x * x + z * z);
        const double implicit_residual =
            ring_term * ring_term - tube_term;
        const double residual_scale =
            fabs(ring_term * ring_term) + fabs(tube_term);

        if (!(
            fabs(implicit_residual) <=
            1e-8 * fmax(1.0, residual_scale)
        )) {
            continue;
        }

        const double common =
            4.0 * ring_term;

        double nx =
            (common - 8.0 * major_radius * major_radius) * x;

        double ny = common * y;

        double nz =
            (common - 8.0 * major_radius * major_radius) * z;

        const double normal_length_squared =
            nx * nx + ny * ny + nz * nz;

        // Match CPU Torus::compute_normal().
        if (normal_length_squared < 1e-12) {
            nx = 0.0;
            ny = 0.0;
            nz = 1.0;
        } else {
            const double normal_length =
                sqrt(normal_length_squared);

            nx /= normal_length;
            ny /= normal_length;
            nz /= normal_length;
        }

        // Match HitRecord::set_face_normal().
        const double direction_dot_normal =
            dx * nx + dy * ny + dz * nz;

        if (direction_dot_normal >= 0.0) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }

        hit_t = static_cast<float>(t);

        hit_x = static_cast<float>(px);
        hit_y = static_cast<float>(py);
        hit_z = static_cast<float>(pz);

        normal_x = static_cast<float>(nx);
        normal_y = static_cast<float>(ny);
        normal_z = static_cast<float>(nz);

        return true;
    }

    return false;
}

__device__ bool gpu_bohemian_dome_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    const double center_x = primitive.parameters[0];
    const double center_y = primitive.parameters[1];
    const double center_z = primitive.parameters[2];

    const double radius = primitive.parameters[3];
    const double radius_squared = radius * radius;

    const double ox = ray.origin_x - center_x;
    const double oy = ray.origin_y - center_y;
    const double oz = ray.origin_z - center_z;

    const double dx = ray.direction_x;
    const double dy = ray.direction_y;
    const double dz = ray.direction_z;

    const double direction_length_squared =
        dx * dx + dy * dy + dz * dz;

    if (direction_length_squared == 0.0) {
        return false;
    }

    const double center_t =
        -(ox * dx + oy * dy + oz * dz) /
        direction_length_squared;
    const double closest_x = ox + center_t * dx;
    const double closest_y = oy + center_t * dy;
    const double closest_z = oz + center_t * dz;
    const double line_distance_squared =
        closest_x * closest_x +
        closest_y * closest_y +
        closest_z * closest_z;
    const double line_tolerance_squared =
        1e-20 * fmax(1.0, ox * ox + oy * oy + oz * oz);

    if (line_distance_squared <= line_tolerance_squared) {
        const double quartic_term =
            direction_length_squared * direction_length_squared -
            4.0 * dx * dx * dz * dz;

        if (dy == 0.0 &&
            fabs(quartic_term) <=
                1e-14 *
                direction_length_squared *
                direction_length_squared) {
            return false;
        }

        if (quartic_term <= 0.0) {
            return false;
        }

        const double offset_t =
            2.0 * radius * fabs(dy) / sqrt(quartic_term);
        double center_line_roots[3] = {
            center_t,
            center_t - offset_t,
            center_t + offset_t
        };

        for (int i = 0; i < 3; ++i) {
            for (int j = i + 1; j < 3; ++j) {
                if (center_line_roots[j] < center_line_roots[i]) {
                    const double temp = center_line_roots[i];
                    center_line_roots[i] = center_line_roots[j];
                    center_line_roots[j] = temp;
                }
            }
        }

        for (int i = 0; i < 3; ++i) {
            const double t = center_line_roots[i];

            if (t <= 0.0001 ||
                t <= ray_t_min ||
                t >= ray_t_max) {
                continue;
            }

            const double px = ray.origin_x + t * ray.direction_x;
            const double py = ray.origin_y + t * ray.direction_y;
            const double pz = ray.origin_z + t * ray.direction_z;
            const double x = px - center_x;
            const double y = py - center_y;
            const double z = pz - center_z;
            const double clipping_tolerance = radius * 1.001;

            if (fabs(x) > clipping_tolerance ||
                fabs(z) > clipping_tolerance ||
                fabs(y) > 2.0 * clipping_tolerance) {
                continue;
            }

            const double s =
                x * x + y * y + z * z -
                2.0 * radius_squared;
            double nx =
                4.0 * x * (
                    s + 2.0 * (radius_squared - z * z)
                );
            double ny = 4.0 * y * s;
            double nz =
                4.0 * z * (
                    s + 2.0 * (radius_squared - x * x)
                );
            const double normal_length_squared =
                nx * nx + ny * ny + nz * nz;

            if (normal_length_squared < 1e-12) {
                nx = 0.0;
                ny = 0.0;
                nz = 1.0;
            }
            else {
                const double inverse_normal_length =
                    1.0 / sqrt(normal_length_squared);
                nx *= inverse_normal_length;
                ny *= inverse_normal_length;
                nz *= inverse_normal_length;
            }

            if (dx * nx + dy * ny + dz * nz >= 0.0) {
                nx = -nx;
                ny = -ny;
                nz = -nz;
            }

            hit_t = static_cast<float>(t);
            hit_x = static_cast<float>(px);
            hit_y = static_cast<float>(py);
            hit_z = static_cast<float>(pz);
            normal_x = static_cast<float>(nx);
            normal_y = static_cast<float>(ny);
            normal_z = static_cast<float>(nz);
            return true;
        }

        return false;
    }

    const double s0 =
        ox * ox + oy * oy + oz * oz -
        2.0 * radius_squared;

    const double s1 =
        2.0 * (ox * dx + oy * dy + oz * dz);

    const double s2 =
        dx * dx + dy * dy + dz * dz;

    const double x0 = radius_squared - ox * ox;
    const double x1 = -2.0 * ox * dx;
    const double x2 = -dx * dx;

    const double z0 = radius_squared - oz * oz;
    const double z1 = -2.0 * oz * dz;
    const double z2 = -dz * dz;

    // Match BohemianDome::solve_coefficients().
    const double a =
        s2 * s2 - 4.0 * x2 * z2;

    const double b =
        2.0 * s1 * s2 -
        4.0 * (x1 * z2 + x2 * z1);

    const double c =
        s1 * s1 +
        2.0 * s0 * s2 -
        4.0 * (x0 * z2 + x1 * z1 + x2 * z0);

    const double d =
        2.0 * s0 * s1 -
        4.0 * (x0 * z1 + x1 * z0);

    const double e =
        s0 * s0 - 4.0 * x0 * z0;

    GPUQuarticRoots roots{};

    if (gpu_solve_polynomial_degree_4(
        a, b, c, d, e, roots
    ) == 0) {
        return false;
    }

    // Match CPU Quartic::hit(): sort roots in ascending order.
    for (int i = 1; i < roots.count; i++) {
        const double value = roots.values[i];
        int j = i - 1;

        while (j >= 0 && roots.values[j] > value) {
            roots.values[j + 1] = roots.values[j];
            j--;
        }

        roots.values[j + 1] = value;
    }

    for (int i = 0; i < roots.count; i++) {
        const double t = roots.values[i];

        // Match CPU Quartic::hit() and Interval::surrounds().
        if (
            t <= 0.0001 ||
            t <= static_cast<double>(ray_t_min) ||
            t >= static_cast<double>(ray_t_max)
        ) {
            continue;
        }

        const double px =
            ray.origin_x + t * ray.direction_x;

        const double py =
            ray.origin_y + t * ray.direction_y;

        const double pz =
            ray.origin_z + t * ray.direction_z;

        const double x = px - center_x;
        const double y = py - center_y;
        const double z = pz - center_z;

        // Match BohemianDome::clipping_check().
        const double clipping_tolerance = radius * 1.001;

        if (
            fabs(x) > clipping_tolerance ||
            fabs(z) > clipping_tolerance ||
            fabs(y) > 2.0 * clipping_tolerance
        ) {
            continue;
        }

        // Match BohemianDome::compute_normal().
        const double s =
            x * x + y * y + z * z -
            2.0 * radius_squared;

        double nx =
            4.0 * x * (
                s + 2.0 * (radius_squared - z * z)
            );

        double ny = 4.0 * y * s;

        double nz =
            4.0 * z * (
                s + 2.0 * (radius_squared - x * x)
            );

        const double normal_length_squared =
            nx * nx + ny * ny + nz * nz;

        if (normal_length_squared < 1e-12) {
            nx = 0.0;
            ny = 0.0;
            nz = 1.0;
        } else {
            const double normal_length =
                sqrt(normal_length_squared);

            nx /= normal_length;
            ny /= normal_length;
            nz /= normal_length;
        }

        // Match HitRecord::set_face_normal().
        const double direction_dot_normal =
            dx * nx + dy * ny + dz * nz;

        if (direction_dot_normal >= 0.0) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }

        hit_t = static_cast<float>(t);

        hit_x = static_cast<float>(px);
        hit_y = static_cast<float>(py);
        hit_z = static_cast<float>(pz);

        normal_x = static_cast<float>(nx);
        normal_y = static_cast<float>(ny);
        normal_z = static_cast<float>(nz);

        return true;
    }

    return false;
}
__device__ bool gpu_chair_surface_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    const double center_x = primitive.parameters[0];
    const double center_y = primitive.parameters[1];
    const double center_z = primitive.parameters[2];

    const double shape_a = primitive.parameters[3];
    const double shape_b = primitive.parameters[4];
    const double scale_k = primitive.parameters[5];

    const double ox = ray.origin_x - center_x;
    const double oy = ray.origin_y - center_y;
    const double oz = ray.origin_z - center_z;

    const double dx = ray.direction_x;
    const double dy = ray.direction_y;
    const double dz = ray.direction_z;

    const double k2 = scale_k * scale_k;

    // Match the CPU's infinite-cylinder clipping.
    const double max_radius = scale_k * 0.95;

    const double A_cyl = dx * dx + dy * dy;
    const double B_cyl = 2.0 * (ox * dx + oy * dy);
    const double C_cyl =
        ox * ox + oy * oy - max_radius * max_radius;

    double cyl_tmin = ray_t_min;
    double cyl_tmax = ray_t_max;

    if (A_cyl < 1e-12) {
        if (C_cyl > 0.0) {
            return false;
        }
    }
    else {
        const double discriminant =
            B_cyl * B_cyl - 4.0 * A_cyl * C_cyl;

        if (discriminant < 0.0) {
            return false;
        }

        const double sqrt_discriminant = sqrt(discriminant);

        double t0 =
            (-B_cyl - sqrt_discriminant) / (2.0 * A_cyl);

        double t1 =
            (-B_cyl + sqrt_discriminant) / (2.0 * A_cyl);

        if (t0 > t1) {
            const double temp = t0;
            t0 = t1;
            t1 = temp;
        }

        cyl_tmin = fmax(cyl_tmin, t0);
        cyl_tmax = fmin(cyl_tmax, t1);

        if (cyl_tmin > cyl_tmax) {
            return false;
        }
    }

    // CPU ChairSurface quartic coefficients.
    const double q0 =
        ox * ox + oy * oy + oz * oz - shape_a * k2;

    const double q1 =
        2.0 * (ox * dx + oy * dy + oz * dz);

    const double q2 =
        dx * dx + dy * dy + dz * dz;

    const double u0 =
        (oz - scale_k) * (oz - scale_k) - 2.0 * ox * ox;

    const double u1 =
        2.0 * (oz - scale_k) * dz - 4.0 * ox * dx;

    const double u2 =
        dz * dz - 2.0 * dx * dx;

    const double v0 =
        (oz + scale_k) * (oz + scale_k) - 2.0 * oy * oy;

    const double v1 =
        2.0 * (oz + scale_k) * dz - 4.0 * oy * dy;

    const double v2 =
        dz * dz - 2.0 * dy * dy;

    const double a =
        q2 * q2 - shape_b * u2 * v2;

    const double b =
        2.0 * q1 * q2
        - shape_b * (u1 * v2 + u2 * v1);

    const double c =
        q1 * q1
        + 2.0 * q0 * q2
        - shape_b * (u0 * v2 + u1 * v1 + u2 * v0);

    const double d =
        2.0 * q0 * q1
        - shape_b * (u0 * v1 + u1 * v0);

    const double e =
        q0 * q0 - shape_b * u0 * v0;

    GPUQuarticRoots roots{};

    const int root_count =
        gpu_solve_polynomial_degree_4(
            a, b, c, d, e, roots
        );

    // Sort roots in ascending order.
    for (int i = 0; i < root_count; ++i) {
        for (int j = i + 1; j < root_count; ++j) {
            if (roots.values[j] < roots.values[i]) {
                const double temp = roots.values[i];
                roots.values[i] = roots.values[j];
                roots.values[j] = temp;
            }
        }
    }

    for (int i = 0; i < root_count; ++i) {
        const double t = roots.values[i];

        if (t <= 0.001 ||
            t < cyl_tmin ||
            t > cyl_tmax ||
            t <= ray_t_min ||
            t >= ray_t_max) {
            continue;
        }

        const double px = ox + t * dx;
        const double py = oy + t * dy;
        const double pz = oz + t * dz;

        // CPU ChairSurface z clipping.
        if (fabs(pz) > scale_k * 1.05) {
            continue;
        }

        const double x2 = px * px;
        const double y2 = py * py;
        const double z2 = pz * pz;

        const double q =
            x2 + y2 + z2 - shape_a * k2;

        const double u =
            (pz - scale_k) * (pz - scale_k) - 2.0 * x2;

        const double v =
            (pz + scale_k) * (pz + scale_k) - 2.0 * y2;

        double nx =
            4.0 * px * q + 4.0 * shape_b * px * v;

        double ny =
            4.0 * py * q + 4.0 * shape_b * py * u;

        double nz =
            4.0 * pz * q
            - 2.0 * shape_b *
                ((pz - scale_k) * v + (pz + scale_k) * u);

        const double normal_length_squared =
            nx * nx + ny * ny + nz * nz;

        if (normal_length_squared < 1e-12) {
            nx = 0.0;
            ny = 0.0;
            nz = 1.0;
        }
        else {
            const double inv_length =
                1.0 / sqrt(normal_length_squared);

            nx *= inv_length;
            ny *= inv_length;
            nz *= inv_length;
        }

        // Orient the normal against the incoming ray.
        if (dx * nx + dy * ny + dz * nz > 0.0) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }

        hit_t = static_cast<float>(t);

        hit_x = static_cast<float>(ray.origin_x + t * dx);
        hit_y = static_cast<float>(ray.origin_y + t * dy);
        hit_z = static_cast<float>(ray.origin_z + t * dz);

        normal_x = static_cast<float>(nx);
        normal_y = static_cast<float>(ny);
        normal_z = static_cast<float>(nz);

        return true;
    }

    return false;
}


__device__ bool gpu_kummer_surface_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    const double center_x = primitive.parameters[0];
    const double center_y = primitive.parameters[1];
    const double center_z = primitive.parameters[2];

    const double lambda = primitive.parameters[3];
    const double scale = primitive.parameters[4];

    const double ox = (ray.origin_x - center_x) / scale;
    const double oy = (ray.origin_y - center_y) / scale;
    const double oz = (ray.origin_z - center_z) / scale;

    const double dx = ray.direction_x / scale;
    const double dy = ray.direction_y / scale;
    const double dz = ray.direction_z / scale;

    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    const double ox2 = ox * ox;
    const double oy2 = oy * oy;
    const double oz2 = oz * oz;

    const double oxdx = ox * dx;
    const double oydy = oy * dy;
    const double ozdz = oz * dz;

    const double S2 = dx2 + dy2 + dz2;
    const double S1 = 2.0 * (oxdx + oydy + ozdz);
    const double S0 = ox2 + oy2 + oz2;

    const double C4 =
        dx2 * dy2 + dy2 * dz2 + dz2 * dx2;

    const double C3 =
        2.0 * (
            oxdx * (dy2 + dz2)
            + oydy * (dx2 + dz2)
            + ozdz * (dx2 + dy2)
        );

    const double C2 =
        ox2 * (dy2 + dz2)
        + oy2 * (dx2 + dz2)
        + oz2 * (dx2 + dy2)
        + 4.0 * (
            oxdx * oydy
            + oydy * ozdz
            + ozdz * oxdx
        );

    const double C1 =
        2.0 * (
            oxdx * (oy2 + oz2)
            + oydy * (ox2 + oz2)
            + ozdz * (ox2 + oy2)
        );

    const double C0 =
        ox2 * oy2 + oy2 * oz2 + oz2 * ox2;

    // CPU KummerSurface quartic coefficients.
    const double a = S2 * S2 - 4.0 * C4;

    const double b = 2.0 * S2 * S1 - 4.0 * C3;

    const double c =
        S1 * S1 + 2.0 * S2 * S0
        - 4.0 * C2 - lambda * S2;

    const double d =
        2.0 * S1 * S0 - 4.0 * C1 - lambda * S1;

    const double e =
        S0 * S0 - 4.0 * C0
        - lambda * (S0 - 1.0) + 1.0;

    GPUQuarticRoots roots{};

    const int root_count =
        gpu_solve_polynomial_degree_4(
            a, b, c, d, e, roots
        );

    for (int i = 0; i < root_count; ++i) {
        for (int j = i + 1; j < root_count; ++j) {
            if (roots.values[j] < roots.values[i]) {
                const double temp = roots.values[i];
                roots.values[i] = roots.values[j];
                roots.values[j] = temp;
            }
        }
    }

    for (int i = 0; i < root_count; ++i) {
        const double t = roots.values[i];

        if (t <= 0.0001 ||
            t <= ray_t_min ||
            t >= ray_t_max) {
            continue;
        }

        const double x = ox + t * dx;
        const double y = oy + t * dy;
        const double z = oz + t * dz;

        // CPU KummerSurface clipping.
        if (fabs(x) > 2.2 ||
            fabs(y) > 2.2 ||
            fabs(z) > 2.2) {
            continue;
        }

        const double x2 = x * x;
        const double y2 = y * y;
        const double z2 = z * z;

        double nx =
            4.0 * x * (x2 - y2 - z2) - 2.0 * lambda * x;

        double ny =
            4.0 * y * (y2 - x2 - z2) - 2.0 * lambda * y;

        double nz =
            4.0 * z * (z2 - x2 - y2) - 2.0 * lambda * z;

        const double normal_length_squared =
            nx * nx + ny * ny + nz * nz;

        if (normal_length_squared < 1e-12) {
            nx = 0.0;
            ny = 0.0;
            nz = 1.0;
        }
        else {
            const double inv_length =
                1.0 / sqrt(normal_length_squared);

            nx *= inv_length;
            ny *= inv_length;
            nz *= inv_length;
        }

        if (dx * nx + dy * ny + dz * nz > 0.0) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }

        hit_t = static_cast<float>(t);

        hit_x = static_cast<float>(ray.origin_x + t * ray.direction_x);
        hit_y = static_cast<float>(ray.origin_y + t * ray.direction_y);
        hit_z = static_cast<float>(ray.origin_z + t * ray.direction_z);

        normal_x = static_cast<float>(nx);
        normal_y = static_cast<float>(ny);
        normal_z = static_cast<float>(nz);

        return true;
    }

    return false;
}


__device__ bool gpu_roman_surface_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    const double center_x = primitive.parameters[0];
    const double center_y = primitive.parameters[1];
    const double center_z = primitive.parameters[2];

    const double scale = primitive.parameters[3];
    const double shape_mu = primitive.parameters[4];

    const double ox = (ray.origin_x - center_x) / scale;
    const double oy = (ray.origin_y - center_y) / scale;
    const double oz = (ray.origin_z - center_z) / scale;

    const double dx = ray.direction_x / scale;
    const double dy = ray.direction_y / scale;
    const double dz = ray.direction_z / scale;

    const double direction_length_squared =
        dx * dx + dy * dy + dz * dz;

    if (direction_length_squared == 0.0) {
        return false;
    }

    const double center_t =
        -(ox * dx + oy * dy + oz * dz) /
        direction_length_squared;
    const double closest_x = ox + center_t * dx;
    const double closest_y = oy + center_t * dy;
    const double closest_z = oz + center_t * dz;
    const double line_distance_squared =
        closest_x * closest_x +
        closest_y * closest_y +
        closest_z * closest_z;
    const double line_tolerance_squared =
        1e-20 * fmax(1.0, ox * ox + oy * oy + oz * oz);

    if (line_distance_squared <= line_tolerance_squared) {
        const double quartic_term =
            dx * dx * dy * dy +
            dy * dy * dz * dz +
            dz * dz * dx * dx;

        if (quartic_term == 0.0) {
            return false;
        }

        const double cubic_term = dx * dy * dz;
        double center_line_roots[2] = {
            center_t,
            center_t + shape_mu * cubic_term / quartic_term
        };

        if (center_line_roots[1] < center_line_roots[0]) {
            const double temp = center_line_roots[0];
            center_line_roots[0] = center_line_roots[1];
            center_line_roots[1] = temp;
        }

        for (int i = 0; i < 2; ++i) {
            const double t = center_line_roots[i];

            if (t <= 0.0001 ||
                t <= ray_t_min ||
                t >= ray_t_max) {
                continue;
            }

            const double x = ox + t * dx;
            const double y = oy + t * dy;
            const double z = oz + t * dz;

            if (fabs(x) > 1.05 ||
                fabs(y) > 1.05 ||
                fabs(z) > 1.05) {
                continue;
            }

            const double x2 = x * x;
            const double y2 = y * y;
            const double z2 = z * z;

            double nx =
                2.0 * x * (y2 + z2) - shape_mu * y * z;
            double ny =
                2.0 * y * (x2 + z2) - shape_mu * x * z;
            double nz =
                2.0 * z * (x2 + y2) - shape_mu * x * y;

            const double normal_length_squared =
                nx * nx + ny * ny + nz * nz;

            if (normal_length_squared < 1e-12) {
                nx = 0.0;
                ny = 0.0;
                nz = 1.0;
            }
            else {
                const double inverse_normal_length =
                    1.0 / sqrt(normal_length_squared);
                nx *= inverse_normal_length;
                ny *= inverse_normal_length;
                nz *= inverse_normal_length;
            }

            if (dx * nx + dy * ny + dz * nz >= 0.0) {
                nx = -nx;
                ny = -ny;
                nz = -nz;
            }

            hit_t = static_cast<float>(t);
            hit_x = static_cast<float>(
                ray.origin_x + t * ray.direction_x
            );
            hit_y = static_cast<float>(
                ray.origin_y + t * ray.direction_y
            );
            hit_z = static_cast<float>(
                ray.origin_z + t * ray.direction_z
            );
            normal_x = static_cast<float>(nx);
            normal_y = static_cast<float>(ny);
            normal_z = static_cast<float>(nz);
            return true;
        }

        return false;
    }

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

    const double l2 =
        ox * dy * dz
        + oy * dx * dz
        + oz * dx * dy;

    const double l1 =
        ox * oy * dz
        + ox * oz * dy
        + oy * oz * dx;

    const double l0 = ox * oy * oz;

    // CPU RomanSurface quartic coefficients.
    const double a = c4;
    const double b = c3 - shape_mu * l3;
    const double c = c2 - shape_mu * l2;
    const double d = c1 - shape_mu * l1;
    const double e = c0 - shape_mu * l0;

    // Detect a quartic that is numerically a perfect fourth power.
    GPUQuarticRoots roots{};

    if (fabs(a) > 1e-12) {
        const double B = b / a;
        const double C = c / a;
        const double D = d / a;
        const double E = e / a;

        const double h = B * 0.25;

        const double expected_C = 6.0 * h * h;
        const double expected_D = 4.0 * h * h * h;
        const double expected_E = h * h * h * h;

        const double tolerance = 1e-10;

        const bool perfect_fourth_power =
            fabs(C - expected_C) <=
                tolerance * fmax(1.0, fabs(C)) &&

            fabs(D - expected_D) <=
                tolerance * fmax(1.0, fabs(D)) &&

            fabs(E - expected_E) <=
                tolerance * fmax(1.0, fabs(E));

        if (perfect_fourth_power) {
            gpu_quartic_push_root(roots, -h);
        }
    }

    // Fall back to the general quartic solver when this is not
    // a numerically perfect fourth power.
    if (roots.count == 0) {
        gpu_solve_polynomial_degree_4(
            a, b, c, d, e, roots
        );
    }

    const int root_count = roots.count;

    for (int i = 0; i < root_count; ++i) {
        for (int j = i + 1; j < root_count; ++j) {
            if (roots.values[j] < roots.values[i]) {
                const double temp = roots.values[i];
                roots.values[i] = roots.values[j];
                roots.values[j] = temp;
            }
        }
    }

    for (int i = 0; i < root_count; ++i) {
        const double t = roots.values[i];

        if (t <= 0.0001 ||
            t <= ray_t_min ||
            t >= ray_t_max) {
            continue;
        }

        const double x = ox + t * dx;
        const double y = oy + t * dy;
        const double z = oz + t * dz;

        // CPU RomanSurface clipping.
        if (fabs(x) > 1.05 ||
            fabs(y) > 1.05 ||
            fabs(z) > 1.05) {
            continue;
        }

        const double x2 = x * x;
        const double y2 = y * y;
        const double z2 = z * z;

        double nx =
            2.0 * x * (y2 + z2) - shape_mu * y * z;

        double ny =
            2.0 * y * (x2 + z2) - shape_mu * x * z;

        double nz =
            2.0 * z * (x2 + y2) - shape_mu * x * y;

        const double normal_length_squared =
            nx * nx + ny * ny + nz * nz;

        if (normal_length_squared < 1e-12) {
            nx = 0.0;
            ny = 0.0;
            nz = 1.0;
        }
        else {
            const double inv_length =
                1.0 / sqrt(normal_length_squared);

            nx *= inv_length;
            ny *= inv_length;
            nz *= inv_length;
        }

        if (dx * nx + dy * ny + dz * nz >= 0.0) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }

        hit_t = static_cast<float>(t);

        hit_x = static_cast<float>(ray.origin_x + t * ray.direction_x);
        hit_y = static_cast<float>(ray.origin_y + t * ray.direction_y);
        hit_z = static_cast<float>(ray.origin_z + t * ray.direction_z);

        normal_x = static_cast<float>(nx);
        normal_y = static_cast<float>(ny);
        normal_z = static_cast<float>(nz);

        return true;
    }

    return false;
}


__device__ bool gpu_goursat_surface_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    const double center_x = primitive.parameters[0];
    const double center_y = primitive.parameters[1];
    const double center_z = primitive.parameters[2];

    const double scale = primitive.parameters[3];

    const double param_a = primitive.parameters[4];
    const double param_b = primitive.parameters[5];
    const double param_c = primitive.parameters[6];

    const double ox = (ray.origin_x - center_x) / scale;
    const double oy = (ray.origin_y - center_y) / scale;
    const double oz = (ray.origin_z - center_z) / scale;

    const double dx = ray.direction_x / scale;
    const double dy = ray.direction_y / scale;
    const double dz = ray.direction_z / scale;

    const double ox2 = ox * ox;
    const double oy2 = oy * oy;
    const double oz2 = oz * oz;

    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    const double S2 = dx2 + dy2 + dz2;

    const double S1 =
        2.0 * (ox * dx + oy * dy + oz * dz);

    const double S0 = ox2 + oy2 + oz2;

    const double F4_4 =
        dx2 * dx2 + dy2 * dy2 + dz2 * dz2;

    const double F4_3 =
        4.0 * (
            ox * dx * dx2
            + oy * dy * dy2
            + oz * dz * dz2
        );

    const double F4_2 =
        6.0 * (
            ox2 * dx2
            + oy2 * dy2
            + oz2 * dz2
        );

    const double F4_1 =
        4.0 * (
            ox2 * ox * dx
            + oy2 * oy * dy
            + oz2 * oz * dz
        );

    const double F4_0 =
        ox2 * ox2 + oy2 * oy2 + oz2 * oz2;

    // CPU GoursatSurface quartic coefficients.
    const double a =
        F4_4 + param_a * S2 * S2;

    const double b =
        F4_3 + param_a * (2.0 * S2 * S1)
        + param_b * S2;

    const double c =
        F4_2
        + param_a * (S1 * S1 + 2.0 * S2 * S0)
        + param_b * S1;

    const double d =
        F4_1 + param_a * (2.0 * S1 * S0)
        + param_b * S0;

    const double e =
        F4_0 + param_a * S0 * S0
        + param_b * S0 + param_c;

    GPUQuarticRoots roots{};

    const int root_count =
        gpu_solve_polynomial_degree_4(
            a, b, c, d, e, roots
        );

    for (int i = 0; i < root_count; ++i) {
        for (int j = i + 1; j < root_count; ++j) {
            if (roots.values[j] < roots.values[i]) {
                const double temp = roots.values[i];
                roots.values[i] = roots.values[j];
                roots.values[j] = temp;
            }
        }
    }

    for (int i = 0; i < root_count; ++i) {
        const double t = roots.values[i];

        if (t <= 0.0001 ||
            t <= ray_t_min ||
            t >= ray_t_max) {
            continue;
        }

        const double x = ox + t * dx;
        const double y = oy + t * dy;
        const double z = oz + t * dz;

        // CPU GoursatSurface clipping.
        if (fabs(x) > 2.0 ||
            fabs(y) > 2.0 ||
            fabs(z) > 2.0) {
            continue;
        }

        const double sum_squared =
            x * x + y * y + z * z;

        const double factor =
            4.0 * param_a * sum_squared + 2.0 * param_b;

        double nx = 4.0 * x * x * x + x * factor;
        double ny = 4.0 * y * y * y + y * factor;
        double nz = 4.0 * z * z * z + z * factor;

        const double normal_length_squared =
            nx * nx + ny * ny + nz * nz;

        if (normal_length_squared < 1e-12) {
            nx = 0.0;
            ny = 0.0;
            nz = 1.0;
        }
        else {
            const double inv_length =
                1.0 / sqrt(normal_length_squared);

            nx *= inv_length;
            ny *= inv_length;
            nz *= inv_length;
        }

        if (dx * nx + dy * ny + dz * nz > 0.0) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }

        hit_t = static_cast<float>(t);

        hit_x = static_cast<float>(ray.origin_x + t * ray.direction_x);
        hit_y = static_cast<float>(ray.origin_y + t * ray.direction_y);
        hit_z = static_cast<float>(ray.origin_z + t * ray.direction_z);

        normal_x = static_cast<float>(nx);
        normal_y = static_cast<float>(ny);
        normal_z = static_cast<float>(nz);

        return true;
    }

    return false;
}


__device__ bool gpu_tangle_cube_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    const double center_x = primitive.parameters[0];
    const double center_y = primitive.parameters[1];
    const double center_z = primitive.parameters[2];

    const double scale = primitive.parameters[3];

    const double ox = (ray.origin_x - center_x) / scale;
    const double oy = (ray.origin_y - center_y) / scale;
    const double oz = (ray.origin_z - center_z) / scale;

    const double dx = ray.direction_x / scale;
    const double dy = ray.direction_y / scale;
    const double dz = ray.direction_z / scale;

    const double ox2 = ox * ox;
    const double oy2 = oy * oy;
    const double oz2 = oz * oz;

    const double dx2 = dx * dx;
    const double dy2 = dy * dy;
    const double dz2 = dz * dz;

    const double ox3 = ox2 * ox;
    const double oy3 = oy2 * oy;
    const double oz3 = oz2 * oz;

    const double dx3 = dx2 * dx;
    const double dy3 = dy2 * dy;
    const double dz3 = dz2 * dz;

    const double dx4 = dx2 * dx2;
    const double dy4 = dy2 * dy2;
    const double dz4 = dz2 * dz2;

    // CPU TangleCube quartic coefficients.
    const double a = dx4 + dy4 + dz4;

    const double b =
        4.0 * (
            ox * dx3
            + oy * dy3
            + oz * dz3
        );

    const double c =
        6.0 * (
            ox2 * dx2
            + oy2 * dy2
            + oz2 * dz2
        )
        - 5.0 * (dx2 + dy2 + dz2);

    const double d =
        4.0 * (
            ox3 * dx
            + oy3 * dy
            + oz3 * dz
        )
        - 10.0 * (
            ox * dx
            + oy * dy
            + oz * dz
        );

    const double e =
        (ox2 * ox2 - 5.0 * ox2)
        + (oy2 * oy2 - 5.0 * oy2)
        + (oz2 * oz2 - 5.0 * oz2)
        + 11.8;

    GPUQuarticRoots roots{};

    const int root_count =
        gpu_solve_polynomial_degree_4(
            a, b, c, d, e, roots
        );

    for (int i = 0; i < root_count; ++i) {
        for (int j = i + 1; j < root_count; ++j) {
            if (roots.values[j] < roots.values[i]) {
                const double temp = roots.values[i];
                roots.values[i] = roots.values[j];
                roots.values[j] = temp;
            }
        }
    }

    for (int i = 0; i < root_count; ++i) {
        const double t = roots.values[i];

        if (t <= 0.0001 ||
            t <= ray_t_min ||
            t >= ray_t_max) {
            continue;
        }

        const double x = ox + t * dx;
        const double y = oy + t * dy;
        const double z = oz + t * dz;

        // CPU TangleCube clipping.
        if (fabs(x) > 2.5 ||
            fabs(y) > 2.5 ||
            fabs(z) > 2.5) {
            continue;
        }

        double nx = 2.0 * x * (2.0 * x * x - 5.0);
        double ny = 2.0 * y * (2.0 * y * y - 5.0);
        double nz = 2.0 * z * (2.0 * z * z - 5.0);

        const double normal_length_squared =
            nx * nx + ny * ny + nz * nz;

        if (normal_length_squared < 1e-12) {
            nx = 0.0;
            ny = 0.0;
            nz = 1.0;
        }
        else {
            const double inv_length =
                1.0 / sqrt(normal_length_squared);

            nx *= inv_length;
            ny *= inv_length;
            nz *= inv_length;
        }

        if (dx * nx + dy * ny + dz * nz > 0.0) {
            nx = -nx;
            ny = -ny;
            nz = -nz;
        }

        hit_t = static_cast<float>(t);

        hit_x = static_cast<float>(ray.origin_x + t * ray.direction_x);
        hit_y = static_cast<float>(ray.origin_y + t * ray.direction_y);
        hit_z = static_cast<float>(ray.origin_z + t * ray.direction_z);

        normal_x = static_cast<float>(nx);
        normal_y = static_cast<float>(ny);
        normal_z = static_cast<float>(nz);

        return true;
    }

    return false;
}

__device__ inline bool gpu_primitive_hit(
    const GPUPrimitive& primitive,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max,
    float& hit_t,
    float& hit_x,
    float& hit_y,
    float& hit_z,
    float& normal_x,
    float& normal_y,
    float& normal_z
) {
    if (primitive.type == GPUPrimitiveType::Quad) {
        const bool hit = gpu_quad_hit(
            primitive,
            ray,
            ray_t_min,
            ray_t_max,
            hit_t,
            hit_x,
            hit_y,
            hit_z
        );

        if (hit) {
            normal_x = primitive.parameters[9];
            normal_y = primitive.parameters[10];
            normal_z = primitive.parameters[11];
        }

        return hit;
    }

    if (primitive.type == GPUPrimitiveType::Triangle) {
        return gpu_triangle_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    if (primitive.type == GPUPrimitiveType::Sphere) {
        return gpu_sphere_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    if (primitive.type == GPUPrimitiveType::Cone) {
        return gpu_cone_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    if (
        primitive.type == GPUPrimitiveType::Cylinder ||
        primitive.type == GPUPrimitiveType::Hyperboloid ||
        primitive.type == GPUPrimitiveType::HyperbolicParaboloid
    ) {
        return gpu_quadric_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    if (primitive.type == GPUPrimitiveType::Torus) {
        return gpu_torus_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    if (primitive.type == GPUPrimitiveType::BohemianDome) {
        return gpu_bohemian_dome_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    if (primitive.type == GPUPrimitiveType::ChairSurface) {
        return gpu_chair_surface_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    if (primitive.type == GPUPrimitiveType::KummerSurface) {
        return gpu_kummer_surface_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    if (primitive.type == GPUPrimitiveType::RomanSurface) {
        return gpu_roman_surface_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    if (primitive.type == GPUPrimitiveType::GoursatSurface) {
        return gpu_goursat_surface_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    if (primitive.type == GPUPrimitiveType::TangleCube) {
        return gpu_tangle_cube_hit(
            primitive, ray, ray_t_min, ray_t_max,
            hit_t, hit_x, hit_y, hit_z,
            normal_x, normal_y, normal_z
        );
    }

    return false;
}

// Traverses the flattened GPU BVH and finds the closest primitive hit
__device__ GPUTraversalResult gpu_bvh_hit(
    const GPUBvhNode* nodes,
    const GPUPrimitive* primitives,
    int node_count,
    int primitive_count,
    const GPURay& ray,
    float ray_t_min,
    float ray_t_max
) {
    GPUTraversalResult result{};

    result.t = ray_t_max;
    result.primitive_index = -1;
    result.hit = 0;
    result.stack_overflow = 0;
    result.u = 0.0f;
    result.v = 0.0f;

    if (node_count == 0 || primitive_count == 0) {
        return result;
    }

    int stack[GPU_BVH_STACK_SIZE];
    int stack_size = 0;

    stack[stack_size++] = 0;

    while (stack_size > 0) {
        const int node_index = stack[--stack_size];

        if (node_index < 0 || node_index >= node_count) {
            continue;
        }

        const GPUBvhNode& node = nodes[node_index];

        if (!gpu_aabb_hit(
            node,
            ray,
            ray_t_min,
            result.t
        )) {
            continue;
        }

        if (node.primitive_count > 0) {
            for (int i = 0; i < node.primitive_count; i++) {
                const int primitive_index =
                    node.primitive_start + i;

                if (primitive_index < 0 ||
                    primitive_index >= primitive_count) {
                    continue;
                }

                const GPUPrimitive& primitive =
                    primitives[primitive_index];

                const GPURay primitive_ray =
                    gpu_primitive_to_local_ray(primitive, ray);

                float hit_t;
                float hit_x;
                float hit_y;
                float hit_z;

                float hit_normal_x;
                float hit_normal_y;
                float hit_normal_z;

                const bool primitive_hit = gpu_primitive_hit(
                    primitive,
                    primitive_ray,
                    ray_t_min,
                    result.t,
                    hit_t,
                    hit_x,
                    hit_y,
                    hit_z,
                    hit_normal_x,
                    hit_normal_y,
                    hit_normal_z
                );

                if (primitive_hit) {
                    result.u = 0.0f;
                    result.v = 0.0f;

                    if (primitive.type == GPUPrimitiveType::Quad) {
                        const float qx = primitive.parameters[0];
                        const float qy = primitive.parameters[1];
                        const float qz = primitive.parameters[2];
                        const float ux = primitive.parameters[3];
                        const float uy = primitive.parameters[4];
                        const float uz = primitive.parameters[5];
                        const float vx = primitive.parameters[6];
                        const float vy = primitive.parameters[7];
                        const float vz = primitive.parameters[8];

                        const float hx = hit_x - qx;
                        const float hy = hit_y - qy;
                        const float hz = hit_z - qz;

                        const float cross_uv_x = uy * vz - uz * vy;
                        const float cross_uv_y = uz * vx - ux * vz;
                        const float cross_uv_z = ux * vy - uy * vx;
                        const float n_squared =
                            cross_uv_x * cross_uv_x +
                            cross_uv_y * cross_uv_y +
                            cross_uv_z * cross_uv_z;

                        if (n_squared > 0.0f) {
                            const float cross_hv_x = hy * vz - hz * vy;
                            const float cross_hv_y = hz * vx - hx * vz;
                            const float cross_hv_z = hx * vy - hy * vx;
                            const float cross_uh_x = uy * hz - uz * hy;
                            const float cross_uh_y = uz * hx - ux * hz;
                            const float cross_uh_z = ux * hy - uy * hx;

                            result.u = (
                                cross_uv_x * cross_hv_x +
                                cross_uv_y * cross_hv_y +
                                cross_uv_z * cross_hv_z
                            ) / n_squared;
                            result.v = (
                                cross_uv_x * cross_uh_x +
                                cross_uv_y * cross_uh_y +
                                cross_uv_z * cross_uh_z
                            ) / n_squared;
                        }
                    } else if (
                        primitive.type == GPUPrimitiveType::Triangle
                    ) {
                        const float e1_x =
                            primitive.parameters[3] -
                            primitive.parameters[0];
                        const float e1_y =
                            primitive.parameters[4] -
                            primitive.parameters[1];
                        const float e1_z =
                            primitive.parameters[5] -
                            primitive.parameters[2];
                        const float e2_x =
                            primitive.parameters[6] -
                            primitive.parameters[0];
                        const float e2_y =
                            primitive.parameters[7] -
                            primitive.parameters[1];
                        const float e2_z =
                            primitive.parameters[8] -
                            primitive.parameters[2];
                        const float px =
                            hit_x - primitive.parameters[0];
                        const float py =
                            hit_y - primitive.parameters[1];
                        const float pz =
                            hit_z - primitive.parameters[2];

                        const float d00 =
                            e1_x * e1_x + e1_y * e1_y + e1_z * e1_z;
                        const float d01 =
                            e1_x * e2_x + e1_y * e2_y + e1_z * e2_z;
                        const float d11 =
                            e2_x * e2_x + e2_y * e2_y + e2_z * e2_z;
                        const float d20 =
                            px * e1_x + py * e1_y + pz * e1_z;
                        const float d21 =
                            px * e2_x + py * e2_y + pz * e2_z;
                        const float denominator =
                            d00 * d11 - d01 * d01;

                        if (denominator != 0.0f) {
                            result.u =
                                (d11 * d20 - d01 * d21) /
                                denominator;
                            result.v =
                                (d00 * d21 - d01 * d20) /
                                denominator;
                        }
                    } else if (
                        primitive.type == GPUPrimitiveType::Sphere
                    ) {
                        const float center_x =
                            primitive.parameters[0] +
                            primitive_ray.time * primitive.parameters[4];
                        const float center_y =
                            primitive.parameters[1] +
                            primitive_ray.time * primitive.parameters[5];
                        const float center_z =
                            primitive.parameters[2] +
                            primitive_ray.time * primitive.parameters[6];
                        const float radius = primitive.parameters[3];

                        if (radius != 0.0f) {
                            const float nx = (hit_x - center_x) / radius;
                            const float ny = (hit_y - center_y) / radius;
                            const float nz = (hit_z - center_z) / radius;
                            const float theta = acosf(
                                fminf(1.0f, fmaxf(-1.0f, -ny))
                            );
                            float phi = atan2f(-nz, nx) +
                                3.14159265358979323846f;

                            if (phi < 0.0f) {
                                phi += 6.28318530717958647692f;
                            }

                            result.u =
                                phi / 6.28318530717958647692f;
                            result.v =
                                theta / 3.14159265358979323846f;
                        }
                    }

                    gpu_primitive_point_to_world(
                        primitive,
                        hit_x,
                        hit_y,
                        hit_z
                    );

                    gpu_primitive_vector_to_world(
                        primitive,
                        hit_normal_x,
                        hit_normal_z
                    );

                    result.t = hit_t;
                    result.primitive_index = primitive_index;
                    result.hit = 1;

                    result.position_x = hit_x;
                    result.position_y = hit_y;
                    result.position_z = hit_z;

                    result.normal_x = hit_normal_x;
                    result.normal_y = hit_normal_y;
                    result.normal_z = hit_normal_z;
                }
            }
        }
        else {
            const int children[2] = {
                node.left_child,
                node.right_child
            };

            for (int i = 0; i < 2; i++) {
                const int child_index = children[i];

                if (child_index < 0 || child_index >= node_count) {
                    continue;
                }

                if (gpu_aabb_hit(
                    nodes[child_index],
                    ray,
                    ray_t_min,
                    result.t
                )) {
                    if (stack_size >= GPU_BVH_STACK_SIZE) {
                        result.stack_overflow = 1;
                        return result;
                    }

                    stack[stack_size++] = child_index;
                }
            }
        }
    }

    return result;
}

#endif