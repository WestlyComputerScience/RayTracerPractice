
#ifndef GPU_SCENE_H
#define GPU_SCENE_H

#include <cstdint>
#include <vector>

// Identifies the type of primitive stored in the GPU scene.
enum class GPUPrimitiveType : uint32_t {
    Quad,
    Triangle,
    Sphere,
    Cone,
    Cylinder,
    Hyperboloid,
    HyperbolicParaboloid,
    Torus,
    BohemianDome,
    ChairSurface,
    KummerSurface,
    RomanSurface,
    GoursatSurface,
    TangleCube
};

// GPU-compatible BVH node.
struct GPUBvhNode {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;

    int left_child;
    int right_child;

    int primitive_start;
    int primitive_count;
};

// GPU-compatible primitive data.
struct GPUPrimitive {
    GPUPrimitiveType type;

    // Axis-aligned bounding box.
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;

    // The meaning of these parameters depends on the primitive type.
    float parameters[16];

    // Rigid local-to-world transform for primitives under Translate/RotateY.
    int has_transform;
    float transform_cos_theta;
    float transform_sin_theta;
    float transform_offset_x;
    float transform_offset_y;
    float transform_offset_z;

    int material_index;
};

struct GPUMedium {
    float center_x;
    float center_y;
    float center_z;
    float radius;

    // boundary_count == 0 means an analytic sphere boundary.
    // Otherwise, this medium references a range of GPU boundary primitives.
    int boundary_start;
    int boundary_count;

    float neg_inv_density;

    int material_index;
    float center_velocity_x;
    float center_velocity_y;
    float center_velocity_z;
};

// GPU material types.
enum class GPUMaterialType : uint32_t {
    Lambertian,
    Metal,
    Dielectric,
    DiffuseLight,
    Isotropic,
    GGX
};

enum class GPUTextureType : uint32_t {
    SolidColor,
    Checker,
    Image,
    Noise
};

struct GPUTexture {
    GPUTextureType type;

    float red;
    float green;
    float blue;

    float scale;

    int even_texture_index;
    int odd_texture_index;

    int image_pixel_start;
    int image_width;
    int image_height;

    int perlin_index;
};

struct GPUTexturePixel {
    uint8_t red;
    uint8_t green;
    uint8_t blue;
};

struct GPUPerlin {
    float random_vectors[256 * 3];
    int perm_x[256];
    int perm_y[256];
    int perm_z[256];
};

// GPU-compatible material data.
struct GPUMaterial {
    GPUMaterialType type;

    float albedo_r;
    float albedo_g;
    float albedo_b;

    // Metal fuzz or GGX roughness, depending on material type.
    float roughness;

    // Dielectric index of refraction.
    float refractive_index;

    // GGX metallic parameter.
    float metalness;

    float emission_r;
    float emission_g;
    float emission_b;

    int albedo_texture_index = -1;
    int emission_texture_index = -1;
};

// Complete GPU scene data.
struct GPUScene {
    std::vector<GPUBvhNode> bvh_nodes;
    std::vector<GPUPrimitive> primitives;
    std::vector<GPUMedium> media;
    std::vector<GPUPrimitive> medium_boundary_primitives;
    std::vector<GPUMaterial> materials;
    std::vector<int> light_indices;
    std::vector<GPUTexture> textures;
    std::vector<GPUTexturePixel> texture_pixels;
    std::vector<GPUPerlin> perlin_data;
};

#endif