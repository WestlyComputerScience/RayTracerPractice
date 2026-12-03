
#ifndef GPU_SCENE_BUILDER_H
#define GPU_SCENE_BUILDER_H

#include <algorithm>
#include <climits>
#include <limits>
#include <memory>
#include <stdexcept>

#include "material.h"
#include "constant_medium.h"
#include "texture.h"
#include "gpu_scene.h"
#include "quad.h"
#include "sphere.h"
#include "hittable_list.h"
#include "gpu_bvh_builder.h"
#include "quadrics.h"
#include "quartic.h"
#include "triangle.h"
#include "bvh.h"

inline int add_texture_to_gpu_scene(
    GPUScene& scene,
    const shared_ptr<Texture>& texture
) {
    if (!texture) {
        throw std::runtime_error(
            "Cannot register a null GPU texture."
        );
    }

    if (scene.textures.size() >= static_cast<size_t>(INT_MAX)) {
        throw std::runtime_error(
            "GPU scene contains too many texture nodes."
        );
    }

    const int texture_index =
        static_cast<int>(scene.textures.size());
    scene.textures.emplace_back();

    GPUTexture gpu_texture{};
    gpu_texture.even_texture_index = -1;
    gpu_texture.odd_texture_index = -1;
    gpu_texture.image_pixel_start = 0;
    gpu_texture.image_width = 0;
    gpu_texture.image_height = 0;
    gpu_texture.perlin_index = -1;

    if (auto solid =
        std::dynamic_pointer_cast<SolidColor>(texture)) {
        const Color& color = solid->get_albedo();

        gpu_texture.type = GPUTextureType::SolidColor;
        gpu_texture.red = static_cast<float>(color.r());
        gpu_texture.green = static_cast<float>(color.g());
        gpu_texture.blue = static_cast<float>(color.b());
    } else if (auto checker =
        std::dynamic_pointer_cast<CheckerTexture>(texture)) {
        gpu_texture.type = GPUTextureType::Checker;
        gpu_texture.scale =
            static_cast<float>(checker->get_inv_scale());
        gpu_texture.even_texture_index =
            add_texture_to_gpu_scene(
                scene,
                checker->get_even_texture()
            );
        gpu_texture.odd_texture_index =
            add_texture_to_gpu_scene(
                scene,
                checker->get_odd_texture()
            );
    } else if (auto image =
        std::dynamic_pointer_cast<ImageTexture>(texture)) {
        const RtwImage& pixels = image->get_image();
        const int width = pixels.width();
        const int height = pixels.height();

        gpu_texture.type = GPUTextureType::Image;
        gpu_texture.image_width = width;
        gpu_texture.image_height = height;

        if (width > 0 && height > 0) {
            const size_t pixel_count =
                static_cast<size_t>(width) *
                static_cast<size_t>(height);

            if (
                scene.texture_pixels.size() >
                static_cast<size_t>(INT_MAX) ||
                pixel_count >
                static_cast<size_t>(INT_MAX) -
                    scene.texture_pixels.size()
            ) {
                throw std::runtime_error(
                    "GPU image texture storage exceeds supported limits."
                );
            }

            gpu_texture.image_pixel_start =
                static_cast<int>(scene.texture_pixels.size());

            scene.texture_pixels.reserve(
                scene.texture_pixels.size() + pixel_count
            );

            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    const unsigned char* pixel =
                        pixels.pixel_data(x, y);

                    scene.texture_pixels.push_back(
                        GPUTexturePixel{
                            pixel[0],
                            pixel[1],
                            pixel[2]
                        }
                    );
                }
            }
        }
    } else if (auto noise =
        std::dynamic_pointer_cast<NoiseTexture>(texture)) {
        gpu_texture.type = GPUTextureType::Noise;
        gpu_texture.scale = static_cast<float>(noise->get_scale());
        if (scene.perlin_data.size() >= static_cast<size_t>(INT_MAX)) {
            throw std::runtime_error(
                "GPU scene contains too many Perlin noise tables."
            );
        }
        gpu_texture.perlin_index =
            static_cast<int>(scene.perlin_data.size());

        GPUPerlin perlin_data{};
        const Perlin& source = noise->get_noise();
        const Vec3* random_vectors = source.get_random_vectors();

        for (int i = 0; i < 256; ++i) {
            perlin_data.random_vectors[3 * i] =
                static_cast<float>(random_vectors[i].x());
            perlin_data.random_vectors[3 * i + 1] =
                static_cast<float>(random_vectors[i].y());
            perlin_data.random_vectors[3 * i + 2] =
                static_cast<float>(random_vectors[i].z());

            perlin_data.perm_x[i] = source.get_perm_x()[i];
            perlin_data.perm_y[i] = source.get_perm_y()[i];
            perlin_data.perm_z[i] = source.get_perm_z()[i];
        }

        scene.perlin_data.push_back(perlin_data);
    } else {
        scene.textures.pop_back();
        throw std::runtime_error(
            "Unsupported texture type in GPU scene."
        );
    }

    scene.textures[texture_index] = gpu_texture;
    return texture_index;
}

inline void set_solid_texture_fallback(
    GPUMaterial& material,
    const shared_ptr<Texture>& texture,
    bool emission = false
) {
    const auto solid =
        std::dynamic_pointer_cast<SolidColor>(texture);

    if (!solid) {
        return;
    }

    const Color& color = solid->get_albedo();
    if (emission) {
        material.emission_r = static_cast<float>(color.r());
        material.emission_g = static_cast<float>(color.g());
        material.emission_b = static_cast<float>(color.b());
    } else {
        material.albedo_r = static_cast<float>(color.r());
        material.albedo_g = static_cast<float>(color.g());
        material.albedo_b = static_cast<float>(color.b());
    }
}

inline GPUMaterial convert_lambertian_to_gpu(
    GPUScene& scene,
    const Lambertian& material
) {
    GPUMaterial gpu_material{};

    gpu_material.type = GPUMaterialType::Lambertian;

    gpu_material.albedo_texture_index =
        add_texture_to_gpu_scene(scene, material.get_texture());
    set_solid_texture_fallback(
        gpu_material,
        material.get_texture()
    );

    return gpu_material;
}

inline GPUMaterial convert_metal_to_gpu(
    const Metal& material
) {
    GPUMaterial gpu_material{};

    gpu_material.type = GPUMaterialType::Metal;

    const Color& albedo = material.get_albedo();

    gpu_material.albedo_r = static_cast<float>(albedo.r());
    gpu_material.albedo_g = static_cast<float>(albedo.g());
    gpu_material.albedo_b = static_cast<float>(albedo.b());

    gpu_material.roughness = static_cast<float>(material.get_fuzz());

    return gpu_material;
}

inline GPUMaterial convert_dielectric_to_gpu(
    const Dielectric& material
) {
    GPUMaterial gpu_material{};

    gpu_material.type = GPUMaterialType::Dielectric;

    gpu_material.refractive_index =
        static_cast<float>(material.get_refraction_index());

    return gpu_material;
}

inline GPUMaterial convert_diffuse_light_to_gpu(
    GPUScene& scene,
    const DiffuseLight& material
) {
    GPUMaterial gpu_material{};

    gpu_material.type = GPUMaterialType::DiffuseLight;

    gpu_material.emission_texture_index =
        add_texture_to_gpu_scene(scene, material.get_texture());
    set_solid_texture_fallback(
        gpu_material,
        material.get_texture(),
        true
    );

    return gpu_material;
}

inline GPUMaterial convert_isotropic_to_gpu(
    GPUScene& scene,
    const Isotropic& material
) {
    GPUMaterial gpu_material{};

    gpu_material.type = GPUMaterialType::Isotropic;

    gpu_material.albedo_texture_index =
        add_texture_to_gpu_scene(scene, material.get_texture());
    set_solid_texture_fallback(
        gpu_material,
        material.get_texture()
    );

    return gpu_material;
}

inline GPUMaterial convert_ggx_to_gpu(
    GPUScene& scene,
    const GGXMaterial& material
) {
    GPUMaterial gpu_material{};

    gpu_material.type = GPUMaterialType::GGX;

    gpu_material.albedo_texture_index =
        add_texture_to_gpu_scene(
            scene,
            material.get_albedo_texture()
        );
    set_solid_texture_fallback(
        gpu_material,
        material.get_albedo_texture()
    );

    gpu_material.roughness =
        static_cast<float>(material.get_roughness());

    gpu_material.metalness =
        static_cast<float>(material.get_metalness());

    return gpu_material;
}

inline int add_material_to_gpu_scene(
    GPUScene& scene,
    const shared_ptr<Material>& material
) {
    if (!material) {
        throw std::runtime_error(
            "Cannot register a null material."
        );
    }

    GPUMaterial gpu_material{};

    if (auto lambertian =
        std::dynamic_pointer_cast<Lambertian>(material)) {

        gpu_material = convert_lambertian_to_gpu(scene, *lambertian);

    } else if (auto metal =
        std::dynamic_pointer_cast<Metal>(material)) {

        gpu_material = convert_metal_to_gpu(*metal);

    } else if (auto dielectric =
        std::dynamic_pointer_cast<Dielectric>(material)) {

        gpu_material = convert_dielectric_to_gpu(*dielectric);

    } else if (auto diffuse_light =
        std::dynamic_pointer_cast<DiffuseLight>(material)) {

        gpu_material = convert_diffuse_light_to_gpu(
            scene,
            *diffuse_light
        );

    } else if (auto isotropic =
        std::dynamic_pointer_cast<Isotropic>(material)) {

        gpu_material = convert_isotropic_to_gpu(scene, *isotropic);

    } else if (auto ggx =
        std::dynamic_pointer_cast<GGXMaterial>(material)) {

        gpu_material = convert_ggx_to_gpu(scene, *ggx);

    } else {
        throw std::runtime_error(
            "Unsupported material type in GPU scene."
        );
    }

    int material_index = static_cast<int>(
        scene.materials.size()
    );

    scene.materials.push_back(gpu_material);

    return material_index;
}

// Converts a CPU Quad into GPU-compatible primitive data.
inline GPUPrimitive convert_quad_to_gpu(
    const Quad& quad,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::Quad;

    Aabb bbox = quad.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& Q = quad.get_Q();
    const Vec3& u = quad.get_u();
    const Vec3& v = quad.get_v();
    const Vec3& normal = quad.get_normal();

    // Q
    primitive.parameters[0] = static_cast<float>(Q.x());
    primitive.parameters[1] = static_cast<float>(Q.y());
    primitive.parameters[2] = static_cast<float>(Q.z());

    // u
    primitive.parameters[3] = static_cast<float>(u.x());
    primitive.parameters[4] = static_cast<float>(u.y());
    primitive.parameters[5] = static_cast<float>(u.z());

    // v
    primitive.parameters[6] = static_cast<float>(v.x());
    primitive.parameters[7] = static_cast<float>(v.y());
    primitive.parameters[8] = static_cast<float>(v.z());

    // Normal
    primitive.parameters[9] = static_cast<float>(normal.x());
    primitive.parameters[10] = static_cast<float>(normal.y());
    primitive.parameters[11] = static_cast<float>(normal.z());

    // Plane constant and area
    primitive.parameters[12] = static_cast<float>(quad.get_D());
    primitive.parameters[13] = static_cast<float>(quad.get_area());

    primitive.material_index = material_index;

    return primitive;
}

// Converts a CPU Triangle into GPU-compatible primitive data.
inline GPUPrimitive convert_triangle_to_gpu(
    const Triangle& triangle,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::Triangle;

    const Point3& v1 = triangle.get_v1();
    const Point3& v2 = triangle.get_v2();
    const Point3& v3 = triangle.get_v3();

    Aabb bbox = triangle.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    // Vertex 1.
    primitive.parameters[0] = static_cast<float>(v1.x());
    primitive.parameters[1] = static_cast<float>(v1.y());
    primitive.parameters[2] = static_cast<float>(v1.z());

    // Vertex 2.
    primitive.parameters[3] = static_cast<float>(v2.x());
    primitive.parameters[4] = static_cast<float>(v2.y());
    primitive.parameters[5] = static_cast<float>(v2.z());

    // Vertex 3.
    primitive.parameters[6] = static_cast<float>(v3.x());
    primitive.parameters[7] = static_cast<float>(v3.y());
    primitive.parameters[8] = static_cast<float>(v3.z());

    primitive.material_index = material_index;

    return primitive;
}

// Converts a CPU Sphere into GPU-compatible primitive data.
inline GPUPrimitive convert_sphere_to_gpu(
    const Sphere& sphere,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::Sphere;

    Aabb bbox = sphere.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = sphere.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());
    primitive.parameters[3] = static_cast<float>(sphere.get_radius());

    const Vec3& center_velocity = sphere.get_center_velocity();
    primitive.parameters[4] =
        static_cast<float>(center_velocity.x());
    primitive.parameters[5] =
        static_cast<float>(center_velocity.y());
    primitive.parameters[6] =
        static_cast<float>(center_velocity.z());

    primitive.material_index = material_index;

    return primitive;
}

// Converts a CPU Cone into GPU-compatible primitive data.
inline GPUPrimitive convert_cone_to_gpu(
    const Cone& cone,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::Cone;

    Aabb bbox = cone.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = cone.get_center();

    // Center
    primitive.parameters[0] =
        static_cast<float>(center.x());

    primitive.parameters[1] =
        static_cast<float>(center.y());

    primitive.parameters[2] =
        static_cast<float>(center.z());

    // Cone dimensions
    primitive.parameters[3] =
        static_cast<float>(cone.get_radius());

    primitive.parameters[4] =
        static_cast<float>(cone.get_height());

    // Radius-to-height ratio
    primitive.parameters[5] =
        static_cast<float>(cone.get_k());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive convert_cylinder_to_gpu(
    const Cylinder& cylinder,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::Cylinder;

    const Aabb bbox = cylinder.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = cylinder.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());

    primitive.parameters[3] =
        static_cast<float>(cylinder.get_radius());

    primitive.parameters[4] =
        static_cast<float>(cylinder.get_height());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive convert_hyperboloid_to_gpu(
    const Hyperboloid& hyperboloid,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::Hyperboloid;

    const Aabb bbox = hyperboloid.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = hyperboloid.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());

    primitive.parameters[3] =
        static_cast<float>(hyperboloid.get_throat_radius());

    primitive.parameters[4] =
        static_cast<float>(hyperboloid.get_height());

    primitive.parameters[5] =
        static_cast<float>(hyperboloid.get_flare());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive convert_hyperbolic_paraboloid_to_gpu(
    const HyperbolicParaboloid& surface,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::HyperbolicParaboloid;

    const Aabb bbox = surface.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = surface.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());

    primitive.parameters[3] =
        static_cast<float>(surface.get_size());

    primitive.parameters[4] =
        static_cast<float>(surface.get_height());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive convert_torus_to_gpu(
    const Torus& torus,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::Torus;

    const Aabb bbox = torus.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = torus.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());

    primitive.parameters[3] =
        static_cast<float>(torus.get_major_radius());

    primitive.parameters[4] =
        static_cast<float>(torus.get_minor_radius());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive convert_bohemian_dome_to_gpu(
    const BohemianDome& dome,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::BohemianDome;

    const Aabb bbox = dome.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = dome.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());

    primitive.parameters[3] =
        static_cast<float>(dome.get_radius());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive convert_chair_surface_to_gpu(
    const ChairSurface& surface,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::ChairSurface;

    const Aabb bbox = surface.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = surface.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());

    primitive.parameters[3] =
        static_cast<float>(surface.get_shape_a());

    primitive.parameters[4] =
        static_cast<float>(surface.get_shape_b());

    primitive.parameters[5] =
        static_cast<float>(surface.get_scale_k());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive convert_kummer_surface_to_gpu(
    const KummerSurface& surface,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::KummerSurface;

    const Aabb bbox = surface.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = surface.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());

    primitive.parameters[3] =
        static_cast<float>(surface.get_lambda());

    primitive.parameters[4] =
        static_cast<float>(surface.get_scale());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive convert_roman_surface_to_gpu(
    const RomanSurface& surface,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::RomanSurface;

    const Aabb bbox = surface.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = surface.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());

    primitive.parameters[3] =
        static_cast<float>(surface.get_scale());

    primitive.parameters[4] =
        static_cast<float>(surface.get_shape_mu());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive convert_goursat_surface_to_gpu(
    const GoursatSurface& surface,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::GoursatSurface;

    const Aabb bbox = surface.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = surface.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());

    primitive.parameters[3] =
        static_cast<float>(surface.get_scale());

    primitive.parameters[4] =
        static_cast<float>(surface.get_param_a());

    primitive.parameters[5] =
        static_cast<float>(surface.get_param_b());

    primitive.parameters[6] =
        static_cast<float>(surface.get_param_c());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive convert_tangle_cube_to_gpu(
    const TangleCube& surface,
    int material_index
) {
    GPUPrimitive primitive{};

    primitive.type = GPUPrimitiveType::TangleCube;

    const Aabb bbox = surface.bounding_box();

    primitive.min_x = static_cast<float>(bbox.x.min);
    primitive.min_y = static_cast<float>(bbox.y.min);
    primitive.min_z = static_cast<float>(bbox.z.min);

    primitive.max_x = static_cast<float>(bbox.x.max);
    primitive.max_y = static_cast<float>(bbox.y.max);
    primitive.max_z = static_cast<float>(bbox.z.max);

    const Point3& center = surface.get_center();

    primitive.parameters[0] = static_cast<float>(center.x());
    primitive.parameters[1] = static_cast<float>(center.y());
    primitive.parameters[2] = static_cast<float>(center.z());

    primitive.parameters[3] =
        static_cast<float>(surface.get_scale());

    primitive.material_index = material_index;

    return primitive;
}

inline GPUPrimitive add_sphere_to_gpu_scene(
    GPUScene& scene,
    const Sphere& sphere
) {
    int material_index = add_material_to_gpu_scene(
        scene,
        sphere.get_material()
    );

    return convert_sphere_to_gpu(
        sphere,
        material_index
    );
}

struct GPURigidTransform {
    float cos_theta = 1.0f;
    float sin_theta = 0.0f;

    float offset_x = 0.0f;
    float offset_y = 0.0f;
    float offset_z = 0.0f;
};

inline void transform_rigid_point(
    float& x,
    float& y,
    float& z,
    const GPURigidTransform& transform
) {
    const float old_x = x;
    const float old_z = z;

    x = transform.cos_theta * old_x
      + transform.sin_theta * old_z
      + transform.offset_x;

    y += transform.offset_y;

    z = -transform.sin_theta * old_x
      + transform.cos_theta * old_z
      + transform.offset_z;
}

inline void transform_rigid_vector(
    float& x,
    float& y,
    float& z,
    const GPURigidTransform& transform
) {
    const float old_x = x;
    const float old_z = z;

    x = transform.cos_theta * old_x
      + transform.sin_theta * old_z;

    z = -transform.sin_theta * old_x
      + transform.cos_theta * old_z;

    (void)y;
}

inline GPURigidTransform compose_gpu_translate(
    const GPURigidTransform& parent,
    const Vec3& offset
) {
    GPURigidTransform child = parent;

    float x = static_cast<float>(offset.x());
    float y = static_cast<float>(offset.y());
    float z = static_cast<float>(offset.z());

    transform_rigid_vector(x, y, z, parent);

    child.offset_x += x;
    child.offset_y += y;
    child.offset_z += z;
    return child;
}

inline GPURigidTransform compose_gpu_rotate_y(
    const GPURigidTransform& parent,
    const RotateY& rotation
) {
    GPURigidTransform child = parent;

    const float local_cos =
        static_cast<float>(rotation.get_cos_theta());
    const float local_sin =
        static_cast<float>(rotation.get_sin_theta());

    child.cos_theta =
        parent.cos_theta * local_cos -
        parent.sin_theta * local_sin;
    child.sin_theta =
        parent.sin_theta * local_cos +
        parent.cos_theta * local_sin;

    return child;
}

inline void apply_gpu_scene_transform(
    GPUPrimitive& primitive,
    const GPURigidTransform& transform
) {
    const bool is_identity =
        transform.cos_theta == 1.0f &&
        transform.sin_theta == 0.0f &&
        transform.offset_x == 0.0f &&
        transform.offset_y == 0.0f &&
        transform.offset_z == 0.0f;

    if (is_identity) {
        return;
    }

    primitive.has_transform = 1;
    primitive.transform_cos_theta = transform.cos_theta;
    primitive.transform_sin_theta = transform.sin_theta;
    primitive.transform_offset_x = transform.offset_x;
    primitive.transform_offset_y = transform.offset_y;
    primitive.transform_offset_z = transform.offset_z;

    const float local_min[3] = {
        primitive.min_x,
        primitive.min_y,
        primitive.min_z
    };
    const float local_max[3] = {
        primitive.max_x,
        primitive.max_y,
        primitive.max_z
    };

    float min_x = std::numeric_limits<float>::infinity();
    float min_y = std::numeric_limits<float>::infinity();
    float min_z = std::numeric_limits<float>::infinity();
    float max_x = -std::numeric_limits<float>::infinity();
    float max_y = -std::numeric_limits<float>::infinity();
    float max_z = -std::numeric_limits<float>::infinity();

    for (int x_side = 0; x_side < 2; ++x_side) {
        for (int y_side = 0; y_side < 2; ++y_side) {
            for (int z_side = 0; z_side < 2; ++z_side) {
                float x = local_min[0] +
                    x_side * (local_max[0] - local_min[0]);
                float y = local_min[1] +
                    y_side * (local_max[1] - local_min[1]);
                float z = local_min[2] +
                    z_side * (local_max[2] - local_min[2]);

                transform_rigid_point(
                    x, y, z, transform
                );

                min_x = std::min(min_x, x);
                min_y = std::min(min_y, y);
                min_z = std::min(min_z, z);
                max_x = std::max(max_x, x);
                max_y = std::max(max_y, y);
                max_z = std::max(max_z, z);
            }
        }
    }

    primitive.min_x = min_x;
    primitive.min_y = min_y;
    primitive.min_z = min_z;
    primitive.max_x = max_x;
    primitive.max_y = max_y;
    primitive.max_z = max_z;
}

inline bool extract_medium_sphere_boundary(
    const shared_ptr<Hittable>& object,
    const GPURigidTransform& transform,
    GPUMedium& medium
) {
    if (!object) {
        throw std::runtime_error(
            "GPU medium boundary contains a null object."
        );
    }

    if (auto sphere =
        std::dynamic_pointer_cast<Sphere>(object)) {
        const Point3& center = sphere->get_center();
        const Vec3& velocity = sphere->get_center_velocity();

        medium.center_x = static_cast<float>(center.x());
        medium.center_y = static_cast<float>(center.y());
        medium.center_z = static_cast<float>(center.z());
        medium.center_velocity_x =
            static_cast<float>(velocity.x());
        medium.center_velocity_y =
            static_cast<float>(velocity.y());
        medium.center_velocity_z =
            static_cast<float>(velocity.z());

        transform_rigid_point(
            medium.center_x,
            medium.center_y,
            medium.center_z,
            transform
        );

        transform_rigid_vector(
            medium.center_velocity_x,
            medium.center_velocity_y,
            medium.center_velocity_z,
            transform
        );

        medium.radius = static_cast<float>(sphere->get_radius());
        return true;
    }

    if (auto translated =
        std::dynamic_pointer_cast<Translate>(object)) {
        GPURigidTransform child_transform = transform;

        const Vec3& offset = translated->get_offset();

        float offset_x = static_cast<float>(offset.x());
        float offset_y = static_cast<float>(offset.y());
        float offset_z = static_cast<float>(offset.z());

        transform_rigid_vector(
            offset_x,
            offset_y,
            offset_z,
            transform
        );

        child_transform.offset_x += offset_x;
        child_transform.offset_y += offset_y;
        child_transform.offset_z += offset_z;

        return extract_medium_sphere_boundary(
            translated->get_object(),
            child_transform,
            medium
        );
    }

    if (auto rotated =
        std::dynamic_pointer_cast<RotateY>(object)) {
        GPURigidTransform child_transform = transform;

        const float local_cos =
            static_cast<float>(rotated->get_cos_theta());

        const float local_sin =
            static_cast<float>(rotated->get_sin_theta());

        const float old_cos = transform.cos_theta;
        const float old_sin = transform.sin_theta;

        child_transform.cos_theta =
            old_cos * local_cos - old_sin * local_sin;

        child_transform.sin_theta =
            old_sin * local_cos + old_cos * local_sin;

        return extract_medium_sphere_boundary(
            rotated->get_object(),
            child_transform,
            medium
        );
    }

    return false;
}

inline void flatten_medium_boundary(
    const shared_ptr<Hittable>& object,
    const GPURigidTransform& transform,
    std::vector<GPUPrimitive>& output
) {
    if (!object) {
        throw std::runtime_error(
            "GPU medium boundary contains a null object."
        );
    }

    if (auto translated =
        std::dynamic_pointer_cast<Translate>(object)) {

        GPURigidTransform child_transform = transform;

        const Vec3& offset = translated->get_offset();

        float ox = static_cast<float>(offset.x());
        float oy = static_cast<float>(offset.y());
        float oz = static_cast<float>(offset.z());

        const float rotated_x =
            transform.cos_theta * ox +
            transform.sin_theta * oz;

        const float rotated_z =
            -transform.sin_theta * ox +
            transform.cos_theta * oz;

        child_transform.offset_x += rotated_x;
        child_transform.offset_y += oy;
        child_transform.offset_z += rotated_z;

        flatten_medium_boundary(
            translated->get_object(),
            child_transform,
            output
        );

        return;
    }

    if (auto rotated =
        std::dynamic_pointer_cast<RotateY>(object)) {

        GPURigidTransform child_transform = transform;

        const float local_cos =
            static_cast<float>(rotated->get_cos_theta());

        const float local_sin =
            static_cast<float>(rotated->get_sin_theta());

        const float old_cos = transform.cos_theta;
        const float old_sin = transform.sin_theta;

        child_transform.cos_theta =
            old_cos * local_cos - old_sin * local_sin;

        child_transform.sin_theta =
            old_sin * local_cos + old_cos * local_sin;

        flatten_medium_boundary(
            rotated->get_object(),
            child_transform,
            output
        );

        return;
    }

    if (auto list =
        std::dynamic_pointer_cast<HittableList>(object)) {

        for (const auto& child : list->objects) {
            flatten_medium_boundary(
                child,
                transform,
                output
            );
        }

        return;
    }

    if (auto node =
        std::dynamic_pointer_cast<BvhNode>(object)) {

        flatten_medium_boundary(
            node->get_left(),
            transform,
            output
        );

        if (node->get_right() != node->get_left()) {
            flatten_medium_boundary(
                node->get_right(),
                transform,
                output
            );
        }

        return;
    }

    GPUPrimitive primitive{};

    if (auto quad = std::dynamic_pointer_cast<Quad>(object)) {
        primitive = convert_quad_to_gpu(*quad, -1);
    } else if (auto triangle =
        std::dynamic_pointer_cast<Triangle>(object)) {
        primitive = convert_triangle_to_gpu(*triangle, -1);
    } else if (auto sphere =
        std::dynamic_pointer_cast<Sphere>(object)) {
        primitive = convert_sphere_to_gpu(*sphere, -1);
    } else if (auto torus =
        std::dynamic_pointer_cast<Torus>(object)) {
        primitive = convert_torus_to_gpu(*torus, -1);
    } else if (auto bohemian_dome =
        std::dynamic_pointer_cast<BohemianDome>(object)) {
        primitive = convert_bohemian_dome_to_gpu(
            *bohemian_dome, -1
        );
    } else if (auto chair_surface =
        std::dynamic_pointer_cast<ChairSurface>(object)) {
        primitive = convert_chair_surface_to_gpu(
            *chair_surface, -1
        );
    } else if (auto kummer_surface =
        std::dynamic_pointer_cast<KummerSurface>(object)) {
        primitive = convert_kummer_surface_to_gpu(
            *kummer_surface, -1
        );
    } else if (auto roman_surface =
        std::dynamic_pointer_cast<RomanSurface>(object)) {
        primitive = convert_roman_surface_to_gpu(
            *roman_surface, -1
        );
    } else if (auto goursat_surface =
        std::dynamic_pointer_cast<GoursatSurface>(object)) {
        primitive = convert_goursat_surface_to_gpu(
            *goursat_surface, -1
        );
    } else if (auto tangle_cube =
        std::dynamic_pointer_cast<TangleCube>(object)) {
        primitive = convert_tangle_cube_to_gpu(*tangle_cube, -1);
    } else if (auto cone =
        std::dynamic_pointer_cast<Cone>(object)) {
        primitive = convert_cone_to_gpu(*cone, -1);
    } else if (auto cylinder =
        std::dynamic_pointer_cast<Cylinder>(object)) {
        primitive = convert_cylinder_to_gpu(*cylinder, -1);
    } else if (auto hyperboloid =
        std::dynamic_pointer_cast<Hyperboloid>(object)) {
        primitive = convert_hyperboloid_to_gpu(*hyperboloid, -1);
    } else if (auto hyperbolic_paraboloid =
        std::dynamic_pointer_cast<HyperbolicParaboloid>(object)) {
        primitive = convert_hyperbolic_paraboloid_to_gpu(
            *hyperbolic_paraboloid, -1
        );
    } else {
        throw std::runtime_error(
            "GPU constant-medium boundary contains an unsupported "
            "hittable type."
        );
    }

    apply_gpu_scene_transform(primitive, transform);
    output.push_back(primitive);
}

inline GPUMedium add_medium_to_gpu_scene(
    GPUScene& scene,
    const ConstantMedium& medium,
    const GPURigidTransform& transform =
        GPURigidTransform{}
) {
    if (medium.get_density() <= 0.0) {
        throw std::runtime_error(
            "GPU constant-medium density must be positive."
        );
    }

    auto isotropic =
        std::dynamic_pointer_cast<Isotropic>(
            medium.get_phase_function()
        );

    if (!isotropic) {
        throw std::runtime_error(
            "GPU constant media require an Isotropic phase function."
        );
    }

    GPUMedium gpu_medium{};

    gpu_medium.neg_inv_density =
        static_cast<float>(-1.0 / medium.get_density());

    gpu_medium.material_index =
        add_material_to_gpu_scene(
            scene,
            isotropic
        );

    gpu_medium.boundary_start = 0;
    gpu_medium.boundary_count = 0;

    if (extract_medium_sphere_boundary(
        medium.get_boundary(),
        transform,
        gpu_medium
    )) {
        return gpu_medium;
    }

    std::vector<GPUPrimitive> boundary_primitives;

    flatten_medium_boundary(
        medium.get_boundary(),
        transform,
        boundary_primitives
    );

    if (boundary_primitives.empty()) {
        throw std::runtime_error(
            "GPU constant-medium boundary contains no primitives."
        );
    }

    if (
        scene.medium_boundary_primitives.size() >
            static_cast<size_t>(INT_MAX) ||
        boundary_primitives.size() >
            static_cast<size_t>(INT_MAX) -
                scene.medium_boundary_primitives.size()
    ) {
        throw std::runtime_error(
            "GPU medium boundary storage exceeds supported limits."
        );
    }

    gpu_medium.boundary_start =
        static_cast<int>(
            scene.medium_boundary_primitives.size()
        );

    gpu_medium.boundary_count =
        static_cast<int>(boundary_primitives.size());

    gpu_medium.center_x = 0.0f;
    gpu_medium.center_y = 0.0f;
    gpu_medium.center_z = 0.0f;
    gpu_medium.radius = 0.0f;

    scene.medium_boundary_primitives.insert(
        scene.medium_boundary_primitives.end(),
        boundary_primitives.begin(),
        boundary_primitives.end()
    );

    return gpu_medium;
}

inline GPUPrimitive add_cone_to_gpu_scene(
    GPUScene& scene,
    const Cone& cone
) {
    int material_index = add_material_to_gpu_scene(
        scene,
        cone.get_material()
    );

    return convert_cone_to_gpu(
        cone,
        material_index
    );
}

inline GPUPrimitive add_cylinder_to_gpu_scene(
    GPUScene& scene,
    const Cylinder& cylinder
) {
    const int material_index = add_material_to_gpu_scene(
        scene,
        cylinder.get_material()
    );

    return convert_cylinder_to_gpu(
        cylinder,
        material_index
    );
}

inline GPUPrimitive add_hyperboloid_to_gpu_scene(
    GPUScene& scene,
    const Hyperboloid& hyperboloid
) {
    const int material_index = add_material_to_gpu_scene(
        scene,
        hyperboloid.get_material()
    );

    return convert_hyperboloid_to_gpu(
        hyperboloid,
        material_index
    );
}

inline GPUPrimitive add_hyperbolic_paraboloid_to_gpu_scene(
    GPUScene& scene,
    const HyperbolicParaboloid& surface
) {
    const int material_index = add_material_to_gpu_scene(
        scene,
        surface.get_material()
    );

    return convert_hyperbolic_paraboloid_to_gpu(
        surface,
        material_index
    );
}

inline GPUPrimitive add_torus_to_gpu_scene(
    GPUScene& scene,
    const Torus& torus
) {
    const int material_index = add_material_to_gpu_scene(
        scene,
        torus.get_material()
    );

    return convert_torus_to_gpu(torus, material_index);
}

inline GPUPrimitive add_bohemian_dome_to_gpu_scene(
    GPUScene& scene,
    const BohemianDome& dome
) {
    const int material_index = add_material_to_gpu_scene(
        scene,
        dome.get_material()
    );

    return convert_bohemian_dome_to_gpu(dome, material_index);
}

inline GPUPrimitive add_chair_surface_to_gpu_scene(
    GPUScene& scene,
    const ChairSurface& surface
) {
    const int material_index = add_material_to_gpu_scene(
        scene,
        surface.get_material()
    );

    return convert_chair_surface_to_gpu(surface, material_index);
}

inline GPUPrimitive add_kummer_surface_to_gpu_scene(
    GPUScene& scene,
    const KummerSurface& surface
) {
    const int material_index = add_material_to_gpu_scene(
        scene,
        surface.get_material()
    );

    return convert_kummer_surface_to_gpu(surface, material_index);
}

inline GPUPrimitive add_roman_surface_to_gpu_scene(
    GPUScene& scene,
    const RomanSurface& surface
) {
    const int material_index = add_material_to_gpu_scene(
        scene,
        surface.get_material()
    );

    return convert_roman_surface_to_gpu(surface, material_index);
}

inline GPUPrimitive add_goursat_surface_to_gpu_scene(
    GPUScene& scene,
    const GoursatSurface& surface
) {
    const int material_index = add_material_to_gpu_scene(
        scene,
        surface.get_material()
    );

    return convert_goursat_surface_to_gpu(surface, material_index);
}

inline GPUPrimitive add_tangle_cube_to_gpu_scene(
    GPUScene& scene,
    const TangleCube& surface
) {
    const int material_index = add_material_to_gpu_scene(
        scene,
        surface.get_material()
    );

    return convert_tangle_cube_to_gpu(surface, material_index);
}

inline GPUPrimitive add_quad_to_gpu_scene(
    GPUScene& scene,
    const Quad& quad
) {
    int material_index = add_material_to_gpu_scene(
        scene,
        quad.get_material()
    );

    return convert_quad_to_gpu(
        quad,
        material_index
    );
}

inline GPUPrimitive add_triangle_to_gpu_scene(
    GPUScene& scene,
    const Triangle& triangle
) {
    int material_index = add_material_to_gpu_scene(
        scene,
        triangle.get_material()
    );

    return convert_triangle_to_gpu(
        triangle,
        material_index
    );
}

inline void append_hittable_to_gpu_scene(
    GPUScene& scene,
    const shared_ptr<Hittable>& object,
    const GPURigidTransform& transform
) {
    if (!object) {
        throw std::runtime_error(
            "GPU scene contains a null object."
        );
    }

    if (auto list = std::dynamic_pointer_cast<HittableList>(object)) {
        for (const auto& child : list->objects) {
            append_hittable_to_gpu_scene(
                scene,
                child,
                transform
            );
        }

        return;
    }

    if (auto node = std::dynamic_pointer_cast<BvhNode>(object)) {
        append_hittable_to_gpu_scene(
            scene,
            node->get_left(),
            transform
        );

        if (node->get_right() != node->get_left()) {
            append_hittable_to_gpu_scene(
                scene,
                node->get_right(),
                transform
            );
        }

        return;
    }

    if (auto translated =
        std::dynamic_pointer_cast<Translate>(object)) {
        append_hittable_to_gpu_scene(
            scene,
            translated->get_object(),
            compose_gpu_translate(
                transform,
                translated->get_offset()
            )
        );

        return;
    }

    if (auto rotated =
        std::dynamic_pointer_cast<RotateY>(object)) {
        append_hittable_to_gpu_scene(
            scene,
            rotated->get_object(),
            compose_gpu_rotate_y(transform, *rotated)
        );

        return;
    }

    if (auto medium =
        std::dynamic_pointer_cast<ConstantMedium>(object)) {
        scene.media.push_back(
            add_medium_to_gpu_scene(
                scene,
                *medium,
                transform
            )
        );

        return;
    }

    GPUPrimitive primitive{};

    if (auto quad = std::dynamic_pointer_cast<Quad>(object)) {
        primitive = add_quad_to_gpu_scene(scene, *quad);
    } else if (auto triangle =
        std::dynamic_pointer_cast<Triangle>(object)) {
        primitive = add_triangle_to_gpu_scene(scene, *triangle);
    } else if (auto sphere =
        std::dynamic_pointer_cast<Sphere>(object)) {
        primitive = add_sphere_to_gpu_scene(scene, *sphere);
    } else if (auto torus =
        std::dynamic_pointer_cast<Torus>(object)) {
        primitive = add_torus_to_gpu_scene(scene, *torus);
    } else if (auto bohemian_dome =
        std::dynamic_pointer_cast<BohemianDome>(object)) {
        primitive = add_bohemian_dome_to_gpu_scene(
            scene, *bohemian_dome
        );
    } else if (auto chair_surface =
        std::dynamic_pointer_cast<ChairSurface>(object)) {
        primitive = add_chair_surface_to_gpu_scene(
            scene, *chair_surface
        );
    } else if (auto kummer_surface =
        std::dynamic_pointer_cast<KummerSurface>(object)) {
        primitive = add_kummer_surface_to_gpu_scene(
            scene, *kummer_surface
        );
    } else if (auto roman_surface =
        std::dynamic_pointer_cast<RomanSurface>(object)) {
        primitive = add_roman_surface_to_gpu_scene(
            scene, *roman_surface
        );
    } else if (auto goursat_surface =
        std::dynamic_pointer_cast<GoursatSurface>(object)) {
        primitive = add_goursat_surface_to_gpu_scene(
            scene, *goursat_surface
        );
    } else if (auto tangle_cube =
        std::dynamic_pointer_cast<TangleCube>(object)) {
        primitive = add_tangle_cube_to_gpu_scene(
            scene, *tangle_cube
        );
    } else if (auto cone =
        std::dynamic_pointer_cast<Cone>(object)) {
        primitive = add_cone_to_gpu_scene(scene, *cone);
    } else if (auto cylinder =
        std::dynamic_pointer_cast<Cylinder>(object)) {
        primitive = add_cylinder_to_gpu_scene(scene, *cylinder);
    } else if (auto hyperboloid =
        std::dynamic_pointer_cast<Hyperboloid>(object)) {
        primitive = add_hyperboloid_to_gpu_scene(
            scene, *hyperboloid
        );
    } else if (auto hyperbolic_paraboloid =
        std::dynamic_pointer_cast<HyperbolicParaboloid>(object)) {
        primitive = add_hyperbolic_paraboloid_to_gpu_scene(
            scene, *hyperbolic_paraboloid
        );
    } else {
        throw std::runtime_error(
            "GPU scene builder currently does not support this object type."
        );
    }

    apply_gpu_scene_transform(primitive, transform);
    scene.primitives.push_back(primitive);
}

inline GPUScene build_gpu_scene_from_list(
    const HittableList& world
) {
    GPUScene scene{};
    const GPURigidTransform identity{};

    for (const auto& object : world.objects) {
        append_hittable_to_gpu_scene(
            scene,
            object,
            identity
        );
    }

    build_gpu_bvh(scene);

    // Rebuild light indices after BVH construction because building the BVH
    // may reorder scene.primitives. Light indices must refer to the final
    // primitive array used by traversal and PDF sampling.
    scene.light_indices.clear();

    for (size_t i = 0; i < scene.primitives.size(); ++i) {
        const GPUPrimitive& primitive = scene.primitives[i];

        if (
            primitive.material_index >= 0 &&
            static_cast<size_t>(primitive.material_index) <
                scene.materials.size() &&
            scene.materials[primitive.material_index].type ==
                GPUMaterialType::DiffuseLight
        ) {
            if (
                primitive.type != GPUPrimitiveType::Quad &&
                primitive.type != GPUPrimitiveType::Sphere
            ) {
                throw std::runtime_error(
                    "GPU direct-light sampling supports only "
                    "quad and sphere emitters."
                );
            }

            if (
                primitive.type == GPUPrimitiveType::Sphere &&
                primitive.parameters[3] <= 0.0f
            ) {
                throw std::runtime_error(
                    "GPU sphere-light sampling requires a positive radius."
                );
            }

            scene.light_indices.push_back(static_cast<int>(i));
        }
    }

    return scene;
}
#endif