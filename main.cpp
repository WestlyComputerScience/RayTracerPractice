#include "common_constants.h"
#include "camera.h"
#include "constant_medium.h"
#include "hittable.h"
#include "hittable_list.h"
#include "sphere.h"
#include "bvh.h"
#include "triangle.h"
#include "quad.h"
#include "quadrics.h"
#include "quartic.h"
#include "gpu_scene_builder.h"
#include "gpu_camera_builder.h"
#include "gpu_renderer.h"
#include "scene.h"
#include "triangle_mesh.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

constexpr int moonlit_platform_frame_count = 240;

/**
* The main class used to setup ray tracer scenarios.
*/

Scene make_scene_data(HittableList world, HittableList lights, const Camera& camera) {
    return Scene{std::move(world), std::move(lights), camera.config};
}

void add_scaled_dude_mesh(HittableList& world, const shared_ptr<Material>& material, real scale, const Vec3& offset, real rotation_degrees = 0) {
    HittableList loaded_mesh;
    if (!load_object_mesh("models/Dude2.obj", loaded_mesh, material)) {
        throw std::runtime_error("Failed to load models/Dude2.obj.");
    }

    HittableList transformed_mesh;
    const real rotation = degrees_to_radians(rotation_degrees);
    const real cos_theta = std::cos(rotation);
    const real sin_theta = std::sin(rotation);
    auto transform_point = [scale, offset, cos_theta, sin_theta](const Point3& point) {
        const real x = scale * point.x();
        const real z = scale * point.z();
        return Point3(cos_theta * x + sin_theta * z + offset.x(), scale * point.y() + offset.y(),
            -sin_theta * x + cos_theta * z + offset.z());
    };

    for (const auto& shape : loaded_mesh.objects) {
        auto triangle = std::dynamic_pointer_cast<Triangle>(shape);
        if (!triangle) {
            throw std::runtime_error("Dude2 mesh contains a non-triangle shape.");
        }

        transformed_mesh.add(make_shared<Triangle>(transform_point(triangle->get_v1()), transform_point(triangle->get_v2()), 
            transform_point(triangle->get_v3()), material));
    }

    if (transformed_mesh.objects.empty()) {
        throw std::runtime_error("Dude2 mesh contains no triangles.");
    }
    world.add(make_shared<BvhNode>(transformed_mesh));
}

Scene make_default_camera_scene(HittableList world) {
    Camera cam;

    cam.aspect_ratio = 16.0 / 9.0;
    cam.image_width = 400;
    cam.samples_per_pixel = 10000;
    cam.max_ray_bounces = 200;
    cam.background = Color(0.7, 0.8, 1.0);

    cam.vfov = 20;
    cam.lookfrom = Point3(26, 3, 6);
    cam.lookat = Point3(0,2,0);
    cam.vup = Vec3(0,1,0);

    cam.defocus_angle = 0;
    // cam.focus_dist = 10.0;

    return make_scene_data(std::move(world), HittableList{}, cam);
}

void make_ray_tracing_in_one_weekend_cover(HittableList& world) {
    // shared_ptr<Material> material_ground = make_shared<Lambertian>(Color(0.5, 0.5, 0.5));
    // world.add(make_shared<Sphere>(Point3(0, -1000, 0), 1000, material_ground));

    shared_ptr<Texture> checker = make_shared<CheckerTexture>(0.32, Color(0.2, 0.3, 0.1), Color(0.9, 0.9, 0.9));
    world.add(make_shared<Sphere>(Point3(0, -1000, 0), 1000, make_shared<Lambertian>(checker)));

    for (int a = -11; a < 11; a++) {
        for (int b = -11; b < 11; b++) {
            real choose_mat = random_real();
            Point3 center(a + 0.9 * random_real(), 0.2, b + 0.9 * random_real());

            if ((center - Point3(4, 0.2, 0)).length() > 0.9) {
                shared_ptr<Material> sphere_material;

                if (choose_mat < 0.1) {
                    shared_ptr<Material> sphere_material_1 = make_shared<Dielectric>(1.5);
                    shared_ptr<Material> sphere_material_2 = make_shared<Dielectric>(1.00 / 1.5);
                    world.add(make_shared<Sphere>(center, 0.2, sphere_material_1));
                    world.add(make_shared<Sphere>(center, 0.15, sphere_material_1));
                } else if (choose_mat < 0.8) {
                    // diffuse
                    Color albedo = Color::random() * Color::random();
                    sphere_material = make_shared<Lambertian>(albedo);
                    world.add(make_shared<Sphere>(center, 0.2, sphere_material));
                    Point3 center2 = center + Vec3(0, random_real(0, 0.5), 0);
                    world.add(make_shared<Sphere>(center, center2, 0.2, sphere_material));
                } else if (choose_mat < 0.95) {
                    // metal
                    Color albedo = Color::random(0.5, 1);
                    real fuzz = random_real(0, 0.5);
                    sphere_material = make_shared<Metal>(albedo, fuzz);
                    world.add(make_shared<Sphere>(center, 0.2, sphere_material));
                } else {
                    sphere_material = make_shared<Dielectric>(1.5);
                    world.add(make_shared<Sphere>(center, 0.2, sphere_material));
                }
            }
        }
    }
}

Scene bouncing_spheres() {
    HittableList world;

    make_ray_tracing_in_one_weekend_cover(world);

    world = HittableList(make_shared<BvhNode>(world));

    return make_default_camera_scene(std::move(world));
}

Scene checkered_spheres() {
    HittableList world;

    shared_ptr<Texture> checker = make_shared<CheckerTexture>(0.32, Color(0.2, 0.3, 0.1), Color(0.9, 0.9, 0.9));

    world.add(make_shared<Sphere>(Point3(0, -10, 0), 10, make_shared<Lambertian>(checker)));
    world.add(make_shared<Sphere>(Point3(0, 10, 0), 10, make_shared<Lambertian>(checker)));

    return make_default_camera_scene(std::move(world));
}

Scene moon() {
    HittableList world;

    // shared_ptr<Texture> earth_texture = make_shared<ImageTexture>("earthmap.jpg");
    shared_ptr<Texture> earth_texture = make_shared<ImageTexture>("images/moon.jpg");
    shared_ptr<Material> earth_surface = make_shared<Lambertian>(earth_texture);
    shared_ptr<Hittable> globe = make_shared<Sphere>(Point3(0, 0, 0), 2, earth_surface);
    world.add(globe);

    return make_default_camera_scene(std::move(world));
}

Scene perlin_spheres() {
    HittableList world;

    shared_ptr<Texture> pertext = make_shared<NoiseTexture>(4);
    world.add(make_shared<Sphere>(Point3(0, -1000, 0), 1000, make_shared<Lambertian>(pertext)));
    world.add(make_shared<Sphere>(Point3(0, 2, 0), 2, make_shared<Lambertian>(pertext)));

    return make_default_camera_scene(std::move(world));
}

Scene triangles() {
    HittableList world;

    shared_ptr<Texture> pertext = make_shared<NoiseTexture>(4);
    world.add(make_shared<Sphere>(Point3(0, -1000, 0), 1000, make_shared<Lambertian>(pertext)));

    shared_ptr<Texture> triangleTex = make_shared<SolidColor>(0.15, 0.6, 0.8);
    world.add(make_shared<Triangle>(Point3(2, 0, 0), Point3(2, 0, 2), Point3(2, 1, 1), make_shared<Lambertian>(triangleTex)));

    return make_default_camera_scene(std::move(world));
}

Scene hat() {
    HittableList world;

    shared_ptr<Texture> sphereTex = make_shared<SolidColor>(0.2, 0.6, 0.8);
    world.add(make_shared<Sphere>(Point3(3, 0, 2), 1, make_shared<Lambertian>(sphereTex)));
    world.add(make_shared<Sphere>(Point3(3, 0, -2), 1, make_shared<Lambertian>(sphereTex)));

    shared_ptr<Texture> triangleTex = make_shared<SolidColor>(0.15, 0.6, 0.8);
    world.add(make_shared<Triangle>(Point3(2, 0, 0), Point3(3, 0, 2), Point3(3, 4, 0), make_shared<Lambertian>(triangleTex)));
    world.add(make_shared<Triangle>(Point3(3, 0, 2), Point3(4, 0, 0), Point3(3, 4, 0), make_shared<Lambertian>(triangleTex)));
    world.add(make_shared<Triangle>(Point3(4, 0, 0), Point3(3, 0, -2), Point3(3, 4, 0), make_shared<Lambertian>(triangleTex)));
    world.add(make_shared<Triangle>(Point3(3, 0, -2), Point3(2, 0, 0), Point3(3, 4, 0), make_shared<Lambertian>(triangleTex)));

    return make_default_camera_scene(std::move(world));
}

Scene pyramids_and_spheres() {
    HittableList world;
    HittableList lights;

    auto add_pyramid = [&world](const Point3& base_center, real half_width, real height, const shared_ptr<Material>& material) {
        const real x = base_center.x();
        const real y = base_center.y();
        const real z = base_center.z();
        const Point3 front_left(x - half_width, y, z - half_width);
        const Point3 front_right(x + half_width, y, z - half_width);
        const Point3 back_right(x + half_width, y, z + half_width);
        const Point3 back_left(x - half_width, y, z + half_width);
        const Point3 apex(x, y + height, z);

        world.add(make_shared<Triangle>(front_left, front_right, apex, material));
        world.add(make_shared<Triangle>(front_right, back_right, apex, material));
        world.add(make_shared<Triangle>(back_right, back_left, apex, material));
        world.add(make_shared<Triangle>(back_left, front_left, apex, material));
        world.add(make_shared<Triangle>(front_left, back_right, front_right, material));
        world.add(make_shared<Triangle>(front_left, back_left, back_right, material));
    };

    auto platform_material = make_shared<Lambertian>(Color(0.24, 0.25, 0.28));
    world.add(box(Point3(-7.2, -1.8, -4.3), Point3(7.2, -1.5, 4.2), platform_material));

    auto copper = make_shared<GGXMaterial>(Color(0.82, 0.32, 0.12), 0.24, 0.72);
    auto teal = make_shared<Lambertian>(Color(0.12, 0.58, 0.56));
    auto gold = make_shared<Metal>(Color(0.88, 0.62, 0.18), 0.18);
    add_pyramid(Point3(-3.7, -1.5, 1.4), 1.1, 2.5, copper);
    add_pyramid(Point3(0, -1.5, 2.2), 1.4, 3.2, teal);
    add_pyramid(Point3(3.7, -1.5, 1.4), 1.1, 2.5, gold);

    world.add(make_shared<Sphere>(Point3(-5.3, -0.55, -1.5), 0.95, make_shared<Lambertian>(Color(0.18, 0.48, 0.24))));
    world.add(make_shared<Sphere>(Point3(-1.7, -0.55, -2.5), 0.95, make_shared<Dielectric>(1.5)));
    world.add(make_shared<Sphere>(Point3(1.7, -0.55, -2.5), 0.95, make_shared<Metal>(Color(0.78, 0.82, 0.9), 0.08)));
    world.add(make_shared<Sphere>(Point3(5.3, -0.55, -1.5), 0.95, make_shared<GGXMaterial>(Color(0.18, 0.34, 0.82), 0.3, 0.35)));

    auto dude_material = make_shared<Lambertian>(Color(0.32, 0.52, 0.78));
    add_scaled_dude_mesh(world, dude_material, 0.02, Vec3(-5.764, -1.493, 1.946));

    const real light_scale = 4.0;
    auto light_material = make_shared<DiffuseLight>(Color(18 * light_scale, 14 * light_scale, 10 * light_scale));
    auto left_light = make_shared<Sphere>(Point3(-4, 4.5, 1), 0.45, light_material);
    auto right_light = make_shared<Sphere>(Point3(4, 4.5, 1), 0.45, light_material);
    world.add(left_light);
    world.add(right_light);
    lights.add(left_light);
    lights.add(right_light);

    Camera cam;
    cam.aspect_ratio = 16.0 / 9.0;
    cam.image_width = 800;
    cam.samples_per_pixel = 10000;
    cam.max_ray_bounces = 200;
    cam.background = Color(1, 1, 1);
    cam.vfov = 38;
    cam.lookfrom = Point3(9, 7, -17);
    cam.lookat = Point3(0, 0, 0);
    cam.vup = Vec3(0, 1, 0);
    cam.defocus_angle = 0;

    return make_scene_data(std::move(world), std::move(lights), cam);
}

Scene moonlit_platform(int frame) {
    HittableList world;
    HittableList lights;

    auto platform_material = make_shared<GGXMaterial>(Color(0.18, 0.21, 0.27), 0.38, 0.25);
    world.add(box(Point3(-4.6, -0.35, -4.3), Point3(4.6, 0, 4.2), platform_material));

    add_scaled_dude_mesh(world, make_shared<Lambertian>(Color(0.48, 0.58, 0.78)), 0.02, Vec3(-0.054, 0.007, 2.014), 90);

    const real frame_phase = 2.0 * pi * frame / moonlit_platform_frame_count;
    constexpr int celestial_object_count = 18;
    constexpr int orbital_lanes = 3;
    auto random_unit = [](unsigned int value) {
        value ^= value >> 16;
        value *= 0x7feb352dU;
        value ^= value >> 15;
        value *= 0x846ca68bU;
        value ^= value >> 16;
        return static_cast<real>(value) / 4294967296.0;
    };
    auto celestial_position = [frame_phase, random_unit](int index, int lane) {
        const unsigned int point_index = static_cast<unsigned int>(lane * celestial_object_count + index);
        const unsigned int seed = point_index * 6u + 1u;
        const real initial_angle = 2.0 * pi * random_unit(seed);
        const real base_radius = 8.0 + 6.0 * random_unit(seed + 1u);
        const real base_height = -5.0 + 10.0 * random_unit(seed + 2u);
        const real orbital_cycles = 1.0 + std::floor(3.0 * random_unit(seed + 3u));
        const real bob_cycles = 1.0 + std::floor(4.0 * random_unit(seed + 4u));
        const real phase = 2.0 * pi * random_unit(seed + 5u);
        const real angle = initial_angle + orbital_cycles * frame_phase + 0.35 * std::sin(2.0 * frame_phase + phase);
        const real radius = base_radius + 0.8 * std::sin(3.0 * frame_phase + 1.3 * phase);
        const real height = base_height + 1.5 * std::sin(bob_cycles * frame_phase + phase) + 0.45 * std::sin((bob_cycles + 1.0) * frame_phase + 1.7 * phase);
        return Point3(radius * std::cos(angle), height, radius * std::sin(angle));
    };

    auto add_pyramid = [&world](const Point3& center, real half_width, real height, const shared_ptr<Material>& material) {
        const real base_y = center.y() - height / 2.0;
        const Point3 front_left(center.x() - half_width, base_y, center.z() - half_width);
        const Point3 front_right(center.x() + half_width, base_y, center.z() - half_width);
        const Point3 back_right(center.x() + half_width, base_y, center.z() + half_width);
        const Point3 back_left(center.x() - half_width, base_y, center.z() + half_width);
        const Point3 apex(center.x(), center.y() + height / 2.0, center.z());

        world.add(make_shared<Triangle>(front_left, front_right, apex, material));
        world.add(make_shared<Triangle>(front_right, back_right, apex, material));
        world.add(make_shared<Triangle>(back_right, back_left, apex, material));
        world.add(make_shared<Triangle>(back_left, front_left, apex, material));
        world.add(make_shared<Triangle>(front_left, back_right, front_right, material));
        world.add(make_shared<Triangle>(front_left, back_left, back_right, material));
    };

    auto add_celestial_primitive = [&](int index, int lane) {
        const Point3 position = celestial_position(index, lane);
        const real size_scale = 1.0 - 0.08 * lane;
        const real color_scale = 1.0 - 0.12 * lane;
        auto tint = [color_scale](const Color& color) {
            return Color(color.r() * color_scale, color.g() * color_scale, color.b() * color_scale);
        };

        switch (index) {
            case 0:
                add_pyramid(position, 0.42 * size_scale, 0.9 * size_scale, make_shared<GGXMaterial>(tint(Color(0.82, 0.32, 0.12)), 0.24, 0.72));
                break;
            case 1: {
                shared_ptr<Material> material;
                if (lane == 1) {
                    material = make_shared<Lambertian>(make_shared<CheckerTexture>(0.7, tint(Color(0.12, 0.58, 0.56)), tint(Color(0.85, 0.72, 0.28))));
                } else if (lane == 2) {
                    material = make_shared<Lambertian>(make_shared<NoiseTexture>(0.65));
                } else {
                    material = make_shared<Lambertian>(tint(Color(0.12, 0.58, 0.56)));
                }
                add_pyramid(position, 0.48 * size_scale, 1.0 * size_scale, material);
                break;
            }
            case 2:
                add_pyramid(position, 0.4 * size_scale, 0.85 * size_scale, make_shared<Metal>(tint(Color(0.88, 0.62, 0.18)), 0.18));
                break;
            case 3: {
                shared_ptr<Material> material;
                if (lane == 1) {
                    material = make_shared<Lambertian>(make_shared<CheckerTexture>(0.8, tint(Color(0.68, 0.24, 0.12)), tint(Color(0.92, 0.72, 0.3))));
                } else {
                    material = make_shared<Lambertian>(tint(Color(0.68, 0.24, 0.12)));
                }
                world.add(make_shared<Sphere>(position, 0.38 * size_scale, material));
                break;
            }
            case 4:
                world.add(make_shared<Sphere>(position, 0.42 * size_scale, make_shared<Dielectric>(1.5 + 0.05 * lane)));
                break;
            case 5:
                world.add(make_shared<Sphere>(position, 0.36 * size_scale, make_shared<Metal>(tint(Color(0.78, 0.82, 0.9)), 0.08)));
                break;
            case 6:
                world.add(make_shared<Sphere>(position, 0.44 * size_scale, 
                    make_shared<GGXMaterial>(tint(Color(0.16, 0.42, 0.82)), 0.24 + 0.08 * lane, 0.55 - 0.1 * lane)));
                break;
            case 7:
                world.add(make_shared<Cone>(Point3(position.x(), position.y() - 0.45 * size_scale, position.z()),
                    0.36 * size_scale, 0.9 * size_scale, make_shared<GGXMaterial>(tint(Color(0.76, 0.32, 0.12)), 0.22, 0.64)));
                break;
            case 8:
                world.add(make_shared<Cylinder>(Point3(position.x(), position.y() - 0.4 * size_scale, position.z()),
                    0.3 * size_scale, 0.8 * size_scale, make_shared<Metal>(tint(Color(0.68, 0.74, 0.86)), 0.12)
                ));
                break;
            case 9:
                world.add(make_shared<Hyperboloid>(position, 0.28 * size_scale, 0.8 * size_scale, 0.35, make_shared<Dielectric>(1.33)));
                break;
            case 10: {
                shared_ptr<Material> material;
                if (lane == 2) {
                    material = make_shared<Lambertian>(make_shared<NoiseTexture>(0.5));
                } else {
                    material = make_shared<Lambertian>(tint(Color(0.22, 0.62, 0.48)));
                }
                world.add(make_shared<HyperbolicParaboloid>(position, 0.38 * size_scale, 0.8 * size_scale, material));
                break;
            }
            case 11: {
                shared_ptr<Material> material;
                if (lane == 0) {
                    material = make_shared<GGXMaterial>(tint(Color(0.82, 0.48, 0.12)), 0.12, 0.92);
                } else if (lane == 1) {
                    material = make_shared<Metal>(tint(Color(0.3, 0.72, 0.82)), 0.28);
                } else {
                    material = make_shared<Lambertian>(
                        make_shared<CheckerTexture>(0.6, tint(Color(0.82, 0.22, 0.16)), tint(Color(0.92, 0.76, 0.28))));
                }
                world.add(make_shared<Torus>(position, 0.4 * size_scale, 0.12 * size_scale, material));
                break;
            }
            case 12:
                world.add(make_shared<BohemianDome>(position, 0.32 * size_scale, make_shared<Lambertian>(tint(Color(0.28, 0.52, 0.82)))));
                break;
            case 13:
                world.add(make_shared<ChairSurface>(position, 1.0, 1.0, 0.34 * size_scale, make_shared<Metal>(tint(Color(0.72, 0.42, 0.18)), 0.2)));
                break;
            case 14:
                world.add(make_shared<KummerSurface>(position, 1.3, 0.22 * size_scale, make_shared<GGXMaterial>(tint(Color(0.22, 0.68, 0.72)), 0.28, 0.42)));
                break;
            case 15:
                world.add(make_shared<RomanSurface>(position, 0.28 * size_scale, make_shared<Dielectric>(1.5)));
                break;
            case 16:
                world.add(make_shared<GoursatSurface>(position, 0.22 * size_scale, -0.04, 0.0, -1.0, make_shared<Lambertian>(tint(Color(0.72, 0.24, 0.32)))));
                break;
            case 17:
                world.add(make_shared<TangleCube>(position, 0.22 * size_scale, make_shared<Metal>(tint(Color(0.58, 0.72, 0.88)), 0.16)));
                break;
        }
    };

    for (int lane = 0; lane < orbital_lanes; lane++) {
        for (int index = 0; index < celestial_object_count; index++) {
            add_celestial_primitive(index, lane);
        }
    }

    const real moon_light_scale = 100.0;
    auto moon_materials = std::array<shared_ptr<Material>, 6>{
        make_shared<DiffuseLight>(Color(18 * moon_light_scale, 12 * moon_light_scale, 8 * moon_light_scale)),
        make_shared<DiffuseLight>(Color(9 * moon_light_scale, 12 * moon_light_scale, 18 * moon_light_scale)),
        make_shared<DiffuseLight>(Color(18 * moon_light_scale, 18 * moon_light_scale, 16 * moon_light_scale)),
        make_shared<DiffuseLight>(Color(18 * moon_light_scale, 7 * moon_light_scale, 9 * moon_light_scale)),
        make_shared<DiffuseLight>(Color(7 * moon_light_scale, 18 * moon_light_scale, 15 * moon_light_scale)),
        make_shared<DiffuseLight>(Color(12 * moon_light_scale, 8 * moon_light_scale, 18 * moon_light_scale))
    };

    constexpr int moon_count = 12;
    for (int i = 0; i < moon_count; i++) {
        const unsigned int seed = static_cast<unsigned int>(i) * 3u + 101u;
        const real phase = 2.0 * pi * random_unit(seed);
        const real angle = 2.0 * pi * i / moon_count + (1.0 + i % 3) * frame_phase + 0.3 * std::sin(2.0 * frame_phase + phase);
        const real radius = 13.0 + 1.5 * std::sin(3.0 * frame_phase + phase);
        const real base_height = -3.5 + 7.0 * random_unit(seed + 1u);
        const real height = base_height + 1.5 * std::sin((1.0 + i % 3) * frame_phase + phase);
        auto moon = make_shared<Sphere>(Point3(radius * std::cos(angle), height, radius * std::sin(angle)),
            0.3 + 0.04 * (i % 3), moon_materials[i % moon_materials.size()]);
        world.add(moon);
        lights.add(moon);
    }

    Camera cam;
    cam.aspect_ratio = 16.0 / 9.0;
    cam.image_width = 800;
    cam.samples_per_pixel = 5000;
    cam.max_ray_bounces = 200;
    cam.background = Color(0.002, 0.003, 0.009);
    cam.vfov = 40;
    cam.lookfrom = Point3(0, 5, -18);
    cam.lookat = Point3(0, 2.1, 0);
    cam.vup = Vec3(0, 1, 0);
    cam.defocus_angle = 0;
    cam.config.output_filename = "moonlit_platform_" + std::to_string(frame) + ".hdr";

    return make_scene_data(std::move(world), std::move(lights), cam);
}

Scene poop_emoji() {
    HittableList world;

    shared_ptr<Texture> poopTex = make_shared<ImageTexture>("images/poop_emoji.jpg");
    world.add(make_shared<Triangle>(Point3(2, 0, -3), Point3(2, 0, 5), Point3(2, 3, 1), make_shared<Lambertian>(poopTex)));

    return make_default_camera_scene(std::move(world));
}

Scene quads() {
    HittableList world;

    shared_ptr<Material> left_red = make_shared<Lambertian>(Color(1.0, 0.2, 0.2));
    shared_ptr<Material> back_green = make_shared<Lambertian>(Color(0.2, 1.0, 0.2));
    shared_ptr<Material> right_blue = make_shared<Lambertian>(Color(0.2, 0.2, 1.0));
    shared_ptr<Material> upper_orange = make_shared<Lambertian>(Color(1.0, 0.5, 0.0));
    shared_ptr<Material> lower_teal = make_shared<Lambertian>(Color(0.2, 0.8, 0.8));

    world.add(make_shared<Quad>(Point3(-3, -2, 5), Vec3(0, 0, -4), Vec3(0, 4, 0), left_red));
    world.add(make_shared<Quad>(Point3(-2, -2, 0), Vec3(4, 0, 0), Vec3(0, 4, 0), back_green));
    world.add(make_shared<Quad>(Point3(3, -2, 1), Vec3(0, 0, 4), Vec3(0, 4, 0), right_blue));
    world.add(make_shared<Quad>(Point3(-2, 3, 1), Vec3(4, 0, 0), Vec3(0, 0, 4), upper_orange));
    world.add(make_shared<Quad>(Point3(-2, -3, 5), Vec3(4, 0, 0), Vec3(0, 0, -4), lower_teal));

    return make_default_camera_scene(std::move(world));
}

Scene simple_light() {
    HittableList world;

    shared_ptr<Texture> pertext = make_shared<NoiseTexture>(4);
    world.add(make_shared<Sphere>(Point3(0,-1000,0), 1000, make_shared<Lambertian>(pertext)));
    world.add(make_shared<Sphere>(Point3(0,2,0), 2, make_shared<Lambertian>(pertext)));

    shared_ptr<Material> difflight = make_shared<DiffuseLight>(Color(4,4,4));
    // world.add(make_shared<Sphere>(Point3(0, 7, 0), 2, difflight));
    auto light_shape = make_shared<Quad>(Point3(3, 1, -2), Vec3(2, 0, 0), Vec3(0, 2, 0), difflight);
    world.add(light_shape);
    HittableList lights;
    lights.add(light_shape);

    Camera cam;
    cam.aspect_ratio      = 16.0 / 9.0;
    cam.image_width       = 400;
    cam.samples_per_pixel = 100;
    cam.max_ray_bounces   = 50;
    cam.background        = Color(0, 0, 0);

    cam.vfov     = 20;
    cam.lookfrom = Point3(26, 3, 6);
    cam.lookat   = Point3(0, 2, 0);
    cam.vup      = Vec3(0, 1, 0);
    cam.defocus_angle = 0;

    return make_scene_data(std::move(world), std::move(lights), cam);
}

Scene cornell_box() {
    HittableList world;

    shared_ptr<Material> red = make_shared<Lambertian>(Color(0.65, 0.05, 0.05));
    shared_ptr<Material> white = make_shared<Lambertian>(Color(0.73, 0.73, 0.73));
    shared_ptr<Material> green = make_shared<Lambertian>(Color(0.12, 0.45, 0.15));
    shared_ptr<Material> light = make_shared<DiffuseLight>(Color(15, 15, 15)); // *50 is from hdr support, can handle brighter values

    world.add(make_shared<Quad>(Point3(555,0,0), Vec3(0,555,0), Vec3(0,0,555), green));
    world.add(make_shared<Quad>(Point3(0,0,0), Vec3(0,555,0), Vec3(0,0,555), red));
    auto light_shape = make_shared<Quad>(Point3(343, 554, 332), Vec3(-130, 0, 0), Vec3(0, 0, -105), light);
    world.add(light_shape);
    HittableList lights;
    lights.add(light_shape);
    world.add(make_shared<Quad>(Point3(0,0,0), Vec3(555,0,0), Vec3(0,0,555), white));
    world.add(make_shared<Quad>(Point3(555,555,555), Vec3(-555,0,0), Vec3(0,0,-555), white));
    world.add(make_shared<Quad>(Point3(0,0,555), Vec3(555,0,0), Vec3(0,555,0), white));

    // shared_ptr<Material> aluminum = make_shared<Metal>(Color(0.8, 0.85, 0.88), 0.0);
    // shared_ptr<Hittable> box1 = box(Point3(0,0,0), Point3(165,330,165), aluminum);
    shared_ptr<Material> ggx_metal = make_shared<GGXMaterial>(Color(0.8, 0.85, 0.88), 0.5, 1.0);
    shared_ptr<Hittable> box1 = box(Point3(0,0,0), Point3(165,330,165), ggx_metal);
    box1 = make_shared<RotateY>(box1, 15);
    box1 = make_shared<Translate>(box1, Vec3(265, 0, 295));
    world.add(box1);

    // shared_ptr<Material> glass = make_shared<Dielectric>(1.5);
    // world.add(make_shared<Sphere>(Point3(190, 90, 190), 90, glass));

    shared_ptr<Material> shiny_plastic = make_shared<Lambertian>(Color(0.1, 0.3, 0.8));
    world.add(make_shared<Sphere>(Point3(190, 90, 190), 90, shiny_plastic));

    shared_ptr<Material> polished_brass = make_shared<GGXMaterial>(Color(0.78, 0.48, 0.12), 0.18, 0.82);
    world.add(make_shared<Sphere>(Point3(475, 40, 100), 38, polished_brass));

    shared_ptr<Material> glass = make_shared<Dielectric>(1.5);
    world.add(make_shared<Sphere>(Point3(366, 368, 353), 38, glass));

    // shared_ptr<Hittable> box2 = box(Point3(0, 0, 0), Point3(165, 165, 165), white);
    // box2 = make_shared<RotateY>(box2, -18);
    // box2 = make_shared<Translate>(box2, Vec3(130, 0, 65));
    // world.add(box2);

    Camera cam;

    cam.aspect_ratio = 1.0;
    cam.image_width = 600;
    cam.samples_per_pixel = 10000;
    cam.max_ray_bounces = 200;
    cam.background = Color(0,0,0);

    cam.vfov = 40;
    cam.lookfrom = Point3(278, 278, -800);
    cam.lookat = Point3(278, 278, 0);
    cam.vup = Vec3(0,1,0);

    cam.defocus_angle = 0;

    return make_scene_data(std::move(world), std::move(lights), cam);
}

Scene cornell_smoke() {
    HittableList world;

    shared_ptr<Material> red = make_shared<Lambertian>(Color(0.65, 0.05, 0.05));
    shared_ptr<Material> white = make_shared<Lambertian>(Color(0.73, 0.73, 0.73));
    shared_ptr<Material> green = make_shared<Lambertian>(Color(0.12, 0.45, 0.15));
    shared_ptr<Material> light = make_shared<DiffuseLight>(Color(7, 7, 7));

    world.add(make_shared<Quad>(Point3(555,0,0), Vec3(0,555,0), Vec3(0,0,555), green));
    world.add(make_shared<Quad>(Point3(0,0,0), Vec3(0,555,0), Vec3(0,0,555), red));
    auto light_shape = make_shared<Quad>(Point3(343, 554, 332), Vec3(-130, 0, 0), Vec3(0, 0, -105), light);
    world.add(light_shape);
    world.add(make_shared<Quad>(Point3(0,0,0), Vec3(555,0,0), Vec3(0,0,555), white));
    world.add(make_shared<Quad>(Point3(555,555,555), Vec3(-555,0,0), Vec3(0,0,-555), white));
    world.add(make_shared<Quad>(Point3(0,0,555), Vec3(555,0,0), Vec3(0,555,0), white));

    shared_ptr<Hittable> box1 = box(Point3(0, 0, 0), Point3(165, 330, 165), white);
    box1 = make_shared<RotateY>(box1, 15);
    box1 = make_shared<Translate>(box1, Vec3(265, 0, 295));

    shared_ptr<Hittable> box2 = box(Point3(0, 0, 0), Point3(165, 165, 165), white);
    box2 = make_shared<RotateY>(box2, -18);
    box2 = make_shared<Translate>(box2, Vec3(130, 0, 65));

    world.add(make_shared<ConstantMedium>(box1, 0.01, Color(0, 0, 0)));
    world.add(make_shared<ConstantMedium>(box2, 0.01, Color(1, 1, 1)));

    Camera cam;

    cam.aspect_ratio = 1.0;
    cam.image_width = 600;
    cam.samples_per_pixel = 10000;
    cam.max_ray_bounces = 200;
    cam.background = Color(0,0,0);

    cam.vfov = 40;
    cam.lookfrom = Point3(278, 278, -800);
    cam.lookat = Point3(278, 278, 0);
    cam.vup = Vec3(0,1,0);

    cam.defocus_angle = 0;

    HittableList lights;
    lights.add(light_shape);
    return make_scene_data(std::move(world), std::move(lights), cam);
}

Scene final_chapt2_scene(int image_width, int samples_per_pixel, int max_depth) {
    HittableList boxes1;
    shared_ptr<Material> ground = make_shared<Lambertian>(Color(0.48, 0.83, 0.53));

    int boxes_per_side = 20;
    for (int i = 0; i < boxes_per_side; i++) {
        for (int j = 0; j < boxes_per_side; j++) {
            real w = 100.0;
            real x0 = -1000.0 + i * w;
            real z0 = -1000.0 + j * w;
            real y0 = 0.0;
            real x1 = x0 + w;
            real y1 = random_real(1, 101);
            real z1 = z0 + w;

            boxes1.add(box(Point3(x0, y0, z0), Point3(x1, y1, z1), ground));
        }
    }

    HittableList world;

    world.add(make_shared<BvhNode>(boxes1));

    shared_ptr<Material> light = make_shared<DiffuseLight>(Color(7, 7, 7));
    auto light_shape = make_shared<Quad>(Point3(123, 554, 147), Vec3(300, 0, 0), Vec3(0, 0, 265), light);
    world.add(light_shape);
    HittableList lights;
    lights.add(light_shape);

    Point3 center1 = Point3(400, 400, 200);
    Point3 center2 = center1 + Vec3(30, 0, 0);
    shared_ptr<Material> sphere_mat = make_shared<Lambertian>(Color(0.7, 0.3, 0.1));
    world.add(make_shared<Sphere>(center1, center2, 50, sphere_mat));

    world.add(make_shared<Sphere>(Point3(260, 150, 45), 50, make_shared<Dielectric>(1.5)));
    world.add(make_shared<Sphere>(Point3(0, 150, 145), 50, make_shared<Metal>(Color(0.8, 0.8, 0.9), 1.0)));

    shared_ptr<Hittable> boundary = make_shared<Sphere>(Point3(360, 150, 145), 70, make_shared<Dielectric>(1.5));
    world.add(boundary);
    world.add(make_shared<ConstantMedium>(boundary, 0.2, Color(0.2, 0.4, 0.9)));
    boundary = make_shared<Sphere>(Point3(0, 0, 0), 5000, make_shared<Dielectric>(1.5));
    world.add(make_shared<ConstantMedium>(boundary, 0.0001, Color(1, 1, 1)));

    shared_ptr<Material> emat = make_shared<Lambertian>(make_shared<ImageTexture>("images/earthmap.jpg"));
    world.add(make_shared<Sphere>(Point3(400, 200, 400), 100, emat));
    shared_ptr<Texture> pertext = make_shared<NoiseTexture>(0.2);
    world.add(make_shared<Sphere>(Point3(220, 280, 300), 80, make_shared<Lambertian>(pertext)));

    HittableList boxes2;
    shared_ptr<Material> white = make_shared<Lambertian>(Color(0.73, 0.73, 0.73));
    int ns = 1000;
    for (int j = 0; j < ns; j++) {
        boxes2.add(make_shared<Sphere>(Point3::random(0, 165), 10, white));
    }

    world.add(make_shared<Translate>(make_shared<RotateY>(make_shared<BvhNode>(boxes2), 15), Vec3(-100, 270, 395)));

    Camera cam;

    cam.aspect_ratio = 1.0;
    cam.image_width = image_width;
    cam.samples_per_pixel = 10000;
    cam.max_ray_bounces = 200;
    cam.background = Color(0,0,0);

    cam.vfov = 40;
    cam.lookfrom = Point3(478, 278, -600);
    cam.lookat = Point3(278, 278, 0);
    cam.vup = Vec3(0,1,0);

    cam.defocus_angle = 0;

    return make_scene_data(std::move(world), std::move(lights), cam);
}

Scene render_blender_triangle_mesh() {
    HittableList world;
    HittableList mesh_objects;
    shared_ptr<Material> red_mat = std::make_shared<Lambertian>(Color(0.8, 0.2, 0.2));

    if (load_object_mesh("models/cube.obj", mesh_objects, red_mat)) {
        auto mesh_bvh = std::make_shared<BvhNode>(mesh_objects);
        world.add(mesh_bvh);
    }

    Camera cam;

    cam.aspect_ratio = 1.0;
    cam.image_width = 400;
    cam.samples_per_pixel = 100;
    cam.max_ray_bounces = 20;
    cam.background = Color(0.7, 0.8, 1.0);

    cam.vfov = 40;
    cam.lookfrom = Point3(3, 3, 5);
    cam.lookat = Point3(0, 1, 0);
    cam.vup = Vec3(0,1,0);

    cam.defocus_angle = 0;

    return make_scene_data(std::move(world), HittableList{}, cam);
}

Scene my_midterm_scene() {
    HittableList world;

    // === MATERIALS ===
    shared_ptr<Material> grey = make_shared<Lambertian>(Color(0.55, 0.55, 0.55));
    shared_ptr<Material> white = make_shared<Lambertian>(Color(0.73, 0.73, 0.73));
    shared_ptr<Material> red = make_shared<Lambertian>(Color(0.65, 0.05, 0.05));
    shared_ptr<Material> green = make_shared<Lambertian>(Color(0.12, 0.45, 0.15));
    shared_ptr<Material> light = make_shared<DiffuseLight>(Color(15, 15, 15));
    shared_ptr<Material> silver = make_shared<Metal>(Color(0.74, 0.78, 0.80), 0.2);
    shared_ptr<Material> glass = make_shared<Dielectric>(1.5);
    shared_ptr<Material> pyramid_material = make_shared<Lambertian>(Color(0.15, 0.6, 0.8));

    // === CORNELL BOX ===
    world.add(make_shared<Quad>(Point3(555,0,0), Vec3(0,555,0), Vec3(0,0,555), green));
    world.add(make_shared<Quad>(Point3(0,0,0), Vec3(0,555,0), Vec3(0,0,555), red));
    world.add(make_shared<Quad>(Point3(0,0,0), Vec3(555,0,0), Vec3(0,0,555), grey));
    world.add(make_shared<Quad>(Point3(555,555,555), Vec3(-555,0,0), Vec3(0,0,-555), grey));
    world.add(make_shared<Quad>(Point3(0,0,555), Vec3(555,0,0), Vec3(0,555,0), grey));

    const Point3 light_origin(343, 554, 332);
    const Vec3 light_u(-130, 0, 0);
    const Vec3 light_v(0, 0, -105);
    auto light_shape = make_shared<Quad>(light_origin, light_u, light_v, light);
    world.add(light_shape);
    HittableList lights;
    lights.add(light_shape);

    // === JPG TEXTURES ===
    shared_ptr<Texture> poopTex = make_shared<ImageTexture>("images/poop_emoji.jpg");
    world.add(make_shared<Quad>(Point3(238, 400, 550), Vec3(80, 0, 0), Vec3(0, 80, 0), make_shared<Lambertian>(poopTex)));

    shared_ptr<Texture> moon_texture = make_shared<ImageTexture>("images/moon.jpg");
    shared_ptr<Material> moon_surface = make_shared<Lambertian>(moon_texture);
    shared_ptr<Hittable> moon = make_shared<Sphere>(Point3(80, 400, 400), 42, moon_surface);
    world.add(moon);

    // === PERLIN NOISE ===
    shared_ptr<Texture> pertext = make_shared<NoiseTexture>(4);
    world.add(make_shared<Sphere>(Point3(400, 400, 440), 42, make_shared<Lambertian>(pertext)));

    // === GLASS AND METAL ===
    world.add(make_shared<Sphere>(Point3(385, 45, 190), 40, glass));
    world.add(make_shared<Sphere>(Point3(475, 45, 300), 40, silver));

    // === ROTATE SMOKE BOXES ===
    shared_ptr<Hittable> smoke_box1 = box(Point3(0, 0, 0), Point3(95, 140, 95), white);
    smoke_box1 = make_shared<RotateY>(smoke_box1, 15);
    smoke_box1 = make_shared<Translate>(smoke_box1, Vec3(75, 0, 365));

    shared_ptr<Hittable> smoke_box2 = box(Point3(0, 0, 0), Point3(90, 90, 90), white);
    smoke_box2 = make_shared<RotateY>(smoke_box2, -18);
    smoke_box2 = make_shared<Translate>(smoke_box2, Vec3(285, 0, 390));

    world.add(make_shared<ConstantMedium>(smoke_box1, 0.02, Color(0.2, 0.8, 0.5)));
    world.add(make_shared<ConstantMedium>(smoke_box2, 0.02, Color(1.0, 0.5, 0.2)));

    // === TRIANGLE PYRAMID ===
    Point3 apex(460, 345, 410);
    Point3 p1(415, 200, 365);
    Point3 p2(505, 200, 365);
    Point3 p3(505, 200, 455);
    Point3 p4(415, 200, 455);

    world.add(make_shared<Triangle>(apex, p1, p2, pyramid_material));
    world.add(make_shared<Triangle>(apex, p2, p3, pyramid_material));
    world.add(make_shared<Triangle>(apex, p3, p4, pyramid_material));
    world.add(make_shared<Triangle>(apex, p4, p1, pyramid_material));

    // === BUNCH OF METAL SPHERES ===
    HittableList sphere_cluster;

    auto cluster_material = make_shared<Metal>(Color(0.65, 0.68, 0.72), 0.12);

    for (int i = 0; i < 1000; i++) {
        sphere_cluster.add(make_shared<Sphere>(Point3::random(0, 1) * Vec3(100, 100, 100) + Vec3(300, 200, 400), 3, cluster_material));
    }
    world.add(make_shared<BvhNode>(sphere_cluster));

    // === MY W DUDE ===
    HittableList dude_mesh;

    if (load_object_mesh("models/Dude2.obj", dude_mesh, grey)) {
        shared_ptr<Hittable> dude = make_shared<HittableList>(dude_mesh);
        dude = make_shared<RotateY>(dude, 90);
        dude = make_shared<Translate>(dude, Vec3(160, 150, 300));
        auto dude_bvh = make_shared<BvhNode>(dude);
        world.add(dude_bvh);
    }

    Camera cam;

    cam.aspect_ratio = 1.0;
    cam.image_width = 600;
    cam.samples_per_pixel = 10000;
    cam.max_ray_bounces = 200;
    cam.background = Color(0, 0, 0);

    cam.vfov = 40;
    cam.lookfrom = Point3(278, 278, -800);
    cam.lookat = Point3(278, 278, 0);
    cam.vup = Vec3(0, 1, 0);

    cam.defocus_angle = 0;

    return make_scene_data(std::move(world), std::move(lights), cam);
}

Scene cube_mapping() {
    HittableList world;
    HittableList lights;
    
    // triangle pyramid
    shared_ptr<Material> pyramid_material = make_shared<Lambertian>(Color(0.15, 0.6, 0.8));
    Point3 apex(460, 345, 410);
    Point3 p1(415, 200, 365);
    Point3 p2(505, 200, 365);
    Point3 p3(505, 200, 455);
    Point3 p4(415, 200, 455);
    world.add(make_shared<Triangle>(apex, p1, p2, pyramid_material));
    world.add(make_shared<Triangle>(apex, p2, p3, pyramid_material));
    world.add(make_shared<Triangle>(apex, p3, p4, pyramid_material));
    world.add(make_shared<Triangle>(apex, p4, p1, pyramid_material));

    shared_ptr<Material> light_material = make_shared<DiffuseLight>(Color(15, 15, 15));
    auto light_shape = make_shared<Quad>(Point3(343, 554, 332), Vec3(-130, 0, 0), Vec3(0, 0, -105), light_material);
    world.add(light_shape);
    lights.add(light_shape);

    Camera cam;

    cam.aspect_ratio = 1.0;
    cam.image_width = 600;
    cam.samples_per_pixel = 50;
    cam.max_ray_bounces = 50;

    cam.vfov = 90;
    cam.lookfrom = Point3(278, 278, -10000);
    cam.lookat = Point3(278, 278, 0);
    cam.vup = Vec3(0, 1, 0);

    cam.defocus_angle = 0;
    cam.config.use_cube_map = true;

    return make_scene_data(std::move(world), std::move(lights), cam);
}

Scene quadrics_cornell_box() {
    HittableList world;

    shared_ptr<Material> red = make_shared<Lambertian>(Color(0.65, 0.05, 0.05));
    shared_ptr<Material> white = make_shared<Lambertian>(Color(0.73, 0.73, 0.73));
    shared_ptr<Material> green = make_shared<Lambertian>(Color(0.12, 0.45, 0.15));
    shared_ptr<Material> light = make_shared<DiffuseLight>(Color(15, 15, 15));

    world.add(make_shared<Quad>(Point3(555,0,0), Vec3(0,555,0), Vec3(0,0,555), green));
    world.add(make_shared<Quad>(Point3(0,0,0), Vec3(0,555,0), Vec3(0,0,555), red));
    auto light_shape = make_shared<Quad>(Point3(343, 554, 332), Vec3(-130, 0, 0), Vec3(0, 0, -105), light);
    world.add(light_shape);
    HittableList lights;
    lights.add(light_shape);
    world.add(make_shared<Quad>(Point3(0,0,0), Vec3(555,0,0), Vec3(0,0,555), white));
    world.add(make_shared<Quad>(Point3(555,555,555), Vec3(-555,0,0), Vec3(0,0,-555), white));
    world.add(make_shared<Quad>(Point3(0,0,555), Vec3(555,0,0), Vec3(0,555,0), white));

    auto cone_material = make_shared<Lambertian>(Color(0.78, 0.24, 0.08));
    auto cylinder_material = make_shared<Metal>(Color(0.78, 0.82, 0.88), 0.08);
    auto hyperboloid_material = make_shared<Dielectric>(1.5);
    auto paraboloid_material = make_shared<GGXMaterial>(Color(0.12, 0.55, 0.62), 0.28, 0.25);
    auto torus_texture = make_shared<CheckerTexture>(0.22, Color(0.08, 0.18, 0.62), Color(0.86, 0.72, 0.22));
    auto torus_material = make_shared<Lambertian>(torus_texture);
    auto dome_texture = make_shared<NoiseTexture>(0.12);
    auto dome_material = make_shared<Lambertian>(dome_texture);
    auto chair_material = make_shared<GGXMaterial>(Color(0.82, 0.36, 0.12), 0.48, 0.72);
    auto kummer_material = make_shared<Metal>(Color(0.32, 0.58, 0.84), 0.24);
    auto roman_material = make_shared<Dielectric>(1.33);
    auto goursat_texture = make_shared<CheckerTexture>(0.16, Color(0.68, 0.12, 0.18), Color(0.95, 0.78, 0.62));
    auto goursat_material = make_shared<Lambertian>(goursat_texture);
    auto tangle_material = make_shared<GGXMaterial>(Color(0.44, 0.24, 0.72), 0.2, 0.58);

    world.add(make_shared<Cone>(Point3(85, 300, 90), 25, 60, cone_material));
    world.add(make_shared<Cylinder>(Point3(225, 5, 100), 24, 72, cylinder_material));
    world.add(make_shared<Hyperboloid>(Point3(380, 300, 90), 22, 90, 0.35, hyperboloid_material));
    world.add(make_shared<HyperbolicParaboloid>(Point3(500, 80, 100), 24, 80, paraboloid_material));
    world.add(make_shared<Torus>(Point3(90, 200, 270), 30, 9, torus_material));
    world.add(make_shared<BohemianDome>(Point3(245, 230, 270), 32, dome_material));
    world.add(make_shared<ChairSurface>(Point3(400, 60, 270), 1.0, 1.0, 22, chair_material));
    world.add(make_shared<KummerSurface>(Point3(510, 120, 270), 1.3, 14.0, kummer_material));
    world.add(make_shared<RomanSurface>(Point3(105, 65, 450), 20, roman_material));
    world.add(make_shared<GoursatSurface>(Point3(275, 65, 450), 18.0, -0.04, 0.0, -1.0, goursat_material));
    world.add(make_shared<TangleCube>(Point3(440, 180, 450), 16, tangle_material));

    Camera cam;

    cam.aspect_ratio = 1.0;
    cam.image_width = 600;
    cam.samples_per_pixel = 10000;
    cam.max_ray_bounces = 200;
    cam.background = Color(0,0,0);

    cam.vfov = 40;
    cam.lookfrom = Point3(278, 278, -800);
    cam.lookat = Point3(278, 278, 0);
    cam.vup = Vec3(0,1,0);

    cam.defocus_angle = 0;

    HittableList bvh_world(make_shared<BvhNode>(world));
    return make_scene_data(std::move(bvh_world), std::move(lights), cam);
}

Scene make_scene(SceneId scene_id, int frame) {
    switch (scene_id) {
        case SceneId::bouncing_spheres: return bouncing_spheres();
        case SceneId::checkered_spheres: return checkered_spheres();
        case SceneId::moon: return moon();
        case SceneId::perlin_spheres: return perlin_spheres();
        case SceneId::triangles: return triangles();
        case SceneId::hat: return hat();
        case SceneId::pyramids_and_spheres: return pyramids_and_spheres();
        case SceneId::moonlit_platform: return moonlit_platform(frame);
        case SceneId::poop_emoji: return poop_emoji();
        case SceneId::quads: return quads();
        case SceneId::simple_light: return simple_light();
        case SceneId::cornell_box: return cornell_box();
        case SceneId::cornell_smoke: return cornell_smoke();
        case SceneId::final_chapt2_scene: return final_chapt2_scene(800, 10000, 40);
        case SceneId::blender_triangle_mesh: return render_blender_triangle_mesh();
        case SceneId::midterm_scene: return my_midterm_scene();
        case SceneId::cube_mapping: return cube_mapping();
        case SceneId::quadrics_cornell_box: return quadrics_cornell_box();
    }

    throw std::invalid_argument("Unknown scene identifier.");
}

SceneId parse_scene_id(const std::string& name) {
    if (name == "bouncing_spheres") return SceneId::bouncing_spheres;
    if (name == "checkered_spheres") return SceneId::checkered_spheres;
    if (name == "moon") return SceneId::moon;
    if (name == "perlin_spheres") return SceneId::perlin_spheres;
    if (name == "triangles") return SceneId::triangles;
    if (name == "hat") return SceneId::hat;
    if (name == "pyramids_and_spheres") return SceneId::pyramids_and_spheres;
    if (name == "moonlit_platform") return SceneId::moonlit_platform;
    if (name == "poop_emoji") return SceneId::poop_emoji;
    if (name == "quads") return SceneId::quads;
    if (name == "simple_light") return SceneId::simple_light;
    if (name == "cornell_box") return SceneId::cornell_box;
    if (name == "cornell_smoke") return SceneId::cornell_smoke;
    if (name == "final_chapt2_scene") return SceneId::final_chapt2_scene;
    if (name == "blender_triangle_mesh") return SceneId::blender_triangle_mesh;
    if (name == "midterm_scene") return SceneId::midterm_scene;
    if (name == "cube_mapping") return SceneId::cube_mapping;
    if (name == "quadrics_cornell_box") return SceneId::quadrics_cornell_box;

    throw std::invalid_argument("Unknown scene name: " + name);
}

void print_usage(const char* executable) {
    std::cout << "Usage: " << executable << " [--gpu] [--scene NAME] [--frame 0-239] [--seed N]\n"
              << "Defaults: CPU backend, cornell_box, seed 1.\n"
              << "Scenes: bouncing_spheres, checkered_spheres, moon, perlin_spheres,\n"
              << "        triangles, hat, pyramids_and_spheres, moonlit_platform,\n"
              << "        poop_emoji, quads,\n"
              << "        simple_light, cornell_box,\n"
              << "        cornell_smoke, final_chapt2_scene, blender_triangle_mesh,\n"
              << "        midterm_scene, cube_mapping, quadrics_cornell_box\n"
              << "--frame selects one of 240 moonlit_platform animation frames.\n";
}

class CpuRenderer {
    public:
        void render(const Scene& scene) const {
                Camera camera;
                camera.config = scene.camera;
                camera.render(scene.world, scene.lights);
        }
};

class GpuRenderer {
    public:
        void render(const Scene& scene, unsigned int random_seed) const {
            #ifndef ENABLE_CUDA
                (void)scene;
                (void)random_seed;
                throw std::runtime_error(
                    "This executable was built without CUDA support; build westly_ray_tracer.");
            #else
                Camera camera;
                camera.config = scene.camera;
                camera.initialize();

                GPUScene gpu_scene = build_gpu_scene_from_list(scene.world);
                GPUCamera gpu_camera = build_gpu_camera(camera, random_seed);
                std::vector<float> pixels = render_gpu_scene(gpu_scene, gpu_camera);

                std::string output_file = scene.camera.output_filename;
                const size_t extension_position = output_file.rfind(".hdr");
                if (extension_position == std::string::npos) {
                    output_file += "_gpu.hdr";
                } else {
                    output_file.insert(extension_position, "_gpu");
                }

                if (!stbi_write_hdr(output_file.c_str(),
                                    gpu_camera.image_width,
                                    gpu_camera.image_height,
                                    3,
                                    pixels.data())) {
                    throw std::runtime_error(std::string("Failed to write GPU HDR image: ") + output_file);
                }

                std::cout << "Successfully wrote GPU HDR image to " << output_file << '\n';
            #endif
        }
};

int main(int argc, char** argv) {
    RenderBackend backend = RenderBackend::cpu;
    SceneId scene_id = SceneId::cornell_box;
    int frame = 2;
    unsigned int random_seed = 1;

    try {
        for (int i = 1; i < argc; i++) {
            const std::string argument = argv[i];

            if (argument == "--gpu") {
                backend = RenderBackend::gpu;
            } else if (argument == "--scene") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("--scene requires a scene name.");
                }
                scene_id = parse_scene_id(argv[++i]);
            } else if (argument == "--frame") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("--frame requires an integer from 0 to 239.");
                }

                const std::string frame_argument = argv[++i];
                size_t parsed_characters = 0;
                int parsed_frame = std::stoi(frame_argument, &parsed_characters);
                if (parsed_characters != frame_argument.size() ||
                    parsed_frame < 0 ||
                    parsed_frame >= moonlit_platform_frame_count) {
                    throw std::invalid_argument("Frame must be between 0 and 239.");
                }
                frame = parsed_frame;
            } else if (argument == "--seed") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("--seed requires an unsigned integer.");
                }

                const std::string seed_argument = argv[++i];
                size_t parsed_characters = 0;
                unsigned long parsed_seed = std::stoul(seed_argument, &parsed_characters);

                if (parsed_characters != seed_argument.size() ||
                    parsed_seed > std::numeric_limits<unsigned int>::max()) {
                    throw std::invalid_argument("Invalid random seed: " + seed_argument);
                }

                random_seed = static_cast<unsigned int>(parsed_seed);
            } else if (argument == "--help") {
                print_usage(argv[0]);
                return 0;
            } else {
                throw std::invalid_argument("Unknown option: " + argument);
            }
        }

        #ifndef ENABLE_CUDA
            if (backend == RenderBackend::gpu) {
                throw std::runtime_error("This executable was built without CUDA support; build westly_ray_tracer.");
            }
        #endif

        seed_random_generators(random_seed);
        Scene scene = make_scene(scene_id, frame);

        CpuRenderer cpu_renderer;
        GpuRenderer gpu_renderer;

        if (backend == RenderBackend::cpu) {
            cpu_renderer.render(scene);
        } else {
            gpu_renderer.render(scene, random_seed);
        }
    } catch (const std::exception& error) {
        std::cerr << "Rendering failed: " << error.what() << '\n';
        print_usage(argv[0]);
        return 1;
    }

    return 0;
}

// Keep this single-translation-unit build compatible with the project's
// non-inline header definitions.
#include "triangle_mesh.cpp"