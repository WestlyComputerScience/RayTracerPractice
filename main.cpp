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

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/**
* The main class used to setup ray tracer scenarios.
*/

Scene make_scene_data(HittableList world, HittableList lights, const Camera& camera) {
    return Scene{std::move(world), std::move(lights), camera.config};
}

Scene make_default_camera_scene(HittableList world) {
    Camera cam;

    cam.aspect_ratio = 16.0 / 9.0;
    cam.image_width = 400;
    cam.samples_per_pixel = 100;
    cam.max_ray_bounces = 50;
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
    auto light_shape =
        make_shared<Quad>(Point3(3, 1, -2), Vec3(2, 0, 0), Vec3(0, 2, 0), difflight);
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
    auto light_shape =
        make_shared<Quad>(Point3(343, 554, 332), Vec3(-130, 0, 0), Vec3(0, 0, -105), light);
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

    // shared_ptr<Hittable> box2 = box(Point3(0, 0, 0), Point3(165, 165, 165), white);
    // box2 = make_shared<RotateY>(box2, -18);
    // box2 = make_shared<Translate>(box2, Vec3(130, 0, 65));
    // world.add(box2);

    Camera cam;

    cam.aspect_ratio = 1.0;
    cam.image_width = 600;
    cam.samples_per_pixel = 100;
    cam.max_ray_bounces = 3;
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
    auto light_shape =
        make_shared<Quad>(Point3(343, 554, 332), Vec3(-130, 0, 0), Vec3(0, 0, -105), light);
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
    cam.samples_per_pixel = 100;
    cam.max_ray_bounces = 20;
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
    auto light_shape =
        make_shared<Quad>(Point3(123, 554, 147), Vec3(300, 0, 0), Vec3(0, 0, 265), light);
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

    shared_ptr<Material> emat =
        make_shared<Lambertian>(make_shared<ImageTexture>("images/earthmap.jpg"));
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
    cam.samples_per_pixel = samples_per_pixel;
    cam.max_ray_bounces = max_depth;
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
    cam.samples_per_pixel = 200;
    cam.max_ray_bounces = 50;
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
    auto light_shape =
        make_shared<Quad>(Point3(343, 554, 332), Vec3(-130, 0, 0), Vec3(0, 0, -105), light_material);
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
    auto light_shape =
        make_shared<Quad>(Point3(343, 554, 332), Vec3(-130, 0, 0), Vec3(0, 0, -105), light);
    world.add(light_shape);
    HittableList lights;
    lights.add(light_shape);
    world.add(make_shared<Quad>(Point3(0,0,0), Vec3(555,0,0), Vec3(0,0,555), white));
    world.add(make_shared<Quad>(Point3(555,555,555), Vec3(-555,0,0), Vec3(0,0,-555), white));
    world.add(make_shared<Quad>(Point3(0,0,555), Vec3(555,0,0), Vec3(0,555,0), white));

    shared_ptr<Material> aluminum = make_shared<Metal>(Color(0.8, 0.85, 0.88), 0.0);
    shared_ptr<Hittable> cone1 = make_shared<Cone>(Point3(0, 200, 0), 40, 100, red);
    cone1 = make_shared<Translate>(cone1, Vec3(265, 0, 295));
    world.add(cone1);

    shared_ptr<Hittable> cylinder1 = make_shared<Cylinder>(Point3(200, 100, 0), 40, 100, red);
    world.add(cylinder1);

    shared_ptr<Hittable> hyperbola1 = make_shared<Hyperboloid>(Point3(0, 100, 200), 30, 100, red);
    world.add(hyperbola1);

    shared_ptr<Hittable> hyperbolicParaboloid1 = make_shared<HyperbolicParaboloid>(Point3(400, 100, 300), 40, 40, red);
    world.add(hyperbolicParaboloid1);

    shared_ptr<Hittable> torus = make_shared<Torus>(Point3(150, 200, 200), 40, 40, red);
    world.add(torus);

    shared_ptr<Hittable> bohemianDome = make_shared<BohemianDome>(Point3(400, 300, 400), 40, red);
    world.add(bohemianDome);

    shared_ptr<Hittable> chairSurface = make_shared<ChairSurface>(Point3(100, 400, 100), 1.0, 1.0, 40, red);
    world.add(chairSurface);

    shared_ptr<Hittable> kummerSurface = make_shared<KummerSurface>(Point3(400, 400, 100), 1.3, 20.0, red);
    world.add(kummerSurface);

    shared_ptr<Hittable> romanSurface = make_shared<RomanSurface>(Point3(400, 200, 100), 60, red);
    world.add(romanSurface);

    shared_ptr<Hittable> goursatSurface = make_shared<GoursatSurface>(Point3(380, 150, 250), 70.0, -0.04, 0.0, -1.0, red);
    world.add(goursatSurface);

    shared_ptr<Hittable> tangleCube = make_shared<TangleCube>(Point3(200, 400, 400), 30, red);
    world.add(tangleCube);

    Camera cam;

    cam.aspect_ratio = 1.0;
    cam.image_width = 600;
    cam.samples_per_pixel = 100;
    cam.max_ray_bounces = 50;
    cam.background = Color(0,0,0);

    cam.vfov = 40;
    cam.lookfrom = Point3(278, 278, -800);
    cam.lookat = Point3(278, 278, 0);
    cam.vup = Vec3(0,1,0);

    cam.defocus_angle = 0;

    HittableList bvh_world(make_shared<BvhNode>(world));
    return make_scene_data(std::move(bvh_world), std::move(lights), cam);
}

Scene make_scene(SceneId scene_id) {
    switch (scene_id) {
        case SceneId::bouncing_spheres: return bouncing_spheres();
        case SceneId::checkered_spheres: return checkered_spheres();
        case SceneId::moon: return moon();
        case SceneId::perlin_spheres: return perlin_spheres();
        case SceneId::triangles: return triangles();
        case SceneId::hat: return hat();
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
    std::cout << "Usage: " << executable << " [--gpu] [--scene NAME] [--seed N]\n"
              << "Defaults: CPU backend, cornell_box, seed 1.\n"
              << "Scenes: bouncing_spheres, checkered_spheres, moon, perlin_spheres,\n"
              << "        triangles, hat, poop_emoji, quads, simple_light, cornell_box,\n"
              << "        cornell_smoke, final_chapt2_scene, blender_triangle_mesh,\n"
              << "        midterm_scene, cube_mapping, quadrics_cornell_box\n";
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

              const char* output_file = "cool_gpu.hdr";
              if (!stbi_write_hdr(output_file,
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
                throw std::runtime_error(
                    "This executable was built without CUDA support; build westly_ray_tracer.");
            }
        #endif

        seed_random_generators(random_seed);
        Scene scene = make_scene(scene_id);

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