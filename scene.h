#ifndef SCENE_H
#define SCENE_H

#include "camera_config.h"
#include "hittable_list.h"

enum class SceneId {
    bouncing_spheres,
    checkered_spheres,
    moon,
    perlin_spheres,
    triangles,
    hat,
    pyramids_and_spheres,
    moonlit_platform,
    poop_emoji,
    quads,
    simple_light,
    cornell_box,
    cornell_smoke,
    final_chapt2_scene,
    blender_triangle_mesh,
    midterm_scene,
    cube_mapping,
    quadrics_cornell_box
};

enum class RenderBackend {
    cpu,
    gpu
};

struct Scene {
    HittableList world;
    HittableList lights;
    CameraConfig camera;
};

#endif
