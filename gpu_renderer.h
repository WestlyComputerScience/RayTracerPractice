#ifndef GPU_RENDERER_H
#define GPU_RENDERER_H

#include <vector>

#include "gpu_camera.h"
#include "gpu_scene.h"

std::vector<float> render_gpu_scene(const GPUScene& scene, const GPUCamera& camera);

#endif
