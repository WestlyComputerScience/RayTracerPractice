
CXX = g++
NVCC = nvcc

CXXFLAGS = -Wall -Werror -Wno-unused-but-set-variable -fopenmp -g
NVCCFLAGS = -std=c++17 -arch=sm_120 -g

# Switches all instances of reals to floats
ifdef USE_FLOAT
    CXXFLAGS += -DUSE_FLOAT
    NVCCFLAGS += -DUSE_FLOAT
endif

# CUDA-enabled executable with CPU rendering as the default backend.
westly_ray_tracer: main.o gpu_scene.o gpu_renderer.o
	$(NVCC) $(NVCCFLAGS) -Xcompiler=-fopenmp main.o gpu_scene.o gpu_renderer.o -o westly_ray_tracer

main.o: aabb.h bvh.h camera.h camera_config.h color.h common_constants.h constant_medium.h cube_map.h gpu_bvh_builder.h gpu_camera_builder.h gpu_renderer.h gpu_scene_builder.h gpu_scene.h hittable_list.h hittable.h interval.h main.cpp material.h onb.h pdf.h perlin.h quad.h quadrics.h quartic.h ray.h rtw_stb_image.h scene.h sphere.h texture.h triangle.h triangle_mesh.cpp triangle_mesh.h vec3.h
	$(CXX) $(CXXFLAGS) -DENABLE_CUDA main.cpp -c

westly_ray_tracer_cpu: main_cpu.o
	$(CXX) $(CXXFLAGS) main_cpu.o -o westly_ray_tracer_cpu

main_cpu.o: aabb.h bvh.h camera.h camera_config.h color.h common_constants.h constant_medium.h cube_map.h gpu_bvh_builder.h gpu_camera_builder.h gpu_renderer.h gpu_scene_builder.h gpu_scene.h hittable_list.h hittable.h interval.h main.cpp material.h onb.h pdf.h perlin.h quad.h quadrics.h quartic.h ray.h rtw_stb_image.h scene.h sphere.h texture.h triangle.h triangle_mesh.cpp triangle_mesh.h vec3.h
	$(CXX) $(CXXFLAGS) main.cpp -c -o main_cpu.o

# CUDA GPU scene memory module
gpu_scene.o: gpu_scene.cu gpu_scene.cuh gpu_scene.h
	$(NVCC) $(NVCCFLAGS) -c gpu_scene.cu -o gpu_scene.o

gpu_renderer.o: gpu_renderer.cu gpu_renderer.h gpu_scene.cuh gpu_scene.h gpu_render.cuh \
	gpu_camera.cuh gpu_camera.h gpu_material.cuh gpu_pdf.cuh gpu_random.cuh \
	gpu_sampling.cuh gpu_texture.cuh gpu_traversal.cuh gpu_vec3.cuh
	$(NVCC) $(NVCCFLAGS) -c gpu_renderer.cu -o gpu_renderer.o

clean:
	rm -f *.o core westly_ray_tracer westly_ray_tracer_cpu

.PHONY: clean
