#ifndef TRIANGLE_MESH_H
#define TRIANGLE_MESH_H

#include <memory>
#include <string>

class HittableList;
class Material;

bool load_object_mesh(
    const std::string& filename,
    HittableList& scene,
    std::shared_ptr<Material> mat
);

#endif
