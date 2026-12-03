#define TINYOBJLOADER_IMPLEMENTATION

#include "triangle_mesh.h"
#include "common_constants.h"
#include "material.h"
#include "hittable_list.h"
#include "triangle.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "external/tiny_obj_loader.h"
#pragma GCC diagnostic pop

bool load_object_mesh(
    const std::string& filename,
    HittableList& scene,
    std::shared_ptr<Material> mat
) {
    tinyobj::ObjReaderConfig reader_config;
    reader_config.mtl_search_path = "";

    tinyobj::ObjReader reader;

    if (!reader.ParseFromFile(filename, reader_config)) {
        if (!reader.Error().empty()) {
            std::cerr << "tinyobj error: "
                      << reader.Error() << std::endl;
        }

        return false;
    }

    const tinyobj::attrib_t& attrib = reader.GetAttrib();
    const std::vector<tinyobj::shape_t>& shapes =
        reader.GetShapes();

    for (const auto& shape : shapes) {
        size_t index_offset = 0;

        for (size_t f = 0;
             f < shape.mesh.num_face_vertices.size();
             f++) {

            int fv = shape.mesh.num_face_vertices[f];

            if (fv == 3) {
                tinyobj::index_t idx0 =
                    shape.mesh.indices[index_offset];

                tinyobj::index_t idx1 =
                    shape.mesh.indices[index_offset + 1];

                tinyobj::index_t idx2 =
                    shape.mesh.indices[index_offset + 2];

                Point3 p0(
                    attrib.vertices[3 * idx0.vertex_index],
                    attrib.vertices[3 * idx0.vertex_index + 1],
                    attrib.vertices[3 * idx0.vertex_index + 2]
                );

                Point3 p1(
                    attrib.vertices[3 * idx1.vertex_index],
                    attrib.vertices[3 * idx1.vertex_index + 1],
                    attrib.vertices[3 * idx1.vertex_index + 2]
                );

                Point3 p2(
                    attrib.vertices[3 * idx2.vertex_index],
                    attrib.vertices[3 * idx2.vertex_index + 1],
                    attrib.vertices[3 * idx2.vertex_index + 2]
                );

                scene.add(
                    std::make_shared<Triangle>(
                        p0, p1, p2, mat
                    )
                );
            }

            index_offset += fv;
        }
    }

    return true;
}