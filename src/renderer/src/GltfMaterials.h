#pragma once

// What the glTF imports of SceneFiles.h share, ImportModel's (SceneFiles.cpp) and ImportClusteredModel's
// (ClusterImport.cpp): the materials and where the nodes stand. Internal to the renderer module.

#include "air/renderer/SceneFiles.h"

#include <array>
#include <functional>
#include <string>
#include <vector>

// NOLINTBEGIN(readability-identifier-naming): the library's own names
struct cgltf_buffer_view;
struct cgltf_data;
struct cgltf_mesh;
struct cgltf_node;
// NOLINTEND(readability-identifier-naming)

namespace air::renderer::detail
{

// The materials of glTF `data` (read from `file`, its buffers' data loaded or mapped) as ImportModel makes them
// (factors, textures decoded and packed at most options.maxTextureSize, cutouts, coats, the add-on's extras;
// options.materialFor replaces them by name), and one more, "Default", for primitives without one: added to the
// scene, their indices in scene.materials.
std::optional<std::vector<u32>> AddGltfMaterials(SceneDesc& scene, const cgltf_data& data,
                                                 const std::filesystem::path& file, const ImportOptions& options,
                                                 std::string* error);

// Whether a mesh's cut out primitives are leaf cards (`airender.leafCards` in its extras, docs/architecture.md §8.31):
// their levels of detail then aggregate the cards (Mesh::leafCards, ClusterMeshPart::leafCards).
bool GltfLeafCards(const cgltf_data& data, const cgltf_mesh& mesh);

// Where a node draws its mesh: its transform to the scene (column-major 4 x 4), or one per instance of
// EXT_mesh_gpu_instancing (its translations, rotations and scales in the node's frame). False with `error` where the
// instances' data does not fit its buffers. `decode` gives the bytes of a compressed view (EXT_meshopt_compression);
// without it they are read from the view's fallback, an error where that holds no data.
using ViewDecoder = std::function<bool(const cgltf_buffer_view& view, std::vector<u8>& bytes, std::string* error)>;
bool GltfPlaces(const cgltf_node& node, std::vector<std::array<float, 16>>& places, std::string* error,
                const ViewDecoder& decode = {});

} // namespace air::renderer::detail
