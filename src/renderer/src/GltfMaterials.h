#pragma once

// glTF materials shared by the imports of SceneFiles.h: ImportModel's (SceneFiles.cpp) and ImportClusteredModel's
// (ClusterImport.cpp). Internal to the renderer module.

#include "air/renderer/SceneFiles.h"

// NOLINTBEGIN(readability-identifier-naming): the library's own names
struct cgltf_data;
struct cgltf_mesh;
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

} // namespace air::renderer::detail
