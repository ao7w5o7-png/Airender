add_library(air_renderer
    src/Animation.cpp
    src/FigureScene.cpp
    src/BlueNoise.cpp
    src/ClusterBlasPool.cpp
    src/ClusterGeometry.cpp
    src/ClusterImport.cpp
    src/ClusterMeshes.cpp
    src/ClusterLeafCards.cpp
    src/ClusterScene.cpp
    src/ClusterSceneStreaming.cpp
    src/CloudMarcher.cpp
    src/Clouds.cpp
    src/Diagnostics.cpp
    src/Dynamics.cpp
    src/DynamicScene.cpp
    src/FeatureRegistry.cpp
    src/Fog.cpp
    src/FroxelFog.cpp
    src/ForestLayout.cpp
    src/ForestNear.cpp
    src/ForestPack.cpp
    src/ForestPlacement.cpp
    src/ForestScatter.cpp
    src/ForestScene.cpp
    src/FlowMap.cpp
    src/FrameRunner.cpp
    src/Grass.cpp
    src/GrassPlants.cpp
    src/LightTree.cpp
    src/Ocean.cpp
    src/OceanCheck.cpp
    src/OceanScene.cpp
    src/OceanSurface.cpp
    src/OpacityMicromaps.cpp
    src/Parameters.cpp
    src/Bodies.cpp
    src/BodyScene.cpp
    src/Particles.cpp
    src/ParticleFiles.cpp
    src/ParticleGasScene.cpp
    src/ParticleScene.cpp
    src/ParticleSchedule.cpp
    src/PlantCards.cpp
    src/PlantLod.cpp
    src/PlantModel.cpp
    src/PrimaryRaster.cpp
    src/ProfileReport.cpp
    src/RasterMeshlets.cpp
    src/QuadtreeCut.cpp
    src/Transfer.cpp
    src/UploadQueue.cpp
    src/River.cpp
    src/Scene.cpp
    src/SceneFiles.cpp
    src/SceneDesc.cpp
    src/Sky.cpp
    src/TemplateSurface.cpp
    src/Terrain.cpp
    src/TerrainCoast.cpp
    src/TerrainErosion.cpp
    src/TerrainGenerate.cpp
    src/TerrainLayers.cpp
    src/TerrainScene.cpp
    src/TlasPartitions.cpp
    src/TextureSampling.cpp
    src/MaterialTextures.cpp
    src/Vdb.cpp
    src/Volume.cpp
    src/VolumeMarcher.cpp
    src/VolumeShadowLayout.cpp
    src/VolumeBricks.cpp
    src/VirtualShadowMaps.cpp
    src/VirtualShadowModel.cpp
    src/Water.cpp
    src/Wind.cpp
    src/World.cpp
    src/WorldHlod.cpp
    src/WorldStreamer.cpp
    src/Vegetation.cpp
    src/ShaderHotReload.cpp
    src/ShaderLoader.cpp
)
target_include_directories(air_renderer PUBLIC include)
target_link_libraries(air_renderer PUBLIC air_rdg)
if(TARGET air_model_files)
    target_link_libraries(air_renderer PRIVATE air_model_files)
endif()
if(TARGET air_meshoptimizer)
    target_link_libraries(air_renderer PRIVATE air_meshoptimizer) # clustered meshes, meshopt-compressed glTF
endif()
# Where `tools/air.py fetch-scenes` puts the assets of the file scenes (AIR_SCENE_ASSETS overrides it).
target_compile_definitions(air_renderer PRIVATE AIR_SCENE_ASSETS_DIR="${PROJECT_SOURCE_DIR}/.deps/scenes")
air_target_defaults(air_renderer)
air_optimize_debug(air_renderer src/ClusterGeometry.cpp src/ClusterLeafCards.cpp src/Clouds.cpp src/ForestScatter.cpp
                   src/LightTree.cpp src/MaterialTextures.cpp src/Ocean.cpp src/OceanSurface.cpp src/Sky.cpp
                   src/Terrain.cpp src/TerrainErosion.cpp src/TerrainGenerate.cpp src/TerrainLayers.cpp
                   src/TextureSampling.cpp src/Transfer.cpp)
# The profile report page (ProfileReport.h), compiled in so reports need no files next to the binary.
air_embed_text(TARGET air_renderer SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/report/ProfileReport.html
               NAME ProfileReportHtml)
# Discover the renderer's own entry points with the same rules as feature shaders.
air_compile_shaders(TARGET air_renderer NAME renderer
                    DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
