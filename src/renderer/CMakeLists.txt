add_library(air_renderer
    src/BlueNoise.cpp
    src/ClusterBlasPool.cpp
    src/ClusterGeometry.cpp
    src/ClusterImport.cpp
    src/ClusterMeshes.cpp
    src/ClusterLeafCards.cpp
    src/ClusterScene.cpp
    src/ClusterSceneStreaming.cpp
    src/Clouds.cpp
    src/Diagnostics.cpp
    src/Dynamics.cpp
    src/DynamicScene.cpp
    src/FeatureRegistry.cpp
    src/Fog.cpp
    src/FogScenes.cpp
    src/FluidScene.cpp
    src/FrameRunner.cpp
    src/GpuParticles.cpp
    src/LightTree.cpp
    src/Mlp.cpp
    src/MlpCheck.cpp
    src/NeuralTextureCheck.cpp
    src/NeuralTextures.cpp
    src/NeuralNetwork.cpp
    src/Ocean.cpp
    src/OceanCheck.cpp
    src/OceanScene.cpp
    src/OceanScenes.cpp
    src/OceanSurface.cpp
    src/OpacityMicromaps.cpp
    src/Parameters.cpp
    src/ProfileReport.cpp
    src/QuadtreeCut.cpp
    src/Transfer.cpp
    src/UploadQueue.cpp
    src/Scene.cpp
    src/SceneFiles.cpp
    src/FileScenes.cpp
    src/LilyPads.cpp
    src/SceneLibrary.cpp
    src/Sky.cpp
    src/TestScenes.cpp
    src/TemplateSurface.cpp
    src/Terrain.cpp
    src/TerrainCoast.cpp
    src/TerrainErosion.cpp
    src/TerrainGenerate.cpp
    src/TerrainLayers.cpp
    src/TerrainScene.cpp
    src/TerrainScenes.cpp
    src/TlasPartitions.cpp
    src/TextureSampling.cpp
    src/MaterialTextures.cpp
    src/PropWorld.cpp
    src/Vdb.cpp
    src/Volume.cpp
    src/VolumeBricks.cpp
    src/Water.cpp
    src/WaterScenes.cpp
    src/Wind.cpp
    src/World.cpp
    src/WorldHlod.cpp
    src/WorldStreamer.cpp
    src/Vegetation.cpp
    src/VegetationScene.cpp
    src/ShaderHotReload.cpp
    src/ShaderLoader.cpp
)
target_include_directories(air_renderer PUBLIC include)
target_link_libraries(air_renderer PUBLIC air_rdg)
if(TARGET air_ntc)
    target_link_libraries(air_renderer PRIVATE air_ntc) # headers only: libntc.dll is loaded at run time
endif()
if(TARGET air_model_files)
    target_link_libraries(air_renderer PRIVATE air_model_files)
endif()
if(TARGET air_meshoptimizer)
    target_link_libraries(air_renderer PRIVATE air_meshoptimizer) # clustered meshes, meshopt-compressed glTF
endif()
# Where `tools/air.py fetch-scenes` puts the assets of the file scenes (AIR_SCENE_ASSETS overrides it).
target_compile_definitions(air_renderer PRIVATE AIR_SCENE_ASSETS_DIR="${PROJECT_SOURCE_DIR}/.deps/scenes")
air_target_defaults(air_renderer)
# The profile report page (ProfileReport.h), compiled in so reports need no files next to the binary.
air_embed_text(TARGET air_renderer SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/report/ProfileReport.html
               NAME ProfileReportHtml)
# The renderer's own shaders (the fallback upscale, the neural networks' optimizer, the checks of the
# network kernels and of neural texture decoding, clustered meshes, the scene's dynamics, the terrain, the sea), loaded
# from <shader root>/renderer.
air_compile_shaders(TARGET air_renderer NAME renderer
                    SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/shaders/Upscale.hlsl ${CMAKE_CURRENT_SOURCE_DIR}/shaders/MlpOptimize.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/MlpCheck.hlsl ${CMAKE_CURRENT_SOURCE_DIR}/shaders/MlpCheckPortable.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/NtcCheck.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterClear.hlsl ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterUpdate.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterSeed.hlsl ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterTraverse.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterScan.hlsl ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterFill.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterHash.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterInstances.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterTlasOps.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterDrawList.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ClusterInstanceUpdate.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/DynamicsBodies.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/DynamicsLeaves.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/DynamicsShift.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/TerrainVertices.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/TerrainBake.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/TerrainDeform.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/OceanSpectrum.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/OceanFft.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/OceanFoam.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/OceanWake.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/OceanMips.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/OceanVertices.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/OceanDepth.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/OceanCheck.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/OceanCheckWater.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/FluidStep.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ParticleReset.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ParticleSimulate.hlsl
                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/ParticleComposite.hlsl
                    INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/shaders ${AIR_NTC_SHADER_INCLUDE})
