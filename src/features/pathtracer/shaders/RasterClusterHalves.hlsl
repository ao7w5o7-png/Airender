// air-shader-target: ms_6_6
// The camera's clusters that split in halves (kClusterHalves), two thread groups each, a half of its triangles in
// each, with half the outputs of RasterClusters.hlsl's (RasterClusters.hlsli).

#define AIR_RASTER_HALVES 1
#include "RasterClusters.hlsli"
