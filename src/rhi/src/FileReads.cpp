// The GDeflate codec's stand-ins where the build has no DirectStorage (RHIFileReads.h): no codec. With it,
// d3d12/D3D12FileReads.cpp defines them.

#include "air/rhi/RHIFileReads.h"

namespace air::rhi
{

#if !AIR_WITH_DIRECTSTORAGE

bool GDeflateAvailable()
{
    return false;
}

bool GDeflateCompress(std::span<const u8>, std::vector<u8>&)
{
    return false;
}

bool GDeflateDecompress(std::span<const u8>, std::span<u8>)
{
    return false;
}

#endif

} // namespace air::rhi
