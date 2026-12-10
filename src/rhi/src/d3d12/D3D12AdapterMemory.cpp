// What every process holds of the adapter's video memory (D3D12Backend.h's LocalSegments): the kernel's per-segment
// statistics (D3DKMTQueryStatistics, a microsecond or two a query), which cap the OS's budget
// (MemoryBudget::BesideOtherProcesses, docs/architecture.md §4.5). In a file of its own: the kernel thunks' header
// stays out of the backend's.

#include "D3D12Backend.h"

#include <winternl.h> // NTSTATUS, which d3dkmthk.h takes as given

#include <d3dkmthk.h>

#include <iterator>

namespace air::rhi::d3d12
{

LocalSegments FindLocalSegments(LUID adapter)
{
    LocalSegments segments;
    D3DKMT_QUERYSTATISTICS query = {};
    query.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
    query.AdapterLuid = adapter;
    if (!NT_SUCCESS(D3DKMTQueryStatistics(&query)))
    {
        return segments;
    }
    const ULONG count = query.QueryResult.AdapterInformation.NbSegments;
    for (ULONG id = 0; id < count && segments.count < std::size(segments.ids); ++id)
    {
        D3DKMT_QUERYSTATISTICS segment = {};
        segment.Type = D3DKMT_QUERYSTATISTICS_SEGMENT;
        segment.AdapterLuid = adapter;
        segment.QuerySegment.SegmentId = id;
        if (NT_SUCCESS(D3DKMTQueryStatistics(&segment)) && !segment.QueryResult.SegmentInformation.Aperture)
        {
            segments.ids[segments.count++] = id;
            segments.bytes += segment.QueryResult.SegmentInformation.CommitLimit;
        }
    }
    return segments;
}

u64 ResidentBytes(LUID adapter, const LocalSegments& segments)
{
    u64 resident = 0;
    for (u32 i = 0; i < segments.count; ++i)
    {
        D3DKMT_QUERYSTATISTICS segment = {};
        segment.Type = D3DKMT_QUERYSTATISTICS_SEGMENT;
        segment.AdapterLuid = adapter;
        segment.QuerySegment.SegmentId = segments.ids[i];
        if (!NT_SUCCESS(D3DKMTQueryStatistics(&segment)))
        {
            return 0;
        }
        resident += segment.QueryResult.SegmentInformation.BytesResident;
    }
    return resident;
}

} // namespace air::rhi::d3d12
