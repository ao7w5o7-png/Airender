#include "DiagnosticsPanels.h"

#include "air/core/Memory.h"
#include "air/renderer/Diagnostics.h"

#include <algorithm>
#include <format>
#include <tuple>

namespace air::editor
{

namespace
{

constexpr float kGraphHeight = 56.0f;
constexpr double kMb = 1024.0 * 1024.0;

const char* KindName(rhi::ResourceInfo::Kind kind)
{
    return renderer::ToString(kind);
}

// Draws one bar of a timeline with a label clipped to it and a tooltip.
void TimelineBar(ImDrawList* draw, ImVec2 min, ImVec2 max, const std::string& name, double ms)
{
    const ImU32 color = ColorForName(name);
    draw->AddRectFilled(min, max, color, 2.0f);
    draw->AddRect(min, max, IM_COL32(0, 0, 0, 90), 2.0f);
    const std::string label = std::format("{} {}", name, FormatMs(ms));
    const ImVec2 size = ImGui::CalcTextSize(label.c_str());
    if (size.x + 6.0f < max.x - min.x)
    {
        draw->AddText(ImVec2(min.x + 3.0f, min.y + (max.y - min.y - size.y) * 0.5f), IM_COL32(15, 15, 15, 255),
                      label.c_str());
    }
    if (ImGui::IsMouseHoveringRect(min, max))
    {
        ImGui::SetTooltip("%s", label.c_str());
    }
}

} // namespace

void DiagnosticsPanels::Update(const renderer::FrameResult& frame, double wallMs, u32 samplesThisFrame)
{
    ++mUpdateCount;
    const float samplesPerSecond = wallMs > 0.0 ? float(double(samplesThisFrame) * 1000.0 / wallMs) : 0.0f;
    mLiveWallMs.Push(float(wallMs));
    if (wallMs > 0.0)
    {
        mLiveSamplesPerSecond = samplesPerSecond;
    }
    if (frame.gpu.frameIndex != ~0ull)
    {
        mLiveGpuMs = frame.gpu.busyMs;
    }
    if (mPaused)
    {
        if (mStepFrames == 0)
        {
            return;
        }
        --mStepFrames;
    }
    mCapturedUpdate = mUpdateCount;
    mWallMs.Push(float(wallMs));
    // The frame thread's work: RenderFrame without its wait for the GPU (vsync shows up there).
    mCpuMs.Push(float(frame.cpuMilliseconds - frame.cpuWaitMilliseconds));
    if (wallMs > 0.0)
    {
        mSamplesPerSecond.Push(samplesPerSecond);
    }
    if (frame.gpu.frameIndex != ~0ull)
    {
        mLastGpu = frame.gpu;
        mGpuMs.Push(float(frame.gpu.busyMs));
        for (const rhi::GpuTimingScope& scope : frame.gpu.scopes)
        {
            ScopeStats& s = mGpuScopes[scope.name];
            s.lastMs = scope.durationMs;
            s.averageMs = s.lastSeen == 0 ? scope.durationMs : s.averageMs * 0.95 + scope.durationMs * 0.05;
            s.maxMs = (mUpdateCount % 240 == 0) ? scope.durationMs : std::max(s.maxMs, scope.durationMs);
            s.depth = scope.depth;
            s.lastSeen = mUpdateCount;
        }
    }
    mPassCpu = frame.passCpu;
    mLastCpu = Profiler::Get().GetLastFrame();
    mMemory = frame.memory;
    mProcess = frame.processMemory;
    mCpuMemory = frame.cpuMemory;
    mTransientPool = frame.transientPool;
    mGraphStats = frame.graphStats;
    mAllocationsPerFrame.Push(float(frame.cpuMemory.allocations));
    mVramUsageMb.Push(float(double(mMemory.local.usageBytes) / kMb));
    mProcessMb.Push(float(double(mProcess.residentBytes) / kMb));
}

float DiagnosticsPanels::GetFps() const
{
    const float ms = mLiveWallMs.Average();
    return ms > 0.0f ? 1000.0f / ms : 0.0f;
}

void DiagnosticsPanels::SetPaused(bool paused)
{
    mPaused = paused;
    mStepFrames = 0;
}

// Pause / step controls shared by the profiler and memory windows.
void DiagnosticsPanels::BuildPauseControls()
{
    bool paused = mPaused;
    if (ImGui::Checkbox("Pause", &paused))
    {
        SetPaused(paused);
    }
    ImGui::SetItemTooltip("Freeze the profiler and memory windows on the current frame (P or Pause key).");
    ImGui::SameLine();
    ImGui::BeginDisabled(!mPaused);
    if (ImGui::Button("Step"))
    {
        StepFrame();
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Capture the next frame and stay paused.");
    if (mPaused)
    {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), "PAUSED at frame %llu (%llu behind)",
                           static_cast<unsigned long long>(mCapturedUpdate),
                           static_cast<unsigned long long>(mUpdateCount - mCapturedUpdate));
    }
}

// --- Profiler ------------------------------------------------------------------------------------

void DiagnosticsPanels::BuildProfiler(bool* open)
{
    if (!ImGui::Begin("Profiler", open))
    {
        ImGui::End();
        return;
    }
    BuildPauseControls();
    ImGui::SameLine();
    if (ImGui::Button("Export HTML"))
    {
        mReportRequested = true;
    }
    ImGui::SetItemTooltip("Write an HTML report of the next frame and open it: GPU timeline per queue with async "
                          "overlap and cross-queue waits, the pipeline stages of every command, barriers, and "
                          "the memory map (transient aliasing, heaps with resource offsets).");
    if (!mReportStatus.empty())
    {
        ImGui::SameLine();
        ImGui::TextDisabled("%s", mReportStatus.c_str());
    }
    const float averageMs = mWallMs.Average(); // of the captured frames, not the live ones
    ImGui::Text("%.1f fps   frame %s   GPU %s   CPU work %s", averageMs > 0.0f ? 1000.0f / averageMs : 0.0f,
                FormatMs(mWallMs.Last()).c_str(), FormatMs(mLastGpu.busyMs).c_str(), FormatMs(mCpuMs.Last()).c_str());
    PlotHistory("Frame", mWallMs, "ms", kGraphHeight);
    PlotHistory("GPU", mGpuMs, "ms", kGraphHeight);
    PlotHistory("CPU work", mCpuMs, "ms", kGraphHeight);
    PlotHistory("Samples/s", mSamplesPerSecond, "spp/s", kGraphHeight);

    if (ImGui::BeginTabBar("profiler"))
    {
        if (ImGui::BeginTabItem("GPU"))
        {
            BuildGpuSection();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("CPU"))
        {
            BuildCpuSection();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::End();
}

void DiagnosticsPanels::BuildGpuSection()
{
    if (mLastGpu.frameIndex == ~0ull)
    {
        ImGui::TextDisabled("No GPU timings yet (the GPU reports a few frames late).");
        return;
    }
    ImGui::Text("GPU frame %llu: busy %s, span %s", static_cast<unsigned long long>(mLastGpu.frameIndex),
                FormatMs(mLastGpu.busyMs).c_str(), FormatMs(mLastGpu.frameMs).c_str());
    ImGui::SetItemTooltip("Busy: time some queue ran a pass. Span: first to last timestamp, as the timeline "
                          "shows it. The difference is waiting: a queue waiting for another, or a submission "
                          "that writes the swapchain waiting for its buffer at vsync.");
    DrawGpuTimeline(22.0f);
    if (ImGui::BeginTable("gpuScopes", 6,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_Resizable |
                              ImGuiTableFlags_ScrollY,
                          ImVec2(0.0f, 0.0f)))
    {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Pass", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Queue");
        ImGui::TableSetupColumn("Last");
        ImGui::TableSetupColumn("Average");
        ImGui::TableSetupColumn("Max");
        ImGui::TableSetupColumn("Share");
        ImGui::TableHeadersRow();
        for (const rhi::GpuTimingScope& scope : mLastGpu.scopes)
        {
            const ScopeStats& s = mGpuScopes[scope.name];
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::Indent(float(scope.depth) * 12.0f);
            ImGui::ColorButton("##c", ImGui::ColorConvertU32ToFloat4(ColorForName(scope.name)),
                               ImGuiColorEditFlags_NoTooltip, ImVec2(10, 10));
            ImGui::SameLine();
            ImGui::TextUnformatted(scope.name.c_str());
            ImGui::Unindent(float(scope.depth) * 12.0f);
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(rhi::ToString(scope.queue));
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(FormatMs(s.lastMs).c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(FormatMs(s.averageMs).c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(FormatMs(s.maxMs).c_str());
            ImGui::TableNextColumn();
            const double share = mLastGpu.busyMs > 0.0 ? s.lastMs / mLastGpu.busyMs : 0.0;
            UsageBar(float(share), std::format("{:.0f}%", share * 100.0).c_str(), ColorForName(scope.name));
        }
        ImGui::EndTable();
    }
}

// One lane per queue that ran work this frame, so async compute shows next to the graphics work it
// overlaps. A lane is as deep as its scopes nest.
void DiagnosticsPanels::DrawGpuTimeline(float rowHeight)
{
    constexpr float kLabel = 70.0f;
    constexpr size_t kQueues = size_t(rhi::QueueType::Count);
    u32 rows[kQueues] = {}; // 0: the queue ran nothing
    for (const auto& scope : mLastGpu.scopes)
    {
        rows[size_t(scope.queue)] = std::max(rows[size_t(scope.queue)], scope.depth + 1);
    }
    float laneTop[kQueues] = {};
    float height = 0.0f;
    for (size_t q = 0; q < kQueues; ++q)
    {
        laneTop[q] = height;
        if (rows[q] > 0)
        {
            height += float(rows[q]) * (rowHeight + 2.0f) + 4.0f;
        }
    }
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float width = std::max(ImGui::GetContentRegionAvail().x - kLabel, 50.0f);
    ImGui::InvisibleButton("gpuTimeline", ImVec2(width + kLabel, std::max(height, 1.0f)));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    for (size_t q = 0; q < kQueues; ++q)
    {
        if (rows[q] == 0)
        {
            continue;
        }
        const float y0 = origin.y + laneTop[q];
        const float y1 = y0 + float(rows[q]) * (rowHeight + 2.0f);
        draw->AddRectFilled(ImVec2(origin.x + kLabel, y0), ImVec2(origin.x + kLabel + width, y1),
                            IM_COL32(30, 30, 34, 255));
        draw->AddText(ImVec2(origin.x, y0 + 2.0f), ImGui::GetColorU32(ImGuiCol_Text), rhi::ToString(rhi::QueueType(q)));
    }
    const double scale = mLastGpu.frameMs > 0.0 ? width / mLastGpu.frameMs : 0.0;
    for (const rhi::GpuTimingScope& scope : mLastGpu.scopes)
    {
        const float x0 = origin.x + kLabel + float(scope.beginMs * scale);
        const float x1 = std::max(x0 + 1.0f, origin.x + kLabel + float((scope.beginMs + scope.durationMs) * scale));
        const float y0 = origin.y + laneTop[size_t(scope.queue)] + float(scope.depth) * (rowHeight + 2.0f);
        TimelineBar(draw, ImVec2(x0, y0), ImVec2(x1, y0 + rowHeight), scope.name, scope.durationMs);
    }
}

void DiagnosticsPanels::BuildCpuSection()
{
    if (mLastCpu.frameIndex == ~0ull)
    {
        ImGui::TextDisabled("CPU profiler has not finished a frame yet.");
        return;
    }
    ImGui::Text("CPU frame %llu: %s on %zu threads", static_cast<unsigned long long>(mLastCpu.frameIndex),
                FormatMs(mLastCpu.durationMs).c_str(), mLastCpu.threadNames.size());
    DrawCpuTimeline();
    if (ImGui::TreeNodeEx("Render graph passes (recording time)", ImGuiTreeNodeFlags_DefaultOpen))
    {
        for (const auto& pass : mPassCpu)
        {
            ImGui::BulletText("%s  %s", pass.name.c_str(), FormatMs(pass.cpuMs).c_str());
        }
        ImGui::TreePop();
    }
}

void DiagnosticsPanels::DrawCpuTimeline()
{
    constexpr float kRow = 18.0f;
    constexpr float kLabel = 90.0f;
    std::vector<u32> depthPerThread(mLastCpu.threadNames.size(), 0);
    for (const CpuEvent& e : mLastCpu.events)
    {
        depthPerThread[e.thread] = std::max(depthPerThread[e.thread], e.depth + 1);
    }
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float width = std::max(ImGui::GetContentRegionAvail().x - kLabel, 50.0f);
    float height = 0.0f;
    for (u32 depth : depthPerThread)
    {
        height += float(std::max(depth, 1u)) * kRow + 4.0f;
    }
    ImGui::InvisibleButton("cpuTimeline", ImVec2(width + kLabel, height));
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const double scale = mLastCpu.durationMs > 0.0 ? width / mLastCpu.durationMs : 0.0;
    float laneY = origin.y;
    std::vector<float> laneTop(mLastCpu.threadNames.size(), 0.0f);
    for (size_t t = 0; t < mLastCpu.threadNames.size(); ++t)
    {
        const float laneHeight = float(std::max(depthPerThread[t], 1u)) * kRow;
        laneTop[t] = laneY;
        draw->AddRectFilled(ImVec2(origin.x + kLabel, laneY), ImVec2(origin.x + kLabel + width, laneY + laneHeight),
                            t % 2 ? IM_COL32(34, 34, 38, 255) : IM_COL32(28, 28, 32, 255));
        draw->AddText(ImVec2(origin.x, laneY + 2.0f), ImGui::GetColorU32(ImGuiCol_Text),
                      mLastCpu.threadNames[t].c_str());
        laneY += laneHeight + 4.0f;
    }
    for (const CpuEvent& e : mLastCpu.events)
    {
        const float x0 = origin.x + kLabel + float(e.startMs * scale);
        const float x1 = std::max(x0 + 1.0f, origin.x + kLabel + float((e.startMs + e.durationMs) * scale));
        const float y0 = laneTop[e.thread] + float(e.depth) * kRow;
        TimelineBar(draw, ImVec2(x0, y0 + 1.0f), ImVec2(x1, y0 + kRow - 1.0f), e.name, e.durationMs);
    }
}

// --- Memory --------------------------------------------------------------------------------------

void DiagnosticsPanels::BuildMemory(rhi::Device& device, bool* open)
{
    if (!ImGui::Begin("Memory", open))
    {
        ImGui::End();
        return;
    }
    BuildPauseControls();
    const rhi::MemoryStats& m = mMemory;

    ImGui::SeparatorText("Video memory (OS budget)");
    auto budgetBar = [](const char* label, const rhi::MemoryBudget& b)
    {
        const float fraction = b.budgetBytes ? float(double(b.usageBytes) / double(b.budgetBytes)) : 0.0f;
        const std::string text = std::format("{}: {} / {}", label, renderer::FormatBytes(b.usageBytes),
                                             renderer::FormatBytes(b.budgetBytes));
        UsageBar(fraction, text.c_str(),
                 fraction > 0.9f   ? IM_COL32(220, 70, 60, 255)
                 : fraction > 0.7f ? IM_COL32(220, 170, 50, 255)
                                   : 0);
    };
    budgetBar("Local (VRAM)", m.local);
    budgetBar("Non-local (system)", m.nonLocal);
    PlotHistory("VRAM usage", mVramUsageMb, "MiB", kGraphHeight);

    ImGui::SeparatorText("Process");
    ImGui::Text("Resident %s, peak %s", renderer::FormatBytes(mProcess.residentBytes).c_str(),
                renderer::FormatBytes(mProcess.peakResidentBytes).c_str());
    PlotHistory("Process memory", mProcessMb, "MiB", kGraphHeight);
    // The engine's general allocator (air/core/Memory.h) and what one frame took from it.
    ImGui::Text("General allocator (%s): %s in %llu allocations", memory::GetBackendName(),
                renderer::FormatBytes(u64(std::max<i64>(mCpuMemory.liveBytes, 0))).c_str(),
                static_cast<unsigned long long>(mCpuMemory.liveAllocations));
    ImGui::Text("This frame: %llu allocations (%llu on the frame thread), %s",
                static_cast<unsigned long long>(mCpuMemory.allocations),
                static_cast<unsigned long long>(mCpuMemory.frameThreadAllocations),
                renderer::FormatBytes(mCpuMemory.allocatedBytes).c_str());
    PlotHistory("Allocations per frame", mAllocationsPerFrame, "", kGraphHeight);

    ImGui::SeparatorText("Render graph transients");
    ImGui::Text("Frame: %u resources in %s (%s without aliasing)", mGraphStats.transientResourceCount,
                renderer::FormatBytes(mGraphStats.transientHeapSize).c_str(),
                renderer::FormatBytes(mGraphStats.transientBytesUnaliased).c_str());
    ImGui::Text("Pool: %u heaps, %s (shared by the frames in flight), %u placed resources kept", mTransientPool.heaps,
                renderer::FormatBytes(mTransientPool.heapBytes).c_str(), mTransientPool.resources);

    ImGui::SeparatorText("Objects");
    ImGui::Text("Buffers %u   Textures %u   Accel structs %u (%s)   Pipelines %u   Bindless slots %u", m.liveBuffers,
                m.liveTextures, m.liveAccelStructs, renderer::FormatBytes(m.accelStructBytes).c_str(), m.livePipelines,
                m.bindlessDescriptors);

    ImGui::SeparatorText("Allocator (by memory location)");
    for (u32 i = 0; i < u32(rhi::MemoryLocation::Count); ++i)
    {
        const auto& s = m.perLocation[i];
        if (s.heapCount == 0 && s.allocationCount == 0)
        {
            continue;
        }
        const float fraction = s.reservedBytes ? float(double(s.usedBytes) / double(s.reservedBytes)) : 0.0f;
        std::string text = std::format("{}: {} used of {} in {} heaps, {} allocations",
                                       rhi::ToString(rhi::MemoryLocation(i)), renderer::FormatBytes(s.usedBytes),
                                       renderer::FormatBytes(s.reservedBytes), s.heapCount, s.allocationCount);
        if (s.evictedHeapCount > 0)
        {
            text += std::format(", {} evicted", renderer::FormatBytes(s.evictedBytes));
        }
        UsageBar(fraction, text.c_str());
    }
    if (ImGui::TreeNode("Pools and heaps"))
    {
        for (const auto& pool : m.pools)
        {
            const std::string title = std::format(
                "{} ({}): {} / {}, largest free {}###pool{}{}", renderer::PoolName(pool), rhi::ToString(pool.location),
                renderer::FormatBytes(pool.stats.usedBytes), renderer::FormatBytes(pool.stats.reservedBytes),
                renderer::FormatBytes(pool.stats.largestFreeBytes), pool.memoryTypeKey,
                pool.smallAllocations ? "s" : "");
            if (ImGui::TreeNode(title.c_str()))
            {
                for (size_t h = 0; h < pool.heaps.size(); ++h)
                {
                    const auto& heap = pool.heaps[h];
                    const std::string text =
                        std::format("heap {}{}{}: {} / {}, {} allocations, largest free {}", h,
                                    heap.dedicated ? " (dedicated)" : "", heap.resident ? "" : " (evicted)",
                                    renderer::FormatBytes(heap.usedBytes), renderer::FormatBytes(heap.size),
                                    heap.allocationCount, renderer::FormatBytes(heap.largestFreeBytes));
                    UsageBar(heap.size ? float(double(heap.usedBytes) / double(heap.size)) : 0.0f, text.c_str());
                }
                ImGui::TreePop();
            }
        }
        ImGui::TreePop();
    }

    ImGui::SeparatorText("Resources");
    // The list walks every live object: refresh twice a second, not every frame. The button is
    // drawn every frame (not short-circuited away) so the row below does not shift on refreshes.
    const bool refresh = ImGui::Button("Refresh");
    // Paused, the list stays on the paused frame unless refreshed by hand.
    const bool due = mResourcesFrame == ~0ull || (!mPaused && mUpdateCount - mResourcesFrame > 30) ||
                     (mPaused && mResourcesFrame < mCapturedUpdate);
    if (refresh || due)
    {
        mResources = device.GetResourceList();
        // Total order: equal sizes are common (render targets), and handle order changes between frames.
        std::sort(mResources.begin(), mResources.end(),
                  [](const rhi::ResourceInfo& a, const rhi::ResourceInfo& b)
                  {
                      if (a.sizeBytes != b.sizeBytes)
                      {
                          return a.sizeBytes > b.sizeBytes;
                      }
                      return std::tie(a.name, a.kind, a.location, a.placedInHeap) <
                             std::tie(b.name, b.kind, b.location, b.placedInHeap);
                  });
        mResourcesFrame = mUpdateCount;
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(200.0f);
    ImGui::InputTextWithHint("##filter", "filter by name", mResourceFilter, sizeof(mResourceFilter));
    u64 total = 0;
    for (const auto& r : mResources)
    {
        total += r.sizeBytes;
    }
    ImGui::SameLine();
    ImGui::Text("%zu resources, %s", mResources.size(), renderer::FormatBytes(total).c_str());
    if (ImGui::BeginTable("resources", 4,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_Resizable |
                              ImGuiTableFlags_BordersInnerV))
    {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Kind");
        ImGui::TableSetupColumn("Memory");
        ImGui::TableSetupColumn("Size");
        ImGui::TableHeadersRow();
        const std::string_view filter = mResourceFilter;
        for (const rhi::ResourceInfo& r : mResources)
        {
            if (!filter.empty() && r.name.find(filter) == std::string::npos)
            {
                continue;
            }
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(r.name.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(KindName(r.kind));
            ImGui::TableNextColumn();
            ImGui::Text("%s%s%s", rhi::ToString(r.location), r.placedInHeap ? " (transient heap)" : "",
                        r.resident ? "" : " (evicted)");
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(renderer::FormatBytes(r.sizeBytes).c_str());
        }
        ImGui::EndTable();
    }
    ImGui::End();
}

} // namespace air::editor
