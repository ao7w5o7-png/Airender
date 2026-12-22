#pragma once

// The desktop window and an offscreen check of the interface draw exactly the same ImGui pass.

#include "air/renderer/FrameRunner.h"

#include <unordered_map>

namespace air::editor
{
class Dx12Ui
{
public:
    explicit Dx12Ui(rhi::Device& device, rhi::Format format);
    ~Dx12Ui();
    Dx12Ui(const Dx12Ui&) = delete;
    Dx12Ui& operator=(const Dx12Ui&) = delete;

    void NewFrame();
    void Draw(renderer::FrameContext& context, rhi::TextureHandle surface, rhi::Access before, rhi::Access after);

private:
    rhi::Device& mDevice;
    std::unordered_map<u64, rhi::BindlessIndex> mSlots;
};

} // namespace air::editor
