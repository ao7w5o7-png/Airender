#include "Dx12Ui.h"

#include <imgui.h>
#include <imgui_impl_dx12.h>

#include <d3d12.h>

namespace air::editor
{

Dx12Ui::Dx12Ui(rhi::Device& device, rhi::Format format) : mDevice(device)
{
    ImGui_ImplDX12_InitInfo init;
    init.Device = static_cast<ID3D12Device*>(device.GetNativeObject(rhi::NativeObject::Device));
    init.CommandQueue = static_cast<ID3D12CommandQueue*>(device.GetNativeObject(rhi::NativeObject::GraphicsQueue));
    init.NumFramesInFlight = int(device.GetFramesInFlight());
    init.RTVFormat = format == rhi::Format::BGRA8_UNORM ? DXGI_FORMAT_B8G8R8A8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
    init.DSVFormat = DXGI_FORMAT_UNKNOWN;
    init.SrvDescriptorHeap =
        static_cast<ID3D12DescriptorHeap*>(device.GetNativeObject(rhi::NativeObject::ResourceDescriptorHeap));
    init.UserData = this;
    init.SrvDescriptorAllocFn =
        [](ImGui_ImplDX12_InitInfo* info, D3D12_CPU_DESCRIPTOR_HANDLE* cpu, D3D12_GPU_DESCRIPTOR_HANDLE* gpu)
    {
        auto& ui = *static_cast<Dx12Ui*>(info->UserData);
        const rhi::BindlessIndex slot = ui.mDevice.AllocateBindlessSlot();
        const rhi::DescriptorHandles handles = ui.mDevice.GetBindlessDescriptor(slot);
        cpu->ptr = SIZE_T(handles.cpu);
        gpu->ptr = handles.gpu;
        ui.mSlots[handles.gpu] = slot;
    };
    init.SrvDescriptorFreeFn =
        [](ImGui_ImplDX12_InitInfo* info, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE gpu)
    {
        auto& ui = *static_cast<Dx12Ui*>(info->UserData);
        if (const auto it = ui.mSlots.find(gpu.ptr); it != ui.mSlots.end())
        {
            ui.mDevice.FreeBindlessSlot(it->second);
            ui.mSlots.erase(it);
        }
    };
    ImGui_ImplDX12_Init(&init);
}

Dx12Ui::~Dx12Ui()
{
    ImGui_ImplDX12_Shutdown();
}

void Dx12Ui::NewFrame()
{
    ImGui_ImplDX12_NewFrame();
}

void Dx12Ui::Draw(renderer::FrameContext& context, rhi::TextureHandle surface, rhi::Access before, rhi::Access after)
{
    const rdg::TextureRef target = context.graph.ImportTexture(surface, before, after);
    const rdg::TextureRef image = context.output;
    context.graph.AddPass(
        "Editor.UI", rdg::PassFlags::Raster | rdg::PassFlags::NeverCull,
        [&](rdg::PassBuilder& b)
        {
            b.Read(image, rhi::Access::SRVGraphics);
            b.Write(target, rhi::Access::RenderTarget);
        },
        [=](rdg::PassContext& ctx)
        {
            const float clear[4] = {0.08f, 0.08f, 0.09f, 1.0f};
            ctx.cmd.BeginRenderPass(ctx.Get(target), clear);
            auto* list = static_cast<ID3D12GraphicsCommandList*>(ctx.cmd.GetNativeHandle());
            ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), list);
            ctx.cmd.EndRenderPass();
        });
}

} // namespace air::editor
