#pragma once

#include "air/core/Log.h"
#include "air/renderer/ShaderLoader.h"

#include <algorithm>
#include <optional>
#include <string_view>
#include <vector>

namespace air::renderer
{

// The pipelines a part of a scene builds its geometry with: what they write becomes TLAS instances, vertices of a BLAS
// or indirect arguments. A scene's parts all ask for theirs, then wait for them (SceneFramePasses).
class ScenePipelines
{
public:
    // Once. `pipelines`, loaded, live as long as this.
    void Ask(rhi::Device& device, std::vector<LazyComputePipeline*> pipelines)
    {
        mPipelines = std::move(pipelines);
        std::ranges::for_each(mPipelines, [&](LazyComputePipeline* p) { p->Get(device); });
    }
    // Whether the driver took them all; the first call waits for it. (Get() stays the caller's afterwards: it takes a
    // changed shader in, which the part has to hear of.)
    bool Wait(rhi::Device& device, std::string_view what)
    {
        if (!mTaken)
        {
            mTaken = std::ranges::all_of(mPipelines, [&](LazyComputePipeline* p) { return p->Create(device); });
            if (!*mTaken)
            {
                AIR_LOG(Error, "Scene", "the driver refused a pipeline of {}: the scene stays as it was loaded", what);
            }
        }
        return *mTaken;
    }

private:
    std::vector<LazyComputePipeline*> mPipelines;
    std::optional<bool> mTaken;
};

} // namespace air::renderer
