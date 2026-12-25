#include "air/core/Assert.h"
#include "air/renderer/RenderFeature.h"

#include <algorithm>

namespace air::renderer
{

std::string_view CurrentFeatureName(std::string_view name)
{
    return name == "pathtracer" ? "raytracing" : name;
}

std::string CurrentSettingName(std::string_view qualifiedName)
{
    const size_t dot = std::min(qualifiedName.find('.'), qualifiedName.size());
    std::string name{CurrentFeatureName(qualifiedName.substr(0, dot))};
    return name.append(qualifiedName.substr(dot));
}

void FeatureRegistry::Register(FeatureInfo info)
{
    AIR_CHECK(!info.name.empty() && info.create, "feature registration needs a name and a factory");
    AIR_CHECK(!Find(info.name), "feature '{}' registered twice", info.name);
    mFeatures.push_back(std::move(info));
}

const FeatureInfo* FeatureRegistry::Find(std::string_view name) const
{
    const std::string_view current = CurrentFeatureName(name);
    for (const FeatureInfo& info : mFeatures)
    {
        if (info.name == current)
        {
            return &info;
        }
    }
    return nullptr;
}

std::unique_ptr<RenderFeature> FeatureRegistry::Create(std::string_view name) const
{
    const FeatureInfo* info = Find(name);
    return info ? info->create() : nullptr;
}

} // namespace air::renderer
