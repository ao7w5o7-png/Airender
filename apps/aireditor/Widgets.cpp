#include "Widgets.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <format>
#include <numeric>

namespace air::editor
{

void History::Push(float value)
{
    mValues[mNext] = value;
    mNext = (mNext + 1) % mValues.size();
    mCount = std::min(mCount + 1, mValues.size());
}

float History::Max() const
{
    return mCount == 0 ? 0.0f : *std::max_element(mValues.begin(), mValues.end());
}

float History::Average() const
{
    if (mCount == 0)
    {
        return 0.0f;
    }
    float sum = 0.0f;
    for (size_t i = 0; i < mCount; ++i)
    {
        sum += mValues[(mNext + mValues.size() - 1 - i) % mValues.size()];
    }
    return sum / float(mCount);
}

void PlotHistory(const char* label, const History& history, const char* unit, float height)
{
    const std::string overlay = std::format("{} {:.2f} {} (avg {:.2f}, max {:.2f})", label, history.Last(), unit,
                                            history.Average(), history.Max());
    ImGui::PushID(label);
    ImGui::PlotLines("##plot", history.Data(), history.Size(), history.Offset(), overlay.c_str(), 0.0f,
                     std::max(history.Max() * 1.15f, 1e-3f), ImVec2(-1.0f, height));
    ImGui::PopID();
}

std::vector<std::string> ParseEnumDescription(std::string_view text)
{
    std::vector<std::string> names;
    size_t pos = 0;
    while (pos < text.size())
    {
        size_t end = text.find(',', pos);
        if (end == std::string_view::npos)
        {
            end = text.size();
        }
        std::string_view item = text.substr(pos, end - pos);
        while (!item.empty() && item.front() == ' ')
        {
            item.remove_prefix(1);
        }
        size_t digits = 0;
        while (digits < item.size() && std::isdigit(static_cast<unsigned char>(item[digits])))
        {
            ++digits;
        }
        if (digits == 0 || digits >= item.size() || item[digits] != ' ' ||
            std::stoul(std::string(item.substr(0, digits))) != names.size())
        {
            return {};
        }
        names.emplace_back(item.substr(digits + 1));
        pos = end + 1;
    }
    return names.size() >= 2 ? names : std::vector<std::string>{};
}

namespace
{

bool ContainsNoCase(std::string_view text, std::string_view part)
{
    return std::search(text.begin(), text.end(), part.begin(), part.end(),
                       [](char a, char b) {
                           return std::tolower(static_cast<unsigned char>(a)) ==
                                  std::tolower(static_cast<unsigned char>(b));
                       }) != text.end();
}

bool EditParameter(const renderer::ParameterSet::Entry& entry);

} // namespace

std::string_view RenderCategory(std::string_view feature, std::string_view group, std::string_view name)
{
    if (feature == "pathtracer")
    {
        if (group.empty() || group == "Sampling")
            return "Path Tracing";
        if (group == "Raster")
        {
            if (name.starts_with("grass"))
                return "Grass";
            if (name.starts_with("shadow") || name.starts_with("virtualShadow") || name == "rasterShadows")
                return "Shadows";
        }
        if (group == "Materials" && (name.starts_with("water") || name == "seaLobe" || name == "ripples"))
            return "Water";
        if (group == "Hybrid")
            return "Hybrid Direct Lighting";
        if (group == "Hybrid indirect light")
            return "Hybrid Indirect Lighting";
        if (group == "Denoiser inputs")
            return "Denoiser Inputs";
        if (group == "Neural radiance cache")
            return "Neural Radiance Cache";
        return group;
    }
    if (feature == "dlss")
        return "DLSS";
    if (feature == "nrd")
        return "NRD";
    if (feature == "tonemap")
        return "Tone Mapping";
    if (feature == "exposure")
        return "Exposure";
    if (feature == "probe_gi")
        return "Probe GI";
    return feature;
}

bool EditParameters(std::string_view feature, renderer::ParameterSet& parameters, std::string_view filter,
                    const std::function<bool(std::string_view)>& hidden)
{
    using Entry = renderer::ParameterSet::Entry;
    struct Section
    {
        std::string_view title;
        std::vector<const Entry*> entries;
    };
    std::vector<Section> sections;
    for (const Entry& entry : parameters.Entries())
    {
        if (hidden(entry.name))
            continue;
        const auto title = RenderCategory(feature, entry.group, entry.name);
        if (!filter.empty() && !ContainsNoCase(title, filter) && !ContainsNoCase(entry.name, filter) &&
            !ContainsNoCase(entry.group, filter))
            continue;
        auto section = std::ranges::find(sections, title, &Section::title);
        if (section == sections.end())
        {
            sections.push_back({title, {&entry}});
        }
        else
        {
            section->entries.push_back(&entry);
        }
    }
    // Keep related controls together regardless of their registration order.
    constexpr std::string_view order[] = {"Path Tracing",
                                          "Raster",
                                          "Shadows",
                                          "Grass",
                                          "Hybrid Direct Lighting",
                                          "Hybrid Indirect Lighting",
                                          "ReSTIR",
                                          "Neural Radiance Cache",
                                          "Clouds",
                                          "Fog",
                                          "Volumes",
                                          "Materials",
                                          "Water",
                                          "Denoiser Inputs"};
    std::stable_sort(sections.begin(), sections.end(), [&](const Section& a, const Section& b)
                     { return std::ranges::find(order, a.title) < std::ranges::find(order, b.title); });
    bool changed = false;
    for (const auto& section : sections)
    {
        const auto label = std::string(section.title);
        if (!filter.empty())
            ImGui::SeparatorText(label.c_str());
        else if (!ImGui::CollapsingHeader(label.c_str()))
            continue;
        std::string_view subgroup;
        for (const Entry* entry : section.entries)
        {
            if (feature != "pathtracer" && entry->group != subgroup)
            {
                subgroup = entry->group;
                ImGui::TextDisabled("%s", entry->group.c_str());
            }
            changed |= EditParameter(*entry);
        }
    }
    if (changed)
    {
        parameters.Touch();
    }
    return !sections.empty();
}

namespace
{

bool EditParameter(const renderer::ParameterSet::Entry& entry)
{
    ImGui::PushID(entry.name.c_str());
    bool edited = false;
    if (auto* b = std::get_if<bool*>(&entry.value))
    {
        edited = ImGui::Checkbox(entry.name.c_str(), *b);
    }
    else if (auto* u = std::get_if<u32*>(&entry.value))
    {
        const std::vector<std::string> names = ParseEnumDescription(entry.description);
        if (!names.empty())
        {
            const u32 current = std::min<u32>(**u, u32(names.size() - 1));
            if (ImGui::BeginCombo(entry.name.c_str(), names[current].c_str()))
            {
                for (u32 i = 0; i < names.size(); ++i)
                {
                    if (ImGui::Selectable(names[i].c_str(), i == current))
                    {
                        **u = i;
                        edited = true;
                    }
                }
                ImGui::EndCombo();
            }
        }
        else
        {
            int value = int(std::min<u32>(**u, 0x7FFFFFFF));
            const int lo = int(entry.min);
            const int hi = int(std::min(entry.max, double(0x7FFFFFFF)));
            if (hi - lo <= 64)
            {
                edited = ImGui::SliderInt(entry.name.c_str(), &value, lo, hi);
            }
            else
            {
                edited = ImGui::DragInt(entry.name.c_str(), &value, 1.0f, lo, hi, "%d",
                                        ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
            }
            if (edited)
            {
                **u = u32(std::clamp(value, lo, hi));
            }
        }
    }
    else if (auto* f = std::get_if<float*>(&entry.value))
    {
        const float lo = float(entry.min);
        const float hi = float(entry.max);
        const bool wide = hi - lo > 100.0f;
        edited =
            ImGui::DragFloat(entry.name.c_str(), *f, wide ? 0.05f : (hi - lo) / 500.0f, lo, hi, "%.3f",
                             (wide && lo > 0.0f ? ImGuiSliderFlags_Logarithmic : 0) | ImGuiSliderFlags_AlwaysClamp);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort) && !entry.description.empty())
    {
        ImGui::SetTooltip("%s", entry.description.c_str());
    }
    ImGui::PopID();
    return edited;
}

} // namespace

ImU32 ColorForName(std::string_view name)
{
    u32 hash = 2166136261u;
    for (char c : name)
    {
        hash = (hash ^ u8(c)) * 16777619u;
    }
    const float hue = float(hash % 360) / 360.0f;
    float r = 0, g = 0, b = 0;
    ImGui::ColorConvertHSVtoRGB(hue, 0.55f, 0.85f, r, g, b);
    return ImGui::GetColorU32(ImVec4(r, g, b, 1.0f));
}

void UsageBar(float fraction, const char* overlay, ImU32 color)
{
    if (color != 0)
    {
        ImGui::PushStyleColor(ImGuiCol_PlotHistogram, color);
    }
    ImGui::ProgressBar(std::clamp(fraction, 0.0f, 1.0f), ImVec2(-1.0f, 0.0f), overlay);
    if (color != 0)
    {
        ImGui::PopStyleColor();
    }
}

std::string FormatMs(double ms)
{
    return ms >= 1.0 ? std::format("{:.2f} ms", ms) : std::format("{:.1f} us", ms * 1000.0);
}

} // namespace air::editor
