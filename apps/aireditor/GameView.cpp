#include "GameView.h"

#include "air/renderer/FrameRunner.h"
#include "air/renderer/Scene.h"

#include <imgui_internal.h>

#include <algorithm>
#include <format>
#include <string>

namespace air::editor
{

namespace
{

using gameplay::Key;

constexpr double kHintSeconds = 5.0; // of the game, in which its picture says how to play it
constexpr ImU32 kWords = IM_COL32(255, 255, 255, 255);
constexpr ImU32 kShadow = IM_COL32(0, 0, 0, 190);
constexpr ImVec4 kWrong(1.0f, 0.45f, 0.4f, 1.0f);

// Words that can be read over a bright picture and a dark one.
void DrawWords(ImDrawList& draw, ImFont* font, ImVec2 at, float size, const std::string& text)
{
    const float shade = std::max(size * 0.05f, 1.0f);
    draw.AddText(font, size, ImVec2(at.x + shade, at.y + shade), kShadow, text.c_str());
    draw.AddText(font, size, at, kWords, text.c_str());
}

// A note at the left edge of the picture, its last line above `bottom`; the height where it begins.
float DrawNote(ImDrawList& draw, float left, float bottom, float width, ImU32 ground, const std::string& text)
{
    const float gap = ImGui::GetStyle().FramePadding.x;
    const float wrap = std::max(width - 2.0f * gap, 1.0f);
    const ImVec2 size = ImGui::CalcTextSize(text.c_str(), nullptr, false, wrap);
    const float top = bottom - size.y - 2.0f * gap;
    draw.AddRectFilled(ImVec2(left, top), ImVec2(left + size.x + 2.0f * gap, bottom), ground);
    draw.AddText(nullptr, 0.0f, ImVec2(left + gap, top + gap), kWords, text.c_str(), nullptr, wrap);
    return top;
}

std::string Listed(const std::vector<std::string>& names)
{
    std::string list;
    for (const std::string& name : names)
    {
        list += (list.empty() ? "" : ", ") + name;
    }
    return list;
}

} // namespace

// --- Who has the devices ------------------------------------------------------------------------------------------

void GameView::SetDevices(const gameplay::Devices& devices, bool focused)
{
    mDevices = devices;
    mWindowFocused = focused;
}

void GameView::SetCameraFree(bool free)
{
    mCameraReturns = mCameraReturns || (mCameraFree && !free);
    mCameraFree = free;
}

void GameView::TakeDevices()
{
    static const Keys kMouseButtons = Keys(7) << size_t(Key::MouseLeft); // and right, and middle
    ImGuiIO& io = ImGui::GetIO();
    // A viewport that is not built any more has not the focus either.
    const bool played = std::exchange(mFocused, false) && mWindowFocused && CanBePlayed();
    if (played != mPlayed)
    {
        // The arrows and Alt would lead away from the viewport.
        mNavigation = played ? io.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard : mNavigation;
        io.ConfigFlags = played ? io.ConfigFlags & ~mNavigation : io.ConfigFlags | mNavigation;
        mPlayed = played;
    }
    const bool escape = mHoldsMouse && mDevices.down[size_t(Key::Escape)];
    mHoldsMouse = mHoldsMouse && played && !escape;
    mOld[size_t(Key::Escape)] = mOld[size_t(Key::Escape)] || escape;
    if (!std::exchange(mPointed, false) && !mHoldsMouse)
    {
        mOld |= mDevices.down & kMouseButtons & ~mGiven.down; // what was pressed over the picture stays the game's
    }
    mOld = played ? mOld & mDevices.down : mDevices.down;
    mGiven = played ? mDevices : gameplay::Devices{};
    mGiven.down &= ~mOld;
    if (mPlayer.UsesMouse() && !mHoldsMouse)
    {
        mGiven.down &= ~kMouseButtons;
        mGiven.mouse = {};
    }
    io.ConfigFlags =
        mHoldsMouse ? io.ConfigFlags | ImGuiConfigFlags_NoMouse : io.ConfigFlags & ~ImGuiConfigFlags_NoMouse;
    if (mHoldsMouse)
    {
        // Else ImGui sees a click into the void, and takes the focus from the viewport.
        for (const ImGuiKey button : {ImGuiKey_MouseLeft, ImGuiKey_MouseRight, ImGuiKey_MouseMiddle})
        {
            ImGui::SetKeyOwner(button, ImHashStr("the game"));
        }
    }
}

// --- The game -----------------------------------------------------------------------------------------------------

void GameView::Update(double seconds, const stage::View& view)
{
    TakeDevices();
    if (std::exchange(mCameraReturns, false))
    {
        const u32 cuts = view.camera.cuts + 1;
        view.camera = view.scene.Desc().camera;
        view.camera.position = (renderer::WorldPosition{} + view.camera.position - view.scene.RenderOrigin()).ToFloat();
        view.camera.cuts = cuts;
        view.camera.ev100 = mPlayer.GetExposure().value_or(view.camera.ev100);
    }
    mPlayer.Update(seconds, mGiven, {view.scene, view.camera, view.runner, mCameraFree});
    if (std::exchange(mTime, mPlayer.GetTime()) != mPlayer.GetTime())
    {
        mScriptMs.Push(float(mPlayer.GetStats().scriptMs));
        mPhysicsMs.Push(float(mPlayer.GetStats().physicsMs));
    }
}

void GameView::Leave(renderer::FrameRunner& runner)
{
    mPlayer.Leave(runner);
    TakeDevices();
}

// --- Over the picture ---------------------------------------------------------------------------------------------

void GameView::BuildPicture(ImVec2 min, ImVec2 size)
{
    mFocused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) && !ImGui::GetIO().WantTextInput;
    mPointed = ImGui::IsItemHovered();
    const bool wantsMouse = mPlayer.UsesMouse() && !mHoldsMouse;
    if (mFocused && mWindowFocused && CanBePlayed() && wantsMouse && ImGui::IsItemClicked())
    {
        mHoldsMouse = true;
        mOld |= mDevices.down; // the click that takes the mouse is no shot
    }
    if (mHoldsMouse)
    {
        ImGui::SetMouseCursor(ImGuiMouseCursor_None);
    }

    ImDrawList& draw = *ImGui::GetWindowDrawList();
    draw.PushClipRect(min, ImVec2(min.x + size.x, min.y + size.y), true);
    if (!mCameraFree)
    {
        for (const auto& [name, label] : mPlayer.GetLabels())
        {
            DrawWords(draw, mFont, ImVec2(min.x + label.x * size.x, min.y + label.y * size.y), label.size * size.y,
                      label.text);
        }
    }
    float bottom = min.y + size.y;
    if (CanBePlayed() && (!mFocused || wantsMouse || mPlayer.GetTime() < kHintSeconds))
    {
        bottom = DrawNote(draw, min.x, bottom, size.x, IM_COL32(0, 0, 0, 140),
                          std::format("Click: play.{} F1: the editor's windows.",
                                      mPlayer.UsesMouse() ? " Escape: have the mouse back." : ""));
    }
    if (const std::vector<script::Error>& errors = mPlayer.GetErrors(); !errors.empty())
    {
        const std::string more = errors.size() > 1 ? std::format("  (and {} more)", errors.size() - 1) : "";
        DrawNote(draw, min.x, bottom, size.x, IM_COL32(150, 20, 20, 220), errors.back().message + more);
    }
    draw.PopClipRect();
}

// --- The window ---------------------------------------------------------------------------------------------------

void GameView::BuildWindow(bool* open)
{
    if (ImGui::Begin("Game", open))
    {
        BuildButtons();
        BuildErrors();
        BuildCosts();
        BuildValues();
    }
    ImGui::End();
}

void GameView::BuildButtons()
{
    const bool running = mPlayer.IsRunning();
    const bool goes = running && !mPlayer.IsPaused();
    if (ImGui::Button(goes ? "Pause" : "Play"))
    {
        mPlayer.SetPaused(goes);
        mRestart = !running;
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(!running);
    if (ImGui::Button("Step"))
    {
        mPlayer.StepOnce();
    }
    ImGui::EndDisabled();
    ImGui::SetItemTooltip("Pauses the game and moves it on by a sixtieth of a second.");
    ImGui::SameLine();
    if (ImGui::Button("Restart"))
    {
        mRestart = true;
    }
    ImGui::SameLine();
    bool own = !mCameraFree;
    if (ImGui::Checkbox("Game's camera", &own))
    {
        SetCameraFree(!own);
    }
    ImGui::SetItemTooltip("Off: the editor's camera flies through the game, which gets no input.");
}

void GameView::BuildErrors()
{
    if (const std::optional<script::ReloadResult>& reload = mPlayer.GetReload(); reload && reload->ok)
    {
        ImGui::TextWrapped("Taken over in %.1f ms: %s", reload->milliseconds, Listed(reload->changed).c_str());
    }
    else if (reload)
    {
        ImGui::PushStyleColor(ImGuiCol_Text, kWrong);
        ImGui::TextWrapped("Not taken over: %s. The scripts from before go on.", Listed(reload->changed).c_str());
        ImGui::PopStyleColor();
    }
    if (mPlayer.GetErrors().empty())
    {
        return;
    }
    ImGui::SeparatorText("Errors");
    if (ImGui::SmallButton("Clear"))
    {
        mPlayer.ClearErrors();
    }
    for (const script::Error& error : mPlayer.GetErrors())
    {
        ImGui::PushStyleColor(ImGuiCol_Text, kWrong);
        ImGui::TextWrapped("%s", error.message.c_str());
        ImGui::PopStyleColor();
        if (!error.trace.empty())
        {
            ImGui::TextDisabled("%s", error.trace.c_str());
        }
    }
}

void GameView::BuildCosts()
{
    ImGui::SeparatorText("A step");
    PlotHistory("Scripts", mScriptMs, "ms", 36.0f);
    PlotHistory("Physics", mPhysicsMs, "ms", 36.0f);
    ImGui::Text("%.2f s of the game; this picture waited %.2f ms for it", mPlayer.GetTime(), mPlayer.GetWaitMs());
}

void GameView::BuildValues()
{
    ImGui::SeparatorText("Values");
    if (ImGui::BeginTable("values", 2, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp))
    {
        for (const auto& [name, value] : mPlayer.GetValues())
        {
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(name.c_str());
            ImGui::TableNextColumn();
            ImGui::Text("%.6g", value);
        }
        ImGui::EndTable();
    }
}

} // namespace air::editor
