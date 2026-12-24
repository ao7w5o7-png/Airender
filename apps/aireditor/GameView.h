#pragma once

// A game made of scripts in the editor (aireditor --scripts): the player that runs it in the viewport's scene, which of
// a person's devices reach it, its words over the viewport's picture, and the window that pauses it, moves it on step
// by step and tells how it is.
//
// The devices are the game's while the viewport has the focus and shows the game's camera. A game that follows the
// mouse's movement keeps the mouse to itself from a click into the viewport until Escape. Another one leaves the
// pointer alone, and hears of the buttons that are pressed over its picture.

#include "Widgets.h"

#include "air/gameplay/Controls.h"
#include "air/stage/Player.h"

#include <imgui.h>

#include <utility>

namespace air::editor
{

class GameView
{
public:
    // `font`: of the game's words; null: the current one.
    explicit GameView(const stage::PlayerDesc& desc, ImFont* font = nullptr) : mPlayer(desc), mFont(font) {}

    stage::Player& GetPlayer() { return mPlayer; }

    // What the devices say, from the layer that has the window, before every Update. `focused`: it has the keyboard.
    void SetDevices(const gameplay::Devices& devices, bool focused);
    // As of the last Update: the devices reach the game, and it has the mouse to itself: the window hides the pointer
    // and keeps it in its place.
    bool IsPlayed() const { return mPlayed; }
    bool HoldsMouse() const { return mHoldsMouse; }
    void GiveMouseBack() { mHoldsMouse = false; } // as Escape does

    // The editor's own camera flies through the game, which goes on without the devices.
    bool IsCameraFree() const { return mCameraFree; }
    void SetCameraFree(bool free);
    // With the next Update the camera is the level's again, exposed for the game's sky, until somebody moves it.
    void ResetCamera() { mCameraReturns = true; }

    // Once a picture, before the editor's windows are built. A free camera is left alone.
    void Update(double seconds, const stage::View& view);
    // The viewport shows something else from now on (stage::Player::Leave).
    void Leave(renderer::FrameRunner& runner);

    // Over the picture, the item that the current window has just got: the game's words, what is wrong with it and how
    // to play it. Takes the click that gives the game the mouse.
    void BuildPicture(ImVec2 min, ImVec2 size);
    void BuildWindow(bool* open);
    // The window has asked for a new start since the last call.
    bool TakeRestart() { return std::exchange(mRestart, false); }

private:
    using Keys = decltype(gameplay::Devices::down);

    bool CanBePlayed() const { return !mCameraFree && mPlayer.IsRunning() && !mPlayer.IsPaused(); }
    void TakeDevices();
    void BuildButtons();
    void BuildCosts();
    void BuildErrors();
    void BuildValues();

    stage::Player mPlayer;
    ImFont* mFont;
    bool mRestart = false;
    bool mCameraFree = false;
    bool mCameraReturns = false; // to the level's place

    gameplay::Devices mDevices, mGiven; // what they say, and what the game hears of it
    Keys mOld;                          // pressed for something else: the game's once they were let go
    bool mWindowFocused = false;
    bool mFocused = false; // the viewport, when it was built last
    bool mPointed = false; // the pointer was over the picture then
    bool mPlayed = false;
    bool mHoldsMouse = false;
    int mNavigation = 0; // ImGui's flag of it, which rests while the game has the keys

    double mTime = 0.0; // of the game, as the costs were noted last
    History mScriptMs, mPhysicsMs;
};

} // namespace air::editor
