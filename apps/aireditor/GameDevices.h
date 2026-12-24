#pragma once

// A person's devices as a game asks for them (gameplay::Devices), read from the editor's window: keys by their place on
// the keyboard, whatever its language; the mouse's own movement, which knows no edge of the screen; the first gamepad.

#include "air/gameplay/Controls.h"

#include <windows.h>

#include <chrono>

namespace air::editor
{

class GameDevices
{
public:
    explicit GameDevices(HWND window);
    ~GameDevices() { Lend(false, false); }
    GameDevices(const GameDevices&) = delete;
    GameDevices& operator=(const GameDevices&) = delete;

    // Every message of the window; it goes on to whoever else wants it.
    void HandleMessage(UINT message, WPARAM wParam, LPARAM lParam);
    bool IsFocused() const { return mFocused; } // the window has the keyboard
    // Once a picture: what is held, or was tapped since the last one, and how far the mouse has moved.
    gameplay::Devices Read();

    // A game has the keys: they write no words, so the input method stays out of it. It has the mouse: the pointer
    // stays where it is, and cannot click into another window.
    void Lend(bool keys, bool mouse);

private:
    using Keys = decltype(gameplay::Devices::down);

    void Press(gameplay::Key key, bool down);
    void MoveMouse(const RAWMOUSE& mouse);
    void ReadGamepad(gameplay::Devices& devices);

    HWND mWindow;
    bool mFocused;
    Keys mDown, mTapped;
    gameplay::Axes mMoved;
    LONG mAbsoluteX = 0, mAbsoluteY = 0; // of a mouse that tells its place, as a remote desktop's does
    bool mPlaced = false;                // these are of its last message

    int mPad = -1; // the gamepad's number; -1: none was found
    std::chrono::steady_clock::time_point mNextLook;

    bool mKeysLent = false, mMouseLent = false;
    POINT mPointer{}; // where it was as the game took the mouse
};

} // namespace air::editor
