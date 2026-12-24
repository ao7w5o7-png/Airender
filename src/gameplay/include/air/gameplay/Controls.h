#pragma once

// From a player's devices to what a game understands. The game names its actions and says which keys and sticks make
// them (`controls` in main.luau); its rules ask for the action and never for a key:
//
//   controls = {
//       move = { left = { "A" }, right = { "D" }, down = { "S" }, up = { "W" }, stick = "left" },
//       jump = { keys = { "Space", "PadA" } },
//   }
//   ... air.input.vector("move"), air.input.wasPressed("jump")
//
// So a test or a play gives actions, and the same rules run without a keyboard.

#include "air/core/Types.h"

#include <bitset>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace air::gameplay
{

// Keys as they are labelled on a US keyboard, by their place; then the mouse's buttons and a gamepad's.
enum class Key : u8
{
    // clang-format off
    A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
    Digit0, Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8, Digit9,
    F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12,
    Space, Enter, Escape, Tab, Backspace, Shift, Control, Alt, Left, Right, Up, Down,
    MouseLeft, MouseRight, MouseMiddle,
    PadA, PadB, PadX, PadY, PadLeftShoulder, PadRightShoulder, PadLeftTrigger, PadRightTrigger, PadStart, PadBack,
    PadLeft, PadRight, PadUp, PadDown, PadLeftStick, PadRightStick,
    Count
    // clang-format on
};

enum class Stick : u8
{
    None,
    Left,
    Right
};

struct Axes
{
    float x = 0.0f; // to the right
    float y = 0.0f; // up, or forward

    bool operator==(const Axes&) const = default;
};

// What the devices say at one moment; the program that owns the window fills it in.
struct Devices
{
    std::bitset<size_t(Key::Count)> down;
    Axes leftStick, rightStick; // -1 .. 1
    Axes mouse;                 // moved since the last picture, in counts of the mouse
};

// What makes an action: keys and a stick, which add up to at most 1, or the mouse. The one says how far something is
// held, the other how far it has moved since it was last asked, so they do not mix.
struct Control
{
    std::vector<Key> keys; // any of them: x is 1
    std::vector<Key> left, right, down, up;
    Stick stick = Stick::None;
    float mouse = 0.0f; // the mouse's movement times this; then the others stay empty

    bool IsMouse() const { return mouse != 0.0f; }
    bool operator==(const Control&) const = default;
};
using Controls = std::map<std::string, Control>;

// The value of every action, in the order of the controls' names. A button is x = 0 or 1.
using Actions = std::vector<Axes>;

void Evaluate(const Controls& controls, const Devices& devices, Actions& actions);

// The actions as scripts see them (air.input): at a step, what is held now and what began or ended with it; at a
// picture, what the devices say now.
class Input
{
public:
    void Reset(const Controls& controls); // keeps the values of actions that stay
    // The place of an action in Actions; -1 when there is none of this name.
    int Find(std::string_view action) const;
    const std::vector<std::string>& GetNames() const { return mNames; }

    // A picture's actions. A tap between two steps is held for the next, and a mouse's movement is kept for it.
    void Add(const Actions& actions);
    // Moves on to the next step, with what was added since the last one.
    void Step();
    // The same with these actions alone, as tests and plays give them.
    void Step(const Actions& actions);
    // Between these two calls scripts see the picture's values.
    void BeginPicture() { mPicture = true; }
    void EndPicture() { mPicture = false; }

    Axes Value(int action) const { return mPicture ? mAdded[action] : mNow[action]; }
    bool IsHeld(int action) const { return Held(Value(action)); }
    bool WasPressed(int action) const { return Held(mNow[action]) && !Held(mBefore[action]); }
    bool WasReleased(int action) const { return !Held(mNow[action]) && Held(mBefore[action]); }

private:
    static bool Held(Axes value) { return value.x * value.x + value.y * value.y > 0.25f; }

    std::vector<std::string> mNames; // sorted
    std::vector<bool> mMoves;        // made by the mouse: its movement adds up
    Actions mBefore, mNow;           // of the last two steps
    Actions mAdded;                  // the last picture's
    Actions mWaiting;                // for the next step
    std::vector<bool> mTapped;       // held at some moment since the last step
    bool mPicture = false;
};

} // namespace air::gameplay
