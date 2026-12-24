#include "GameDevices.h"

#include <imm.h>
#include <xinput.h>

#include <algorithm>
#include <array>
#include <string_view>
#include <utility>

namespace air::editor
{

namespace
{

using gameplay::Key;

// Looking for a gamepad where there is none takes Windows milliseconds.
constexpr std::chrono::seconds kLookInterval{2};

// The keys by the codes that a PC's keyboard sends, which name a place on it (scan code set 1; 0x100: with the prefix
// 0xE0). Key::Count: none that a game knows.
constexpr std::array<Key, 0x200> MakeKeys()
{
    std::array<Key, 0x200> keys{};
    keys.fill(Key::Count);
    const auto row = [&](size_t code, std::string_view letters)
    {
        for (const char letter : letters)
        {
            keys[code++] = letter <= '9' ? Key(int(Key::Digit0) + letter - '0') : Key(int(Key::A) + letter - 'A');
        }
    };
    row(0x02, "1234567890");
    row(0x10, "QWERTYUIOP");
    row(0x1E, "ASDFGHJKL");
    row(0x2C, "ZXCVBNM");
    for (size_t i = 0; i < 10; ++i)
    {
        keys[0x3B + i] = Key(size_t(Key::F1) + i);
    }
    keys[0x57] = Key::F11;
    keys[0x58] = Key::F12;
    keys[0x01] = Key::Escape;
    keys[0x0E] = Key::Backspace;
    keys[0x0F] = Key::Tab;
    keys[0x39] = Key::Space;
    keys[0x1C] = keys[0x11C] = Key::Enter; // and the number pad's
    keys[0x2A] = keys[0x36] = Key::Shift;
    keys[0x1D] = keys[0x11D] = Key::Control;
    keys[0x38] = keys[0x138] = Key::Alt;
    keys[0x14B] = Key::Left;
    keys[0x14D] = Key::Right;
    keys[0x148] = Key::Up;
    keys[0x150] = Key::Down;
    return keys;
}
constexpr std::array<Key, 0x200> kKeys = MakeKeys();

constexpr std::pair<WORD, Key> kPadButtons[] = {
    {XINPUT_GAMEPAD_A, Key::PadA},
    {XINPUT_GAMEPAD_B, Key::PadB},
    {XINPUT_GAMEPAD_X, Key::PadX},
    {XINPUT_GAMEPAD_Y, Key::PadY},
    {XINPUT_GAMEPAD_LEFT_SHOULDER, Key::PadLeftShoulder},
    {XINPUT_GAMEPAD_RIGHT_SHOULDER, Key::PadRightShoulder},
    {XINPUT_GAMEPAD_START, Key::PadStart},
    {XINPUT_GAMEPAD_BACK, Key::PadBack},
    {XINPUT_GAMEPAD_DPAD_LEFT, Key::PadLeft},
    {XINPUT_GAMEPAD_DPAD_RIGHT, Key::PadRight},
    {XINPUT_GAMEPAD_DPAD_UP, Key::PadUp},
    {XINPUT_GAMEPAD_DPAD_DOWN, Key::PadDown},
    {XINPUT_GAMEPAD_LEFT_THUMB, Key::PadLeftStick},
    {XINPUT_GAMEPAD_RIGHT_THUMB, Key::PadRightStick},
};

float Part(SHORT value)
{
    return std::max(float(value) / 32767.0f, -1.0f);
}

} // namespace

GameDevices::GameDevices(HWND window) : mWindow(window), mFocused(GetFocus() == window)
{
    // The mouse as it moves on the table (generic desktop, mouse), beside the pointer's messages.
    const RAWINPUTDEVICE mouse{.usUsagePage = 1, .usUsage = 2, .dwFlags = 0, .hwndTarget = window};
    RegisterRawInputDevices(&mouse, 1, sizeof(mouse));
}

void GameDevices::HandleMessage(UINT message, WPARAM wParam, LPARAM lParam)
{
    switch (message)
    {
    case WM_SETFOCUS: mFocused = true; break;
    case WM_KILLFOCUS:
        // What is let go in another window is not told here.
        mFocused = false;
        mDown = mTapped = {};
        break;
    case WM_KEYDOWN:
    case WM_SYSKEYDOWN:
    case WM_KEYUP:
    case WM_SYSKEYUP:
    {
        // A program that types for a person may leave the place out.
        const UINT place = HIWORD(lParam) & 0x1FF;
        Press(kKeys[(place ? place : MapVirtualKeyW(UINT(wParam), MAPVK_VK_TO_VSC)) & 0x1FF],
              message == WM_KEYDOWN || message == WM_SYSKEYDOWN);
        break;
    }
    case WM_LBUTTONDOWN:
    case WM_LBUTTONUP: Press(Key::MouseLeft, message == WM_LBUTTONDOWN); break;
    case WM_RBUTTONDOWN:
    case WM_RBUTTONUP: Press(Key::MouseRight, message == WM_RBUTTONDOWN); break;
    case WM_MBUTTONDOWN:
    case WM_MBUTTONUP: Press(Key::MouseMiddle, message == WM_MBUTTONDOWN); break;
    case WM_INPUT:
    {
        RAWINPUT input{};
        UINT size = sizeof(input);
        if (GetRawInputData(reinterpret_cast<HRAWINPUT>(lParam), RID_INPUT, &input, &size, sizeof(RAWINPUTHEADER)) !=
                UINT(-1) &&
            input.header.dwType == RIM_TYPEMOUSE)
        {
            MoveMouse(input.data.mouse);
        }
        break;
    }
    default: break;
    }
}

void GameDevices::Press(Key key, bool down)
{
    if (key != Key::Count)
    {
        mDown[size_t(key)] = down;
        mTapped[size_t(key)] = mTapped[size_t(key)] || down;
    }
}

void GameDevices::MoveMouse(const RAWMOUSE& mouse)
{
    LONG x = mouse.lLastX, y = mouse.lLastY;
    if (mouse.usFlags & MOUSE_MOVE_ABSOLUTE)
    {
        // Its place in 65536ths of the screen.
        const bool everywhere = mouse.usFlags & MOUSE_VIRTUAL_DESKTOP;
        x = MulDiv(x, GetSystemMetrics(everywhere ? SM_CXVIRTUALSCREEN : SM_CXSCREEN), 65536);
        y = MulDiv(y, GetSystemMetrics(everywhere ? SM_CYVIRTUALSCREEN : SM_CYSCREEN), 65536);
        const LONG placeX = std::exchange(mAbsoluteX, x), placeY = std::exchange(mAbsoluteY, y);
        const bool known = std::exchange(mPlaced, true);
        x = known ? x - placeX : 0;
        y = known ? y - placeY : 0;
    }
    mMoved.x += float(x);
    mMoved.y -= float(y); // away from the person is up, as with a stick
}

gameplay::Devices GameDevices::Read()
{
    gameplay::Devices devices;
    devices.down = mDown | std::exchange(mTapped, {});
    devices.mouse = std::exchange(mMoved, {});
    if (mFocused)
    {
        ReadGamepad(devices);
    }
    return devices;
}

void GameDevices::ReadGamepad(gameplay::Devices& devices)
{
    XINPUT_STATE state{};
    if (mPad < 0 && std::chrono::steady_clock::now() >= mNextLook)
    {
        mNextLook = std::chrono::steady_clock::now() + kLookInterval;
        for (DWORD pad = 0; pad < XUSER_MAX_COUNT && mPad < 0; ++pad)
        {
            mPad = XInputGetState(pad, &state) == ERROR_SUCCESS ? int(pad) : -1;
        }
    }
    if (mPad < 0 || XInputGetState(DWORD(mPad), &state) != ERROR_SUCCESS)
    {
        mPad = -1;
        return;
    }
    const XINPUT_GAMEPAD& pad = state.Gamepad;
    devices.leftStick = {Part(pad.sThumbLX), Part(pad.sThumbLY)};
    devices.rightStick = {Part(pad.sThumbRX), Part(pad.sThumbRY)};
    for (const auto& [button, key] : kPadButtons)
    {
        devices.down[size_t(key)] = pad.wButtons & button;
    }
    devices.down[size_t(Key::PadLeftTrigger)] = pad.bLeftTrigger > XINPUT_GAMEPAD_TRIGGER_THRESHOLD;
    devices.down[size_t(Key::PadRightTrigger)] = pad.bRightTrigger > XINPUT_GAMEPAD_TRIGGER_THRESHOLD;
}

void GameDevices::Lend(bool keys, bool mouse)
{
    if (keys && !mKeysLent)
    {
        ImmAssociateContext(mWindow, nullptr);
    }
    else if (!keys && mKeysLent)
    {
        ImmAssociateContextEx(mWindow, nullptr, IACE_DEFAULT);
    }
    mKeysLent = keys;
    if (mouse && !mMouseLent)
    {
        GetCursorPos(&mPointer);
    }
    if (mouse)
    {
        // Again and again: another program's window that comes and goes takes the bounds away.
        const RECT place{mPointer.x, mPointer.y, mPointer.x + 1, mPointer.y + 1};
        ClipCursor(&place);
    }
    else if (mMouseLent)
    {
        ClipCursor(nullptr);
    }
    mMouseLent = mouse;
}

} // namespace air::editor
