// The keyboard as the editor's window hears of it (apps/aireditor/GameDevices.h), with a window that nobody sees. The
// mouse's own movement and the gamepad need the devices themselves, and the pointer belongs to who sits there.

#include "../apps/aireditor/GameDevices.h"
#include "TestFramework.h"

#include <imm.h>

#include <initializer_list>

using namespace air;

namespace
{

using gameplay::Key;
using Keys = decltype(gameplay::Devices::down);

Keys Only(std::initializer_list<Key> keys)
{
    Keys down;
    for (const Key key : keys)
    {
        down[size_t(key)] = true;
    }
    return down;
}

} // namespace

TEST(GameDevices_HearsKeysByTheirPlace)
{
    const HWND window = CreateWindowExW(0, L"STATIC", L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, nullptr, nullptr);
    EXPECT(window != nullptr);
    {
        editor::GameDevices devices(window);
        const auto press = [&](UINT code, bool down, bool prefixed = false)
        { devices.HandleMessage(down ? WM_KEYDOWN : WM_KEYUP, 0, LPARAM(code | (prefixed ? 0x100u : 0u)) << 16); };
        const auto held = [&] { return devices.Read().down; };
        press(0x11, true); // where W is on an English keyboard, and Z on a French one
        press(0x0B, true);
        press(0x4B, true);       // the number pad's 4 is no key of a game
        press(0x4B, true, true); // the arrow is
        press(0x1D, true, true);
        EXPECT(held() == Only({Key::W, Key::Digit0, Key::Left, Key::Control}));
        press(0x11, false);
        press(0x0B, false);
        press(0x1D, false, true);
        press(0x39, true);
        press(0x39, false);
        EXPECT(held() == Only({Key::Left, Key::Space})); // tapped between two pictures
        EXPECT(held() == Only({Key::Left}));
        devices.HandleMessage(WM_KEYDOWN, 'Q', 0); // from a program that names no place
        devices.HandleMessage(WM_SYSKEYDOWN, VK_MENU, LPARAM(0x38) << 16);
        devices.HandleMessage(WM_RBUTTONDOWN, 0, 0);
        EXPECT(held() == Only({Key::Left, Key::Q, Key::Alt, Key::MouseRight}));
        // Another window takes the keyboard, and will hear what is let go.
        devices.HandleMessage(WM_KILLFOCUS, 0, 0);
        EXPECT(!devices.IsFocused() && held().none());
        devices.HandleMessage(WM_SETFOCUS, 0, 0);
        EXPECT(devices.IsFocused() && held().none());
    }
    DestroyWindow(window);
}

// While a game has the keys they write no words, whatever language they are typed in.
TEST(GameDevices_KeepTheInputMethodOut)
{
    const HWND window = CreateWindowExW(0, L"STATIC", L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, nullptr, nullptr);
    const auto method = [&]
    {
        const HIMC context = ImmGetContext(window);
        ImmReleaseContext(window, context);
        return context;
    };
    const HIMC own = method(); // none where the machine has no input method
    {
        editor::GameDevices devices(window);
        devices.Lend(true, false);
        EXPECT(method() == nullptr);
        devices.Lend(true, false);
        devices.Lend(false, false);
        EXPECT(method() == own);
        devices.Lend(true, false);
    }
    EXPECT(method() == own); // as the editor closes
    DestroyWindow(window);
}
