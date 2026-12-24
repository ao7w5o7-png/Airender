#include "air/gameplay/Controls.h"

#include <algorithm>
#include <cmath>

namespace air::gameplay
{

namespace
{

constexpr float kDeadZone = 0.15f; // of a stick that is let go

// Beyond the dead zone a stick starts from zero again, so that it can be moved a little.
Axes Usable(Axes stick)
{
    const float length = std::sqrt(stick.x * stick.x + stick.y * stick.y);
    if (length <= kDeadZone)
    {
        return {};
    }
    const float scale = std::min((length - kDeadZone) / (1.0f - kDeadZone), 1.0f) / length;
    return {stick.x * scale, stick.y * scale};
}

} // namespace

void Evaluate(const Controls& controls, const Devices& devices, Actions& actions)
{
    const auto any = [&](const std::vector<Key>& keys)
    { return std::any_of(keys.begin(), keys.end(), [&](Key key) { return devices.down[size_t(key)]; }) ? 1.0f : 0.0f; };
    actions.clear();
    for (const auto& [name, control] : controls)
    {
        if (control.IsMouse())
        {
            actions.push_back({devices.mouse.x * control.mouse, devices.mouse.y * control.mouse});
            continue;
        }
        const Axes stick = control.stick == Stick::None
                               ? Axes{}
                               : Usable(control.stick == Stick::Left ? devices.leftStick : devices.rightStick);
        Axes value{any(control.keys) + any(control.right) - any(control.left) + stick.x,
                   any(control.up) - any(control.down) + stick.y};
        // As far in a corner as along an axis: nobody runs faster diagonally.
        const float length = std::sqrt(value.x * value.x + value.y * value.y);
        actions.push_back(length > 1.0f ? Axes{value.x / length, value.y / length} : value);
    }
}

void Input::Reset(const Controls& controls)
{
    std::vector<std::string> names;
    std::vector<bool> moves;
    Actions values[4];
    for (const auto& [name, control] : controls)
    {
        const int old = Find(name);
        names.push_back(name);
        moves.push_back(control.IsMouse());
        const Actions* const from[4] = {&mBefore, &mNow, &mAdded, &mWaiting};
        for (int i = 0; i < 4; ++i)
        {
            values[i].push_back(old < 0 ? Axes{} : (*from[i])[old]);
        }
    }
    mNames = std::move(names);
    mMoves = std::move(moves);
    mBefore = std::move(values[0]);
    mNow = std::move(values[1]);
    mAdded = std::move(values[2]);
    mWaiting = std::move(values[3]);
    mTapped.assign(mNames.size(), false);
}

int Input::Find(std::string_view action) const
{
    const auto name = std::lower_bound(mNames.begin(), mNames.end(), action);
    return name == mNames.end() || *name != action ? -1 : int(name - mNames.begin());
}

void Input::Add(const Actions& actions)
{
    for (size_t i = 0; i < std::min(actions.size(), mNames.size()); ++i)
    {
        mAdded[i] = actions[i];
        if (mMoves[i])
        {
            mWaiting[i] = {mWaiting[i].x + actions[i].x, mWaiting[i].y + actions[i].y};
        }
        else if (Held(actions[i]) || !mTapped[i])
        {
            mWaiting[i] = actions[i];
            mTapped[i] = Held(actions[i]);
        }
    }
}

void Input::Step()
{
    mBefore = mNow;
    mNow = mWaiting;
    for (size_t i = 0; i < mNames.size(); ++i)
    {
        mWaiting[i] = mMoves[i] ? Axes{} : mAdded[i];
        mTapped[i] = false;
    }
}

void Input::Step(const Actions& actions)
{
    mBefore = mNow;
    std::copy_n(actions.begin(), std::min(actions.size(), mNow.size()), mNow.begin());
}

} // namespace air::gameplay
