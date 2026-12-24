#pragma once

#include <chrono>
#include <thread>

namespace airtest
{

// Calls `step` until `done`, and says whether it came to that. For what is looked at in real time, as changed files
// are, by a thread that a busy machine lets wait: the minute is for something broken.
template <typename Done, typename Step> bool Await(const Done& done, const Step& step)
{
    const auto end = std::chrono::steady_clock::now() + std::chrono::minutes(1);
    while (!done() && std::chrono::steady_clock::now() < end)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        step();
    }
    return done();
}

} // namespace airtest
