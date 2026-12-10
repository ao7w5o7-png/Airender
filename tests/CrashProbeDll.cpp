// air_crash_probe_dll: a DLL that crashes in one of its loader notifications when air_crash_probe asks
// (CrashProbe.cpp): in DLL_PROCESS_DETACH while the process exits (the loader's shutdown, after ExitProcess ended
// the other threads), or in DLL_THREAD_DETACH (a thread that holds the loader lock while the others run on).

#include <windows.h>

namespace
{

volatile LONG gCrashIn = -1; // the DLL_* notification to crash in; -1: none
int* volatile gNull = nullptr;

} // namespace

extern "C" __declspec(dllexport) void AirCrashProbeIn(DWORD reason)
{
    gCrashIn = LONG(reason);
}

BOOL WINAPI DllMain(HINSTANCE, DWORD reason, void*)
{
    if (LONG(reason) == gCrashIn)
    {
        *gNull = 1;
    }
    return TRUE;
}
