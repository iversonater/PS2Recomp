#pragma once

#include <cstdint>
#include <cstring>
#include <functional>

// Display aspect ratio (widescreen). PS2X_ASPECT picks it: "4:3" (default), "16:9", "21:9", "32:9", or a
// number such as 2.39. A game override makes the game draw for it (as PCSX2's widescreen patches do), using
// widenFactor() and a per-vblank hook.
//
// Scenes the override has not widened (full-screen menus, say) would be stretched, so the override reports
// each frame that it widened (noteWideScene, from the widened code path). Without such a report for a few
// game frames the picture drops back to 4:3 with side bars, and the vblank hook is told so it can undo its
// data patches. PS2X_ASPECT_MENUS=stretch keeps the whole picture wide instead.
namespace PS2Aspect
{
    // Width / height of the picture on screen when wide.
    float displayAspect();
    // How much wider than 4:3 the picture is (1.0 at 4:3, 1.333 at 16:9).
    float widenFactor();

    inline uint32_t floatBits(float value)
    {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    // Called by the game override from code that renders a widened scene.
    void noteWideScene();
    // Whether the current picture is widened (false at 4:3 or in scenes the override does not widen).
    bool wideActive();
    // Aspect the window should show the frame at right now.
    float presentAspect();

    // Runs at every vblank with guest RAM while widescreen is on (patches the game's data, like a pnach).
    // wide says whether the scene is currently widened; the hook undoes its patches when it is not.
    void setVblankHook(std::function<void(uint8_t *rdram, bool wide)> hook);
    // displayBuffer identifies the frame buffer on screen (the game flips it once per finished frame). The
    // picture switches between wide and 4:3 by game frames, a few in a row having to agree, so loading
    // stalls (no new frames) and single stray frames do not flip it.
    void runVblankHook(uint8_t *rdram, uint32_t displayBuffer);
}
