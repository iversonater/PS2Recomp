#pragma once

#include <cstdint>
#include <cstring>
#include <functional>

// Display aspect ratio (widescreen). PS2X_ASPECT picks it: "4:3" (default), "16:9", "21:9", "32:9", or a
// number such as 2.39. The window shows the game's frame stretched to it; a game override makes the game
// draw for it (as PCSX2's widescreen patches do), using widenFactor() and a per-vblank hook.
namespace PS2Aspect
{
    // Width / height of the picture on screen.
    float displayAspect();
    // How much wider than 4:3 the picture is (1.0 at 4:3, 1.333 at 16:9).
    float widenFactor();

    inline uint32_t floatBits(float value)
    {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    // Runs at every vblank with guest RAM, while widescreen is on (patches the game's data, like a pnach).
    void setVblankHook(std::function<void(uint8_t *rdram)> hook);
    void runVblankHook(uint8_t *rdram);
}
