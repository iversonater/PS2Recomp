#pragma once

#include <cstdint>

// Chooses which passes of the window loop are shown when repeated frames are skipped (PS2X_SKIP_REPEATED_FRAMES=1).
// The game draws 30 pictures a second but the window refreshes 60 times, so half of its frames are repeats. Frame
// generation programs take those for real frames; without them they see the game's own rate.
class PresentPacing
{
public:
    // A picture that has not changed for this long is a still scene, not a repeat: refresh it normally again, so
    // overlays (Steam's, for example) stay responsive.
    static constexpr int64_t kStillMs = 250;

    // changed: the picture is new. forced: the window itself needs drawing (resized, refocused, overlay open).
    bool shouldPresent(bool changed, bool forced, int64_t nowMs)
    {
        if (changed || !m_started)
        {
            m_started = true;
            m_changedMs = nowMs;
            return true;
        }
        return forced || nowMs - m_changedMs >= kStillMs;
    }

private:
    bool m_started = false;
    int64_t m_changedMs = 0;
};
