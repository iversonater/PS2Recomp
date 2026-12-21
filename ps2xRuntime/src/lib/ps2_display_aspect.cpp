#include "runtime/ps2_display_aspect.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace
{
    // Vblanks without a widened frame before the picture falls back to 4:3 (~0.25 s).
    constexpr uint32_t kWideHoldVblanks = 15;

    float parseAspect()
    {
        const char *value = std::getenv("PS2X_ASPECT");
        float aspect = 4.0f / 3.0f;
        if (value && *value)
        {
            float w = 0.0f, h = 0.0f;
            if (std::sscanf(value, "%f:%f", &w, &h) == 2 && w > 0.0f && h > 0.0f)
                aspect = w / h;
            else if (std::sscanf(value, "%f", &w) == 1 && w > 0.0f)
                aspect = w;
        }
        // Anything from 4:3 to 4 x 4:3 is accepted.
        if (aspect < 4.0f / 3.0f)
            aspect = 4.0f / 3.0f;
        if (aspect > 16.0f / 3.0f)
            aspect = 16.0f / 3.0f;
        if (value && *value)
            std::fprintf(stderr, "[aspect] display %.4f (%.3fx wider than 4:3)\n", aspect, aspect * 0.75f);
        return aspect;
    }

    bool stretchAll()
    {
        static const bool all = []
        {
            const char *value = std::getenv("PS2X_ASPECT_MENUS");
            return value && std::strcmp(value, "stretch") == 0;
        }();
        return all;
    }

    std::atomic<uint32_t> g_vblank{0};
    std::atomic<uint32_t> g_lastWide{0};
    std::atomic<bool> g_wide{false};

    std::mutex g_hookMutex;
    std::function<void(uint8_t *, bool)> g_hook;
}

namespace PS2Aspect
{
    float displayAspect()
    {
        static const float aspect = parseAspect();
        return aspect;
    }

    float widenFactor()
    {
        return displayAspect() * 0.75f;
    }

    void noteWideScene()
    {
        g_lastWide.store(g_vblank.load(std::memory_order_relaxed), std::memory_order_relaxed);
        g_wide.store(widenFactor() > 1.0001f, std::memory_order_relaxed);
    }

    bool wideActive()
    {
        return g_wide.load(std::memory_order_relaxed);
    }

    float presentAspect()
    {
        return (stretchAll() || wideActive()) ? displayAspect() : 4.0f / 3.0f;
    }

    void setVblankHook(std::function<void(uint8_t *rdram, bool wide)> hook)
    {
        std::lock_guard<std::mutex> lock(g_hookMutex);
        g_hook = std::move(hook);
    }

    void runVblankHook(uint8_t *rdram)
    {
        const uint32_t now = g_vblank.fetch_add(1, std::memory_order_relaxed) + 1;
        if (!rdram || widenFactor() <= 1.0001f)
            return;
        bool wide = g_wide.load(std::memory_order_relaxed);
        if (wide && now - g_lastWide.load(std::memory_order_relaxed) > kWideHoldVblanks)
        {
            wide = false;
            g_wide.store(false, std::memory_order_relaxed);
        }
        static bool s_logged = false;
        static bool s_lastLogged = false;
        if (!s_logged || wide != s_lastLogged)
        {
            s_logged = true;
            s_lastLogged = wide;
            std::fprintf(stderr, "[aspect] vblank %u: %s\n", now, wide ? "wide" : "4:3");
        }
        std::lock_guard<std::mutex> lock(g_hookMutex);
        if (g_hook)
            g_hook(rdram, wide || stretchAll());
    }
}
