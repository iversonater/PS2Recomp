#include "runtime/ps2_display_aspect.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace
{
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
        // 21:9 monitors are ~64:27; anything from 4:3 to 4 x 4:3 is accepted.
        if (aspect < 4.0f / 3.0f)
            aspect = 4.0f / 3.0f;
        if (aspect > 16.0f / 3.0f)
            aspect = 16.0f / 3.0f;
        if (value && *value)
            std::fprintf(stderr, "[aspect] display %.4f (%.3fx wider than 4:3)\n", aspect, aspect * 0.75f);
        return aspect;
    }

    std::mutex g_hookMutex;
    std::function<void(uint8_t *)> g_hook;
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

    void setVblankHook(std::function<void(uint8_t *rdram)> hook)
    {
        std::lock_guard<std::mutex> lock(g_hookMutex);
        g_hook = std::move(hook);
    }

    void runVblankHook(uint8_t *rdram)
    {
        if (!rdram || widenFactor() <= 1.0001f)
            return;
        std::lock_guard<std::mutex> lock(g_hookMutex);
        if (g_hook)
            g_hook(rdram);
    }
}
