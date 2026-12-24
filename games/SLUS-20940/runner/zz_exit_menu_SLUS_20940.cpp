// "Exit Game" on the main menu wheel, after Load: closes the port the way closing its window does.
//
// The wheel (handler 0x37B5F0) has six entries, or five when the game hides Sound Mode. Its three draw functions
// look each entry's pictures up in byte tables by position, so before each draw the tables are rewritten for
// the entries around the cursor, counting one entry more. The handler wraps the cursor at the original
// count; the draw hooks correct that, since they know which way the wheel turned.
//
// The pictures sit on one 512x512 sheet. The label's own three go into an empty corner of it (GSTexPatch):
// the stone is the player's own copy of the Load label with the word taken off, the lettering is ours
// (zz_exit_label.inc). The sheet's records 0x20..0x24, small highlights this menu never shows, are pointed
// there. The corner is narrow, so the label is stored at half width.

#include "game_overrides.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/gs/gs_texture_patch.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace
{
    constexpr uint32_t kHandler = 0x0037B5F0u;
    constexpr uint32_t kDrawStill = 0x00354A60u, kDrawUp = 0x00355E80u, kDrawDown = 0x003563C0u;
    constexpr uint32_t kConfirmReturn = 0x0037B790u; // where the handler's confirm draw returns to
    constexpr uint32_t kMenuPointer = 0x004FDFD0u;
    constexpr uint32_t kMenuState = 0x0048FD90u;
    constexpr uint32_t kFlags = 0x0048FDE4u, kFlagMasks = 0x00441978u, kSoundFlag = 0x4DCu;
    constexpr uint32_t kSpriteManager = 0x004FE0D0u, kMenuBank = 6u;
    constexpr uint32_t kRecordBytes = 96u, kRecordCount = 48u, kRecordUv = 0x40u;

    constexpr uint64_t kSheetHash = 0x6D1462D3759AF050ull;
    constexpr float kSheetSize = 512.0f;

    // Picture numbers: slab highlight, small top/bottom half, large top/bottom half.
    constexpr uint8_t kExitSmallTop = 0x20u, kExitGlow = 0x24u;
    constexpr uint32_t kTables5 = 0x00416CD0u, kTables6 = 0x00416CF8u;
    constexpr uint8_t kPictures[5][7] = {
        {0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, kExitGlow},
        {0x00, 0x02, 0x04, 0x06, 0x08, 0x0A, kExitSmallTop},
        {0x01, 0x03, 0x05, 0x07, 0x09, 0x0B, kExitSmallTop + 1},
        {0x10, 0x12, 0x14, 0x16, 0x18, 0x1A, kExitSmallTop + 2},
        {0x11, 0x13, 0x15, 0x17, 0x19, 0x1B, kExitSmallTop + 3},
    };
    constexpr uint32_t kSoundEntry = 3u;

    PS2Runtime::RecompiledFunction g_handler = nullptr;
    PS2Runtime::RecompiledFunction g_drawStill = nullptr, g_drawUp = nullptr, g_drawDown = nullptr;
    uint32_t g_cursorBefore = 0;

    template <typename T>
    T peek(const uint8_t *rdram, uint32_t address)
    {
        T value{};
        std::memcpy(&value, rdram + (address & 0x01FFFFFFu), sizeof(T));
        return value;
    }

    template <typename T>
    void poke(uint8_t *rdram, uint32_t address, T value)
    {
        std::memcpy(rdram + (address & 0x01FFFFFFu), &value, sizeof(T));
    }

    // The menu's cursor block, or 0 when there is no menu.
    uint32_t menuBlock(const uint8_t *rdram)
    {
        const uint32_t menu = peek<uint32_t>(rdram, kMenuPointer);
        return menu ? peek<uint32_t>(rdram, menu + 0x150u) : 0u;
    }

    uint32_t gameEntries(const uint8_t *rdram)
    {
        const uint8_t mask = peek<uint8_t>(rdram, kFlagMasks + (kSoundFlag & 7u));
        return (peek<uint8_t>(rdram, kFlags + (kSoundFlag >> 3)) & mask) != 0u ? 6u : 5u;
    }

    // Where each label picture goes on the sheet, in its own pixels.
    struct Rect
    {
        float x, y, w, h;
    };
    constexpr Rect kSmallAt{384, 0, 128, 32}, kLargeAt{384, 32, 128, 32}, kGlowAt{440, 68, 72, 32};

    // Points the spare picture records at the label. False if the sheet's records are not the known ones.
    bool preparePictures(uint8_t *rdram)
    {
        const uint32_t manager = peek<uint32_t>(rdram, kSpriteManager);
        const uint32_t bank = manager ? peek<uint32_t>(rdram, manager + 0x1400u + kMenuBank * 4u) : 0u;
        if (bank == 0u || peek<uint16_t>(rdram, bank + 0x42u) != kRecordCount)
            return false;
        const uint32_t records = peek<uint32_t>(rdram, bank + 0x24u);
        const auto uvIs = [&](uint32_t picture, Rect at)
        {
            const uint32_t uv = records + picture * kRecordBytes + kRecordUv;
            return records != 0u && peek<float>(rdram, uv) == at.x / kSheetSize &&
                   peek<float>(rdram, uv + 4u) == at.y / kSheetSize &&
                   peek<float>(rdram, uv + 8u) == (at.x + at.w) / kSheetSize &&
                   peek<float>(rdram, uv + 12u) == (at.y + at.h) / kSheetSize;
        };
        if (!uvIs(0x0Au, {0, 224, 256, 16}) || !uvIs(0x1Au, {0, 480, 256, 16}) || !uvIs(0x2Eu, {256, 256, 144, 32}))
            return false;
        const auto set = [&](uint32_t picture, uint32_t like, Rect at)
        {
            const uint32_t to = records + picture * kRecordBytes, from = records + like * kRecordBytes;
            std::memcpy(rdram + (to & 0x01FFFFFFu), rdram + (from & 0x01FFFFFFu), kRecordBytes);
            const float uv[4] = {at.x / kSheetSize, at.y / kSheetSize, (at.x + at.w) / kSheetSize,
                                 (at.y + at.h) / kSheetSize};
            std::memcpy(rdram + ((to + kRecordUv) & 0x01FFFFFFu), uv, sizeof(uv));
        };
        set(kExitSmallTop, 0x0Au, {kSmallAt.x, kSmallAt.y, kSmallAt.w, 16});
        set(kExitSmallTop + 1u, 0x0Bu, {kSmallAt.x, kSmallAt.y + 16, kSmallAt.w, 16});
        set(kExitSmallTop + 2u, 0x1Au, {kLargeAt.x, kLargeAt.y, kLargeAt.w, 16});
        set(kExitSmallTop + 3u, 0x1Bu, {kLargeAt.x, kLargeAt.y + 16, kLargeAt.w, 16});
        set(kExitGlow, 0x2Eu, kGlowAt);
        return true;
    }

    enum class Turn
    {
        Still,
        Up,
        Down,
    };

    // Runs before each draw of the wheel. True when Exit Game was just confirmed.
    bool beforeDraw(uint8_t *rdram, R5900Context *ctx, Turn turn)
    {
        const uint32_t block = menuBlock(rdram);
        if (block == 0u)
            return false;
        const uint32_t count = gameEntries(rdram);
        const bool added = GSTexPatch::active() && preparePictures(rdram);
        const uint32_t total = added ? count + 1u : count;
        uint32_t cursor = peek<uint16_t>(rdram, block + 0xCu);
        if (added && ((turn == Turn::Up && g_cursorBefore == 0u && cursor == count - 1u) ||
                      (turn == Turn::Down && g_cursorBefore == count - 1u && cursor == 0u)))
        {
            cursor = count; // the game went past the new entry
            poke<uint16_t>(rdram, block + 0xAu, static_cast<uint16_t>(cursor));
            poke<uint16_t>(rdram, block + 0xCu, static_cast<uint16_t>(cursor));
        }
        if (cursor >= total)
            return false;

        // The draws show at most two entries either side of the cursor, at (cursor + k) mod count, except
        // the current one, which they look up at the cursor itself.
        const uint32_t tables = count == 6u ? kTables6 : kTables5;
        for (int k = -2; k <= 2; ++k)
        {
            const uint32_t entry = (cursor + total + k) % total;
            const uint32_t slot = k == 0 ? cursor : (cursor + count + k) % count;
            uint32_t picture = entry == count ? 6u : entry;
            if (count == 5u && entry < count && entry >= kSoundEntry)
                ++picture; // Sound Mode is hidden
            for (uint32_t table = 0; table < 5u; ++table)
                poke<uint8_t>(rdram, tables + table * 8u + slot, kPictures[table][picture]);
        }
        return added && turn == Turn::Still && cursor == count && GPR_U32(ctx, 31) == kConfirmReturn;
    }

    void menuHandler(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (const uint32_t block = menuBlock(rdram))
            g_cursorBefore = peek<uint16_t>(rdram, block + 0xAu);
        g_handler(rdram, ctx, runtime);
    }

    void drawStill(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        if (beforeDraw(rdram, ctx, Turn::Still))
        {
            std::fprintf(stderr, "[SLUS_209.40] Exit Game chosen on the main menu\n");
            // The handler adds one to its state after this draw; keep that from being the state that
            // follows a menu script, which has no line for this entry.
            poke<uint16_t>(rdram, kMenuState, 1u);
            runtime->requestStop();
        }
        g_drawStill(rdram, ctx, runtime);
    }

    void drawUp(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        beforeDraw(rdram, ctx, Turn::Up);
        g_drawUp(rdram, ctx, runtime);
    }

    void drawDown(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        beforeDraw(rdram, ctx, Turn::Down);
        g_drawDown(rdram, ctx, runtime);
    }

    // ---- The label's art ----

    struct Colour
    {
        float r, g, b, a;
    };

    Colour mix(const Colour &a, const Colour &b, float t)
    {
        return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t, a.a + (b.a - a.a) * t};
    }

    float ramp(float from, float to, float value)
    {
        const float t = std::clamp((value - from) / (to - from), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }

    // Distance to the lettering's edge in label pixels, inside positive (see make_exit_label.py).
    class Lettering
    {
    public:
        static constexpr int kWidth = 288, kHeight = 64;

        Lettering()
        {
            static const char kText[] =
#include "zz_exit_label.inc"
                ;
            m_field.reserve(size_t(kWidth) * kHeight + 2u);
            uint32_t bits = 0, held = 0;
            for (const char *p = kText; *p && *p != '='; ++p)
            {
                const char c = *p;
                const uint32_t value = c >= 'A' && c <= 'Z'   ? c - 'A'
                                       : c >= 'a' && c <= 'z' ? c - 'a' + 26
                                       : c >= '0' && c <= '9' ? c - '0' + 52
                                       : c == '+'             ? 62
                                                              : 63;
                bits = (bits << 6) | value;
                held += 6u;
                if (held >= 8u)
                {
                    held -= 8u;
                    m_field.push_back(static_cast<uint8_t>(bits >> held));
                }
            }
            m_field.resize(size_t(kWidth) * kHeight);
        }

        // x and y from the middle of a 144x32 label.
        float distance(float x, float y) const
        {
            const float fx = std::clamp((x + 72.0f) * 2.0f - 0.5f, 0.0f, float(kWidth - 1));
            const float fy = std::clamp((y + 16.0f) * 2.0f - 0.5f, 0.0f, float(kHeight - 1));
            const int x0 = std::min(int(fx), kWidth - 2), y0 = std::min(int(fy), kHeight - 2);
            const float tx = fx - float(x0), ty = fy - float(y0);
            const auto at = [&](int px, int py) { return float(m_field[size_t(py) * kWidth + px]); };
            const float top = at(x0, y0) * (1 - tx) + at(x0 + 1, y0) * tx;
            const float bottom = at(x0, y0 + 1) * (1 - tx) + at(x0 + 1, y0 + 1) * tx;
            return (top * (1 - ty) + bottom * ty - 128.0f) / 12.0f;
        }

    private:
        std::vector<uint8_t> m_field;
    };

    void drawExitLabel(GSTexHash::LoadedTexture &image)
    {
        static const Lettering s_lettering;
        if (image.width < 512u || image.width != image.height)
            return;
        const float scale = float(image.width) / kSheetSize;
        const std::vector<uint8_t> original = image.data;
        const auto sheet = [&](float x, float y) -> Colour
        {
            const float limit = float(image.width - 1u);
            const float fx = std::clamp(x * scale - 0.5f, 0.0f, limit), fy = std::clamp(y * scale - 0.5f, 0.0f, limit);
            const uint32_t x0 = uint32_t(fx), y0 = uint32_t(fy);
            const uint32_t x1 = std::min(x0 + 1u, image.width - 1u), y1 = std::min(y0 + 1u, image.width - 1u);
            const auto at = [&](uint32_t px, uint32_t py) -> Colour
            {
                const uint8_t *p = original.data() + (size_t(py) * image.width + px) * 4u;
                return {float(p[0]), float(p[1]), float(p[2]), float(p[3])};
            };
            return mix(mix(at(x0, y0), at(x1, y0), fx - float(x0)), mix(at(x0, y1), at(x1, y1), fx - float(x0)),
                       fy - float(y0));
        };
        // The Load label's stone, the word covered by the stone to its left and right, mirrored.
        const auto stone = [&](float x, float y, float sheetY, float wordFrom, float wordTo)
        {
            if (x <= wordFrom || x >= wordTo)
                return sheet(x, sheetY + y);
            const float middle = (wordFrom + wordTo) * 0.5f;
            return mix(sheet(2 * wordFrom - x, sheetY + y), sheet(2 * wordTo - x, sheetY + y),
                       ramp(middle - 8, middle + 8, x));
        };
        const float soft = 0.5f / scale; // half an image pixel: the width of a smooth edge
        const auto lettered = [&](Colour c, float x, float y, float size, const Colour &light, const Colour &dark)
        {
            const float distance = s_lettering.distance(x / size, y / size) * size;
            const float shadow = s_lettering.distance((x - 0.8f) / size, (y - 0.8f) / size) * size;
            const float opacity = c.a;
            c = mix(c, {8, 6, 4, opacity}, 0.75f * ramp(-1.4f, 0.2f, std::max(distance, shadow)));
            const Colour face = mix(light, dark, std::clamp((y / size + 10.0f) / 20.0f, 0.0f, 1.0f));
            c = mix(c, face, ramp(-soft - 0.25f, soft - 0.25f, distance));
            c.a = opacity;
            return c;
        };
        const auto fill = [&](const Rect &at, float width, const auto &shade)
        {
            const uint32_t left = uint32_t(at.x * scale), top = uint32_t(at.y * scale);
            const uint32_t columns = uint32_t(at.w * scale), rows = uint32_t(at.h * scale);
            for (uint32_t row = 0; row < rows; ++row)
            {
                for (uint32_t column = 0; column < columns; ++column)
                {
                    const float y = (float(row) + 0.5f) / scale;
                    const float step = width / float(columns);
                    const Colour c = mix(shade((float(column) + 0.25f) * step, y),
                                         shade((float(column) + 0.75f) * step, y), 0.5f);
                    uint8_t *p = image.data.data() + (size_t(top + row) * image.width + left + column) * 4u;
                    const float values[4] = {c.r, c.g, c.b, c.a};
                    for (int i = 0; i < 4; ++i)
                        p[i] = static_cast<uint8_t>(std::clamp(values[i] + 0.5f, 0.0f, 255.0f));
                }
            }
        };

        // The sheet comes once for each palette, with every picture in it; only the matching one is seen.
        fill(kSmallAt, 256, [&](float x, float y)
             { return lettered(stone(x, y, 224, 101, 155), x - 128, y - 16.6f, 0.715f, {250, 214, 84, 128},
                               {206, 146, 34, 128}); });
        fill(kLargeAt, 256, [&](float x, float y)
             { return lettered(stone(x, y, 480, 94, 161), x - 128, y - 16, 1.0f, {240, 176, 36, 128},
                               {190, 122, 14, 128}); });
        fill(kGlowAt, 144, [&](float x, float y) -> Colour
             {
                 const float distance = s_lettering.distance(x - 72, y - 16);
                 const float halo = std::clamp(1.0f + distance / 7.0f, 0.0f, 1.0f);
                 const Colour glow{214 * halo * halo, 158 * halo * halo, 40 * halo * halo * halo, 128};
                 return mix(glow, {255, 252, 226, 128}, ramp(-soft - 0.6f, soft - 0.15f, distance));
             });
    }

    void applyExitMenu(PS2Runtime &runtime)
    {
        g_handler = runtime.lookupFunction(kHandler);
        g_drawStill = runtime.lookupFunction(kDrawStill);
        g_drawUp = runtime.lookupFunction(kDrawUp);
        g_drawDown = runtime.lookupFunction(kDrawDown);
        if (!g_handler || !g_drawStill || !g_drawUp || !g_drawDown)
            return;
        GSTexPatch::add(kSheetHash, &drawExitLabel);
        runtime.replaceFunction(kHandler, &menuHandler);
        runtime.replaceFunction(kDrawStill, &drawStill);
        runtime.replaceFunction(kDrawUp, &drawUp);
        runtime.replaceFunction(kDrawDown, &drawDown);
    }
}

PS2_REGISTER_GAME_OVERRIDE("Yu-Gi-Oh! Capsule Monster Coliseum Exit Game menu entry",
                           "SLUS_209.40", 0x002790B8u, 0u, &applyExitMenu)
