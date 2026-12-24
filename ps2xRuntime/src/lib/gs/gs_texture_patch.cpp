#include "runtime/gs/gs_texture_patch.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <unordered_map>
#include <utility>

namespace
{
    std::unordered_map<uint64_t, GSTexPatch::Patch> &patches()
    {
        static std::unordered_map<uint64_t, GSTexPatch::Patch> s_patches;
        return s_patches;
    }

    std::atomic<bool> s_active{false};
}

namespace GSTexPatch
{
    void add(uint64_t texHash, Patch patch) { patches()[texHash] = std::move(patch); }

    const Patch *find(uint64_t texHash)
    {
        const auto it = patches().find(texHash);
        return it != patches().end() ? &it->second : nullptr;
    }

    bool any() { return !patches().empty(); }
    void setActive(bool active) { s_active.store(active, std::memory_order_release); }
    bool active() { return s_active.load(std::memory_order_acquire); }

    bool toRgba8(GSTexHash::LoadedTexture &image)
    {
        using Format = GSTexHash::LoadedTexture::Format;
        if (image.format == Format::RGBA8)
            return image.data.size() >= size_t(image.width) * image.height * 4u;
        if (image.format == Format::BC7)
            return false;
        const size_t blockBytes = image.format == Format::BC1 ? 8u : 16u;
        const uint32_t blocksX = (image.width + 3u) / 4u, blocksY = (image.height + 3u) / 4u;
        if (image.data.size() < size_t(blocksX) * blocksY * blockBytes)
            return false;

        std::vector<uint8_t> out(size_t(image.width) * image.height * 4u);
        for (uint32_t by = 0; by < blocksY; ++by)
        {
            for (uint32_t bx = 0; bx < blocksX; ++bx)
            {
                const uint8_t *block = image.data.data() + (size_t(by) * blocksX + bx) * blockBytes;
                const uint8_t *colour = block + (blockBytes - 8u);
                const uint32_t c0 = colour[0] | (colour[1] << 8), c1 = colour[2] | (colour[3] << 8);
                uint32_t palette[4][4] = {};
                const auto expand = [](uint32_t c, uint32_t *rgba)
                {
                    const uint32_t r = c >> 11, g = (c >> 5) & 63u, b = c & 31u;
                    rgba[0] = (r << 3) | (r >> 2);
                    rgba[1] = (g << 2) | (g >> 4);
                    rgba[2] = (b << 3) | (b >> 2);
                    rgba[3] = 255u;
                };
                expand(c0, palette[0]);
                expand(c1, palette[1]);
                const bool fourColours = image.format != Format::BC1 || c0 > c1;
                for (int i = 0; i < 3; ++i)
                {
                    palette[2][i] = fourColours ? (2u * palette[0][i] + palette[1][i]) / 3u
                                                : (palette[0][i] + palette[1][i]) / 2u;
                    palette[3][i] = fourColours ? (palette[0][i] + 2u * palette[1][i]) / 3u : 0u;
                }
                palette[2][3] = 255u;
                palette[3][3] = fourColours ? 255u : 0u;
                uint32_t indices = 0;
                std::memcpy(&indices, colour + 4, 4);

                uint32_t alpha[8] = {};
                uint64_t alphaBits = 0;
                if (image.format == Format::BC2)
                    std::memcpy(&alphaBits, block, 8);
                else if (image.format == Format::BC3)
                {
                    std::memcpy(&alphaBits, block + 2, 6);
                    alpha[0] = block[0];
                    alpha[1] = block[1];
                    const uint32_t steps = alpha[0] > alpha[1] ? 7u : 5u;
                    for (uint32_t i = 1; i < steps; ++i)
                        alpha[i + 1u] = ((steps - i) * alpha[0] + i * alpha[1]) / steps;
                    if (steps == 5u)
                    {
                        alpha[6] = 0u;
                        alpha[7] = 255u;
                    }
                }

                for (uint32_t i = 0; i < 16u; ++i)
                {
                    const uint32_t x = bx * 4u + (i & 3u), y = by * 4u + (i >> 2);
                    if (x >= image.width || y >= image.height)
                        continue;
                    const uint32_t *source = palette[(indices >> (i * 2u)) & 3u];
                    uint32_t a = source[3];
                    if (image.format == Format::BC2)
                        a = uint32_t((alphaBits >> (i * 4u)) & 15u) * 17u;
                    else if (image.format == Format::BC3)
                        a = alpha[(alphaBits >> (i * 3u)) & 7u];
                    uint8_t *pixel = out.data() + (size_t(y) * image.width + x) * 4u;
                    for (int c = 0; c < 3; ++c)
                        pixel[c] = static_cast<uint8_t>(source[c]);
                    pixel[3] = static_cast<uint8_t>(a);
                }
            }
        }
        image.data = std::move(out);
        image.format = Format::RGBA8;
        return true;
    }

    GSTexHash::LoadedTexture doubled(const std::vector<uint32_t> &rgba, uint32_t width, uint32_t height)
    {
        GSTexHash::LoadedTexture out;
        if (width == 0u || height == 0u || rgba.size() < size_t(width) * height)
            return out;
        out.width = width * 2u;
        out.height = height * 2u;
        out.data.resize(size_t(out.width) * out.height * 4u);
        const auto *source = reinterpret_cast<const uint8_t *>(rgba.data());
        for (uint32_t y = 0; y < out.height; ++y)
        {
            // Each new pixel sits a quarter of a pixel from its nearest original one: weights 3:1.
            const uint32_t nearY = y / 2u;
            const uint32_t farY = (y & 1u) ? std::min(nearY + 1u, height - 1u) : (nearY ? nearY - 1u : 0u);
            for (uint32_t x = 0; x < out.width; ++x)
            {
                const uint32_t nearX = x / 2u;
                const uint32_t farX = (x & 1u) ? std::min(nearX + 1u, width - 1u) : (nearX ? nearX - 1u : 0u);
                const auto at = [&](uint32_t px, uint32_t py, uint32_t c)
                { return uint32_t(source[(size_t(py) * width + px) * 4u + c]); };
                for (uint32_t c = 0; c < 4u; ++c)
                    out.data[(size_t(y) * out.width + x) * 4u + c] = static_cast<uint8_t>(
                        (9u * at(nearX, nearY, c) + 3u * at(farX, nearY, c) + 3u * at(nearX, farY, c) +
                         at(farX, farY, c) + 8u) / 16u);
            }
        }
        return out;
    }
}
