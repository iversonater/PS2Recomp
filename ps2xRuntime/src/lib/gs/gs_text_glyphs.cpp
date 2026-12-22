#include "runtime/gs/gs_text_glyphs.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace
{
    constexpr uint32_t kAtlasColumns = 16;

    uint64_t fnv1a(const uint8_t *data, size_t size, uint64_t hash = 0xCBF29CE484222325ull)
    {
        for (size_t i = 0; i < size; ++i)
            hash = (hash ^ data[i]) * 0x100000001B3ull;
        return hash;
    }
}

bool GSTextGlyphs::load(const std::string &dirs)
{
    std::stringstream list(dirs);
    std::string dir;
    while (std::getline(list, dir, ';'))
    {
        if (dir.empty())
            continue;
        std::ifstream in(dir + "/text_glyphs.txt");
        if (!in)
            continue;
        uint32_t cellW = 0, cellH = 0, scale = 0;
        uint64_t clut = 0;
        std::unordered_map<uint64_t, uint32_t> glyphs;
        std::string line;
        while (std::getline(in, line))
        {
            std::istringstream fields(line);
            std::string key;
            fields >> key;
            if (key == "cell")
                fields >> cellW >> cellH >> scale;
            else if (key == "clut")
                fields >> std::hex >> clut;
            else if (key == "glyph")
            {
                uint64_t hash = 0;
                uint32_t index = 0;
                fields >> std::hex >> hash >> std::dec >> index;
                if (fields)
                    glyphs[hash] = index;
            }
        }
        GSTexHash::LoadedTexture atlas;
        if (cellW == 0u || cellH == 0u || scale == 0u || glyphs.empty() ||
            !GSTexHash::loadReplacement(dir + "/text_glyphs.png", atlas) ||
            atlas.format != GSTexHash::LoadedTexture::Format::RGBA8)
        {
            std::fprintf(stderr, "[text-glyphs] %s/text_glyphs.* unusable\n", dir.c_str());
            continue;
        }
        m_cellW = cellW;
        m_cellH = cellH;
        m_scale = scale;
        m_clut = clut;
        m_glyphs = std::move(glyphs);
        m_atlas = std::move(atlas);
        std::fprintf(stderr, "[text-glyphs] %zu HD letters from %s\n", m_glyphs.size(), dir.c_str());
        return true;
    }
    return false;
}

bool GSTextGlyphs::handles(const GSTexHash::Name &name, uint32_t width, uint32_t height) const
{
    return loaded() && name.clutHash == m_clut && width >= m_cellW && height >= m_cellH;
}

bool GSTextGlyphs::compose(const std::vector<uint32_t> &rgba, uint32_t width, uint32_t height,
                           GSTexHash::LoadedTexture &out, uint32_t &unknown) const
{
    unknown = 0;
    if (!loaded() || rgba.size() < size_t(width) * height)
        return false;
    const uint32_t s = m_scale, cw = m_cellW, ch = m_cellH;
    out.format = GSTexHash::LoadedTexture::Format::RGBA8;
    out.width = width * s;
    out.height = height * s;
    out.data.assign(size_t(out.width) * out.height * 4u, 0u);
    std::vector<uint32_t> cell(size_t(cw) * ch);
    for (uint32_t cy = 0; cy + ch <= height; cy += ch)
        for (uint32_t cx = 0; cx + cw <= width; cx += cw)
        {
            bool empty = true;
            for (uint32_t y = 0; y < ch; ++y)
                for (uint32_t x = 0; x < cw; ++x)
                {
                    const uint32_t p = rgba[size_t(cy + y) * width + cx + x];
                    cell[size_t(y) * cw + x] = p;
                    empty = empty && p == 0u;
                }
            if (empty)
                continue;
            const auto found = m_glyphs.find(fnv1a(reinterpret_cast<const uint8_t *>(cell.data()), cell.size() * 4u));
            if (found != m_glyphs.end())
            {
                const uint32_t ax = (found->second % kAtlasColumns) * cw * s, ay = (found->second / kAtlasColumns) * ch * s;
                if (ax + cw * s > m_atlas.width || ay + ch * s > m_atlas.height)
                    continue;
                for (uint32_t y = 0; y < ch * s; ++y)
                    std::memcpy(&out.data[(size_t(cy * s + y) * out.width + cx * s) * 4u],
                                &m_atlas.data[(size_t(ay + y) * m_atlas.width + ax) * 4u], size_t(cw) * s * 4u);
                continue;
            }
            ++unknown;
            for (uint32_t y = 0; y < ch * s; ++y)
                for (uint32_t x = 0; x < cw * s; ++x)
                    std::memcpy(&out.data[(size_t(cy * s + y) * out.width + cx * s + x) * 4u],
                                &cell[size_t(y / s) * cw + x / s], 4u);
        }
    return true;
}
