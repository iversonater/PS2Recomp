#pragma once

#include "runtime/gs/gs_texture_hash.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

// HD text by letter. Some games build each message as its own texture, copying letters from a font onto a
// fixed grid, so no texture pack can name every message. A text_glyphs.txt next to a replacement pack maps
// each letter cell (by the hash of its pixels) to an HD letter in text_glyphs.png; a message the pack does
// not have is then rebuilt at the pack's scale, letter by letter. Letters missing from the table keep their
// original pixels (scaled up), so a message is never shown wrong, at worst partly unsharpened.
//
// text_glyphs.txt:
//   cell <width> <height> <scale>     size of one letter cell in the game's texture, and the HD factor
//   clut <hex>                        palette hash of the message textures (as in the pack's file names)
//   glyph <hex> <index>               FNV-1a 64 of the cell's RGBA bytes -> letter <index> in the atlas
// text_glyphs.png holds the HD letters, 16 to a row, each width*scale by height*scale.
class GSTextGlyphs
{
public:
    // Loads <dir>/text_glyphs.txt and .png from the first of the ';'-separated dirs that has them.
    bool load(const std::string &dirs);
    bool loaded() const { return m_cellW != 0u; }
    bool handles(const GSTexHash::Name &name, uint32_t width, uint32_t height) const;
    // Builds the HD message from the original pixels. unknown counts the letter cells left original.
    bool compose(const std::vector<uint32_t> &rgba, uint32_t width, uint32_t height, GSTexHash::LoadedTexture &out,
                 uint32_t &unknown) const;

private:
    uint32_t m_cellW = 0, m_cellH = 0, m_scale = 0;
    uint64_t m_clut = 0;
    std::unordered_map<uint64_t, uint32_t> m_glyphs;
    GSTexHash::LoadedTexture m_atlas;
};
