#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct GSDrawState;

// Texture names compatible with PCSX2's texture dumping and replacement
// (GSTextureReplacements.cpp): <texture hash>[-<palette hash>]-<TEX0/TEXA bits>.png, where the texture
// hash is XXH3-64 over the texture's GS memory blocks (or its unswizzled texels for small and partial
// formats) and the palette hash is XXH3-64 over its 16 or 256 colours as 32-bit RGBA.
//
// PS2X_TEX_DUMP_DIR=<dir> writes every texture the game draws with to <dir>, once per name, as PCSX2
// would with "Dump Replaceable Textures" (direct and palette textures, no mipmaps). Runs on the GS
// thread, in stream order.
namespace GSTexHash
{
    struct Name
    {
        uint64_t texHash = 0;
        uint64_t clutHash = 0; // 0 for direct-colour formats
        uint32_t bits = 0;     // PSM | TW << 6 | TH << 10 | TA0 << 15 | AEM << 23 | TA1 << 24
        bool operator==(const Name &o) const { return texHash == o.texHash && clutHash == o.clutHash && bits == o.bits; }
    };

    bool dumpEnabled();

    // Anything that changes local memory other than drawing (uploads, local-to-local copies).
    void noteVramWrite();
    // A draw's frame buffer; textures read from recent frame buffers are not dumped (PCSX2 doesn't either).
    void noteFrameBuffer(uint32_t fbp, uint32_t fbw, uint32_t psm);

    // A textured draw. vram is the 4 MiB GS memory in its native layout; clut holds the palette expanded
    // to RGBA for indices 0..255 (CSA applied), or null for direct formats.
    void onTexturedDraw(const uint8_t *vram, const GSDrawState &state, const uint32_t *clut, uint64_t clutGeneration);

    // The name for a texture as it is in memory now.
    Name compute(const uint8_t *vram, const GSDrawState &state, const uint32_t *clut);

    // The same from raw TEX0 and TEXA register values, with the palette read from local memory.
    Name computeFromRegs(const uint8_t *vram, uint64_t tex0, uint64_t texa);

    // Dumps the texture TEX0/TEXA name (palette from local memory), if dumping is on and it is new.
    void dumpFromRegs(const uint8_t *vram, uint64_t tex0, uint64_t texa);
    // Decodes the texture TEX0/TEXA names to RGBA (the same pixels a dump writes). False for formats the
    // dumper does not handle or a palette that cannot be read.
    bool decodeFromRegs(const uint8_t *vram, uint64_t tex0, uint64_t texa, std::vector<uint32_t> &rgba,
                        uint32_t &width, uint32_t &height);
    struct NameHash
    {
        size_t operator()(const Name &n) const
        {
            return static_cast<size_t>(n.texHash ^ (n.clutHash * 0x9E3779B97F4A7C15ull) ^ (uint64_t(n.bits) << 17));
        }
    };

    // The palette an indexed texture uses, read from local memory at TEX0.CBP (CSM1 layouts only), as
    // RGBA8 the way PCSX2 hashes it. False for CSM2 or a non-indexed format.
    bool readClut(const uint8_t *vram, const GSDrawState &state, uint32_t *rgba256);

    // Replacement files in dir and its subfolders, by name (PCSX2 naming; region and mip files skipped).
    std::unordered_map<Name, std::string, NameHash> scanReplacements(const std::string &dir);

    struct LoadedTexture
    {
        enum class Format
        {
            RGBA8,
            BC1,
            BC2,
            BC3,
            BC7,
        };
        uint32_t width = 0, height = 0;
        Format format = Format::RGBA8;
        std::vector<uint8_t> data; // level 0 only
    };
    // Reads a PNG (or anything stb_image reads) or a DDS (DXT1/3/5, BC7).
    bool loadReplacement(const std::string &path, LoadedTexture &out);
}
