#pragma once

#include "runtime/gs/gs_texture_hash.h"

#include <cstdint>
#include <functional>
#include <vector>

// Textures a game override draws on before they are shown (a menu entry the game does not have, say).
// The guest's own copy stays as it is, so replacement packs keep matching it. A patch gets the pack's image
// when the pack has one, otherwise the game's own pixels at twice their size. Only the paraLLEl-GS renderer
// applies patches: check active() before relying on one.
namespace GSTexPatch
{
    // Edits an RGBA8 image in place (alpha as the game stores it: 0x80 is opaque). It may be called on a
    // loading thread, once for each palette the texture is used with.
    using Patch = std::function<void(GSTexHash::LoadedTexture &image)>;

    // Register before the renderer starts. texHash is the first part of the texture's file name.
    void add(uint64_t texHash, Patch patch);
    const Patch *find(uint64_t texHash);
    bool any();

    // Set by the renderer once it applies patches.
    void setActive(bool active);
    bool active();

    // Unpacks DXT1/3/5 to RGBA8 (an RGBA8 image is left alone). False for BC7 or short data.
    bool toRgba8(GSTexHash::LoadedTexture &image);
    // The game's own pixels at twice their size, smoothed as the GS would when drawing them that large.
    GSTexHash::LoadedTexture doubled(const std::vector<uint32_t> &rgba, uint32_t width, uint32_t height);
}
