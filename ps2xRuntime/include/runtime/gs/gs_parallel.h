#pragma once

#include <cstdint>
#include <vector>

struct GSRegisters;

// GPU GS renderer: paraLLEl-GS (Vulkan compute, LGPL-3.0+, github.com/Arntzen-Software/parallel-gs).
// Built when CMake's PS2X_PARALLEL_GS_DIR names its source tree; chosen at run time with
// PS2X_GS_RENDERER=parallel (PS2X_GS_SSAA=1/2/4/8/16 picks super-sampling).
//
// It is fed the GIF packets in the order the GIF arbiter releases them and the display registers at
// each vblank, on a thread of its own; each scanned-out frame is copied back for presentation.
// The CPU renderer keeps running beside it for the frontend's bookkeeping.
namespace GSParallel
{
    // True when the renderer was built and chosen (decided once, at first call).
    bool enabled();

    // GIF packet from path 1..3, whole qwords, in arbiter order.
    void gifPacket(uint8_t path, const uint8_t *data, uint32_t sizeBytes);

    // A GS register written outside GIF (the HLE graphics library stubs write some directly).
    void registerWrite(uint8_t reg, uint64_t value);

    // A vblank: the display registers at that point, and the vblank count.
    void vsync(const GSRegisters &regs, uint64_t tick);

    // Latest scanned-out frame as RGBA8 rows, top first. False until the first one.
    // `serial` changes with every new frame. Pass back the serial last returned: `rgba` is only replaced
    // (by swapping buffers, not copying) when a newer frame exists, and keeps its contents otherwise.
    bool latestFrame(std::vector<uint8_t> &rgba, uint32_t &width, uint32_t &height, uint64_t &serial);

    void shutdown();
}
