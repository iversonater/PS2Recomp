#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

// A CPU copy of GS local memory that follows only what host uploads and local-to-local copies write
// (not drawing), kept in step with a GS that consumes the same GIF stream. process() hands the stream
// on in pieces so that the GS has consumed everything before each memory change when the change is
// applied, and nothing after it: a draw the GS makes while consuming a piece sees this copy exactly as
// the GS's own memory was for uploaded data. Used to name textures for replacement.
class GSShadowVram
{
public:
    using Forward = std::function<void(const uint8_t *data, size_t size)>;

    GSShadowVram();

    const uint8_t *data() const { return m_vram.data(); }

    // GIF data from path 1..3, whole qwords.
    void process(uint8_t path, const uint8_t *data, size_t size, const Forward &forward);
    // A register written outside GIF.
    void writeRegister(uint8_t reg, uint64_t value);

private:
    struct PathState
    {
        uint32_t nloop = 0;
        uint32_t nreg = 0;
        uint32_t regIndex = 0;
        uint64_t regs = 0;
        uint32_t flg = 0;
        uint32_t reglistWords = 0; // 64-bit words left in a REGLIST loop
    };

    void startTransfer(uint32_t dir);
    void localCopy();
    void imageBytes(const uint8_t *data, size_t size);
    void writePixel(uint32_t value);

    std::vector<uint8_t> m_vram;
    PathState m_paths[3];
    uint64_t m_bitbltbuf = 0, m_trxpos = 0, m_trxreg = 0;

    // Host-to-local transfer in progress.
    bool m_xferActive = false;
    uint32_t m_xferPsm = 0, m_xferBp = 0, m_xferBw = 0;
    uint32_t m_xferX0 = 0, m_xferY0 = 0, m_xferW = 0, m_xferH = 0;
    uint64_t m_xferPixel = 0, m_xferPixels = 0;
    uint32_t m_bitsPerPixel = 32;
    uint64_t m_carry = 0;
    uint32_t m_carryBits = 0;
};
