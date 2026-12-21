#include "gs_shadow_vram.h"

#include "runtime/gs/ps2_gs_memory.h"
#include "runtime/gs/gs_texture_hash.h"

#include <algorithm>
#include <cstring>

namespace
{
    constexpr uint32_t kVramBytes = 4u * 1024u * 1024u;

    uint64_t load64(const uint8_t *p)
    {
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    uint32_t bitsPerPixel(uint32_t psm)
    {
        switch (psm)
        {
        case 0x00: case 0x30: return 32; // CT32, Z32
        case 0x01: case 0x31: return 24; // CT24, Z24
        case 0x02: case 0x0A: case 0x32: case 0x3A: return 16;
        case 0x13: case 0x1B: return 8; // T8, T8H
        case 0x14: case 0x24: case 0x2C: return 4; // T4, T4HL, T4HH
        default: return 0;
        }
    }

    void writeTexel(uint8_t *vram, uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y, uint32_t v)
    {
        switch (psm)
        {
        case 0x00: GSMem::WriteCT32(vram, bp, bw, x, y, v); break;
        case 0x01: GSMem::WriteCT24(vram, bp, bw, x, y, v); break;
        case 0x02: GSMem::WriteCT16(vram, bp, bw, x, y, v); break;
        case 0x0A: GSMem::WriteCT16S(vram, bp, bw, x, y, v); break;
        case 0x13: GSMem::WriteP8(vram, bp, bw, x, y, v); break;
        case 0x1B: GSMem::WriteP8H(vram, bp, bw, x, y, v); break;
        case 0x14: GSMem::WriteP4(vram, bp, bw, x, y, v); break;
        case 0x24: GSMem::WriteP4HL(vram, bp, bw, x, y, v); break;
        case 0x2C: GSMem::WriteP4HH(vram, bp, bw, x, y, v); break;
        case 0x30: GSMem::WriteZ32(vram, bp, bw, x, y, v); break;
        case 0x31: GSMem::WriteZ24(vram, bp, bw, x, y, v); break;
        case 0x32: GSMem::WriteZ16(vram, bp, bw, x, y, v); break;
        case 0x3A: GSMem::WriteZ16S(vram, bp, bw, x, y, v); break;
        default: break;
        }
    }

    uint32_t readTexel(uint8_t *vram, uint32_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y)
    {
        switch (psm)
        {
        case 0x00: return GSMem::ReadCT32(vram, bp, bw, x, y);
        case 0x01: return GSMem::ReadCT24(vram, bp, bw, x, y);
        case 0x02: return GSMem::ReadCT16(vram, bp, bw, x, y);
        case 0x0A: return GSMem::ReadCT16S(vram, bp, bw, x, y);
        case 0x13: return GSMem::ReadP8(vram, bp, bw, x, y);
        case 0x1B: return GSMem::ReadP8H(vram, bp, bw, x, y);
        case 0x14: return GSMem::ReadP4(vram, bp, bw, x, y);
        case 0x24: return GSMem::ReadP4HL(vram, bp, bw, x, y);
        case 0x2C: return GSMem::ReadP4HH(vram, bp, bw, x, y);
        case 0x30: return GSMem::ReadZ32(vram, bp, bw, x, y);
        case 0x31: return GSMem::ReadZ24(vram, bp, bw, x, y);
        case 0x32: return GSMem::ReadZ16(vram, bp, bw, x, y);
        case 0x3A: return GSMem::ReadZ16S(vram, bp, bw, x, y);
        default: return 0;
        }
    }
}

GSShadowVram::GSShadowVram() : m_vram(kVramBytes, 0u)
{
}

void GSShadowVram::process(uint8_t path, const uint8_t *data, size_t size, const Forward &forward)
{
    if (path < 1u || path > 3u)
    {
        forward(data, size);
        return;
    }
    PathState &ps = m_paths[path - 1u];
    const size_t qwords = size / 16u;
    size_t segStart = 0;
    size_t q = 0;
    while (q < qwords)
    {
        const uint8_t *ptr = data + q * 16u;
        if (ps.nloop == 0u)
        {
            const uint64_t lo = load64(ptr);
            ps.nloop = static_cast<uint32_t>(lo & 0x7FFFu);
            ps.flg = static_cast<uint32_t>((lo >> 58) & 3u);
            ps.nreg = static_cast<uint32_t>((lo >> 60) & 0xFu);
            if (ps.nreg == 0u)
                ps.nreg = 16u;
            ps.regs = load64(ptr + 8);
            ps.regIndex = 0u;
            ps.reglistWords = ps.flg == 1u ? ps.nloop * ps.nreg : 0u;
            ++q;
            continue;
        }
        switch (ps.flg)
        {
        case 0: // PACKED
        {
            const uint32_t reg = static_cast<uint32_t>((ps.regs >> (4u * ps.regIndex)) & 0xFu);
            if (reg == 0xEu) // A+D
            {
                const uint8_t addr = ptr[8];
                const uint64_t value = load64(ptr);
                if (addr == 0x53u)
                {
                    // The GS acts on TRXDIR (a copy runs, an upload starts) where it sits in the stream.
                    forward(data + segStart, (q + 1u) * 16u - segStart);
                    segStart = (q + 1u) * 16u;
                }
                writeRegister(addr, value);
            }
            if (++ps.regIndex >= ps.nreg)
            {
                ps.regIndex = 0u;
                --ps.nloop;
            }
            ++q;
            break;
        }
        case 1: // REGLIST: two registers per qword, none of them A+D
        {
            const uint32_t words = std::min<uint32_t>(2u, ps.reglistWords);
            ps.reglistWords -= words;
            if (ps.reglistWords == 0u)
                ps.nloop = 0u;
            ++q;
            break;
        }
        default: // IMAGE
        {
            const size_t n = std::min<size_t>(ps.nloop, qwords - q);
            // Everything before the data reaches the GS first, then local memory changes.
            if (q * 16u > segStart)
                forward(data + segStart, q * 16u - segStart);
            segStart = q * 16u;
            imageBytes(ptr, n * 16u);
            ps.nloop -= static_cast<uint32_t>(n);
            q += n;
            break;
        }
        }
    }
    if (size > segStart)
        forward(data + segStart, size - segStart);
}

void GSShadowVram::writeRegister(uint8_t reg, uint64_t value)
{
    switch (reg)
    {
    case 0x50: m_bitbltbuf = value; break;
    case 0x51: m_trxpos = value; break;
    case 0x52: m_trxreg = value; break;
    case 0x53: startTransfer(static_cast<uint32_t>(value & 3u)); break;
    case 0x4C: // FRAME_1, FRAME_2: textures read from a render target are not dumped
    case 0x4D:
        if (GSTexHash::dumpEnabled())
            GSTexHash::noteFrameBuffer(static_cast<uint32_t>(value & 0x1FFu), static_cast<uint32_t>((value >> 16) & 0x3Fu),
                                       static_cast<uint32_t>((value >> 24) & 0x3Fu));
        break;
    default: break;
    }
}

void GSShadowVram::startTransfer(uint32_t dir)
{
    m_xferActive = false;
    m_carry = 0;
    m_carryBits = 0;
    if (dir == 2u)
    {
        localCopy();
        return;
    }
    if (dir != 0u)
        return;
    m_xferBp = static_cast<uint32_t>((m_bitbltbuf >> 32) & 0x3FFFu);
    m_xferBw = static_cast<uint32_t>((m_bitbltbuf >> 48) & 0x3Fu);
    m_xferPsm = static_cast<uint32_t>((m_bitbltbuf >> 56) & 0x3Fu);
    m_xferX0 = static_cast<uint32_t>((m_trxpos >> 32) & 0x7FFu);
    m_xferY0 = static_cast<uint32_t>((m_trxpos >> 48) & 0x7FFu);
    m_xferW = static_cast<uint32_t>(m_trxreg & 0xFFFu);
    m_xferH = static_cast<uint32_t>((m_trxreg >> 32) & 0xFFFu);
    m_bitsPerPixel = bitsPerPixel(m_xferPsm);
    m_xferPixel = 0;
    m_xferPixels = uint64_t(m_xferW) * m_xferH;
    m_xferActive = m_bitsPerPixel != 0u && m_xferPixels != 0u;
}

void GSShadowVram::imageBytes(const uint8_t *data, size_t size)
{
    if (!m_xferActive)
        return;
    const uint64_t mask = (m_bitsPerPixel == 32u) ? 0xFFFFFFFFull : ((1ull << m_bitsPerPixel) - 1ull);
    for (size_t i = 0; i < size && m_xferActive; ++i)
    {
        m_carry |= uint64_t(data[i]) << m_carryBits;
        m_carryBits += 8u;
        while (m_carryBits >= m_bitsPerPixel && m_xferActive)
        {
            writePixel(static_cast<uint32_t>(m_carry & mask));
            m_carry >>= m_bitsPerPixel;
            m_carryBits -= m_bitsPerPixel;
        }
    }
}

void GSShadowVram::writePixel(uint32_t value)
{
    const uint32_t x = (m_xferX0 + static_cast<uint32_t>(m_xferPixel % m_xferW)) & 2047u;
    const uint32_t y = (m_xferY0 + static_cast<uint32_t>(m_xferPixel / m_xferW)) & 2047u;
    writeTexel(m_vram.data(), m_xferPsm, m_xferBp, m_xferBw, x, y, value);
    if (++m_xferPixel >= m_xferPixels)
        m_xferActive = false;
}

void GSShadowVram::localCopy()
{
    const uint32_t sbp = static_cast<uint32_t>(m_bitbltbuf & 0x3FFFu);
    const uint32_t sbw = static_cast<uint32_t>((m_bitbltbuf >> 16) & 0x3Fu);
    const uint32_t spsm = static_cast<uint32_t>((m_bitbltbuf >> 24) & 0x3Fu);
    const uint32_t dbp = static_cast<uint32_t>((m_bitbltbuf >> 32) & 0x3FFFu);
    const uint32_t dbw = static_cast<uint32_t>((m_bitbltbuf >> 48) & 0x3Fu);
    const uint32_t dpsm = static_cast<uint32_t>((m_bitbltbuf >> 56) & 0x3Fu);
    const uint32_t ssax = static_cast<uint32_t>(m_trxpos & 0x7FFu);
    const uint32_t ssay = static_cast<uint32_t>((m_trxpos >> 16) & 0x7FFu);
    const uint32_t dsax = static_cast<uint32_t>((m_trxpos >> 32) & 0x7FFu);
    const uint32_t dsay = static_cast<uint32_t>((m_trxpos >> 48) & 0x7FFu);
    const uint32_t w = static_cast<uint32_t>(m_trxreg & 0xFFFu);
    const uint32_t h = static_cast<uint32_t>((m_trxreg >> 32) & 0xFFFu);
    if (!bitsPerPixel(spsm) || !bitsPerPixel(dpsm) || w == 0u || h == 0u)
        return;
    std::vector<uint32_t> pixels(size_t(w) * h);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
            pixels[size_t(y) * w + x] = readTexel(m_vram.data(), spsm, sbp, sbw, (ssax + x) & 2047u, (ssay + y) & 2047u);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
            writeTexel(m_vram.data(), dpsm, dbp, dbw, (dsax + x) & 2047u, (dsay + y) & 2047u, pixels[size_t(y) * w + x]);
}
