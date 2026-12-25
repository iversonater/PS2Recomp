#ifndef PS2_VU1_INLINE_H
#define PS2_VU1_INLINE_H

// The VU1 per-instruction-pair hot path, shared by the interpreter loop (VU1Interpreter::run) and
// by recompiled microcode, which calls execPair with a compile-time decoded pair.

#include "runtime/ps2_vu1.h"
#include "ps2_vu1_detail.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <emmintrin.h>

namespace vu1detail
{
    inline uint32_t lowestBit(uint32_t mask)
    {
#if defined(_MSC_VER)
        unsigned long index = 0;
        _BitScanForward(&index, mask);
        return static_cast<uint32_t>(index);
#else
        return static_cast<uint32_t>(__builtin_ctz(mask));
#endif
    }
}

namespace vu1detail
{
    // Clamp like normalizeOperand, four lanes at once: denormals to signed zero, Inf/NaN to signed max.
    PS2_FORCE_INLINE __m128 normalizeLanes(__m128 value)
    {
        const __m128i bits = _mm_castps_si128(value);
        const __m128i expMask = _mm_set1_epi32(0x7F800000);
        const __m128i exponent = _mm_and_si128(bits, expMask);
        const __m128i sign = _mm_and_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u)));
        const __m128i isZero = _mm_cmpeq_epi32(exponent, _mm_setzero_si128());
        const __m128i isMax = _mm_cmpeq_epi32(exponent, expMask);
        __m128i out = _mm_andnot_si128(_mm_or_si128(isZero, isMax), bits);
        out = _mm_or_si128(out, _mm_and_si128(isZero, sign));
        out = _mm_or_si128(out, _mm_and_si128(isMax, _mm_or_si128(sign, _mm_set1_epi32(0x7F7FFFFF))));
        return _mm_castsi128_ps(out);
    }

    // DEST bit 3 = x (lane 0) ... bit 0 = w (lane 3).
    PS2_FORCE_INLINE __m128 destMask(uint8_t dest)
    {
        return _mm_castsi128_ps(_mm_set_epi32((dest & 1u) ? -1 : 0, (dest & 2u) ? -1 : 0,
                                              (dest & 4u) ? -1 : 0, (dest & 8u) ? -1 : 0));
    }

    PS2_FORCE_INLINE void storeDest(float *dst, __m128 value, uint8_t dest)
    {
        const __m128 mask = destMask(dest);
        const __m128 old = _mm_loadu_ps(dst);
        _mm_storeu_ps(dst, _mm_or_ps(_mm_and_ps(mask, value), _mm_andnot_ps(mask, old)));
    }
}

PS2_FORCE_INLINE uint32_t VU1Interpreter::microAddressMask() const
{
    return m_unit == Unit::VU1 ? 0x3FFFu : 0x0FFFu;
}

PS2_FORCE_INLINE int32_t VU1Interpreter::readBranchVi(uint8_t reg) const
{
    if (reg == 0u)
        return 0;
    if (m_viBranchBackupValid &&
        m_viBranchBackupReg == reg)
    {
        return m_viBranchBackupValue;
    }
    return m_state.vi[reg];
}

PS2_FORCE_INLINE void VU1Interpreter::recordViWriteForBranch(uint8_t reg, int32_t oldValue)
{
    if (reg == 0u)
        return;
    m_viBranchBackupValue = oldValue;
    m_viBranchBackupReg = reg;
    m_viBranchBackupValid = true;
}

PS2_FORCE_INLINE void VU1Interpreter::applyDest(float *dst, const float *result, uint8_t dest)
{
    if (dest & 0x8u)
        dst[0] = result[0];
    if (dest & 0x4u)
        dst[1] = result[1];
    if (dest & 0x2u)
        dst[2] = result[2];
    if (dest & 0x1u)
        dst[3] = result[3];
}

PS2_FORCE_INLINE void VU1Interpreter::writeStore(uint32_t address, const uint32_t words[4], uint8_t laneMask)
{
    // Stores land one cycle after issue. Nothing reads VU memory within that cycle (one lower
    // op per pair, and PATH1 copies at the cycle boundary after the store's cycle), so write now.
    if (m_activeVuData && address + 16u <= m_activeVuDataSize)
        vu1detail::storeDest(reinterpret_cast<float *>(m_activeVuData + address),
                             _mm_loadu_ps(reinterpret_cast<const float *>(words)), laneMask);
}

// SSE path for the common upper ops when this pair's MAC/status flags are dead (m_flagsLive false):
// the same float operations as execUpper, lane by lane, so results are bit-identical. Returns false
// for anything it does not handle.
PS2_FORCE_INLINE bool VU1Interpreter::execUpperFast(uint32_t instr)
{
    const uint8_t dest = DEST(instr);
    const uint8_t ft = FT(instr);
    const uint8_t fs = FS(instr);
    uint32_t op = instr & 0x3Fu;
    bool toAcc = false;
    if (op >= 0x3Cu)
    {
        op = (instr & 3u) | ((instr >> 4) & 0x7Cu);
        // Special group: ADDA/SUBA/MADDA/MSUBA bc, MULA bc/q/i, the q/i forms and full forms.
        const bool accOp = op <= 0x0Fu || (op >= 0x18u && op <= 0x1Cu) || op == 0x1Eu ||
                           (op >= 0x20u && op <= 0x2Au) || (op >= 0x2Cu && op <= 0x2Eu);
        if (op == 0x2Fu || op == 0x30u)
            return true; // NOP
        if (op >= 0x10u && op <= 0x13u) // ITOF0/4/12/15: int -> float (MXCSR rounding), exact power-of-two divide
        {
            static const float kDivisors[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
            const __m128 converted = _mm_cvtepi32_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(m_state.vf[fs])));
            const __m128 value = op == 0x10u ? converted : _mm_div_ps(converted, _mm_set1_ps(kDivisors[op & 3u]));
            vu1detail::storeDest(m_state.vf[ft], value, dest);
            return true;
        }
        if (op >= 0x14u && op <= 0x17u) // FTOI0/4/12/15: truncate, saturating like vuFloatToInt
        {
            static const float kScales[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
            // Power-of-two scaling is exact in float, so it matches the double product, and float
            // overflow to +-Inf still saturates the same way.
            const __m128 scaled = _mm_mul_ps(vu1detail::normalizeLanes(_mm_loadu_ps(m_state.vf[fs])), _mm_set1_ps(kScales[op & 3u]));
            const __m128i truncated = _mm_cvttps_epi32(scaled); // out of range -> INT_MIN
            const __m128i positiveOverflow = _mm_castps_si128(_mm_cmpge_ps(scaled, _mm_set1_ps(2147483648.0f)));
            const __m128i value = _mm_or_si128(_mm_andnot_si128(positiveOverflow, truncated),
                                               _mm_and_si128(positiveOverflow, _mm_set1_epi32(0x7FFFFFFF)));
            vu1detail::storeDest(m_state.vf[ft], _mm_castsi128_ps(value), dest);
            return true;
        }
        if (op == 0x1Du) // ABS
        {
            const __m128 value = _mm_andnot_ps(_mm_castsi128_ps(_mm_set1_epi32(static_cast<int>(0x80000000u))),
                                               vu1detail::normalizeLanes(_mm_loadu_ps(m_state.vf[fs])));
            vu1detail::storeDest(m_state.vf[ft], value, dest);
            return true;
        }
        if (op == 0x1Fu) // CLIP: |x|, |y|, |z| against |w|, compared as ordered integers
        {
            uint32_t wBits = 0u;
            std::memcpy(&wBits, &m_state.vf[ft][3], sizeof(wBits));
            const __m128i limit = _mm_set1_epi32((wBits & 0x7F800000u) != 0u ? static_cast<int32_t>(wBits & 0x7FFFFFFFu) : 0x007FFFFF);
            const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(m_state.vf[fs]));
            const __m128i flipped = _mm_xor_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u)));
            static constexpr uint8_t kSpread[8] = {0x00u, 0x01u, 0x04u, 0x05u, 0x10u, 0x11u, 0x14u, 0x15u};
            const int above = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(bits, limit))) & 7;
            const int below = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(flipped, limit))) & 7;
            queueClip(kSpread[above] | (static_cast<uint32_t>(kSpread[below]) << 1));
            return true;
        }
        if (!accOp)
            return false;
        toAcc = true;
    }
    else if (op >= 0x30u)
    {
        return false;
    }
    m_currentUpperInstruction = instr;

    const __m128 vs = vu1detail::normalizeLanes(_mm_loadu_ps(m_state.vf[fs]));
    const __m128 vt = vu1detail::normalizeLanes(_mm_loadu_ps(m_state.vf[ft]));
    const __m128 acc = vu1detail::normalizeLanes(_mm_loadu_ps(m_state.acc));
    __m128 other;
    if (op <= 0x1Bu)
        other = _mm_set1_ps(normalizeOperand(m_state.vf[ft][op & 3u]));
    else if (op >= 0x28u)
        other = vt;
    else if (op == 0x1Cu || op == 0x20u || op == 0x21u || op == 0x24u || op == 0x25u)
        other = _mm_set1_ps(normalizeOperand(m_state.q));
    else
        other = _mm_set1_ps(normalizeOperand(m_state.i));

    __m128 result;
    __m128 left = vs, right = other; // product operands, for the flags
    bool productSum = false;
    bool fmac = true;
    switch (op)
    {
    case 0x00: case 0x01: case 0x02: case 0x03: // ADDbc
    case 0x20: case 0x22:                       // ADDq, ADDi
    case 0x28:                                  // ADD
        result = _mm_add_ps(vs, other);
        break;
    case 0x04: case 0x05: case 0x06: case 0x07: // SUBbc
    case 0x24: case 0x26:                       // SUBq, SUBi
    case 0x2C:                                  // SUB
        result = _mm_sub_ps(vs, other);
        break;
    case 0x08: case 0x09: case 0x0A: case 0x0B: // MADDbc
    case 0x21: case 0x23:                       // MADDq, MADDi
    case 0x29:                                  // MADD
        result = _mm_add_ps(acc, _mm_mul_ps(vs, other));
        productSum = true;
        break;
    case 0x0C: case 0x0D: case 0x0E: case 0x0F: // MSUBbc
    case 0x25: case 0x27:                       // MSUBq, MSUBi
    case 0x2D:                                  // MSUB
        result = _mm_sub_ps(acc, _mm_mul_ps(vs, other));
        productSum = true;
        break;
    case 0x18: case 0x19: case 0x1A: case 0x1B: // MULbc
    case 0x1C: case 0x1E:                       // MULq, MULi
    case 0x2A:                                  // MUL
        result = _mm_mul_ps(vs, other);
        break;
    case 0x10: case 0x11: case 0x12: case 0x13: // MAXbc
    case 0x1D:                                  // MAXi
    case 0x2B:                                  // MAX
        if (toAcc)
            return false;
        result = _mm_max_ps(vs, other); // (vs > other) ? vs : other
        fmac = false;
        break;
    case 0x14: case 0x15: case 0x16: case 0x17: // MINIbc
    case 0x1F:                                  // MINIi
    case 0x2F:                                  // MINI
        if (toAcc)
            return false;
        result = _mm_min_ps(vs, other); // (vs < other) ? vs : other
        fmac = false;
        break;
    case 0x2E: // OPMSUB / OPMULA: xyz cross terms, w = 0
    {
        left = _mm_shuffle_ps(vs, vs, _MM_SHUFFLE(3, 0, 2, 1));
        right = _mm_shuffle_ps(vt, vt, _MM_SHUFFLE(3, 1, 0, 2));
        const __m128 product = _mm_mul_ps(left, right);
        result = toAcc ? product : _mm_sub_ps(acc, product);
        productSum = !toAcc;
        result = _mm_and_ps(result, _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1)));
        break;
    }
    default:
        return false;
    }

    if (fmac)
    {
        if (m_flagsLive)
        {
            if (dest == 0u)
                return true;
            if (queueFmacFlagsFast(result, left, right, productSum, dest))
            {
                vu1detail::storeDest(toAcc ? m_state.acc : m_state.vf[FD(instr)], result, dest);
                return true;
            }
            alignas(16) float lanes[4];
            _mm_store_ps(lanes, result);
            if (toAcc)
                applyFmacDestAcc(lanes, dest);
            else
                applyFmacDest(m_state.vf[FD(instr)], lanes, dest);
            return true;
        }
        result = vu1detail::normalizeLanes(result);
    }
    vu1detail::storeDest(toAcc ? m_state.acc : m_state.vf[FD(instr)], result, dest);
    return true;
}

PS2_FORCE_INLINE void VU1Interpreter::advanceOneCycle()
{
    ++m_cycle;
    // LSU commits become visible at the cycle boundary before PATH1 consumes
    // its next qword from VU memory.
    commitReadyPipelines();
    progressXgkick();
}

PS2_FORCE_INLINE void VU1Interpreter::execLowerHot(uint8_t lowerKind, uint32_t instr, uint32_t upperInstr, uint8_t *vuData,
                                                uint32_t dataSize, GS &gs, PS2Memory *memory)
{
    switch (lowerKind)
    {
    case LowerNop:
        return;
    case LowerLqi: // same as execLower's LQI
    {
        const uint8_t vfT = FT(instr), viS = VIS(instr), dest = DEST(instr);
        const uint32_t addr = ((static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[viS])) * 16u)) & (dataSize - 1u);
        if (addr + 16u <= dataSize)
        {
            float tmp[4];
            std::memcpy(tmp, vuData + addr, 16);
            applyDest(m_state.vf[vfT], tmp, dest);
        }
        if (viS != 0u)
            m_state.vi[viS] = static_cast<int16_t>(m_state.vi[viS] + 1);
        return;
    }
    case LowerSqi: // same as execLower's SQI
    {
        const uint8_t vfS = FS(instr), viT = VIT(instr), dest = DEST(instr);
        const uint32_t addr = ((static_cast<uint32_t>(static_cast<uint16_t>(m_state.vi[viT])) * 16u)) & (dataSize - 1u);
        if (addr + 16u <= dataSize)
        {
            uint32_t words[4];
            std::memcpy(words, m_state.vf[vfS], sizeof(words));
            writeStore(addr, words, dest);
        }
        if (viT != 0u)
            m_state.vi[viT] = static_cast<int16_t>(m_state.vi[viT] + 1);
        return;
    }
    default:
        execLower(instr, vuData, dataSize, gs, memory, upperInstr);
        return;
    }
}

PS2_FORCE_INLINE uint64_t VU1Interpreter::calculatePairReadyCycle(const DecodedInstructionPair &decoded) const
{
    uint64_t ready = m_cycle;
    bool vfPending = false;
    for (uint32_t index = 0; index < decoded.vfReadRegCount; ++index)
        vfPending |= m_vfRegReady[decoded.vfReadRegs[index]] > m_cycle;
    if (vfPending)
    {
        const uint64_t *vfReady = m_vfReady[0].data();
        for (uint32_t index = 0; index < decoded.vfReadCount; ++index)
            ready = std::max(ready, vfReady[decoded.vfReadFlat[index]]);
    }
    for (uint32_t mask = decoded.viReadMask; mask != 0u; mask &= mask - 1u)
        ready = std::max(ready, m_viReady[vu1detail::lowestBit(mask)]);
    for (uint32_t mask = decoded.accReadLanes; mask != 0u; mask &= mask - 1u)
        ready = std::max(ready, m_accReady[3u - vu1detail::lowestBit(mask)]);

    if (decoded.lowerUsage.pipeline == PipelineFdiv && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.pipeline == PipelineEfu)
        ready = std::max(ready, m_efuResourceReady);
    if (decoded.lowerUsage.waitQ && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.waitP)
    {
        for (const ScalarPipelineEntry &entry : m_efu)
            if (entry.valid)
                ready = std::max(ready, entry.readyCycle);
    }
    if (decoded.lowerUsage.pipeline == PipelineXgkick && m_xgkick.active)
        ready = std::max(ready, m_cycle + 1u);
    return ready;
}

PS2_FORCE_INLINE void VU1Interpreter::markPairWrites(const DecodedInstructionPair &decoded)
{
    uint64_t *vfReady = m_vfReady[0].data();
    for (uint32_t index = 0; index < decoded.vfWriteCount; ++index)
    {
        const uint64_t ready = m_cycle + decoded.vfWriteLatency[index];
        const uint32_t flat = decoded.vfWriteFlat[index];
        vfReady[flat] = ready;
        uint64_t &regReady = m_vfRegReady[flat >> 2];
        regReady = std::max(regReady, ready);
    }

    if (const uint32_t viWrite = decoded.lowerUsage.viWrite & 0xFFFEu; viWrite != 0u)
    {
        const uint64_t viReady = m_cycle + (decoded.lowerUsage.viLatency != 0u ? decoded.lowerUsage.viLatency : decoded.lowerUsage.latency);
        for (uint32_t mask = viWrite; mask != 0u; mask &= mask - 1u)
            m_viReady[vu1detail::lowestBit(mask)] = viReady;
    }
    for (uint32_t mask = decoded.upperUsage.accWrite & 0xFu; mask != 0u; mask &= mask - 1u)
        m_accReady[3u - vu1detail::lowestBit(mask)] = m_cycle + kAccForwardLatency;
}


// One instruction pair: wait for its operands, execute it, advance one cycle. Returns
// kPairContinue, kPairEnded (the program ended) or kPairBudget (cycle budget used up first).
PS2_FORCE_INLINE int VU1Interpreter::execPair(const DecodedInstructionPair &decoded, uint64_t budgetEnd,
                                           uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory,
                                           uint32_t codeSize)
{
    uint64_t readyCycle = calculatePairReadyCycle(decoded);
    while (readyCycle > m_cycle)
    {
        if (readyCycle >= budgetEnd)
        {
            advanceTo(budgetEnd);
            break;
        }
        advanceTo(readyCycle);
        readyCycle = calculatePairReadyCycle(decoded);
    }
    if (m_cycle >= budgetEnd)
        return kPairBudget;

    const uint8_t writtenVi = decoded.writtenVi;
    const int32_t oldVi = m_state.vi[writtenVi];

    if (decoded.iBit)
    {
        if (!execUpperFast(decoded.upper)) execUpper(decoded.upper);
        float immediate = 0.0f;
        std::memcpy(&immediate, &decoded.lower, sizeof(immediate));
        m_state.i = normalizeOperand(immediate);
    }
    else if (decoded.upperVfShadowReg != 0u)
    {
        float oldVf[4]{};
        float upperVf[4]{};
        std::memcpy(oldVf, m_state.vf[decoded.upperVfShadowReg], sizeof(oldVf));
        if (!execUpperFast(decoded.upper)) execUpper(decoded.upper);
        std::memcpy(upperVf, m_state.vf[decoded.upperVfShadowReg], sizeof(upperVf));
        std::memcpy(m_state.vf[decoded.upperVfShadowReg], oldVf, sizeof(oldVf));
        execLowerHot(decoded.lowerKind, decoded.lower, decoded.upper, vuData, dataSize, gs, memory);
        std::memcpy(m_state.vf[decoded.upperVfShadowReg], upperVf, sizeof(upperVf));
    }
    else
    {
        if (!execUpperFast(decoded.upper)) execUpper(decoded.upper);
        // vf0 is constant. Microcode uses it as a discard destination to keep
        // only the MAC flags, so the lower instruction must still read (0,0,0,1).
        m_state.vf[0][0] = 0.0f;
        m_state.vf[0][1] = 0.0f;
        m_state.vf[0][2] = 0.0f;
        m_state.vf[0][3] = 1.0f;
        execLowerHot(decoded.lowerKind, decoded.lower, decoded.upper, vuData, dataSize, gs, memory);
    }

    m_viBranchBackupValid = false;

    // VF, ACC and VI results are written immediately: every read of them stalls (calculatePairReadyCycle)
    // until the writer's ready cycle (markPairWrites), so a queued write would already be committed.
    // Branches that read a VI written by the previous pair get the old value via recordViWriteForBranch.
    if (writtenVi != 0u)
        m_state.vi[writtenVi] = static_cast<int16_t>(m_state.vi[writtenVi]);

    markPairWrites(decoded);
    if (writtenVi != 0u && decoded.lowerUsage.delaysNextBranchRead)
        recordViWriteForBranch(writtenVi, oldVi);

    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;
    m_state.vi[0] = 0;

    advancePc(codeSize);
    const bool programEnded = applyEndBits(decoded.eBit, decoded.dBit, decoded.tBit,
                                           decoded.lowerUsage.pipeline == PipelineBranch);
    advanceOneCycle();
    return programEnded ? kPairEnded : kPairContinue;
}

PS2_FORCE_INLINE void VU1Interpreter::advancePc(uint32_t codeSize)
{
    uint32_t nextPc = m_state.pc + 8u;
    if (nextPc >= codeSize)
        nextPc = 0u;
    m_state.pc = nextPc;

    if (m_state.branchPending)
    {
        if (m_state.branchDelay == 0u)
        {
            m_state.pc = m_state.branchTarget & microAddressMask();
            m_state.branchPending = false;
        }
        else
        {
            --m_state.branchDelay;
        }
    }
}

// The E/D/T bits of the pair just executed and a pending end or halt. Returns true when the program
// ends with this pair.
PS2_FORCE_INLINE bool VU1Interpreter::applyEndBits(bool eBit, bool dBit, bool tBit, bool branchPair)
{
    bool programEnded = false;
    const bool dHalt = dBit && m_state.dBitEnabled;
    const bool tHalt = tBit && m_state.tBitEnabled;
    const bool haltBit = dHalt || tHalt;
    const bool haltBranch = haltBit && branchPair;

    if (!(m_state.haltAfterDelaySlot | m_state.ebit | haltBit | eBit))
    {
        // Common case: no end or halt this pair.
    }
    else if (m_state.haltAfterDelaySlot)
    {
        m_state.stoppedByD = m_pendingHaltD;
        m_state.stoppedByT = m_pendingHaltT;
        programEnded = true;
    }
    else if (m_state.ebit)
        programEnded = true;
    else if (haltBit && !haltBranch)
    {
        m_state.stoppedByD = dHalt;
        m_state.stoppedByT = tHalt;
        programEnded = true;
    }
    else if (eBit)
        m_state.ebit = true;
    else if (haltBranch)
    {
        m_state.haltAfterDelaySlot = true;
        m_pendingHaltD = dHalt;
        m_pendingHaltT = tHalt;
    }
    return programEnded;
}

// Building blocks for recompiled microcode. A generated program holds one constexpr decoded pair
// per instruction pair, a function per straight run of pairs, and one per chunk that enters them.
struct VU1CompiledAccess
{
    using Pair = VU1Interpreter::DecodedInstructionPair;
    using Usage = VU1Interpreter::InstructionUsage;
    using VfAccess = VU1Interpreter::VfAccess;
    using Pipeline = VU1Interpreter::Pipeline;
    static constexpr int kContinue = VU1Interpreter::kPairContinue;
    static constexpr int kEnded = VU1Interpreter::kPairEnded;
    static constexpr int kBudget = VU1Interpreter::kPairBudget;
    static constexpr int kFallback = VU1Interpreter::kCompiledFallback;
    static constexpr int kRedispatch = -1; // the pc left the chunk
    static constexpr uint32_t kChunkPairs = VU1Interpreter::kCompiledChunkPairs;
    static constexpr uint32_t kCompiledCodeSize = VU1Interpreter::kMaxDecodedPairs * 8u;
    static constexpr uint32_t kCompiledDataSize = 0x4000u; // run() uses compiled code only with VU1's 16 KiB of data

    // Region pair index loaded at the current pc (-1 if none). Generated code is addressed by it:
    // compiled code goes on to the next region pair only if that is what is loaded at the next pc.
    static PS2_FORCE_INLINE int32_t regionPair(const VU1Interpreter &vu)
    {
        const uint32_t pc = vu.m_state.pc;
        return (pc & 7u) == 0u ? vu.m_pairRegion[pc >> 3] : -1;
    }
    // The same after a pair ran in compiled code: its pc is pair-aligned (setPc, branch targets).
    static PS2_FORCE_INLINE int32_t nextRegionPair(const VU1Interpreter &vu) { return vu.m_pairRegion[vu.m_state.pc >> 3]; }

    // For the generator: the decoded pairs (flag liveness included) the interpreter uses for an image.
    static std::vector<Pair> decodeImage(const uint8_t *code, uint32_t codeSize);

    // A whole pair the generic way, with the interpreter loop's checks (out of line: rare pairs).
    static PS2_NOINLINE int generic(VU1Interpreter &vu, const Pair &d, uint64_t budgetEnd, uint8_t *vuData,
                                            uint32_t dataSize, GS &gs, PS2Memory *memory, uint32_t codeSize)
    {
        if (vu.m_cycle >= budgetEnd || vu.m_stopRequested)
            return kBudget;
        vu.m_flagsLive = vu.m_decodedCodeCache[vu.m_state.pc >> 3].flagsLive; // d's may come from another image
        return vu.execPair(d, budgetEnd, vuData, dataSize, gs, memory, codeSize);
    }

    // Specialized pairs: the steps of execPair in its order, with the pair's fields as constants.
    // Conservative operand-pending tests; stall() then computes the exact ready cycle.
    static PS2_FORCE_INLINE bool vfBusy(const VU1Interpreter &vu, uint32_t reg) { return vu.m_vfRegReady[reg] > vu.m_cycle; }
    static PS2_FORCE_INLINE bool viBusy(const VU1Interpreter &vu, uint32_t reg) { return vu.m_viReady[reg] > vu.m_cycle; }
    // execPair's stall loop. False when the cycle budget ran out.
    static PS2_NOINLINE bool stall(VU1Interpreter &vu, const Pair &d, uint64_t budgetEnd)
    {
        uint64_t readyCycle = vu.calculatePairReadyCycle(d);
        while (readyCycle > vu.m_cycle)
        {
            if (readyCycle >= budgetEnd)
            {
                vu.advanceTo(budgetEnd);
                break;
            }
            vu.advanceTo(readyCycle);
            readyCycle = vu.calculatePairReadyCycle(d);
        }
        return vu.m_cycle < budgetEnd;
    }
    static PS2_FORCE_INLINE int32_t vi(const VU1Interpreter &vu, uint32_t reg) { return vu.m_state.vi[reg]; }
    static PS2_FORCE_INLINE void upper(VU1Interpreter &vu, uint32_t instr)
    {
        if (!vu.execUpperFast(instr))
            vu.execUpper(instr);
    }
    static PS2_FORCE_INLINE void setI(VU1Interpreter &vu, uint32_t normalizedBits)
    {
        std::memcpy(&vu.m_state.i, &normalizedBits, sizeof(normalizedBits));
    }
    static PS2_FORCE_INLINE void vf0(VU1Interpreter &vu)
    {
        _mm_storeu_ps(vu.m_state.vf[0], _mm_setr_ps(0.0f, 0.0f, 0.0f, 1.0f));
    }
    static PS2_FORCE_INLINE void lower(VU1Interpreter &vu, uint8_t kind, uint32_t instr, uint32_t upperInstr, uint8_t *vuData,
                                    uint32_t dataSize, GS &gs, PS2Memory *memory)
    {
        vu.execLowerHot(kind, instr, upperInstr, vuData, dataSize, gs, memory);
    }
    static PS2_FORCE_INLINE void afterExec(VU1Interpreter &vu, uint32_t writtenVi)
    {
        vu.m_viBranchBackupValid = false;
        if (writtenVi != 0u)
            vu.m_state.vi[writtenVi] = static_cast<int16_t>(vu.m_state.vi[writtenVi]);
    }
    static PS2_FORCE_INLINE void viWrite(VU1Interpreter &vu, uint32_t reg, uint32_t latency) { vu.m_viReady[reg] = vu.m_cycle + latency; }
    static PS2_FORCE_INLINE void recordVi(VU1Interpreter &vu, uint32_t reg, int32_t oldVi) { vu.recordViWriteForBranch(static_cast<uint8_t>(reg), oldVi); }
    // Generated code resets vf0/vi0 only after pairs that write them, so it starts only when they hold
    // their constant values (the interpreter restores them after every pair).
    static PS2_FORCE_INLINE bool constantRegsIntact(const VU1Interpreter &vu)
    {
        return vu.m_state.vi[0] == 0 && vu.m_state.vf[0][0] == 0.0f && vu.m_state.vf[0][1] == 0.0f &&
               vu.m_state.vf[0][2] == 0.0f && vu.m_state.vf[0][3] == 1.0f &&
               !std::signbit(vu.m_state.vf[0][0]) && !std::signbit(vu.m_state.vf[0][1]) && !std::signbit(vu.m_state.vf[0][2]);
    }
    static PS2_FORCE_INLINE void advance(VU1Interpreter &vu) { vu.advanceOneCycle(); }

    // Straight runs of specialized pairs. runReady makes the checks execPair makes for every pair once for
    // the whole run: its pairs are loaded in a row, the cycle budget covers it, and no branch, end or stop
    // is pending. Inside the run only stalls can use more cycles, so those check the budget again.
    static PS2_FORCE_INLINE bool runReady(const VU1Interpreter &vu, uint64_t budgetEnd, uint32_t pairs)
    {
        return vu.m_pairRun[vu.m_state.pc >> 3] >= pairs && budgetCovers(vu, budgetEnd, pairs) &&
               !(vu.m_state.branchPending | vu.m_state.haltAfterDelaySlot | vu.m_state.ebit | vu.m_stopRequested);
    }
    static PS2_FORCE_INLINE bool budgetCovers(const VU1Interpreter &vu, uint64_t budgetEnd, uint32_t pairs)
    {
        return vu.m_cycle + pairs < budgetEnd;
    }
    static PS2_FORCE_INLINE uint32_t pairIndex(const VU1Interpreter &vu) { return vu.m_state.pc >> 3; }
    // The pc is only kept up to date where something reads it: branches, stalls and the end of the run.
    static PS2_FORCE_INLINE void setPc(VU1Interpreter &vu, uint32_t pair) { vu.m_state.pc = (pair * 8u) & (kCompiledCodeSize - 1u); }
    static PS2_FORCE_INLINE void flagsLiveAt(VU1Interpreter &vu, uint32_t pair) { vu.m_flagsLive = vu.m_pairFlagsLive[pair] != 0u; }
    static PS2_FORCE_INLINE void clearViBackup(VU1Interpreter &vu) { vu.m_viBranchBackupValid = false; }
    static PS2_FORCE_INLINE bool fdivBusy(const VU1Interpreter &vu) { return vu.m_fdiv.valid; }
    static PS2_FORCE_INLINE bool efuBusy(const VU1Interpreter &vu) { return vu.m_efuResourceReady > vu.m_cycle; }
    static PS2_FORCE_INLINE bool efuPending(const VU1Interpreter &vu) { return vu.m_efuMask != 0u; }
    static PS2_FORCE_INLINE bool xgkickBusy(const VU1Interpreter &vu) { return vu.m_xgkick.active; }
    // Marks lanes of a VF register (bit n = lane n) pending until the write's latency has passed.
    static PS2_FORCE_INLINE void vfWriteLanes(VU1Interpreter &vu, uint32_t reg, uint32_t lanes, uint32_t latency)
    {
        const uint64_t ready = vu.m_cycle + latency;
        uint64_t *laneReady = vu.m_vfReady[reg].data();
        for (uint32_t lane = 0; lane < 4u; ++lane)
            if ((lanes & (1u << lane)) != 0u)
                laneReady[lane] = ready;
        uint64_t &regReady = vu.m_vfRegReady[reg];
        regReady = std::max(regReady, ready);
    }
    static PS2_FORCE_INLINE __m128 loadVf(const VU1Interpreter &vu, uint32_t reg) { return _mm_loadu_ps(vu.m_state.vf[reg]); }
    static PS2_FORCE_INLINE void storeVf(VU1Interpreter &vu, uint32_t reg, __m128 value) { _mm_storeu_ps(vu.m_state.vf[reg], value); }
    // After a branch pair: the next pair is its delay slot (what advancePc leaves behind).
    static PS2_FORCE_INLINE void enterDelaySlot(VU1Interpreter &vu) { vu.m_state.branchDelay = 0; }
    // After the delay slot, with the pc already at the fallthrough pair.
    static PS2_FORCE_INLINE void leaveDelaySlot(VU1Interpreter &vu)
    {
        if (vu.m_state.branchPending)
        {
            vu.m_state.pc = vu.m_state.branchTarget & vu.microAddressMask();
            vu.m_state.branchPending = false;
        }
    }

    // Common lower ops, shared by execLower and generated code (where instr is a constant).
    static PS2_FORCE_INLINE uint32_t lsuAddress(const VU1Interpreter &vu, uint8_t base, int16_t imm, uint32_t dataSize)
    {
        return (((uint32_t)(int32_t)(vu.m_state.vi[base] + imm)) * 16u) & (dataSize - 1);
    }
    static PS2_FORCE_INLINE void lq(VU1Interpreter &vu, uint32_t instr, uint8_t *vuData, uint32_t dataSize)
    {
        const uint32_t addr = lsuAddress(vu, VIS(instr), IMM11(instr), dataSize);
        if (addr + 16 <= dataSize)
        {
            float tmp[4];
            std::memcpy(tmp, vuData + addr, 16);
            vu.applyDest(vu.m_state.vf[FT(instr)], tmp, (instr >> 21) & 0xF);
        }
    }
    static PS2_FORCE_INLINE void sq(VU1Interpreter &vu, uint32_t instr, uint8_t *vuData, uint32_t dataSize)
    {
        (void)vuData;
        const uint32_t addr = lsuAddress(vu, VIT(instr), IMM11(instr), dataSize);
        if (addr + 16 <= dataSize)
        {
            uint32_t words[4]{};
            std::memcpy(words, vu.m_state.vf[FS(instr)], sizeof(words));
            vu.writeStore(addr, words, (instr >> 21) & 0xF);
        }
    }
    static PS2_FORCE_INLINE void ilw(VU1Interpreter &vu, uint32_t instr, uint8_t *vuData, uint32_t dataSize)
    {
        const uint8_t it = VIT(instr);
        const uint8_t dest = (instr >> 21) & 0xF;
        const uint32_t addr = lsuAddress(vu, VIS(instr), IMM11(instr), dataSize);
        if (addr + 16 <= dataSize)
        {
            const int comp = (dest & 0x8) ? 0 : (dest & 0x4) ? 1 : (dest & 0x2) ? 2 : 3;
            uint32_t v;
            std::memcpy(&v, vuData + addr + comp * 4, 4);
            if (it != 0)
                vu.m_state.vi[it] = (int32_t)(int16_t)(v & 0xFFFF);
        }
    }
    static PS2_FORCE_INLINE void isw(VU1Interpreter &vu, uint32_t instr, uint8_t *vuData, uint32_t dataSize)
    {
        (void)vuData;
        const uint32_t addr = lsuAddress(vu, VIS(instr), IMM11(instr), dataSize);
        if (addr + 16 <= dataSize)
        {
            const uint32_t val = static_cast<uint32_t>(static_cast<uint16_t>(vu.m_state.vi[VIT(instr)] & 0xFFFF));
            const uint32_t words[4] = {val, val, val, val};
            vu.writeStore(addr, words, (instr >> 21) & 0xF);
        }
    }
    static PS2_FORCE_INLINE int16_t imm15(uint32_t instr) { return (int16_t)(instr & 0x7FF) | ((instr >> 10) & 0x7800); }
    static PS2_FORCE_INLINE void iaddiu(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (const uint8_t it = VIT(instr); it != 0)
            vu.m_state.vi[it] = (int16_t)(vu.m_state.vi[VIS(instr)] + imm15(instr));
    }
    static PS2_FORCE_INLINE void isubiu(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (const uint8_t it = VIT(instr); it != 0)
            vu.m_state.vi[it] = (int16_t)(vu.m_state.vi[VIS(instr)] - imm15(instr));
    }
    static PS2_FORCE_INLINE void iadd(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (const uint8_t d = VID(instr); d != 0)
            vu.m_state.vi[d] = (int16_t)(vu.m_state.vi[VIS(instr)] + vu.m_state.vi[VIT(instr)]);
    }
    static PS2_FORCE_INLINE void isub(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (const uint8_t d = VID(instr); d != 0)
            vu.m_state.vi[d] = (int16_t)(vu.m_state.vi[VIS(instr)] - vu.m_state.vi[VIT(instr)]);
    }
    static PS2_FORCE_INLINE void iand(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (const uint8_t d = VID(instr); d != 0)
            vu.m_state.vi[d] = vu.m_state.vi[VIS(instr)] & vu.m_state.vi[VIT(instr)];
    }
    static PS2_FORCE_INLINE void ior(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (const uint8_t d = VID(instr); d != 0)
            vu.m_state.vi[d] = vu.m_state.vi[VIS(instr)] | vu.m_state.vi[VIT(instr)];
    }
    static PS2_FORCE_INLINE void branchTo(VU1Interpreter &vu, uint32_t target)
    {
        vu.m_state.branchPending = true;
        vu.m_state.branchTarget = target;
        vu.m_state.branchDelay = 1;
    }
    static PS2_FORCE_INLINE uint32_t relativeTarget(const VU1Interpreter &vu, uint32_t instr)
    {
        const int16_t imm = IMM11(instr);
        return (vu.m_state.pc + 8 + imm * 8) & vu.microAddressMask();
    }
    static PS2_FORCE_INLINE void b(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t) { branchTo(vu, relativeTarget(vu, instr)); }
    static PS2_FORCE_INLINE void bal(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        const uint32_t target = relativeTarget(vu, instr);
        if (const uint8_t it = VIT(instr); it != 0)
            vu.m_state.vi[it] = (int32_t)((vu.m_state.pc + 16) / 8);
        branchTo(vu, target);
    }
    static PS2_FORCE_INLINE void jr(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        branchTo(vu, ((uint32_t)(uint16_t)vu.readBranchVi(VIS(instr)) * 8u) & vu.microAddressMask());
    }
    static PS2_FORCE_INLINE void jalr(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        const uint32_t target = ((uint32_t)(uint16_t)vu.readBranchVi(VIS(instr)) * 8u) & vu.microAddressMask();
        if (const uint8_t it = VIT(instr); it != 0)
            vu.m_state.vi[it] = (int32_t)((vu.m_state.pc + 16) / 8);
        branchTo(vu, target);
    }
    static PS2_FORCE_INLINE int16_t branchVi(const VU1Interpreter &vu, uint8_t reg) { return (int16_t)vu.readBranchVi(reg); }
    static PS2_FORCE_INLINE void ibeq(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (branchVi(vu, VIS(instr)) == branchVi(vu, VIT(instr)))
            branchTo(vu, relativeTarget(vu, instr));
    }
    static PS2_FORCE_INLINE void ibne(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (branchVi(vu, VIS(instr)) != branchVi(vu, VIT(instr)))
            branchTo(vu, relativeTarget(vu, instr));
    }
    static PS2_FORCE_INLINE void ibltz(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (branchVi(vu, VIS(instr)) < 0)
            branchTo(vu, relativeTarget(vu, instr));
    }
    static PS2_FORCE_INLINE void ibgtz(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (branchVi(vu, VIS(instr)) > 0)
            branchTo(vu, relativeTarget(vu, instr));
    }
    static PS2_FORCE_INLINE void iblez(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (branchVi(vu, VIS(instr)) <= 0)
            branchTo(vu, relativeTarget(vu, instr));
    }
    static PS2_FORCE_INLINE void ibgez(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (branchVi(vu, VIS(instr)) >= 0)
            branchTo(vu, relativeTarget(vu, instr));
    }
    static PS2_FORCE_INLINE void fcand(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        vu.m_state.vi[1] = ((vu.m_state.clip & (instr & 0xFFFFFF)) != 0) ? 1 : 0;
    }
    static PS2_FORCE_INLINE void fcor(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        vu.m_state.vi[1] = ((vu.m_state.clip | (instr & 0xFFFFFF)) == 0xFFFFFF) ? 1 : 0;
    }
    static PS2_FORCE_INLINE void fcget(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (const uint8_t it = VIT(instr); it != 0)
            vu.m_state.vi[it] = static_cast<int32_t>(vu.m_state.clip & 0x0FFFu);
    }
    static PS2_FORCE_INLINE void fmand(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        if (const uint8_t it = VIT(instr); it != 0)
            vu.m_state.vi[it] = (int32_t)(vu.m_state.mac & (uint32_t)(uint16_t)vu.m_state.vi[VIS(instr)]);
    }
    static PS2_FORCE_INLINE void iaddi(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        const int16_t imm5 = (int16_t)((int32_t)((instr >> 6) & 0x1F) << 27 >> 27);
        if (const uint8_t it = VIT(instr); it != 0)
            vu.m_state.vi[it] = (int16_t)(vu.m_state.vi[VIS(instr)] + imm5);
    }
    // MTIR encodes a two-bit fsf component selector in bits 22:21. It is not a four-bit destination mask.
    static PS2_FORCE_INLINE void mtir(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        uint32_t fval;
        std::memcpy(&fval, &vu.m_state.vf[FS(instr)][(instr >> 21) & 0x3u], 4);
        if (const uint8_t it = VIT(instr); it != 0)
            vu.m_state.vi[it] = (int32_t)(int16_t)(fval & 0xFFFF);
    }
    static PS2_FORCE_INLINE void mfir(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        float result[4];
        const int32_t val = (int32_t)(int16_t)(vu.m_state.vi[VIS(instr)] & 0xFFFF);
        std::memcpy(&result[0], &val, 4);
        result[1] = result[0];
        result[2] = result[0];
        result[3] = result[0];
        vu.applyDest(vu.m_state.vf[FT(instr)], result, (instr >> 21) & 0xF);
    }
    static PS2_FORCE_INLINE void move(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        float tmp[4];
        std::memcpy(tmp, vu.m_state.vf[FS(instr)], 16);
        vu.applyDest(vu.m_state.vf[FT(instr)], tmp, (instr >> 21) & 0xF);
    }
    static PS2_FORCE_INLINE void mr32(VU1Interpreter &vu, uint32_t instr, uint8_t *, uint32_t)
    {
        const uint8_t s = FS(instr);
        float tmp[4] = {vu.m_state.vf[s][1], vu.m_state.vf[s][2], vu.m_state.vf[s][3], vu.m_state.vf[s][0]};
        vu.applyDest(vu.m_state.vf[FT(instr)], tmp, (instr >> 21) & 0xF);
    }
    // Name of the helper above for a lower instruction, or nullptr (generator use).
    static const char *lowerHelperName(uint32_t instr)
    {
        if (instr == 0x00000000u || instr == 0x8000033Cu)
            return nullptr;
        switch ((instr >> 25) & 0x7F)
        {
        case 0x00: return "lq";
        case 0x01: return "sq";
        case 0x04: return "ilw";
        case 0x05: return "isw";
        case 0x08: return "iaddiu";
        case 0x09: return "isubiu";
        case 0x12: return "fcand";
        case 0x13: return "fcor";
        case 0x1A: return "fmand";
        case 0x1C: return "fcget";
        case 0x20: return "b";
        case 0x21: return "bal";
        case 0x24: return "jr";
        case 0x25: return "jalr";
        case 0x28: return "ibeq";
        case 0x29: return "ibne";
        case 0x2C: return "ibltz";
        case 0x2D: return "ibgtz";
        case 0x2E: return "iblez";
        case 0x2F: return "ibgez";
        case 0x40:
            switch (instr & 0x3Fu)
            {
            case 0x30: return "iadd";
            case 0x31: return "isub";
            case 0x32: return "iaddi";
            case 0x34: return "iand";
            case 0x35: return "ior";
            case 0x3C: case 0x3D: case 0x3E: case 0x3F:
                switch ((instr & 0x3u) | ((instr >> 4) & 0x7Cu))
                {
                case 0x30: return "move";
                case 0x31: return "mr32";
                case 0x3C: return "mtir";
                case 0x3D: return "mfir";
                default: return nullptr;
                }
            default: return nullptr;
            }
        default: return nullptr;
        }
    }
};

#endif