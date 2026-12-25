#include "runtime/ps2_vu1.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_memory.h"
#include "ps2_vu1_detail.h"
#include "ps2_vu1_inline.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <ps2_log.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace
{
    constexpr uint8_t laneForComponent(uint32_t component)
    {
        return static_cast<uint8_t>(1u << (3u - component));
    }
}

void VU1Interpreter::addVfRead(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (lanes == 0u)
        return;
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
        {
            usage.vfRead[index].lanes |= lanes;
            return;
        }
    }
    if (usage.vfReadCount < usage.vfRead.size())
        usage.vfRead[usage.vfReadCount++] = {reg, lanes};
}

void VU1Interpreter::addVfWrite(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (reg == 0u || lanes == 0u)
        return;
    if (usage.vfWrite.reg == 0u)
        usage.vfWrite = {reg, lanes};
    else if (usage.vfWrite.reg == reg)
        usage.vfWrite.lanes |= lanes;
}

uint8_t VU1Interpreter::vfReadLanes(const InstructionUsage &usage, uint8_t reg)
{
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
            return usage.vfRead[index].lanes;
    }
    return 0u;
}

VU1Interpreter::VU1Interpreter(Unit unit)
    : m_unit(unit)
{
    reset();
}

void VU1Interpreter::resetScheduler()
{
    m_flagHead = m_flagCount = 0;
    m_fdiv = {};
    m_efu = {};
    m_nextCommitCycle = ~0ull;
    m_efuMask = 0;
    // Not m_xgkick = {}: that zeroes and copies its 64 KB packet buffer, which is never read past copiedBytes.
    m_xgkick.sourceAddress = m_xgkick.totalBytes = m_xgkick.copiedBytes = 0u;
    m_xgkick.currentTagEnd = m_xgkick.cycleCredit = 0u;
    m_xgkick.issueCycle = 0u;
    m_xgkick.active = m_xgkick.currentTagEop = false;
    m_vfReady = {};
    m_vfRegReady = {};
    m_viReady = {};
    m_accReady = {};
    m_efuResourceReady = 0;
    m_workingClip = m_state.clip;
    m_viBranchBackupValue = 0;
    m_viBranchBackupReg = 0;
    m_viBranchBackupValid = false;
    m_stopRequested = false;
    m_pendingHaltD = false;
    m_pendingHaltT = false;
}

void VU1Interpreter::reset()
{
    std::memset(&m_state, 0, sizeof(m_state));
    m_state.vf[0][3] = 1.0f;
    m_state.q = 1.0f;
    m_state.r = 0x3F800000u;
    m_cycle = 0;
    resetScheduler();
}

float VU1Interpreter::broadcast(const float *vf, uint8_t bc)
{
    return normalizeOperand(vf[bc & 3u]);
}

float VU1Interpreter::normalizeResult(float value, uint32_t &laneFlags) const
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    const uint32_t exponent = (bits >> 23) & 0xFFu;

    laneFlags = sign != 0u ? 0x2u : 0u;
    if (magnitude == 0u)
    {
        laneFlags |= 0x1u;
    }
    else if (exponent == 0u)
    {
        laneFlags |= 0x5u;
        bits = sign;
    }
    else if (exponent == 0xFFu)
    {
        laneFlags |= 0x8u;
        bits = sign | 0x7F7FFFFFu;
    }

    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// microAddressMask, readBranchVi, recordViWriteForBranch and applyDest are inline in ps2_vu1_inline.h.

void VU1Interpreter::applyDestAcc(const float *result, uint8_t dest)
{
    applyDest(m_state.acc, result, dest);
}

void VU1Interpreter::normalizeFmacResult(float *result, uint8_t dest,
                                         uint8_t laneFlags[4])
{
    for (uint32_t component = 0; component < 4u; ++component)
    {
        laneFlags[component] = 0u;
        if ((dest & laneForComponent(component)) == 0u)
            continue;

        long double exactResult = 0.0L;
        if (calculateFmacExactResult(component, exactResult))
        {
            laneFlags[component] = normalizeFmacExactResult(result[component], exactResult);
            continue;
        }

        uint32_t flags = 0u;
        result[component] = normalizeResult(result[component], flags);
        laneFlags[component] = static_cast<uint8_t>(flags);
    }
}

bool VU1Interpreter::calculateFmacExactResult(uint32_t component,
                                               long double &result) const
{
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t special = op >= 0x3Cu
                                ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu))
                                : 0xFFu;
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);

    const auto operand = [this](float value)
    {
        return static_cast<long double>(normalizeOperand(value));
    };
    const auto vs = [&](uint32_t lane)
    {
        return operand(m_state.vf[fs][lane]);
    };
    const auto vt = [&](uint32_t lane)
    {
        return operand(m_state.vf[ft][lane]);
    };
    const auto acc = [&](uint32_t lane)
    {
        return operand(m_state.acc[lane]);
    };

    const long double q = operand(m_state.q);
    const long double i = operand(m_state.i);

    if (op < 0x3Cu)
    {
        if (op <= 0x03u)
            result = vs(component) + vt(op & 3u);
        else if (op <= 0x07u)
            result = vs(component) - vt(op & 3u);
        else if (op <= 0x0Bu)
            result = acc(component) + vs(component) * vt(op & 3u);
        else if (op <= 0x0Fu)
            result = acc(component) - vs(component) * vt(op & 3u);
        else if (op >= 0x18u && op <= 0x1Bu)
            result = vs(component) * vt(op & 3u);
        else
        {
            switch (op)
            {
            case 0x1Cu:
                result = vs(component) * q;
                break;
            case 0x1Eu:
                result = vs(component) * i;
                break;
            case 0x20u:
                result = vs(component) + q;
                break;
            case 0x21u:
                result = acc(component) + vs(component) * q;
                break;
            case 0x22u:
                result = vs(component) + i;
                break;
            case 0x23u:
                result = acc(component) + vs(component) * i;
                break;
            case 0x24u:
                result = vs(component) - q;
                break;
            case 0x25u:
                result = acc(component) - vs(component) * q;
                break;
            case 0x26u:
                result = vs(component) - i;
                break;
            case 0x27u:
                result = acc(component) - vs(component) * i;
                break;
            case 0x28u:
                result = vs(component) + vt(component);
                break;
            case 0x29u:
                result = acc(component) + vs(component) * vt(component);
                break;
            case 0x2Au:
                result = vs(component) * vt(component);
                break;
            case 0x2Cu:
                result = vs(component) - vt(component);
                break;
            case 0x2Du:
                result = acc(component) - vs(component) * vt(component);
                break;
            case 0x2Eu:
            {
                static constexpr uint8_t left[4] = {1u, 2u, 0u, 3u};
                static constexpr uint8_t right[4] = {2u, 0u, 1u, 3u};
                result = component == 3u
                             ? 0.0L
                             : acc(component) - vs(left[component]) * vt(right[component]);
                break;
            }
            default:
                return false;
            }
        }
        return true;
    }

    if (special <= 0x03u)
        result = vs(component) + vt(special & 3u);
    else if (special <= 0x07u)
        result = vs(component) - vt(special & 3u);
    else if (special <= 0x0Bu)
        result = acc(component) + vs(component) * vt(special & 3u);
    else if (special <= 0x0Fu)
        result = acc(component) - vs(component) * vt(special & 3u);
    else if (special >= 0x18u && special <= 0x1Bu)
        result = vs(component) * vt(special & 3u);
    else
    {
        switch (special)
        {
        case 0x1Cu:
            result = vs(component) * q;
            break;
        case 0x1Eu:
            result = vs(component) * i;
            break;
        case 0x20u:
            result = vs(component) + q;
            break;
        case 0x21u:
            result = acc(component) + vs(component) * q;
            break;
        case 0x22u:
            result = vs(component) + i;
            break;
        case 0x23u:
            result = acc(component) + vs(component) * i;
            break;
        case 0x24u:
            result = vs(component) - q;
            break;
        case 0x25u:
            result = acc(component) - vs(component) * q;
            break;
        case 0x26u:
            result = vs(component) - i;
            break;
        case 0x27u:
            result = acc(component) - vs(component) * i;
            break;
        case 0x28u:
            result = vs(component) + vt(component);
            break;
        case 0x29u:
            result = acc(component) + vs(component) * vt(component);
            break;
        case 0x2Au:
            result = vs(component) * vt(component);
            break;
        case 0x2Cu:
            result = vs(component) - vt(component);
            break;
        case 0x2Du:
            result = acc(component) - vs(component) * vt(component);
            break;
        case 0x2Eu:
        {
            static constexpr uint8_t left[4] = {1u, 2u, 0u, 3u};
            static constexpr uint8_t right[4] = {2u, 0u, 1u, 3u};
            result = component == 3u
                         ? 0.0L
                         : vs(left[component]) * vt(right[component]);
            break;
        }
        default:
            return false;
        }
    }
    return true;
}

uint8_t VU1Interpreter::normalizeFmacExactResult(float &value,
                                                  long double exactResult) const
{
    const bool negative = std::signbit(exactResult);
    const long double magnitude = std::fabs(exactResult);
    const long double maximum = static_cast<long double>(std::numeric_limits<float>::max());
    const long double minimum = static_cast<long double>(std::numeric_limits<float>::min());
    uint8_t flags = negative ? 0x2u : 0u;

    uint32_t bits = negative ? 0x80000000u : 0u;
    if (magnitude == 0.0L)
    {
        flags |= 0x1u;
        std::memcpy(&value, &bits, sizeof(value));
    }
    else if (magnitude > maximum)
    {
        flags |= 0x8u;
        bits |= 0x7F7FFFFFu;
        std::memcpy(&value, &bits, sizeof(value));
    }
    else if (magnitude < minimum)
    {
        flags |= 0x5u;
        std::memcpy(&value, &bits, sizeof(value));
    }

    return flags;
}

uint32_t VU1Interpreter::calculateFmacProductSticky(uint8_t dest) const
{
    uint32_t extraSticky = 0u;
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t special = op >= 0x3Cu ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu)) : 0xFFu;
    const bool productSum =
        (op >= 0x08u && op <= 0x0Fu) ||
        op == 0x21u || op == 0x23u || op == 0x25u || op == 0x27u ||
        op == 0x29u || op == 0x2Du || op == 0x2Eu ||
        (special >= 0x08u && special <= 0x0Fu) ||
        special == 0x21u || special == 0x23u || special == 0x25u ||
        special == 0x27u || special == 0x29u || special == 0x2Du;
    if (!productSum)
        return 0u;

    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    for (uint32_t component = 0; component < 4u; ++component)
    {
        if ((dest & laneForComponent(component)) == 0u)
            continue;
        static constexpr uint8_t crossLeft[4] = {1u, 2u, 0u, 3u};
        static constexpr uint8_t crossRight[4] = {2u, 0u, 1u, 3u};
        const uint8_t leftComponent = op == 0x2Eu ? crossLeft[component] : static_cast<uint8_t>(component);
        const float left = normalizeOperand(m_state.vf[fs][leftComponent]);
        float right = 0.0f;
        if ((op >= 0x08u && op <= 0x0Fu) || (special >= 0x08u && special <= 0x0Fu))
        {
            right = normalizeOperand(m_state.vf[ft][(op >= 0x08u && op <= 0x0Fu ? op : special) & 3u]);
        }
        else if (op == 0x21u || op == 0x25u || special == 0x21u || special == 0x25u)
        {
            right = normalizeOperand(m_state.q);
        }
        else if (op == 0x23u || op == 0x27u || special == 0x23u || special == 0x27u)
        {
            right = normalizeOperand(m_state.i);
        }
        else if (op == 0x2Eu)
        {
            right = normalizeOperand(m_state.vf[ft][crossRight[component]]);
        }
        else
        {
            right = normalizeOperand(m_state.vf[ft][component]);
        }

        float product = left * right;
        const long double exactProduct = static_cast<long double>(left) * static_cast<long double>(right);
        const uint8_t productFlags = normalizeFmacExactResult(product, exactProduct);
        // Product-sum instructions report Z/S/U/O from the add/subtract result
        // as current flags, while every product condition accumulates into the
        // corresponding sticky flag.
        extraSticky |= productFlags & 0xFu;
    }
    return extraSticky;
}

void VU1Interpreter::updateFmacFlags(const uint8_t laneFlags[4], uint8_t dest,
                                     uint32_t extraSticky)
{
    if (dest == 0u)
        return;

    uint32_t mac = 0u;
    uint32_t status = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        const uint8_t lane = laneForComponent(component);
        if ((dest & lane) == 0u)
            continue;

        const uint32_t flags = laneFlags[component];
        if ((flags & 0x1u) != 0u)
            mac |= lane;
        if ((flags & 0x2u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 4;
        if ((flags & 0x4u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 8;
        if ((flags & 0x8u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 12;
        status |= flags;
    }

    FlagPipelineEntry *entry = pushFlagEntry(true, 0xFFFFFFFFu);
    if (!entry)
        return;
    entry->mac = mac;
    entry->status = status;
    entry->extraSticky = extraSticky;
    entry->writesMac = true;
    entry->writesStatus = true;
}

// The next free flag pipeline slot, ready kFmacLatency cycles from now and writing nothing yet.
VU1Interpreter::FlagPipelineEntry *VU1Interpreter::pushFlagEntry(bool upper, uint32_t instruction)
{
    if (m_flagCount >= kMaxFlagEntries)
    {
        reportReservedInstruction(upper, instruction);
        return nullptr;
    }
    FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + m_flagCount) % kMaxFlagEntries];
    ++m_flagCount;
    entry.issueCycle = m_cycle;
    entry.readyCycle = m_cycle + kFmacLatency;
    entry.writesMac = entry.writesStatus = entry.writesSticky = entry.writesClip = false;
    m_nextCommitCycle = std::min(m_nextCommitCycle, entry.readyCycle);
    return &entry;
}

// fastFmacFlags and updateFmacFlags in one step on SSE lanes, for execUpperFast. left and right are the
// normalized product operands (unused unless productSum). Returns false, with nothing queued, when a
// lane needs the exact path.
bool PS2_VECTORCALL VU1Interpreter::queueFmacFlagsFast(__m128 result, __m128 left, __m128 right, bool productSum, uint8_t dest)
{
    // DEST and MAC lanes run x = bit 3 ... w = bit 0; movemask lanes run x = bit 0 ... w = bit 3.
    static constexpr uint8_t kReverse[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
    const uint32_t lanes = kReverse[dest & 0xFu];
    const auto exponentOf = [](__m128 value)
    { return _mm_and_si128(_mm_srli_epi32(_mm_castps_si128(value), 23), _mm_set1_epi32(0xFF)); };
    const auto maskOf = [](__m128i value)
    { return static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(value))); };
    const auto outsideSafeRange = [](__m128i exponent)
    { return _mm_or_si128(_mm_cmplt_epi32(exponent, _mm_set1_epi32(2)), _mm_cmpgt_epi32(exponent, _mm_set1_epi32(0xFD))); };

    const __m128i sumExponent = exponentOf(result);
    uint32_t unsafe = maskOf(outsideSafeRange(sumExponent));
    const uint32_t sumSign = static_cast<uint32_t>(_mm_movemask_ps(result)) & lanes;
    uint32_t zeroLanes = 0u;
    uint32_t sticky = 0u;
    if (productSum)
    {
        const __m128 zero = _mm_setzero_ps();
        const uint32_t zeroProduct = static_cast<uint32_t>(_mm_movemask_ps(_mm_or_ps(_mm_cmpeq_ps(left, zero), _mm_cmpeq_ps(right, zero))));
        const uint32_t productSign = static_cast<uint32_t>(_mm_movemask_ps(_mm_xor_ps(left, right)));
        const __m128i productExponent = exponentOf(_mm_mul_ps(left, right));
        const uint32_t unsafeProduct = maskOf(_mm_or_si128(
            outsideSafeRange(productExponent),
            _mm_cmpgt_epi32(productExponent, _mm_add_epi32(sumExponent, _mm_set1_epi32(20)))));
        zeroLanes = zeroProduct & static_cast<uint32_t>(_mm_movemask_ps(_mm_cmpeq_ps(result, zero)));
        unsafe = (unsafe & ~zeroLanes) | (unsafeProduct & ~zeroProduct);
        sticky = ((zeroProduct & lanes) != 0u ? 0x1u : 0u) | ((productSign & lanes) != 0u ? 0x2u : 0u);
        zeroLanes &= lanes;
    }
    if ((unsafe & lanes) != 0u)
        return false;

    FlagPipelineEntry *entry = pushFlagEntry(true, 0xFFFFFFFFu);
    if (!entry)
        return true;
    entry->mac = kReverse[zeroLanes] | (static_cast<uint32_t>(kReverse[sumSign]) << 4);
    entry->status = (zeroLanes != 0u ? 0x1u : 0u) | (sumSign != 0u ? 0x2u : 0u);
    entry->extraSticky = sticky;
    entry->writesMac = true;
    entry->writesStatus = true;
    return true;
}

// Flags without the exact (double) recompute, for the common case where they are
// provably the same: every result lane is a normal float far from the limits, so
// the exact result has the same sign and no Z/U/O. Product-sum ops also need each
// product normal (or exactly zero) and the sum not much smaller than the product,
// otherwise the float sum's two roundings could flip the sign. Returns false when
// a lane needs the exact path.
bool VU1Interpreter::fastFmacFlags(const float *result, uint8_t dest, uint8_t laneFlags[4],
                                   uint32_t &extraSticky) const
{
    const auto exponentOf = [](float value)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return (bits >> 23) & 0xFFu;
    };
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t special = op >= 0x3Cu ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu)) : 0xFFu;
    const bool productSum =
        (op >= 0x08u && op <= 0x0Fu) ||
        op == 0x21u || op == 0x23u || op == 0x25u || op == 0x27u ||
        op == 0x29u || op == 0x2Du || op == 0x2Eu ||
        (special >= 0x08u && special <= 0x0Fu) ||
        special == 0x21u || special == 0x23u || special == 0x25u ||
        special == 0x27u || special == 0x29u || special == 0x2Du;
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    uint32_t sticky = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        laneFlags[component] = 0u;
        if ((dest & laneForComponent(component)) == 0u)
            continue;
        const float sum = result[component];
        const uint32_t sumExponent = exponentOf(sum);
        const uint8_t sumSign = std::signbit(sum) ? 0x2u : 0u;
        if (!productSum)
        {
            if (sumExponent < 2u || sumExponent > 0xFDu)
                return false;
            laneFlags[component] = sumSign;
            continue;
        }

        // Same operand selection as calculateFmacProductSticky.
        static constexpr uint8_t crossLeft[4] = {1u, 2u, 0u, 3u};
        static constexpr uint8_t crossRight[4] = {2u, 0u, 1u, 3u};
        const uint8_t leftComponent = op == 0x2Eu ? crossLeft[component] : static_cast<uint8_t>(component);
        const float left = normalizeOperand(m_state.vf[fs][leftComponent]);
        float right = 0.0f;
        if ((op >= 0x08u && op <= 0x0Fu) || (special >= 0x08u && special <= 0x0Fu))
            right = normalizeOperand(m_state.vf[ft][(op >= 0x08u && op <= 0x0Fu ? op : special) & 3u]);
        else if (op == 0x21u || op == 0x25u || special == 0x21u || special == 0x25u)
            right = normalizeOperand(m_state.q);
        else if (op == 0x23u || op == 0x27u || special == 0x23u || special == 0x27u)
            right = normalizeOperand(m_state.i);
        else if (op == 0x2Eu)
            right = normalizeOperand(m_state.vf[ft][crossRight[component]]);
        else
            right = normalizeOperand(m_state.vf[ft][component]);

        const uint8_t productSign = (std::signbit(left) != std::signbit(right)) ? 0x2u : 0u;
        if (left == 0.0f || right == 0.0f)
        {
            // Exact zero product: Z plus sign in the sticky bits; the sum is exact.
            sticky |= 0x1u | productSign;
            if (sum == 0.0f)
            {
                laneFlags[component] = static_cast<uint8_t>(0x1u | sumSign);
                continue;
            }
            if (sumExponent < 2u || sumExponent > 0xFDu)
                return false;
            laneFlags[component] = sumSign;
            continue;
        }
        const uint32_t productExponent = exponentOf(left * right);
        if (productExponent < 2u || productExponent > 0xFDu)
            return false;
        sticky |= productSign;
        if (sumExponent < 2u || sumExponent > 0xFDu || sumExponent + 20u < productExponent)
            return false;
        laneFlags[component] = sumSign;
    }
    extraSticky = sticky;
    return true;
}

void VU1Interpreter::applyFmacDest(float *dst, float *result, uint8_t dest)
{
    if (!m_flagsLive)
    {
        // No microcode reads MAC/status: clamp values only (same values as the flag path).
        for (uint32_t component = 0; component < 4u; ++component)
            if ((dest & laneForComponent(component)) != 0u)
                result[component] = normalizeOperand(result[component]);
        applyDest(dst, result, dest);
        return;
    }
    uint8_t laneFlags[4]{};
    uint32_t fastSticky = 0u;
    if (fastFmacFlags(result, dest, laneFlags, fastSticky))
    {
        updateFmacFlags(laneFlags, dest, fastSticky);
        applyDest(dst, result, dest);
        return;
    }
    normalizeFmacResult(result, dest, laneFlags);
    updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    applyDest(dst, result, dest);
}

void VU1Interpreter::applyFmacDestAcc(float *result, uint8_t dest)
{
    if (!m_flagsLive)
    {
        for (uint32_t component = 0; component < 4u; ++component)
            if ((dest & laneForComponent(component)) != 0u)
                result[component] = normalizeOperand(result[component]);
        applyDestAcc(result, dest);
        return;
    }
    uint8_t laneFlags[4]{};
    uint32_t fastSticky = 0u;
    if (fastFmacFlags(result, dest, laneFlags, fastSticky))
    {
        updateFmacFlags(laneFlags, dest, fastSticky);
        applyDestAcc(result, dest);
        return;
    }
    normalizeFmacResult(result, dest, laneFlags);
    updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    applyDestAcc(result, dest);
}

void VU1Interpreter::queueFsset(uint16_t immediate)
{
    for (uint32_t index = 0; index < m_flagCount; ++index)
    {
        FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + index) % kMaxFlagEntries];
        if (entry.issueCycle == m_cycle)
            entry.writesStatus = false;
    }

    if (FlagPipelineEntry *entry = pushFlagEntry(false, 0xFFFFFFFEu))
    {
        entry->status = static_cast<uint32_t>(immediate) & 0xFC0u;
        entry->writesSticky = true;
    }
}

void VU1Interpreter::queueClip(uint32_t clip)
{
    m_workingClip = ((m_workingClip << 6) | (clip & 0x3Fu)) & 0xFFFFFFu;
    if (FlagPipelineEntry *entry = pushFlagEntry(true, 0xFFFFFFFDu))
    {
        entry->clip = m_workingClip;
        entry->writesClip = true;
    }
}

void VU1Interpreter::queueFcset(uint32_t clip)
{
    m_workingClip = clip & 0xFFFFFFu;
    for (uint32_t index = 0; index < m_flagCount; ++index)
    {
        FlagPipelineEntry &entry = m_flagPipeline[(m_flagHead + index) % kMaxFlagEntries];
        if (entry.issueCycle == m_cycle)
            entry.writesClip = false;
    }
    if (FlagPipelineEntry *entry = pushFlagEntry(false, 0xFFFFFFFAu))
    {
        entry->clip = m_workingClip;
        entry->writesClip = true;
    }
}

void VU1Interpreter::queueQ(float value, uint32_t latency, uint32_t statusDi)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    m_fdiv.valid = true;
    m_fdiv.readyCycle = m_cycle + latency;
    m_nextCommitCycle = std::min(m_nextCommitCycle, m_fdiv.readyCycle);
    m_fdiv.value = value;
    m_fdiv.statusDi = statusDi & 0x30u;
}

void VU1Interpreter::queueP(float value, uint32_t latency)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (!entry.valid)
        {
            entry.valid = true;
            entry.readyCycle = m_cycle + latency;
            m_nextCommitCycle = std::min(m_nextCommitCycle, entry.readyCycle);
            m_efuMask |= 1u << static_cast<uint32_t>(&entry - m_efu.data());
            entry.value = value;
            // EFU throughput is one cycle shorter than result visibility.
            m_efuResourceReady = m_cycle + (latency > 0u ? latency - 1u : 0u);
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF9u);
}


void VU1Interpreter::commitDuePipelines()
{
    uint64_t nextDue = ~0ull;
    auto noteLater = [&nextDue](uint64_t readyCycle) { nextDue = std::min(nextDue, readyCycle); };

    // Walk occupied slots in ascending index order (same order as the old full scans).
    const auto forEachSlot = [](uint32_t &mask, auto &&fn)
    {
        for (uint32_t pending = mask; pending != 0u; pending &= pending - 1u)
        {
#if defined(_MSC_VER)
            unsigned long index = 0;
            _BitScanForward(&index, pending);
#else
            const uint32_t index = static_cast<uint32_t>(__builtin_ctz(pending));
#endif
            if (fn(static_cast<uint32_t>(index)))
                mask &= ~(1u << index);
        }
    };

    while (m_flagCount != 0u)
    {
        const FlagPipelineEntry &entry = m_flagPipeline[m_flagHead];
        if (entry.readyCycle > m_cycle)
        {
            noteLater(entry.readyCycle);
            break;
        }
        if (entry.writesMac)
            m_state.mac = entry.mac;
        if (entry.writesStatus)
        {
            const uint32_t current = entry.status & 0xFu;
            m_state.status = (m_state.status & 0xFF0u) | current | ((current | entry.extraSticky) << 6);
        }
        if (entry.writesSticky)
            m_state.status = (m_state.status & 0x03Fu) | (entry.status & 0xFC0u);
        if (entry.writesClip)
            m_state.clip = entry.clip;
        m_flagHead = (m_flagHead + 1u) % kMaxFlagEntries;
        --m_flagCount;
    }

    if (m_fdiv.valid && m_fdiv.readyCycle <= m_cycle)
    {
        m_state.q = m_fdiv.value;
        const uint32_t currentDi = m_fdiv.statusDi & 0x30u;
        m_state.status = (m_state.status & 0xFCFu) | currentDi | (currentDi << 6);
        m_fdiv = {};
    }
    else if (m_fdiv.valid)
    {
        noteLater(m_fdiv.readyCycle);
    }

    forEachSlot(m_efuMask, [&](uint32_t index)
    {
        ScalarPipelineEntry &entry = m_efu[index];
        if (!entry.valid)
            return true;
        if (entry.readyCycle > m_cycle)
        {
            noteLater(entry.readyCycle);
            return false;
        }
        m_state.p = entry.value;
        entry = {};
        return true;
    });

    m_nextCommitCycle = nextDue;
}

void VU1Interpreter::progressActiveXgkick()
{
    if (!m_xgkick.active || !m_activeVuData || m_activeVuDataSize == 0u)
        return;

    ++m_xgkick.cycleCredit;
    while (m_xgkick.active && m_xgkick.cycleCredit >= 2u)
    {
        m_xgkick.cycleCredit -= 2u;
        if (m_xgkick.copiedBytes > XgkickPipeline::kBufferSize - 16u)
        {
            reportReservedInstruction(false, 0xFFFFFFFBu);
            m_xgkick.active = false;
            return;
        }

        const uint32_t qwordOffset = m_xgkick.copiedBytes;
        const uint32_t start = (m_xgkick.sourceAddress + m_xgkick.copiedBytes) % m_activeVuDataSize;
        if (start + 16u <= m_activeVuDataSize)
        {
            std::memcpy(m_xgkick.packet.data() + qwordOffset, m_activeVuData + start, 16u);
        }
        else
        {
            for (uint32_t i = 0; i < 16u; ++i)
            {
                const uint32_t source = (m_xgkick.sourceAddress + m_xgkick.copiedBytes + i) % m_activeVuDataSize;
                m_xgkick.packet[m_xgkick.copiedBytes + i] = m_activeVuData[source];
            }
        }
        m_xgkick.copiedBytes += 16u;

        if (m_xgkick.currentTagEnd == 0u)
        {
            uint64_t tagLo = 0;
            std::memcpy(&tagLo, m_xgkick.packet.data() + qwordOffset, sizeof(tagLo));
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint32_t format = static_cast<uint32_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            uint64_t tagBytes = 16u;
            if (format == 0u)
                tagBytes += static_cast<uint64_t>(nloop) * nreg * 16u;
            else if (format == 1u)
                tagBytes += ((static_cast<uint64_t>(nloop) * nreg + 1u) & ~1ull) * 8u;
            else if (format == 2u || format == 3u) // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
                tagBytes += static_cast<uint64_t>(nloop) * 16u;
            else
            {
                reportReservedInstruction(false, 0xFFFFFFF8u);
                m_xgkick.active = false;
                return;
            }

            if (tagBytes > XgkickPipeline::kBufferSize - qwordOffset)
            {
                reportReservedInstruction(false, 0xFFFFFFFBu);
                m_xgkick.active = false;
                return;
            }
            m_xgkick.currentTagEnd = qwordOffset + static_cast<uint32_t>(tagBytes);
            m_xgkick.currentTagEop = ((tagLo >> 15) & 1u) != 0u;
            if (m_xgkick.currentTagEop)
                m_xgkick.totalBytes = m_xgkick.currentTagEnd;
        }

        if (m_xgkick.copiedBytes >= m_xgkick.currentTagEnd)
        {
            if (m_xgkick.currentTagEop)
                finishXgkick();
            else
            {
                // The next transferred qword is another GIFtag.
                m_xgkick.currentTagEnd = 0u;
                m_xgkick.currentTagEop = false;
            }
        }
    }
}

void VU1Interpreter::finishXgkick()
{
    if (!m_xgkick.active)
        return;

    if (m_activeMemory)
        m_activeMemory->submitGifPacket(GifPathId::Path1, m_xgkick.packet.data(), m_xgkick.totalBytes);
    else if (m_activeGs)
        m_activeGs->processGIFPacket(m_xgkick.packet.data(), m_xgkick.totalBytes);
    m_xgkick.active = false;
}

void VU1Interpreter::startXgkick(uint32_t qwordAddress)
{
    if (m_unit != Unit::VU1 || !m_activeVuData || m_activeVuDataSize < 16u)
        return;

    const uint32_t sourceAddress = (qwordAddress * 16u) % m_activeVuDataSize;
    // Reset the fields only: assigning {} built and copied a zeroed 64 KB packet buffer on every kick.
    // Bytes past copiedBytes are never read.
    m_xgkick.totalBytes = 0u;
    m_xgkick.copiedBytes = 0u;
    m_xgkick.currentTagEnd = 0u;
    m_xgkick.currentTagEop = false;
    m_xgkick.active = true;
    m_xgkick.sourceAddress = sourceAddress;
    m_xgkick.cycleCredit = 1u; // XGKICK's issue cycle counts toward PATH1.
    m_xgkick.issueCycle = m_cycle;
}


void VU1Interpreter::advanceTo(uint64_t targetCycle)
{
    while (m_cycle < targetCycle)
        advanceOneCycle();
}

bool VU1Interpreter::pipelinesPending() const
{
    if (m_fdiv.valid || m_xgkick.active)
        return true;
    for (const ScalarPipelineEntry &entry : m_efu)
        if (entry.valid)
            return true;
    return m_flagCount != 0u;
}

void VU1Interpreter::flushPipelines()
{
    while (pipelinesPending())
        advanceOneCycle();
}



void VU1Interpreter::finishDecodedPair(DecodedInstructionPair &decoded)
{
    decoded.lowerKind = LowerGeneral;
    if (decoded.lower == 0u || decoded.lower == 0x8000033Cu)
        decoded.lowerKind = LowerNop;
    else if (((decoded.lower >> 25) & 0x7Fu) == 0x40u && (decoded.lower & 0x3Fu) >= 0x3Cu)
    {
        const uint32_t special = (decoded.lower & 3u) | ((decoded.lower >> 4) & 0x7Cu);
        if (special == 0x34u)
            decoded.lowerKind = LowerLqi;
        else if (special == 0x35u)
            decoded.lowerKind = LowerSqi;
    }

    const uint16_t viWrite = static_cast<uint16_t>(decoded.lowerUsage.viWrite & 0xFFFEu);
    decoded.writtenVi = viWrite != 0u ? static_cast<uint8_t>(vu1detail::lowestBit(viWrite)) : 0u;

    decoded.vfReadCount = 0u;
    for (const InstructionUsage *usage : {&decoded.upperUsage, &decoded.lowerUsage})
    {
        for (uint32_t index = 0; index < usage->vfReadCount; ++index)
        {
            const VfAccess &access = usage->vfRead[index];
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((access.lanes & laneForComponent(component)) != 0u && decoded.vfReadCount < 16u)
                    decoded.vfReadFlat[decoded.vfReadCount++] = static_cast<uint8_t>(access.reg * 4u + component);
            }
            if (access.lanes != 0u &&
                std::find(decoded.vfReadRegs, decoded.vfReadRegs + decoded.vfReadRegCount, access.reg) ==
                    decoded.vfReadRegs + decoded.vfReadRegCount &&
                decoded.vfReadRegCount < 4u)
            {
                decoded.vfReadRegs[decoded.vfReadRegCount++] = access.reg;
            }
        }
    }
    decoded.viReadMask = static_cast<uint16_t>((decoded.upperUsage.viRead | decoded.lowerUsage.viRead) & 0xFFFEu);
    decoded.accReadLanes = static_cast<uint8_t>((decoded.upperUsage.accRead | decoded.lowerUsage.accRead) & 0xFu);

    // Same order as markPairWrites applied them: lower first, then upper (upper wins on overlap).
    decoded.vfWriteCount = 0u;
    const auto addWrites = [&](const InstructionUsage &usage, VfAccess write)
    {
        const uint32_t latency = usage.vfLatency != 0u ? usage.vfLatency : usage.latency;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((write.lanes & laneForComponent(component)) != 0u && decoded.vfWriteCount < 8u)
            {
                decoded.vfWriteFlat[decoded.vfWriteCount] = static_cast<uint8_t>(write.reg * 4u + component);
                decoded.vfWriteLatency[decoded.vfWriteCount] = static_cast<uint8_t>(latency);
                ++decoded.vfWriteCount;
            }
        }
    };
    const VfAccess lowerWrite = decoded.lowerUsage.vfWrite;
    if (lowerWrite.reg != 0u && decoded.suppressedLowerVf != lowerWrite.reg)
        addWrites(decoded.lowerUsage, lowerWrite);
    if (decoded.upperUsage.vfWrite.reg != 0u)
        addWrites(decoded.upperUsage, decoded.upperUsage.vfWrite);
}



VU1Interpreter::InstructionUsage VU1Interpreter::decodeUpperUsage(uint32_t upper) const
{
    InstructionUsage usage;
    usage.pipeline = PipelineFmac;
    usage.latency = kFmacLatency;

    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t dest = DEST(upper);
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    const uint8_t fd = FD(upper);

    if (op <= 0x2Fu)
    {
        addVfRead(usage, fs, dest);
        addVfWrite(usage, fd, dest);
        if (op <= 0x1Bu)
            addVfRead(usage, ft, laneForComponent(op & 3u));
        else if (op >= 0x28u)
            addVfRead(usage, ft, op == 0x2Eu ? 0xEu : dest);
        if (op == 0x08u || op == 0x09u || op == 0x0Au || op == 0x0Bu ||
            op == 0x0Cu || op == 0x0Du || op == 0x0Eu || op == 0x0Fu ||
            op == 0x21u || op == 0x23u || op == 0x25u || op == 0x27u ||
            op == 0x29u || op == 0x2Du || op == 0x2Eu)
        {
            usage.accRead = dest;
        }
        return usage;
    }

    if (op >= 0x3Cu)
    {
        const uint8_t special = static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu));
        const bool writesAcc =
            special <= 0x0Fu ||
            (special >= 0x18u && special <= 0x1Cu) ||
            special == 0x1Eu ||
            (special >= 0x20u && special <= 0x2Au) ||
            (special >= 0x2Cu && special <= 0x2Eu);
        if (writesAcc)
        {
            addVfRead(usage, fs, dest);
            if (special <= 0x1Bu)
                addVfRead(usage, ft, laneForComponent(special & 3u));
            else if ((special >= 0x28u && special <= 0x2Eu))
                addVfRead(usage, ft, special == 0x2Eu ? 0xEu : dest);
            usage.accWrite = dest;
            if ((special >= 0x08u && special <= 0x0Fu) ||
                special == 0x21u || special == 0x23u || special == 0x25u ||
                special == 0x27u || special == 0x29u || special == 0x2Du)
            {
                usage.accRead = dest;
            }
        }
        else if (special >= 0x10u && special <= 0x17u)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Du)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Fu)
        {
            addVfRead(usage, fs, 0xEu);
            addVfRead(usage, ft, 0x1u);
            usage.writesClip = true;
        }
        else if (special != 0x2Fu && special != 0x30u)
        {
            usage.reserved = true;
        }
        return usage;
    }

    usage.reserved = true;
    return usage;
}

VU1Interpreter::InstructionUsage VU1Interpreter::decodeLowerUsage(uint32_t lower) const
{
    InstructionUsage usage;
    if (lower == 0u || lower == 0x8000033Cu)
        return usage;

    const uint8_t opHi = static_cast<uint8_t>((lower >> 25) & 0x7Fu);
    const uint8_t vfT = FT(lower);
    const uint8_t vfS = FS(lower);
    const uint8_t viT = VIT(lower);
    const uint8_t viS = VIS(lower);
    const uint8_t viD = VID(lower);
    const uint8_t dest = DEST(lower);
    auto readVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viRead |= static_cast<uint16_t>(1u << reg);
    };
    auto writeVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viWrite |= static_cast<uint16_t>(1u << reg);
    };

    switch (opHi)
    {
    case 0x00:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        return usage;
    case 0x01:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viT);
        addVfRead(usage, vfS, dest);
        return usage;
    case 0x04:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x05:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x08:
    case 0x09:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x10:
    case 0x12:
    case 0x13:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(1u);
        return usage;
    case 0x11:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        usage.writesClip = true;
        return usage;
    case 0x14:
    case 0x16:
    case 0x17:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x15:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        return usage;
    case 0x18:
    case 0x1A:
    case 0x1B:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x1C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(viT);
        return usage;
    case 0x20:
        usage.pipeline = PipelineBranch;
        return usage;
    case 0x21:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x24:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x25:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x28:
    case 0x29:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x2C:
    case 0x2D:
    case 0x2E:
    case 0x2F:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x40:
        break;
    default:
        usage.reserved = true;
        return usage;
    }

    const uint8_t direct = static_cast<uint8_t>(lower & 0x3Fu);
    if (direct == 0x30u || direct == 0x31u || direct == 0x34u || direct == 0x35u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        readVi(viT);
        writeVi(viD);
        return usage;
    }
    if (direct == 0x32u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    }
    if (direct < 0x3Cu)
    {
        usage.reserved = true;
        return usage;
    }

    const uint8_t special = static_cast<uint8_t>((lower & 3u) | ((lower >> 4) & 0x7Cu));
    switch (special)
    {
    case 0x30:
    case 0x31:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfRead(usage, vfS, special == 0x31u ? 0xFu : dest);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x34:
    case 0x36:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        usage.viLatency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x35:
    case 0x37:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viT);
        writeVi(viT);
        addVfRead(usage, vfS, dest);
        break;
    case 0x38:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x39:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3A:
        usage.pipeline = PipelineFdiv;
        usage.latency = 13u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3B:
        usage.pipeline = PipelineFdiv;
        usage.waitQ = true;
        break;
    case 0x3C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        writeVi(viT);
        break;
    case 0x3D:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x3E:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        break;
    case 0x3F:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        break;
    case 0x40:
    case 0x41:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x42:
    case 0x43:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x64:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x68:
    case 0x69:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        break;
    case 0x6C:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineXgkick;
        usage.latency = 2u;
        readVi(viS);
        break;
    case 0x70:
    case 0x71:
    case 0x72:
    case 0x73:
    case 0x74:
    case 0x75:
    case 0x76:
    case 0x78:
    case 0x79:
    case 0x7A:
    case 0x7C:
    case 0x7D:
    case 0x7E:
        // EFU (PCSX2 LowerOP_T3_xx): ESADD 70, ERSADD 71, ELENG 72, ERLENG 73, EATANxy 74, EATANxz 75, ESUM 76, ESQRT 78,
        // ERSQRT 79, ERCPR 7A, ESIN 7C, EATAN 7D, EEXP 7E (77 is invalid)
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        switch (special)
        {
        case 0x70:
            usage.latency = 11u;
            break;
        case 0x71:
        case 0x72:
        case 0x79:
            usage.latency = 18u;
            break;
        case 0x73:
            usage.latency = 24u;
            break;
        case 0x74:
        case 0x75:
        case 0x7D:
            usage.latency = 54u;
            break;
        case 0x76:
        case 0x78:
        case 0x7A:
            usage.latency = 12u;
            break;
        case 0x7C:
            usage.latency = 29u;
            break;
        case 0x7E:
            usage.latency = 44u;
            break;
        default:
            break;
        }
        if (special >= 0x70u && special <= 0x73u)
            addVfRead(usage, vfS, 0xEu);
        else if (special == 0x74u)
            addVfRead(usage, vfS, 0xCu);
        else if (special == 0x75u)
            addVfRead(usage, vfS, 0xAu);
        else if (special == 0x76u)
            addVfRead(usage, vfS, 0xFu);
        else
            addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x7B:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        usage.waitP = true;
        break;
    default:
        usage.reserved = true;
        break;
    }
    return usage;
}

VU1Interpreter::DecodedInstructionPair VU1Interpreter::decodeInstructionPair(const uint8_t *vuCode, uint32_t pc) const
{
    DecodedInstructionPair decoded;
    std::memcpy(&decoded.lower, vuCode + pc, sizeof(decoded.lower));
    std::memcpy(&decoded.upper, vuCode + pc + sizeof(decoded.lower), sizeof(decoded.upper));
    decoded.iBit = (decoded.upper & 0x80000000u) != 0u;
    decoded.eBit = (decoded.upper & 0x40000000u) != 0u;
    decoded.mBit = (decoded.upper & 0x20000000u) != 0u;
    decoded.dBit = (decoded.upper & 0x10000000u) != 0u;
    decoded.tBit = (decoded.upper & 0x08000000u) != 0u;
    decoded.upperUsage = decodeUpperUsage(decoded.upper);
    if (!decoded.iBit)
        decoded.lowerUsage = decodeLowerUsage(decoded.lower);

    const uint8_t upperWriteReg = decoded.upperUsage.vfWrite.reg;
    if (upperWriteReg != 0u && (vfReadLanes(decoded.lowerUsage, upperWriteReg) != 0u || decoded.lowerUsage.vfWrite.reg == upperWriteReg))
    {
        decoded.upperVfShadowReg = upperWriteReg;
        if (decoded.lowerUsage.vfWrite.reg == upperWriteReg)
            decoded.suppressedLowerVf = upperWriteReg;
    }
    finishDecodedPair(decoded);
    return decoded;
}

// Marks which FMAC pairs need their MAC/status flags computed. A flag read (FSAND, FMAND, FMEQ, FMOR)
// at cycle C sees the last flag write issued at or before C-4. Walking back from each read, a writer
// 1-3 pairs earlier may be the visible one (stalls can push it back past 4 cycles), and the first
// writer at least 4 pairs back is always visible and hides every older write, so each backward
// path stops there. MAC and the current status bits are fully rewritten by each writer; any read of
// the sticky status bits (FSEQ, FSOR, FSAND with sticky mask bits) makes every writer live.
// Predecessors are over-approximated: the previous pair, the delay slot of each branch to this pair,
// the delay slot of every JR/JALR, and every program end (the next program can read leftover flags).
void VU1Interpreter::computeFlagLiveness(uint32_t pairCount)
{
    if (pairCount == 0u)
        return;
    if (m_unit != Unit::VU1)
    {
        // The EE reads VU0's MAC/status/sticky flags directly (CFC2), so they are always live.
        for (uint32_t i = 0; i < pairCount; ++i)
            m_decodedCodeCache[i].flagsLive = true;
        return;
    }
    const auto isFlagWriter = [](uint32_t upper)
    {
        const uint32_t op = upper & 0x3Fu;
        uint32_t cls = op;
        if (op >= 0x3Cu)
            cls = (upper & 3u) | ((upper >> 4) & 0x7Cu);
        else if (op >= 0x30u)
            return false;
        if (DEST(upper) == 0u)
            return false;
        return cls <= 0x0Fu || (cls >= 0x18u && cls <= 0x1Cu) || cls == 0x1Eu ||
               (cls >= 0x20u && cls <= 0x2Au) || (cls >= 0x2Cu && cls <= 0x2Eu);
    };

    bool anyRead = false;
    bool allLive = false;
    std::vector<uint32_t> readers;
    std::vector<uint32_t> anyPcPreds; // delay slots of indirect jumps, plus program ends
    std::vector<std::vector<uint32_t>> branchPreds(pairCount);
    for (uint32_t i = 0; i < pairCount; ++i)
    {
        const DecodedInstructionPair &pair = m_decodedCodeCache[i];
        const uint32_t next = (i + 1u) % pairCount;
        if (pair.eBit)
            anyPcPreds.push_back(next);
        if (pair.dBit || pair.tBit)
        {
            anyPcPreds.push_back(i);
            anyPcPreds.push_back(next);
        }
        if (pair.iBit)
            continue;
        const uint32_t lower = pair.lower;
        const uint32_t opHi = (lower >> 25) & 0x7Fu;
        if (opHi == 0x16u)
        {
            const uint32_t imm12 = (((lower >> 21) & 0x1u) << 11) | (lower & 0x7FFu);
            anyRead = true;
            if ((imm12 & 0xFC0u) != 0u)
                allLive = true;
            readers.push_back(i);
        }
        else if (opHi == 0x14u || opHi == 0x17u)
        {
            anyRead = true;
            allLive = true;
        }
        else if (opHi == 0x18u || opHi == 0x1Au || opHi == 0x1Bu)
        {
            anyRead = true;
            readers.push_back(i);
        }
        else if (opHi == 0x24u || opHi == 0x25u) // JR, JALR
        {
            anyPcPreds.push_back(next);
        }
        else if (opHi == 0x20u || opHi == 0x21u || (opHi >= 0x28u && opHi <= 0x2Fu && opHi != 0x2Au && opHi != 0x2Bu))
        {
            const int32_t target = (static_cast<int32_t>(i) + 1 + IMM11(lower)) & static_cast<int32_t>(microAddressMask() >> 3);
            if (static_cast<uint32_t>(target) < pairCount)
                branchPreds[static_cast<uint32_t>(target)].push_back(next);
        }
    }

    for (uint32_t i = 0; i < pairCount; ++i)
        m_decodedCodeCache[i].flagsLive = anyRead && allLive;
    if (!anyRead || allLive)
        return;

    std::sort(anyPcPreds.begin(), anyPcPreds.end());
    anyPcPreds.erase(std::unique(anyPcPreds.begin(), anyPcPreds.end()), anyPcPreds.end());
    // visited[pair * 4 + (distance - 1)], distance capped at 4.
    std::vector<uint8_t> visited(static_cast<size_t>(pairCount) * 4u, 0u);
    std::vector<std::pair<uint32_t, uint32_t>> work;
    const auto pushPreds = [&](uint32_t pair, uint32_t distance)
    {
        const auto push = [&](uint32_t pred)
        {
            uint8_t &seen = visited[static_cast<size_t>(pred) * 4u + (distance - 1u)];
            if (!seen)
            {
                seen = 1u;
                work.emplace_back(pred, distance);
            }
        };
        push(pair == 0u ? pairCount - 1u : pair - 1u);
        for (uint32_t pred : branchPreds[pair])
            push(pred);
        for (uint32_t pred : anyPcPreds)
            push(pred);
    };
    for (uint32_t reader : readers)
        pushPreds(reader, 1u);
    while (!work.empty())
    {
        const auto [pair, distance] = work.back();
        work.pop_back();
        const DecodedInstructionPair &candidate = m_decodedCodeCache[pair];
        if (isFlagWriter(candidate.upper))
        {
            m_decodedCodeCache[pair].flagsLive = true;
            // FSSET in the same pair cancels this write's status update, so it hides nothing.
            const bool pairedFsset = !candidate.iBit && ((candidate.lower >> 25) & 0x7Fu) == 0x15u;
            if (distance >= 4u && !pairedFsset)
                continue;
        }
        pushPreds(pair, std::min(distance + 1u, 4u));
    }
}

namespace
{
    // The region of the executable that the game copies its microcode from, its compiled chunks, and
    // an index from each 4-pair window of the region to the pairs where it starts.
    constexpr uint32_t kWindowPairs = 4u;
    constexpr size_t kMaxWindowStarts = 16u;
    struct CompiledRegion
    {
        const uint8_t *bytes = nullptr;
        uint32_t pairs = 0;
        std::vector<VU1Interpreter::CompiledChunk> chunks;
        std::unordered_map<uint64_t, std::vector<uint32_t>> windows;
        std::once_flag indexed;
    };
    CompiledRegion &compiledRegion()
    {
        static CompiledRegion region;
        return region;
    }
    uint64_t windowKey(const uint8_t *pairs)
    {
        return VU1Interpreter::hashCode(pairs, kWindowPairs * 8u);
    }
    uint64_t pairBits(const uint8_t *code, uint32_t pairIndex)
    {
        uint64_t bits;
        std::memcpy(&bits, code + pairIndex * 8u, sizeof(bits));
        return bits;
    }
    bool compiledProgramsEnabled()
    {
        // PS2X_VU1_RECOMPILED=0 runs every program in the interpreter.
        static const bool enabled = []
        {
            const char *value = std::getenv("PS2X_VU1_RECOMPILED");
            return !(value && value[0] == '0');
        }();
        return enabled;
    }
}

void VU1Interpreter::registerCompiledRegion(const uint8_t *bytes, uint32_t size)
{
    CompiledRegion &region = compiledRegion();
    region.bytes = bytes;
    region.pairs = size / 8u;
    const size_t chunkCount = (region.pairs + kCompiledChunkPairs - 1u) / kCompiledChunkPairs;
    if (region.chunks.size() < chunkCount)
        region.chunks.resize(chunkCount);
}

void VU1Interpreter::registerCompiledChunk(uint32_t chunkIndex, CompiledChunk chunk)
{
    CompiledRegion &region = compiledRegion();
    if (region.chunks.size() <= chunkIndex)
        region.chunks.resize(chunkIndex + 1u);
    region.chunks[chunkIndex] = chunk;
}

uint64_t VU1Interpreter::hashCode(const uint8_t *code, uint32_t codeSize)
{
    uint64_t hash = 1469598103934665603ull; // FNV-1a
    for (uint32_t i = 0; i < codeSize; ++i)
        hash = (hash ^ code[i]) * 1099511628211ull;
    return hash;
}

// Matches the loaded code to the region by content: from each pair, the longest run of pairs equal
// to a run of region pairs that starts with the same 4-pair window. Pairs in a matched run get their
// region pair index when its chunk was compiled.
void VU1Interpreter::matchCompiledRegion(const uint8_t *vuCode, uint32_t pairCount)
{
    m_pairRegion.fill(-1);
    m_hasCompiledChunks = false;
    CompiledRegion &region = compiledRegion();
    // Compiled code assumes a full 16 KiB code image (VU1CompiledAccess::setPc).
    if (m_unit != Unit::VU1 || pairCount != kMaxDecodedPairs || !region.bytes || !compiledProgramsEnabled())
        return;
    std::call_once(region.indexed, [&region]
    {
        for (uint32_t start = 0; start + kWindowPairs <= region.pairs; ++start)
        {
            std::vector<uint32_t> &starts = region.windows[windowKey(region.bytes + start * 8u)];
            if (starts.size() < kMaxWindowStarts)
                starts.push_back(start);
        }
    });
    for (uint32_t pair = 0; pair + kWindowPairs <= pairCount;)
    {
        uint32_t bestStart = 0, bestLength = 0;
        const auto found = region.windows.find(windowKey(vuCode + pair * 8u));
        if (found != region.windows.end())
        {
            for (const uint32_t start : found->second)
            {
                uint32_t length = 0;
                while (pair + length < pairCount && start + length < region.pairs &&
                       pairBits(vuCode, pair + length) == pairBits(region.bytes, start + length))
                    ++length;
                if (length > bestLength)
                {
                    bestLength = length;
                    bestStart = start;
                }
            }
        }
        if (bestLength < kWindowPairs) // no match (or a hash collision)
        {
            ++pair;
            continue;
        }
        for (uint32_t k = 0; k < bestLength; ++k)
        {
            if (region.chunks[(bestStart + k) / kCompiledChunkPairs])
            {
                m_pairRegion[pair + k] = static_cast<int32_t>(bestStart + k);
                m_hasCompiledChunks = true;
            }
        }
        pair += bestLength;
    }
}

// Runs compiled chunks from the current pc until the program ends, the budget runs out, or the pc
// reaches code without a compiled chunk (kCompiledFallback: the interpreter continues there).
int VU1Interpreter::runCompiled(uint64_t budgetEnd, uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory)
{
    if (!VU1CompiledAccess::constantRegsIntact(*this))
        return kCompiledFallback;
    const std::vector<CompiledChunk> &chunks = compiledRegion().chunks;
    for (;;)
    {
        if (m_state.pc >= m_cachedCodeSize)
            return kCompiledFallback;
        const int32_t regionPair = VU1CompiledAccess::regionPair(*this);
        if (regionPair < 0)
            return kCompiledFallback;
        const int result = chunks[regionPair / kCompiledChunkPairs](*this, budgetEnd, vuData, dataSize, gs, memory);
        if (result != VU1CompiledAccess::kRedispatch)
            return result;
    }
}

// PS2X_VU1_CODE_DUMP=<dir>: finds microcode the recompiler does not cover. When the interpreter runs
// a pair with no compiled code, the code image goes to <dir>/vu1code_<hash>.bin (16 KiB, once per
// image) and "<hash> <pc>" to <dir>/vu1uncovered.txt (once per image and 512 bytes of code).
bool VU1Interpreter::codeDumpEnabled()
{
    static const bool enabled = []
    {
        const char *dir = std::getenv("PS2X_VU1_CODE_DUMP");
        return dir && *dir;
    }();
    return enabled;
}

void VU1Interpreter::dumpCodeImage(const uint8_t *code, uint32_t codeSize, uint64_t hash, uint32_t pc)
{
    static const char *dir = std::getenv("PS2X_VU1_CODE_DUMP");
    static std::mutex mutex;
    static std::vector<uint64_t> images;
    static std::vector<std::pair<uint64_t, uint32_t>> seen;
    std::lock_guard<std::mutex> lock(mutex);
    if (std::find(seen.begin(), seen.end(), std::make_pair(hash, pc / 0x200u)) != seen.end())
        return;
    seen.emplace_back(hash, pc / 0x200u);
    char path[1024];
    if (std::find(images.begin(), images.end(), hash) == images.end())
    {
        images.push_back(hash);
        std::snprintf(path, sizeof(path), "%s/vu1code_%016llx.bin", dir, static_cast<unsigned long long>(hash));
        if (FILE *file = std::fopen(path, "wb"))
        {
            std::fwrite(code, 1, codeSize, file);
            std::fclose(file);
        }
    }
    std::snprintf(path, sizeof(path), "%s/vu1uncovered.txt", dir);
    if (FILE *file = std::fopen(path, "a"))
    {
        std::fprintf(file, "%016llx %x\n", static_cast<unsigned long long>(hash), pc);
        std::fclose(file);
    }
}

std::vector<VU1Interpreter::DecodedInstructionPair> VU1CompiledAccess::decodeImage(const uint8_t *code, uint32_t codeSize)
{
    auto vu = std::make_unique<VU1Interpreter>(VU1Interpreter::Unit::VU1);
    vu->rebuildDecodedCodeCache(code, codeSize, nullptr, 0u);
    const uint32_t pairCount = std::min<uint32_t>(codeSize / 8u, VU1Interpreter::kMaxDecodedPairs);
    return std::vector<Pair>(vu->m_decodedCodeCache.begin(), vu->m_decodedCodeCache.begin() + pairCount);
}

void VU1Interpreter::rebuildDecodedCodeCache(const uint8_t *vuCode, uint32_t codeSize,
                                             const PS2Memory *memory, uint64_t generation)
{
    const uint32_t pairCount = std::min<uint32_t>(codeSize / 8u, kMaxDecodedPairs);
    bool readsFlags = m_unit != Unit::VU1;
    for (uint32_t i = 0; i < pairCount; ++i)
    {
        m_decodedCodeCache[i] = decodeInstructionPair(vuCode, i * 8u);
        const DecodedInstructionPair &pair = m_decodedCodeCache[i];
        if (!pair.iBit)
        {
            // FSEQ 0x14, FSSET 0x15, FSAND 0x16, FSOR 0x17, FMEQ 0x18, FMAND 0x1A, FMOR 0x1B
            const uint32_t opHi = (pair.lower >> 25) & 0x7Fu;
            if ((opHi >= 0x14u && opHi <= 0x18u) || opHi == 0x1Au || opHi == 0x1Bu)
                readsFlags = true;
        }
    }
    m_cachedCodeReadsFlags = readsFlags;
    computeFlagLiveness(pairCount);
    matchCompiledRegion(vuCode, pairCount);
    uint32_t run = 0u;
    for (uint32_t i = pairCount; i-- > 0u;)
    {
        const bool joined = i + 1u < pairCount && m_pairRegion[i + 1u] == m_pairRegion[i] + 1;
        run = m_pairRegion[i] < 0 ? 0u : joined ? run + 1u : 1u;
        m_pairRun[i] = static_cast<uint16_t>(run);
        m_pairFlagsLive[i] = m_decodedCodeCache[i].flagsLive ? 1u : 0u;
    }
    m_cachedCodeHash = codeDumpEnabled() ? hashCode(vuCode, codeSize) : 0u;

    m_cachedVuCode = vuCode;
    m_cachedMemory = memory;
    m_cachedCodeSize = codeSize;
    m_cachedCodeGeneration = generation;
    m_decodedCodeCacheValid = true;
}

const VU1Interpreter::DecodedInstructionPair &VU1Interpreter::getDecodedInstructionPairForPc(
    const uint8_t *vuCode, uint32_t codeSize, PS2Memory *memory, uint32_t pc)
{
    const auto uncached = [&]() -> const DecodedInstructionPair &
    {
        m_flagsLive = true;
        m_uncachedDecoded = decodeInstructionPair(vuCode, pc);
        return m_uncachedDecoded;
    };
    if ((pc & 7u) != 0u)
        return uncached();

    const bool trackedVu1Code = memory != nullptr &&
                                ((m_unit == Unit::VU1 && vuCode == memory->getVU1Code()) ||
                                 (m_unit == Unit::VU0 && vuCode == memory->getVU0Code()));
    if (!trackedVu1Code)
        return uncached();

    const uint64_t generation = m_unit == Unit::VU1 ? memory->getVU1CodeGeneration() : memory->getVU0CodeGeneration();
    if (!m_decodedCodeCacheValid ||
        m_cachedVuCode != vuCode ||
        m_cachedMemory != memory ||
        m_cachedCodeSize != codeSize ||
        m_cachedCodeGeneration != generation)
    {
        rebuildDecodedCodeCache(vuCode, codeSize, memory, generation);
    }
    const uint32_t pairIndex = pc / 8u;
    if (pairIndex >= kMaxDecodedPairs)
        return uncached();
    m_flagsLive = m_decodedCodeCache[pairIndex].flagsLive;
    return m_decodedCodeCache[pairIndex];
}

void VU1Interpreter::reportReservedInstruction(bool upper, uint32_t instruction)
{
    RUNTIME_ERROR(
        "[VU" << (m_unit == Unit::VU1 ? "1" : "0")
              << " reserved " << (upper ? "upper" : "lower")
              << "] cycle=" << m_cycle
              << " pc=0x" << std::hex << m_state.pc
              << " instruction=0x" << instruction
              << std::dec << '\n');
    m_stopRequested = true;
}

void VU1Interpreter::execute(uint8_t *vuCode, uint32_t codeSize,
                             uint8_t *vuData, uint32_t dataSize,
                             GS &gs, PS2Memory *memory,
                             uint32_t startPC, uint32_t top, uint32_t itop,
                             uint32_t maxCycles)
{
    resetScheduler();
    m_state.pc = startPC & microAddressMask();
    m_state.ebit = false;
    m_state.haltAfterDelaySlot = false;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_state.top = top;
    m_state.itop = itop;
    m_state.branchPending = false;
    m_state.branchTarget = 0;
    m_state.branchDelay = 0;
    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

void VU1Interpreter::resume(uint8_t *vuCode, uint32_t codeSize,
                            uint8_t *vuData, uint32_t dataSize,
                            GS &gs, PS2Memory *memory,
                            uint32_t top, uint32_t itop, uint32_t maxCycles)
{
    m_state.top = top;
    m_state.itop = itop;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
}

void VU1Interpreter::run(uint8_t *vuCode, uint32_t codeSize,
                         uint8_t *vuData, uint32_t dataSize,
                         GS &gs, PS2Memory *memory, uint32_t maxCycles)
{
    m_activeVuData = vuData;
    m_activeVuDataSize = dataSize;
    m_activeGs = &gs;
    m_activeMemory = memory;

    const int previousRoundingMode = std::fegetround();
    const bool useVuRounding = std::fesetround(FE_TOWARDZERO) == 0;
    const uint64_t budgetEnd = m_cycle + maxCycles;
    bool programEnded = false;
    // Validate (and rebuild if needed) the decoded cache once; lookups below index it directly.
    const bool cacheTracked =
        &getDecodedInstructionPairForPc(vuCode, codeSize, memory, 0u) == &m_decodedCodeCache[0];
    const uint32_t cachedPairs = std::min<uint32_t>(codeSize / 8u, kMaxDecodedPairs);
    // Later cycles commit in advanceOneCycle, right after the cycle count moves.
    commitReadyPipelines();
    // Compiled chunks run where the loaded code matched them; the interpreter runs the rest and hands
    // back to compiled code at the next pair that has some. Both switch only between pairs.
    const bool useCompiled = cacheTracked && m_hasCompiledChunks && codeSize == m_cachedCodeSize &&
                             dataSize == VU1CompiledAccess::kCompiledDataSize;
    const bool dumping = cacheTracked && codeDumpEnabled();
    bool tryCompiled = useCompiled;
    bool interpretOne = false; // compiled code just handed this pc back
    uint32_t dumpedBlock = ~0u;
    while (m_cycle < budgetEnd && !m_stopRequested)
    {
        if (tryCompiled)
        {
            tryCompiled = false;
            const int result = runCompiled(budgetEnd, vuData, dataSize, gs, memory);
            if (result == kPairEnded)
            {
                programEnded = true;
                break;
            }
            if (result == kPairBudget)
                break;
            // Interpret this pair; try compiled code again from the next one.
            interpretOne = true;
            continue;
        }
        if (m_state.pc + 8u > codeSize)
            break;
        if (useCompiled && !interpretOne && VU1CompiledAccess::regionPair(*this) >= 0)
        {
            tryCompiled = true;
            continue;
        }
        interpretOne = false;
        if (dumping && m_state.pc / 0x200u != dumpedBlock && VU1CompiledAccess::regionPair(*this) < 0)
        {
            dumpedBlock = m_state.pc / 0x200u;
            dumpCodeImage(vuCode, codeSize, m_cachedCodeHash, m_state.pc);
        }

        // The code cannot change while VU1 runs, so a tracked cache stays valid for the whole run.
        const uint32_t pairIndex = m_state.pc >> 3;
        const DecodedInstructionPair &decoded =
            (cacheTracked && (m_state.pc & 7u) == 0u && pairIndex < cachedPairs)
                ? (m_flagsLive = m_decodedCodeCache[pairIndex].flagsLive, m_decodedCodeCache[pairIndex])
                : getDecodedInstructionPairForPc(vuCode, codeSize, memory, m_state.pc);
        if (decoded.upperUsage.reserved || decoded.lowerUsage.reserved)
        {
            reportReservedInstruction(decoded.upperUsage.reserved, decoded.upperUsage.reserved ? decoded.upper : decoded.lower);
            break;
        }

        const int pairResult = execPair(decoded, budgetEnd, vuData, dataSize, gs, memory, codeSize);
        if (pairResult == kPairBudget)
            break;
        if (pairResult == kPairEnded)
        {
            programEnded = true;
            break;
        }
    }

    if (programEnded)
    {
        flushPipelines();
        m_state.ebit = false;
        m_state.haltAfterDelaySlot = false;
        m_pendingHaltD = false;
        m_pendingHaltT = false;
    }
    m_state.cycles = m_cycle;
    if (useVuRounding && previousRoundingMode != -1)
        std::fesetround(previousRoundingMode);
}
