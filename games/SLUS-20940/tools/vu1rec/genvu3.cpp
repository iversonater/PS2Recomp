// vu1recomp: turns VU1 code images into C++ with each instruction pair specialized: the steps of
// VU1Interpreter::execPair emitted with the pair's decoded fields as constants (VU1CompiledAccess
// helpers), rare pairs and stalls going out of line to the interpreter's own code.
// Straight runs of pairs become one function each, with the checks execPair makes per pair made once per run.
#include <array>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>
#define private public
#define protected public
#include "runtime/ps2_memory.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_vu1.h"
#include "ps2_vu1_inline.h"
#undef private
#undef protected

void PS2Memory::submitGifPacket(GifPathId, const uint8_t *, uint32_t, bool, bool) {}
void GS::processGIFPacket(const uint8_t *, uint32_t) {}

using Pair = VU1Interpreter::DecodedInstructionPair;
using Usage = VU1Interpreter::InstructionUsage;

static std::vector<std::vector<uint8_t>> readImages(const char *path)
{
    std::vector<std::vector<uint8_t>> out;
    FILE *f = std::fopen(path, "rb");
    if (!f)
        return out;
    std::fseek(f, 0, SEEK_END);
    const long size = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (size == 0x4000)
    {
        out.emplace_back(0x4000);
        std::fread(out.back().data(), 0x4000, 1, f);
        std::fclose(f);
        return out;
    }
    for (;;)
    {
        uint32_t hdr[7];
        if (std::fread(hdr, sizeof(hdr), 1, f) != 1 || hdr[0] != 0x42435556u)
            break;
        if (hdr[6])
        {
            out.emplace_back(0x4000);
            std::fread(out.back().data(), 0x4000, 1, f);
        }
        std::fseek(f, 0x4000 + sizeof(VU1State) + 8 + 4 + sizeof(VU1State) + 8 + 8 + 8 + 4 + 4, SEEK_CUR);
    }
    std::fclose(f);
    return out;
}

static void emit(std::string &out, const char *format, ...)
{
    char line[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(line, sizeof(line), format, args);
    va_end(args);
    out += line;
}

static std::string usage(const Usage &u)
{
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{.vfRead = {{{%u, %u}, {%u, %u}}}, .vfWrite = {%u, %u}, .vfReadCount = %u, .viRead = 0x%x, .viWrite = 0x%x, "
                  ".accRead = %u, .accWrite = %u, .latency = %u, .vfLatency = %u, .viLatency = %u, .pipeline = static_cast<A::Pipeline>(%u), "
                  ".waitQ = %d, .waitP = %d, .readsClip = %d, .writesClip = %d, .delaysNextBranchRead = %d, .reserved = %d}",
                  u.vfRead[0].reg, u.vfRead[0].lanes, u.vfRead[1].reg, u.vfRead[1].lanes, u.vfWrite.reg, u.vfWrite.lanes,
                  u.vfReadCount, u.viRead, u.viWrite, u.accRead, u.accWrite, u.latency, u.vfLatency, u.viLatency,
                  static_cast<unsigned>(u.pipeline), u.waitQ, u.waitP, u.readsClip, u.writesClip, u.delaysNextBranchRead, u.reserved);
    return buf;
}

template <size_t N>
static std::string bytes(const uint8_t (&a)[N])
{
    std::string s = "{";
    for (size_t i = 0; i < N; ++i)
        s += (i ? ", " : "") + std::to_string(a[i]);
    return s + "}";
}

static std::string pairInit(const Pair &p)
{
    char head[256];
    std::snprintf(head, sizeof(head), "{.lower = 0x%08xu, .upper = 0x%08xu, ", p.lower, p.upper);
    std::string s = head;
    s += ".lowerUsage = " + usage(p.lowerUsage) + ", .upperUsage = " + usage(p.upperUsage);
    char mid[512];
    std::snprintf(mid, sizeof(mid),
                  ", .iBit = %d, .eBit = %d, .mBit = %d, .dBit = %d, .tBit = %d, .upperVfShadowReg = %u, .suppressedLowerVf = %u, "
                  ".flagsLive = %d, .writtenVi = %u, .vfReadCount = %u, .vfReadFlat = ",
                  p.iBit, p.eBit, p.mBit, p.dBit, p.tBit, p.upperVfShadowReg, p.suppressedLowerVf, p.flagsLive, p.writtenVi,
                  p.vfReadCount);
    s += mid + bytes(p.vfReadFlat);
    s += ", .vfReadRegCount = " + std::to_string(p.vfReadRegCount) + ", .vfReadRegs = " + bytes(p.vfReadRegs);
    char tail[160];
    std::snprintf(tail, sizeof(tail), ", .viReadMask = 0x%x, .accReadLanes = %u, .lowerKind = %u, .vfWriteCount = %u, .vfWriteFlat = ",
                  p.viReadMask, p.accReadLanes, p.lowerKind, p.vfWriteCount);
    s += tail + bytes(p.vfWriteFlat) + ", .vfWriteLatency = " + bytes(p.vfWriteLatency) + "}";
    return s;
}

static uint32_t lowestBit(uint32_t m)
{
    uint32_t i = 0;
    while (!(m & 1u))
        m >>= 1, ++i;
    return i;
}


static bool isBranch(const Pair &p) { return p.lowerUsage.pipeline == VU1Interpreter::PipelineBranch; }
static bool isReserved(const Pair &p) { return p.upperUsage.reserved || p.lowerUsage.reserved; }
// Pairs with E/D/T bits stay with the interpreter's own step.
static bool isPlain(const Pair &p) { return !isReserved(p) && !p.eBit && !p.dBit && !p.tBit; }
static uint32_t special(uint32_t i) { return (i & 3u) | ((i >> 4) & 0x7Cu); }
static bool upperWritesFlags(uint32_t u)
{
    const uint32_t op = u & 0x3Fu;
    if (op >= 0x30u && op < 0x3Cu)
        return false;
    const uint32_t cls = op >= 0x3Cu ? special(u) : op;
    return cls <= 0x0Fu || (cls >= 0x18u && cls <= 0x1Cu) || cls == 0x1Eu || (cls >= 0x20u && cls <= 0x2Au) || (cls >= 0x2Cu && cls <= 0x2Eu);
}
static bool upperWritesVf0(uint32_t u)
{
    if (DEST(u) == 0u)
        return false;
    if ((u & 0x3Fu) < 0x3Cu)
        return FD(u) == 0u;
    const uint32_t sp = special(u);
    return ((sp >= 0x10u && sp <= 0x17u) || sp == 0x1Du) && FT(u) == 0u;
}
// Lower ops with an FT destination: LQ, and the special group's moves and loads.
static bool lowerWritesVf0(const Pair &p)
{
    if (p.iBit || p.lower == 0u || p.lower == 0x8000033Cu || FT(p.lower) != 0u)
        return false;
    const uint32_t opHi = (p.lower >> 25) & 0x7Fu;
    if (opHi == 0x00u)
        return true;
    if (opHi != 0x40u || (p.lower & 0x3Fu) < 0x3Cu)
        return false;
    const uint32_t sp = special(p.lower);
    return sp == 0x30u || sp == 0x31u || sp == 0x34u || sp == 0x36u || sp == 0x3Du || sp == 0x40u || sp == 0x41u || sp == 0x64u;
}
static uint32_t viLatency(const Pair &p) { return p.lowerUsage.viLatency != 0u ? p.lowerUsage.viLatency : p.lowerUsage.latency; }
static bool recordsVi(const Pair &p) { return p.writtenVi != 0u && p.lowerUsage.delaysNextBranchRead; }

// usage: genvu3 <out-prefix> <include-spelling> <executable> <region-start-hex> <region-end-hex>
// Compiles the region of the executable the game copies its VU1 microcode from, in chunks of 64
// pairs addressed by pair index in the region. At run time the loaded code is matched to the region
// by content (VU1Interpreter::matchCompiledRegion), wherever the game put it in VU1 memory.
// Writes <out-prefix>_region.cpp (the region's bytes) and <out-prefix>_NN.cpp (the chunks).
int main(int argc, char **argv)
{
    if (argc != 6)
    {
        std::printf("usage: genvu3 <out-prefix> <include-spelling> <executable> <region-start-hex> <region-end-hex>\n");
        return 2;
    }
    constexpr uint32_t kCodeSize = 0x4000u;
    constexpr uint32_t kChunkPairs = VU1Interpreter::kCompiledChunkPairs;
    const uint32_t regionStart = static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 16)) & ~7u;
    const uint32_t regionEnd = static_cast<uint32_t>(std::strtoul(argv[5], nullptr, 16)) & ~7u;
    std::vector<uint8_t> region;
    {
        FILE *f = std::fopen(argv[3], "rb");
        if (!f)
            return 2;
        std::fseek(f, 0, SEEK_END);
        const long size = std::ftell(f);
        if (regionEnd <= regionStart || regionEnd > static_cast<uint32_t>(size))
            return 2;
        region.resize(regionEnd - regionStart);
        std::fseek(f, static_cast<long>(regionStart), SEEK_SET);
        std::fread(region.data(), 1, region.size(), f);
        std::fclose(f);
    }
    const uint32_t regionPairs = static_cast<uint32_t>(region.size() / 8u);
    const uint32_t chunkCount = (regionPairs + kChunkPairs - 1u) / kChunkPairs;
    const uint32_t perFile = std::getenv("GEN_PER_FILE") ? static_cast<uint32_t>(std::atoi(std::getenv("GEN_PER_FILE"))) : 8u;

    {
        char path[1024];
        std::snprintf(path, sizeof(path), "%s_region.cpp", argv[1]);
        FILE *o = std::fopen(path, "w");
        if (!o)
            return 2;
        std::fprintf(o, "// Generated by genvu3 (VU1 microcode recompiler). Do not edit.\n#include \"%s\"\n\n", argv[2]);
        std::fprintf(o, "// The microcode region: executable file offsets 0x%x-0x%x.\nnamespace vu1rec_region\n{\nalignas(8) const uint8_t kRegion[0x%zx] = {", regionStart, regionEnd, region.size());
        for (size_t i = 0; i < region.size(); ++i)
            std::fprintf(o, "%s%u", i % 32 == 0 ? "\n    " : "", region[i]), std::fputs(i + 1 < region.size() ? "," : "", o);
        std::fprintf(o, "\n};\nstruct Register\n{\n    Register() { VU1Interpreter::registerCompiledRegion(kRegion, sizeof(kRegion)); }\n} g_register;\n} // namespace\n");
        std::fclose(o);
    }

    VU1Interpreter scratch;
    FILE *o = nullptr;
    uint32_t fileIndex = 0, inFile = 0;
    std::string regs;
    const auto closeFile = [&]
    {
        if (!o)
            return;
        std::fprintf(o, "\nstruct Register\n{\n    Register()\n    {\n%s    }\n} g_register;\n} // namespace\n", regs.c_str());
        std::fclose(o);
        o = nullptr;
        regs.clear();
        inFile = 0;
    };
    size_t emitted = 0, specialized = 0, chunkFunctions = 0, skipped = 0, runs = 0;
    // Pairs other code jumps to. Runs start there; relative branches keep their distance wherever the code is loaded.
    std::vector<bool> target(regionPairs + 1u, false);
    for (uint32_t k = 0; k < regionPairs; ++k)
    {
        uint32_t lower, upper;
        std::memcpy(&lower, region.data() + k * 8u, 4);
        std::memcpy(&upper, region.data() + k * 8u + 4u, 4);
        const uint32_t opHi = (lower >> 25) & 0x7Fu;
        if ((upper & 0x80000000u) == 0u && (opHi == 0x20u || opHi == 0x21u || opHi == 0x28u || opHi == 0x29u || (opHi >= 0x2Cu && opHi <= 0x2Fu)))
        {
            const int64_t t = static_cast<int64_t>(k) + 1 + IMM11(lower);
            if (t >= 0 && t < regionPairs)
                target[static_cast<size_t>(t)] = true;
        }
    }
    std::vector<uint8_t> image(kCodeSize);
    for (uint32_t c = 0; c < chunkCount; ++c)
    {
        const uint32_t lo = c * kChunkPairs;
        const uint32_t n = std::min(kChunkPairs, regionPairs - lo);
        std::fill(image.begin(), image.end(), 0);
        std::memcpy(image.data(), region.data() + lo * 8u, n * 8u);
        const std::vector<Pair> pairs = VU1CompiledAccess::decodeImage(image.data(), kCodeSize);
        // A chunk of nothing but reserved instructions is data, not microcode.
        bool anyCode = false;
        for (uint32_t k = 0; k < n; ++k)
            anyCode = anyCode || !(pairs[k].upperUsage.reserved || pairs[k].lowerUsage.reserved);
        if (!anyCode)
        {
            ++skipped;
            continue;
        }
        if (!o)
        {
            char path[1024];
            std::snprintf(path, sizeof(path), "%s_%02u.cpp", argv[1], fileIndex);
            o = std::fopen(path, "w");
            if (!o)
                return 2;
            std::fprintf(o, "// Generated by genvu3 (VU1 microcode recompiler). Do not edit.\n#include \"%s\"\n\n", argv[2]);
            std::fprintf(o, "// A named namespace per file: unity builds may combine generated files.\nnamespace vu1rec_%02u\n{\nusing A = VU1CompiledAccess;\n", fileIndex);
            ++fileIndex;
        }
        ++chunkFunctions;
        char tag[16];
        std::snprintf(tag, sizeof(tag), "%04x", c);
        std::fprintf(o, "\n// ---- chunk %u: region pairs 0x%x-0x%x (executable offsets 0x%x-0x%x) ----\n", c, lo, lo + n - 1u,
                     regionStart + lo * 8u, regionStart + (lo + n) * 8u - 1u);
        for (uint32_t k = 0; k < n; ++k)
            std::fprintf(o, "constexpr A::Pair k%s_%02x%s;\n", tag, k, pairInit(pairs[k]).c_str());
        char reg[160];
        std::snprintf(reg, sizeof(reg), "        VU1Interpreter::registerCompiledChunk(%u, &chunk%s);\n", c, tag);
        regs += reg;
        std::string body;
        emit(body, "\nint chunk%s(VU1Interpreter &vu, uint64_t budgetEnd, uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory)\n{\n", tag);
        emit(body, "dispatch:\n    switch (A::regionPair(vu) - 0x%x)\n    {\n", lo);
        for (uint32_t k = 0; k < n; ++k)
            emit(body, "    case %u: goto L%02x;\n", k, k);
        emit(body, "    default: return A::kRedispatch;\n    }\n");
        bool leader = true; // the previous pair does not flow into a run that already covers this one
        uint32_t covered = 0;
        for (uint32_t k = 0; k < n; ++k)
        {
            ++emitted;
            const auto name = [&](uint32_t j) { char b[24]; std::snprintf(b, sizeof(b), "k%s_%02x", tag, j); return std::string(b); };
            const auto follow = [&](uint32_t next)
            {
                char b[200];
                if (next < n)
                    std::snprintf(b, sizeof(b), "if (A::nextRegionPair(vu) != 0x%x) goto dispatch;", lo + next);
                else
                    std::snprintf(b, sizeof(b), "goto dispatch;");
                return std::string(b);
            };
            emit(body, "L%02x:\n", k);
            if (isReserved(pairs[k]))
            {
                emit(body, "    return A::kFallback;\n");
                covered = k + 1u;
                continue;
            }
            leader = k == 0u || k >= covered || target[lo + k];
            // The run from here: up to the next jump target, an unusual pair, or a branch's delay slot.
            uint32_t len = 0;
            bool branch = false;
            if (leader)
            {
                while (k + len < n && isPlain(pairs[k + len]) && (len == 0u || !target[lo + k + len]))
                {
                    const uint32_t j = k + len;
                    if (isBranch(pairs[j]))
                    {
                        if (j + 1u < n && isPlain(pairs[j + 1u]) && !isBranch(pairs[j + 1u]))
                        {
                            len += 2u;
                            branch = true;
                        }
                        break;
                    }
                    ++len;
                }
            }
            if (len != 0u)
            {
                ++runs;
                specialized += len;
                covered = std::max(covered, k + len);
                std::string s;
                char line[256];
                std::snprintf(line, sizeof(line), "\nPS2_NOINLINE static int run%s_%02x(VU1Interpreter &vu, uint64_t budgetEnd, uint8_t *vuData, GS &gs, PS2Memory *memory)\n{\n", tag, k);
                s += line;
                s += "    constexpr uint32_t dataSize = A::kCompiledDataSize;\n    const uint32_t at = A::pairIndex(vu);\n";
                for (uint32_t d = 0; d < len; ++d)
                {
                    const uint32_t j = k + d;
                    const Pair &p = pairs[j];
                    const auto pipe = p.lowerUsage.pipeline;
                    // Which operands can still be pending? Writes before the run are at least d + 1 cycles old, writes
                    // in it at least their distance, and no VF or VI write takes more than kMaxLatency cycles.
                    constexpr uint32_t kMaxLatency = 4u;
                    std::string gate;
                    const auto add = [&](const std::string &test) { gate += (gate.empty() ? "" : " || ") + test; };
                    for (uint32_t r = 0; r < p.vfReadRegCount; ++r)
                    {
                        const uint32_t reg = p.vfReadRegs[r];
                        bool pending = reg != 0u && d + 1u < kMaxLatency;
                        for (uint32_t e = 1u; e <= d && e < kMaxLatency; ++e)
                            for (uint32_t w = 0; w < pairs[j - e].vfWriteCount; ++w)
                            {
                                if (pairs[j - e].vfWriteLatency[w] > kMaxLatency) { std::printf("latency\n"); return 3; }
                                pending = pending || (pairs[j - e].vfWriteFlat[w] / 4u == reg && pairs[j - e].vfWriteLatency[w] > e);
                            }
                        if (pending)
                            add("A::vfBusy(vu, " + std::to_string(reg) + ")");
                    }
                    for (uint32_t m = p.viReadMask; m; m &= m - 1u)
                    {
                        const uint32_t reg = lowestBit(m);
                        bool pending = d + 1u < kMaxLatency;
                        for (uint32_t e = 1u; e <= d && e < kMaxLatency; ++e)
                            pending = pending || (((pairs[j - e].lowerUsage.viWrite >> reg) & 1u) != 0u && viLatency(pairs[j - e]) > e);
                        if (pending)
                            add("A::viBusy(vu, " + std::to_string(reg) + ")");
                    }
                    static_assert(VU1Interpreter::kAccForwardLatency == 1u, "ACC is always ready for the next pair");
                    if (pipe == VU1Interpreter::PipelineFdiv || p.lowerUsage.waitQ)
                        add("A::fdivBusy(vu)");
                    if (pipe == VU1Interpreter::PipelineEfu)
                        add("A::efuBusy(vu)");
                    if (p.lowerUsage.waitP)
                        add("A::efuPending(vu)");
                    if (pipe == VU1Interpreter::PipelineXgkick)
                        add("A::xgkickBusy(vu)");
                    std::snprintf(line, sizeof(line), "        { // %02x\n", j);
                    s += line;
                    if (!gate.empty())
                    {
                        std::snprintf(line, sizeof(line), "            A::setPc(vu, at + %uu);\n            if (!A::stall(vu, %s, budgetEnd)) return A::kBudget;\n            if (!A::budgetCovers(vu, budgetEnd, %u)) return A::kContinue;\n",
                                      d, name(j).c_str(), len - d);
                        s += "        if (" + gate + ")\n        {\n" + line + "        }\n";
                    }
                    const uint32_t w = p.writtenVi;
                    if (recordsVi(p))
                        s += "        const int32_t oldVi = A::vi(vu, " + std::to_string(w) + ");\n";
                    if (upperWritesFlags(p.upper))
                        s += "        A::flagsLiveAt(vu, at + " + std::to_string(d) + "u);\n";
                    const std::string shadow = std::to_string(p.upperVfShadowReg);
                    if (p.upperVfShadowReg != 0u)
                        s += "        const __m128 oldVf = A::loadVf(vu, " + shadow + ");\n";
                    std::snprintf(line, sizeof(line), "        A::upper(vu, 0x%08xu);\n", p.upper);
                    s += line;
                    if (p.upperVfShadowReg != 0u)
                        s += "        const __m128 upperVf = A::loadVf(vu, " + shadow + ");\n        A::storeVf(vu, " + shadow + ", oldVf);\n";
                    if (p.iBit)
                    {
                        float imm;
                        std::memcpy(&imm, &p.lower, 4);
                        const float norm = scratch.normalizeOperand(imm);
                        uint32_t bits;
                        std::memcpy(&bits, &norm, 4);
                        std::snprintf(line, sizeof(line), "        A::setI(vu, 0x%08xu);\n", bits);
                        s += line;
                    }
                    if (upperWritesVf0(p.upper))
                        s += "        A::vf0(vu);\n";
                    if (!p.iBit && p.lowerKind != 1u)
                    {
                        if (isBranch(p))
                            s += "        A::setPc(vu, at + " + std::to_string(d) + "u);\n";
                        const char *helper = p.lowerKind == 0 ? VU1CompiledAccess::lowerHelperName(p.lower) : nullptr;
                        if (helper)
                            std::snprintf(line, sizeof(line), "        A::%s(vu, 0x%08xu, vuData, dataSize);\n", helper, p.lower);
                        else
                            std::snprintf(line, sizeof(line), "        A::lower(vu, %u, 0x%08xu, 0x%08xu, vuData, dataSize, gs, memory);\n", p.lowerKind, p.lower, p.upper);
                        s += line;
                    }
                    if (p.upperVfShadowReg != 0u)
                        s += "        A::storeVf(vu, " + shadow + ", upperVf);\n";
                    if (w != 0u)
                        s += "        A::afterExec(vu, " + std::to_string(w) + ");\n";
                    else if (d == 0u || recordsVi(pairs[j - 1u]))
                        s += "        A::clearViBackup(vu);\n";
                    for (uint32_t i = 0; i < p.vfWriteCount;)
                    {
                        const uint32_t reg = p.vfWriteFlat[i] / 4u, lat = p.vfWriteLatency[i];
                        uint32_t lanes = 0;
                        for (; i < p.vfWriteCount && p.vfWriteFlat[i] / 4u == reg && p.vfWriteLatency[i] == lat; ++i)
                            lanes |= 1u << (p.vfWriteFlat[i] & 3u);
                        std::snprintf(line, sizeof(line), "        A::vfWriteLanes(vu, %u, %u, %u);\n", reg, lanes, lat);
                        s += line;
                    }
                    for (uint32_t m = p.lowerUsage.viWrite & 0xFFFEu; m; m &= m - 1u)
                        s += "        A::viWrite(vu, " + std::to_string(lowestBit(m)) + ", " + std::to_string(viLatency(p)) + ");\n";
                    if (recordsVi(p))
                        s += "        A::recordVi(vu, " + std::to_string(w) + ", oldVi);\n";
                    if (lowerWritesVf0(p))
                        s += "        A::vf0(vu);\n";
                    if (isBranch(p))
                        s += "        A::enterDelaySlot(vu);\n";
                    if (d + 1u == len)
                    {
                        s += "        A::setPc(vu, at + " + std::to_string(len) + "u);\n";
                        if (branch)
                            s += "        A::leaveDelaySlot(vu);\n";
                    }
                    s += "        A::advance(vu);\n        }\n";
                }
                s += "    return A::kContinue;\n}\n";
                std::fputs(s.c_str(), o);
                std::snprintf(line, sizeof(line), "    if (A::runReady(vu, budgetEnd, %u))\n    {\n        if (const int r = run%s_%02x(vu, budgetEnd, vuData, gs, memory)) return r;\n        ", len, tag, k);
                body += line + follow(k + len) + "\n";
                if (k + len < n)
                    emit(body, "        goto L%02x;\n", k + len);
                body += "    }\n";
            }
            // One pair the interpreter's way: entry inside a run, a pending branch or end, or the budget's last cycles.
            emit(body, "    if (const int r = A::generic(vu, %s, budgetEnd, vuData, dataSize, gs, memory, 0x%xu)) return r;\n    %s\n",
                         name(k).c_str(), kCodeSize, follow(k + 1u).c_str());
        }
        std::fputs(body.c_str(), o);
        std::fprintf(o, "}\n");
        if (++inFile == perFile)
            closeFile();
    }
    closeFile();
    std::printf("region 0x%x-0x%x: %u chunks, %zu compiled (%zu data-only skipped), %zu pairs, %zu run(s) covering %zu in %u file(s)\n",
                regionStart, regionEnd, chunkCount, chunkFunctions, skipped, emitted, runs, specialized, fileIndex);
    return 0;
}
