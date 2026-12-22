// vu1recomp: turns VU1 code images into C++ with each instruction pair specialized: the steps of
// VU1Interpreter::execPair emitted with the pair's decoded fields as constants (VU1CompiledAccess
// helpers), rare pairs and stalls going out of line to the interpreter's own code.
// usage: genvu2 <out.cpp> <include-spelling> <capture-or-raw-image>...
#include <array>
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
    size_t emitted = 0, specialized = 0, chunkFunctions = 0, skipped = 0;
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
        std::fprintf(o, "\nint chunk%s(VU1Interpreter &vu, uint64_t budgetEnd, uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory)\n{\n", tag);
        std::fprintf(o, "dispatch:\n    switch (A::regionPair(vu) - 0x%x)\n    {\n", lo);
        for (uint32_t k = 0; k < n; ++k)
            std::fprintf(o, "    case %u: goto L%02x;\n", k, k);
        std::fprintf(o, "    default: return A::kRedispatch;\n    }\n");
        for (uint32_t k = 0; k < n; ++k)
        {
            ++emitted;
            const Pair &p = pairs[k];
            const std::string kp = std::string("k") + tag + "_" + [&] { char b[8]; std::snprintf(b, sizeof(b), "%02x", k); return std::string(b); }();
            // Straight on to the next label only if the next pc holds the next region pair.
            char follow[160];
            if (k + 1u < n)
                std::snprintf(follow, sizeof(follow), "    if (A::nextRegionPair(vu) != 0x%x) goto dispatch;\n", lo + k + 1u);
            else
                std::snprintf(follow, sizeof(follow), "    goto dispatch;\n");
            std::fprintf(o, "L%02x:\n", k);
            if (p.upperUsage.reserved || p.lowerUsage.reserved)
            {
                std::fprintf(o, "    return A::kFallback;\n");
                continue;
            }
            if (std::getenv("GEN_GENERIC") || p.upperVfShadowReg != 0u || p.eBit || p.dBit || p.tBit)
            {
                std::fprintf(o, "    if (const int r = A::generic(vu, %s, budgetEnd, vuData, dataSize, gs, memory, 0x%xu)) return r;\n",
                             kp.c_str(), kCodeSize);
                std::fputs(follow, o);
                continue;
            }
            ++specialized;
            std::string s = "    {\n        if (A::out(vu, budgetEnd)) return A::kBudget;\n        A::flagsLive(vu);\n";
            char line[256];
            const auto pipe = p.lowerUsage.pipeline;
            const bool special = pipe == VU1Interpreter::PipelineFdiv || pipe == VU1Interpreter::PipelineEfu ||
                                 p.lowerUsage.waitQ || p.lowerUsage.waitP || pipe == VU1Interpreter::PipelineXgkick;
            std::string gate;
            if (special)
                gate = "true";
            else
            {
                for (uint32_t r = 0; r < p.vfReadRegCount; ++r)
                    gate += (gate.empty() ? "" : " || ") + std::string("A::vfBusy(vu, ") + std::to_string(p.vfReadRegs[r]) + ")";
                for (uint32_t m = p.viReadMask; m; m &= m - 1u)
                    gate += (gate.empty() ? "" : " || ") + std::string("A::viBusy(vu, ") + std::to_string(lowestBit(m)) + ")";
                for (uint32_t m = p.accReadLanes; m; m &= m - 1u)
                    gate += (gate.empty() ? "" : " || ") + std::string("A::accBusy(vu, ") + std::to_string(3u - lowestBit(m)) + ")";
            }
            if (!gate.empty())
                s += "        if (" + gate + ")\n            if (!A::stall(vu, " + kp + ", budgetEnd)) return A::kBudget;\n";
            const uint32_t w = p.writtenVi;
            const bool recordVi = w != 0u && p.lowerUsage.delaysNextBranchRead;
            if (recordVi)
                s += "        const int32_t oldVi = A::vi(vu, " + std::to_string(w) + ");\n";
            std::snprintf(line, sizeof(line), "        A::upper(vu, 0x%08xu);\n", p.upper);
            s += line;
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
            else
            {
                const char *helper = p.lowerKind == 0 ? VU1CompiledAccess::lowerHelperName(p.lower) : nullptr;
                if (helper)
                    std::snprintf(line, sizeof(line), "        A::vf0(vu);\n        A::%s(vu, 0x%08xu, vuData, dataSize);\n", helper, p.lower);
                else
                    std::snprintf(line, sizeof(line), "        A::vf0(vu);\n        A::lower(vu, %u, 0x%08xu, 0x%08xu, vuData, dataSize, gs, memory);\n",
                                  p.lowerKind, p.lower, p.upper);
                s += line;
            }
            s += "        A::afterExec(vu, " + std::to_string(w) + ");\n";
            for (uint32_t i = 0; i < p.vfWriteCount; ++i)
                s += "        A::vfWrite(vu, " + std::to_string(p.vfWriteFlat[i]) + ", " + std::to_string(p.vfWriteLatency[i]) + ");\n";
            if (const uint32_t viw = p.lowerUsage.viWrite & 0xFFFEu)
            {
                const uint32_t lat = p.lowerUsage.viLatency != 0u ? p.lowerUsage.viLatency : p.lowerUsage.latency;
                for (uint32_t m = viw; m; m &= m - 1u)
                    s += "        A::viWrite(vu, " + std::to_string(lowestBit(m)) + ", " + std::to_string(lat) + ");\n";
            }
            for (uint32_t m = p.upperUsage.accWrite & 0xFu; m; m &= m - 1u)
                s += "        A::accWrite(vu, " + std::to_string(3u - lowestBit(m)) + ");\n";
            if (recordVi)
                s += "        A::recordVi(vu, " + std::to_string(w) + ", oldVi);\n";
            s += "        A::zeroRegs(vu);\n        A::nextPc(vu);\n";
            const bool branchPair = pipe == VU1Interpreter::PipelineBranch;
            s += std::string("        const bool ended = A::endPending(vu) && A::endSlow(vu, ") + (branchPair ? "true" : "false") + ");\n";
            s += "        A::advance(vu);\n        if (ended) return A::kEnded;\n    }\n";
            s += follow;
            std::fputs(s.c_str(), o);
        }
        std::fprintf(o, "}\n");
        if (++inFile == perFile)
            closeFile();
    }
    closeFile();
    std::printf("region 0x%x-0x%x: %u chunks, %zu compiled (%zu data-only skipped), %zu pairs (%zu specialized) in %u file(s)\n",
                regionStart, regionEnd, chunkCount, chunkFunctions, skipped, emitted, specialized, fileIndex);
    return 0;
}
