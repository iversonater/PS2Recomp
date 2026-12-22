#include "runtime/gs/gs_texture_hash.h"

#include "runtime/gs/gs_types.h"
#include "runtime/gs/ps2_gs_memory.h"

#define XXH_INLINE_ALL
#include "xxhash.h"

#include "raylib.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace
{
    constexpr uint32_t kBlockBytes = 256u;
    constexpr uint32_t kBlockMask = 0x3FFFu; // 16384 blocks = 4 MiB

    // GS block arrangement inside a page (GS manual, "Storage Formats").
    constexpr uint8_t kBlocks32[4][8] = {
        {0, 1, 4, 5, 16, 17, 20, 21},
        {2, 3, 6, 7, 18, 19, 22, 23},
        {8, 9, 12, 13, 24, 25, 28, 29},
        {10, 11, 14, 15, 26, 27, 30, 31},
    };
    constexpr uint8_t kBlocks16[8][4] = {
        {0, 2, 8, 10}, {1, 3, 9, 11}, {4, 6, 12, 14}, {5, 7, 13, 15},
        {16, 18, 24, 26}, {17, 19, 25, 27}, {20, 22, 28, 30}, {21, 23, 29, 31},
    };
    constexpr uint8_t kBlocks16S[8][4] = {
        {0, 2, 16, 18}, {1, 3, 17, 19}, {8, 10, 24, 26}, {9, 11, 25, 27},
        {4, 6, 20, 22}, {5, 7, 21, 23}, {12, 14, 28, 30}, {13, 15, 29, 31},
    };

    bool isPalette(uint8_t psm)
    {
        return psm == GS_PSM_T8 || psm == GS_PSM_T4 || psm == GS_PSM_T8H || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
    }
    bool isFourBit(uint8_t psm)
    {
        return psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
    }
    // Formats whose texels don't fill their storage word; PCSX2 hashes these unswizzled.
    bool isPartial(uint8_t psm)
    {
        switch (psm)
        {
        case GS_PSM_CT24: case GS_PSM_CT16: case GS_PSM_CT16S: case GS_PSM_T8H: case GS_PSM_T4HL: case GS_PSM_T4HH:
        case 49: /* Z24 */ case 50: /* Z16 */ case 58: /* Z16S */
            return true;
        default:
            return false;
        }
    }

    struct BlockSize
    {
        uint32_t x, y;
    };
    BlockSize blockSize(uint8_t psm)
    {
        switch (psm)
        {
        case GS_PSM_CT16: case GS_PSM_CT16S: case 50: case 58:
            return {16, 8};
        case GS_PSM_T8:
            return {16, 16};
        case GS_PSM_T4:
            return {32, 16};
        default:
            return {8, 8};
        }
    }

    // Block number of the block holding texel (x, y), as PCSX2's GSSwizzleInfo::bn.
    uint32_t blockNumber(uint8_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y)
    {
        uint32_t page, block;
        switch (psm)
        {
        case GS_PSM_CT16: case 50:
            page = (y >> 6) * bw + (x >> 6);
            block = kBlocks16[(y >> 3) & 7][(x >> 4) & 3];
            break;
        case GS_PSM_CT16S: case 58:
            page = (y >> 6) * bw + (x >> 6);
            block = kBlocks16S[(y >> 3) & 7][(x >> 4) & 3];
            break;
        case GS_PSM_T8:
            page = (y >> 6) * (bw >> 1) + (x >> 7);
            block = kBlocks32[(y >> 4) & 3][(x >> 4) & 7];
            break;
        case GS_PSM_T4:
            page = (y >> 7) * (bw >> 1) + (x >> 7);
            block = kBlocks16[(y >> 4) & 7][(x >> 5) & 3];
            break;
        default: // 32-bit layouts: CT32/CT24/T8H/T4HL/T4HH (Z layouts are not used as textures here)
            page = (y >> 5) * bw + (x >> 6);
            block = kBlocks32[(y >> 3) & 3][(x >> 3) & 7];
            break;
        }
        return (bp + page * 32u + block) & kBlockMask;
    }

    uint32_t readTexel(uint8_t *vram, uint8_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y)
    {
        switch (psm)
        {
        case GS_PSM_CT32: return GSMem::ReadCT32(vram, bp, bw, x, y);
        case GS_PSM_CT24: return GSMem::ReadCT24(vram, bp, bw, x, y);
        case GS_PSM_CT16: return GSMem::ReadCT16(vram, bp, bw, x, y);
        case GS_PSM_CT16S: return GSMem::ReadCT16S(vram, bp, bw, x, y);
        case GS_PSM_T8: return GSMem::ReadP8(vram, bp, bw, x, y);
        case GS_PSM_T8H: return GSMem::ReadP8H(vram, bp, bw, x, y);
        case GS_PSM_T4: return GSMem::ReadP4(vram, bp, bw, x, y);
        case GS_PSM_T4HL: return GSMem::ReadP4HL(vram, bp, bw, x, y);
        case GS_PSM_T4HH: return GSMem::ReadP4HH(vram, bp, bw, x, y);
        default: return 0;
        }
    }

    // A direct texel as RGBA8 the way PCSX2's readTexture expands it (TEXA for 24/16-bit).
    uint32_t expandDirect(uint8_t psm, uint32_t texel, const GSTexaReg &texa)
    {
        switch (psm)
        {
        case GS_PSM_CT24:
        {
            const uint32_t rgb = texel & 0x00FFFFFFu;
            const uint32_t a = (texa.aem && rgb == 0u) ? 0u : texa.ta0;
            return rgb | (a << 24);
        }
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
        {
            const uint32_t c = texel & 0xFFFFu;
            const uint32_t rgb = ((c & 0x001Fu) << 3) | ((c & 0x03E0u) << 6) | ((c & 0x7C00u) << 9);
            const uint32_t a = (c & 0x8000u) ? texa.ta1 : ((texa.aem && (c & 0x7FFFu) == 0u) ? 0u : texa.ta0);
            return rgb | (a << 24);
        }
        default:
            return texel;
        }
    }

    // ------------------------------------------------------------------ dumping

    struct NameHash
    {
        size_t operator()(const GSTexHash::Name &n) const
        {
            return static_cast<size_t>(n.texHash ^ (n.clutHash * 0x9E3779B97F4A7C15ull) ^ (uint64_t(n.bits) << 17));
        }
    };

    struct DumpJob
    {
        std::string path;
        uint32_t width, height;
        std::vector<uint32_t> rgba;
    };

    class Dumper
    {
    public:
        explicit Dumper(std::string dir) : m_dir(std::move(dir))
        {
            std::error_code ec;
            std::filesystem::create_directories(m_dir, ec);
            m_thread = std::thread([this] { run(); });
            m_thread.detach();
        }

        bool claim(const GSTexHash::Name &name)
        {
            return m_seen.insert(name).second;
        }

        const std::string &dir() const { return m_dir; }

        void push(DumpJob &&job)
        {
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_jobs.push_back(std::move(job));
            }
            m_ready.notify_one();
        }

    private:
        void run()
        {
            for (;;)
            {
                DumpJob job;
                {
                    std::unique_lock<std::mutex> lock(m_mutex);
                    m_ready.wait(lock, [&] { return !m_jobs.empty(); });
                    job = std::move(m_jobs.front());
                    m_jobs.pop_front();
                }
                if (std::filesystem::exists(job.path))
                    continue;
                Image image{};
                image.data = job.rgba.data();
                image.width = static_cast<int>(job.width);
                image.height = static_cast<int>(job.height);
                image.mipmaps = 1;
                image.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8;
                ExportImage(image, job.path.c_str());
            }
        }

        std::string m_dir;
        std::unordered_set<GSTexHash::Name, NameHash> m_seen; // GS thread only
        std::thread m_thread;
        std::mutex m_mutex;
        std::condition_variable m_ready;
        std::deque<DumpJob> m_jobs;
    };

    Dumper *dumper()
    {
        static Dumper *instance = []() -> Dumper *
        {
            const char *dir = std::getenv("PS2X_TEX_DUMP_DIR");
            if (!dir || !*dir)
                return nullptr;
            std::fprintf(stderr, "[texdump] writing PCSX2-named textures to %s\n", dir);
            return new Dumper(dir);
        }();
        return instance;
    }

    std::atomic<uint64_t> g_vramWrites{0};

    struct FrameRange
    {
        uint32_t beginBlock = 0, endBlock = 0;
    };
    std::array<FrameRange, 4> g_frames{};
    uint32_t g_nextFrame = 0;

    struct CacheKey
    {
        uint64_t tex0, texa, clutGeneration;
        bool operator==(const CacheKey &o) const { return tex0 == o.tex0 && texa == o.texa && clutGeneration == o.clutGeneration; }
    };
    struct CacheKeyHash
    {
        size_t operator()(const CacheKey &k) const { return static_cast<size_t>(k.tex0 * 31u ^ k.texa * 131u ^ k.clutGeneration); }
    };
}

namespace GSTexHash
{
    bool dumpEnabled()
    {
        return dumper() != nullptr;
    }

    void noteVramWrite()
    {
        g_vramWrites.fetch_add(1u, std::memory_order_relaxed);
    }

    void noteFrameBuffer(uint32_t fbp, uint32_t fbw, uint32_t psm)
    {
        (void)psm;
        const uint32_t begin = fbp * 32u;
        // A 512-line buffer of fbw pages per row, whatever its format: generous on purpose.
        const uint32_t pages = std::max<uint32_t>(fbw, 1u) * 16u;
        const uint32_t end = begin + pages * 32u;
        for (const auto &range : g_frames)
            if (range.beginBlock == begin && range.endBlock == end)
                return;
        g_frames[g_nextFrame++ & 3u] = {begin, end};
    }

    Name compute(const uint8_t *vramConst, const GSDrawState &state, const uint32_t *clut)
    {
        auto *vram = const_cast<uint8_t *>(vramConst);
        const GSTex0Reg &tex = state.context.tex0;
        const uint8_t psm = tex.psm;
        const uint32_t tw = 1u << std::min<uint32_t>(tex.tw, 10u);
        const uint32_t th = 1u << std::min<uint32_t>(tex.th, 10u);
        const BlockSize bs = blockSize(psm);
        const bool palette = isPalette(psm);

        Name name{};
        XXH3_state_t st;
        XXH3_64bits_reset(&st);
        if (tw < bs.x || th < bs.y || isPartial(psm))
        {
            if (palette)
            {
                std::vector<uint8_t> row(tw);
                for (uint32_t y = 0; y < th; ++y)
                {
                    for (uint32_t x = 0; x < tw; ++x)
                        row[x] = static_cast<uint8_t>(readTexel(vram, psm, tex.tbp0, tex.tbw, x, y));
                    XXH3_64bits_update(&st, row.data(), row.size());
                }
            }
            else
            {
                std::vector<uint32_t> row(tw);
                for (uint32_t y = 0; y < th; ++y)
                {
                    for (uint32_t x = 0; x < tw; ++x)
                        row[x] = expandDirect(psm, readTexel(vram, psm, tex.tbp0, tex.tbw, x, y), state.texa);
                    XXH3_64bits_update(&st, row.data(), row.size() * 4u);
                }
            }
        }
        else
        {
            for (uint32_t y = 0; y < th; y += bs.y)
                for (uint32_t x = 0; x < tw; x += bs.x)
                    XXH3_64bits_update(&st, vram + blockNumber(psm, tex.tbp0, tex.tbw, x, y) * kBlockBytes, kBlockBytes);
        }
        name.texHash = XXH3_64bits_digest(&st);

        if (palette && clut)
            name.clutHash = XXH3_64bits(clut, (isFourBit(psm) ? 16u : 256u) * sizeof(uint32_t));

        name.bits = (psm & 0x3Fu) | ((tex.tw & 0xFu) << 6) | ((tex.th & 0xFu) << 10);
        const bool usesTexa = !palette && psm != GS_PSM_CT32 && psm != 48u /* Z32 */;
        if (usesTexa)
            name.bits |= (uint32_t(state.texa.ta0) << 15) | (uint32_t(state.texa.aem ? 1u : 0u) << 23) | (uint32_t(state.texa.ta1) << 24);
        return name;
    }

    static void dumpNow(Dumper &dumpTo, const uint8_t *vram, const GSDrawState &state, const uint32_t *clut);
    GSDrawState stateFromRegs(uint64_t tex0, uint64_t texa);

    void onTexturedDraw(const uint8_t *vram, const GSDrawState &state, const uint32_t *clut, uint64_t clutGeneration)
    {
        Dumper *d = dumper();
        if (!d || !vram)
            return;
        const GSTex0Reg &tex = state.context.tex0;
        const uint8_t psm = tex.psm;
        if (psm != GS_PSM_CT32 && psm != GS_PSM_CT24 && psm != GS_PSM_CT16 && psm != GS_PSM_CT16S && !isPalette(psm))
            return;
        for (const auto &range : g_frames)
            if (tex.tbp0 >= range.beginBlock && tex.tbp0 < range.endBlock)
                return;

        // Skip draws whose texture, TEXA, palette and local memory are unchanged since the last look.
        static std::unordered_map<CacheKey, bool, CacheKeyHash> seen;
        static uint64_t seenAt = UINT64_MAX;
        const uint64_t writes = g_vramWrites.load(std::memory_order_relaxed);
        if (writes != seenAt)
        {
            seen.clear();
            seenAt = writes;
        }
        const uint64_t tex0Key = uint64_t(tex.tbp0) | (uint64_t(tex.tbw) << 14) | (uint64_t(psm) << 20) |
                                 (uint64_t(tex.tw) << 26) | (uint64_t(tex.th) << 30) | (uint64_t(tex.csa) << 34) |
                                 (uint64_t(tex.cpsm) << 39) | (uint64_t(tex.csm) << 43);
        const uint64_t texaKey = uint64_t(state.texa.ta0) | (uint64_t(state.texa.ta1) << 8) | (uint64_t(state.texa.aem) << 16);
        if (!seen.emplace(CacheKey{tex0Key, texaKey, isPalette(psm) ? clutGeneration : 0u}, true).second)
            return;
        dumpNow(*d, vram, state, clut);
    }

    void dumpFromRegs(const uint8_t *vram, uint64_t tex0, uint64_t texa)
    {
        Dumper *d = dumper();
        if (!d || !vram)
            return;
        const GSDrawState state = stateFromRegs(tex0, texa);
        const GSTex0Reg &tex = state.context.tex0;
        if (tex.psm != GS_PSM_CT32 && tex.psm != GS_PSM_CT24 && tex.psm != GS_PSM_CT16 && tex.psm != GS_PSM_CT16S &&
            !isPalette(tex.psm))
            return;
        for (const auto &range : g_frames)
            if (tex.tbp0 >= range.beginBlock && tex.tbp0 < range.endBlock)
                return;
        uint32_t clut[256];
        const bool hasClut = readClut(vram, state, clut);
        if (isPalette(tex.psm) && !hasClut)
            return;
        dumpNow(*d, vram, state, hasClut ? clut : nullptr);
    }

    static void dumpNow(Dumper &dumpTo, const uint8_t *vram, const GSDrawState &state, const uint32_t *clut)
    {
        Dumper *d = &dumpTo;
        const GSTex0Reg &tex = state.context.tex0;
        const uint8_t psm = tex.psm;
        const Name name = compute(vram, state, clut);
        if (!d->claim(name))
            return;

        char file[96];
        if (name.clutHash)
            std::snprintf(file, sizeof(file), "%llx-%llx-%08x.png", static_cast<unsigned long long>(name.texHash),
                          static_cast<unsigned long long>(name.clutHash), name.bits);
        else
            std::snprintf(file, sizeof(file), "%llx-%08x.png", static_cast<unsigned long long>(name.texHash), name.bits);

        DumpJob job;
        job.path = d->dir() + "/" + file;
        job.width = 1u << std::min<uint32_t>(tex.tw, 10u);
        job.height = 1u << std::min<uint32_t>(tex.th, 10u);
        job.rgba.resize(size_t(job.width) * job.height);
        auto *mem = const_cast<uint8_t *>(vram);
        for (uint32_t y = 0; y < job.height; ++y)
            for (uint32_t x = 0; x < job.width; ++x)
            {
                const uint32_t texel = readTexel(mem, psm, tex.tbp0, tex.tbw, x, y);
                job.rgba[size_t(y) * job.width + x] = isPalette(psm) ? (clut ? clut[texel & 0xFFu] : 0u)
                                                                    : expandDirect(psm, texel, state.texa);
            }
        d->push(std::move(job));
    }

    bool decodeFromRegs(const uint8_t *vram, uint64_t tex0, uint64_t texa, std::vector<uint32_t> &rgba,
                        uint32_t &width, uint32_t &height)
    {
        if (!vram)
            return false;
        const GSDrawState state = stateFromRegs(tex0, texa);
        const GSTex0Reg &tex = state.context.tex0;
        const uint8_t psm = tex.psm;
        if (psm != GS_PSM_CT32 && psm != GS_PSM_CT24 && psm != GS_PSM_CT16 && psm != GS_PSM_CT16S && !isPalette(psm))
            return false;
        uint32_t clut[256];
        const bool hasClut = readClut(vram, state, clut);
        if (isPalette(psm) && !hasClut)
            return false;
        width = 1u << std::min<uint32_t>(tex.tw, 10u);
        height = 1u << std::min<uint32_t>(tex.th, 10u);
        rgba.resize(size_t(width) * height);
        auto *mem = const_cast<uint8_t *>(vram);
        for (uint32_t y = 0; y < height; ++y)
            for (uint32_t x = 0; x < width; ++x)
            {
                const uint32_t texel = readTexel(mem, psm, tex.tbp0, tex.tbw, x, y);
                rgba[size_t(y) * width + x] = isPalette(psm) ? clut[texel & 0xFFu] : expandDirect(psm, texel, state.texa);
            }
        return true;
    }
}

namespace GSTexHash
{
    bool readClut(const uint8_t *vramConst, const GSDrawState &state, uint32_t *rgba256)
    {
        const GSTex0Reg &tex = state.context.tex0;
        if (!isPalette(tex.psm) || tex.csm != 0u)
            return false;
        auto *vram = const_cast<uint8_t *>(vramConst);
        const bool four = isFourBit(tex.psm);
        const uint32_t count = four ? 16u : 256u;
        for (uint32_t i = 0; i < count; ++i)
        {
            uint32_t x, y;
            if (four)
            {
                x = i & 7u;
                y = i >> 3;
            }
            else
            {
                // CSM1 stores entries 8-15 and 16-23 of every 32 swapped.
                const uint32_t j = (i & ~0x18u) | ((i & 0x08u) << 1) | ((i & 0x10u) >> 1);
                x = j & 15u;
                y = j >> 4;
            }
            if (tex.cpsm == GS_PSM_CT16 || tex.cpsm == GS_PSM_CT16S)
            {
                const uint32_t c = tex.cpsm == GS_PSM_CT16 ? GSMem::ReadCT16(vram, tex.cbp, 1, x, y)
                                                           : GSMem::ReadCT16S(vram, tex.cbp, 1, x, y);
                rgba256[i] = expandDirect(GS_PSM_CT16, c, state.texa);
            }
            else
            {
                rgba256[i] = GSMem::ReadCT32(vram, tex.cbp, 1, x, y);
            }
        }
        for (uint32_t i = count; i < 256u; ++i)
            rgba256[i] = 0u;
        return true;
    }

    GSDrawState stateFromRegs(uint64_t tex0, uint64_t texa)
    {
        GSDrawState state{};
        GSTex0Reg &t = state.context.tex0;
        t.tbp0 = static_cast<uint32_t>(tex0 & 0x3FFFu);
        t.tbw = static_cast<uint8_t>((tex0 >> 14) & 0x3Fu);
        t.psm = static_cast<uint8_t>((tex0 >> 20) & 0x3Fu);
        t.tw = static_cast<uint8_t>((tex0 >> 26) & 0xFu);
        t.th = static_cast<uint8_t>((tex0 >> 30) & 0xFu);
        t.cbp = static_cast<uint32_t>((tex0 >> 37) & 0x3FFFu);
        t.cpsm = static_cast<uint8_t>((tex0 >> 51) & 0xFu);
        t.csm = static_cast<uint8_t>((tex0 >> 55) & 1u);
        t.csa = static_cast<uint8_t>((tex0 >> 56) & 0x1Fu);
        state.texa.ta0 = static_cast<uint8_t>(texa & 0xFFu);
        state.texa.aem = ((texa >> 15) & 1u) != 0u;
        state.texa.ta1 = static_cast<uint8_t>((texa >> 32) & 0xFFu);
        return state;
    }

    Name computeFromRegs(const uint8_t *vram, uint64_t tex0, uint64_t texa)
    {
        const GSDrawState state = stateFromRegs(tex0, texa);
        uint32_t clut[256];
        const bool hasClut = readClut(vram, state, clut);
        return compute(vram, state, hasClut ? clut : nullptr);
    }

    namespace
    {
        std::vector<std::string> splitList(const std::string &text)
        {
            std::vector<std::string> parts;
            std::string part;
            for (const char c : text + ";")
            {
                if (c == ';')
                {
                    while (!part.empty() && std::isspace(static_cast<unsigned char>(part.back())))
                        part.pop_back();
                    const size_t start = part.find_first_not_of(" \t");
                    if (start != std::string::npos)
                        parts.push_back(part.substr(start));
                    part.clear();
                }
                else
                {
                    part += c;
                }
            }
            return parts;
        }

        std::string lower(std::string text)
        {
            for (auto &c : text)
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return text;
        }

        void scanReplacementDir(const std::string &dir, const std::vector<std::string> &skip,
                                std::unordered_map<Name, std::string, NameHash> &found)
        {
            std::unordered_map<Name, std::string, NameHash> out;
            std::error_code ec;
            for (auto it = std::filesystem::recursive_directory_iterator(dir, ec);
                 !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec))
            {
                if (it->is_directory(ec))
                {
                    const std::string folder = lower(it->path().filename().string());
                    for (const auto &name : skip)
                        if (folder == name)
                            it.disable_recursion_pending();
                    continue;
                }
                if (!it->is_regular_file(ec))
                    continue;
                std::string ext = it->path().extension().string();
                for (auto &c : ext)
                    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (ext != ".png" && ext != ".dds")
                    continue;
                const std::string file = it->path().filename().string();
                unsigned long long a = 0, b = 0;
                unsigned int bits = 0;
                char dot = 0;
                Name name{};
                if (std::sscanf(file.c_str(), "%llx-%llx-%x%c", &a, &b, &bits, &dot) == 4 && dot == '.')
                {
                    name.texHash = a;
                    name.clutHash = b;
                }
                else if (std::sscanf(file.c_str(), "%llx-%x%c", &a, &bits, &dot) == 3 && dot == '.')
                {
                    name.texHash = a;
                }
                else
                {
                    continue;
                }
                name.bits = bits & ~(1u << 14); // PCSX2's RemoveUnusedBits: the old TCC bit
                // Both forms of one texture: take the DDS, which loads faster.
                auto existing = out.find(name);
                if (existing == out.end())
                    out.emplace(name, it->path().string());
                else if (ext == ".dds")
                    existing->second = it->path().string();
            }
            // A later folder in the list wins over an earlier one.
            for (auto &entry : out)
                found[entry.first] = std::move(entry.second);
        }
    }

    // dir is one folder or a ';' list (later folders override earlier ones). Subfolders named in
    // PS2X_TEX_REPLACE_SKIP (a ';' list, case-insensitive) are left out, e.g. an optional button-icon set.
    std::unordered_map<Name, std::string, NameHash> scanReplacements(const std::string &dir)
    {
        std::vector<std::string> skip;
        if (const char *value = std::getenv("PS2X_TEX_REPLACE_SKIP"))
            for (const auto &name : splitList(value))
                skip.push_back(lower(name));
        std::unordered_map<Name, std::string, NameHash> out;
        for (const auto &folder : splitList(dir))
            scanReplacementDir(folder, skip, out);
        return out;
    }

    bool loadReplacement(const std::string &path, LoadedTexture &out)
    {
        std::string ext = std::filesystem::path(path).extension().string();
        for (auto &c : ext)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (ext == ".dds")
        {
            FILE *f = std::fopen(path.c_str(), "rb");
            if (!f)
                return false;
            std::vector<uint8_t> file;
            std::fseek(f, 0, SEEK_END);
            file.resize(static_cast<size_t>(std::ftell(f)));
            std::fseek(f, 0, SEEK_SET);
            const size_t got = std::fread(file.data(), 1, file.size(), f);
            std::fclose(f);
            if (got != file.size() || file.size() < 128u || std::memcmp(file.data(), "DDS ", 4) != 0)
                return false;
            const auto u32 = [&](size_t at)
            {
                uint32_t v;
                std::memcpy(&v, file.data() + at, 4);
                return v;
            };
            out.height = u32(12);
            out.width = u32(16);
            const uint32_t pfFlags = u32(80);
            const uint32_t fourcc = u32(84);
            size_t offset = 128u;
            uint32_t blockBytes = 0;
            const auto cc = [](const char *s) { return uint32_t(s[0]) | (uint32_t(s[1]) << 8) | (uint32_t(s[2]) << 16) | (uint32_t(s[3]) << 24); };
            if (pfFlags & 0x4u)
            {
                if (fourcc == cc("DXT1")) { out.format = LoadedTexture::Format::BC1; blockBytes = 8; }
                else if (fourcc == cc("DXT3")) { out.format = LoadedTexture::Format::BC2; blockBytes = 16; }
                else if (fourcc == cc("DXT5")) { out.format = LoadedTexture::Format::BC3; blockBytes = 16; }
                else if (fourcc == cc("DX10") && file.size() >= 148u)
                {
                    offset = 148u;
                    switch (u32(128))
                    {
                    case 71: case 72: out.format = LoadedTexture::Format::BC1; blockBytes = 8; break;
                    case 74: case 75: out.format = LoadedTexture::Format::BC2; blockBytes = 16; break;
                    case 77: case 78: out.format = LoadedTexture::Format::BC3; blockBytes = 16; break;
                    case 98: case 99: out.format = LoadedTexture::Format::BC7; blockBytes = 16; break;
                    default: return false;
                    }
                }
                else
                    return false;
                const size_t bytes = size_t(std::max(1u, (out.width + 3u) / 4u)) * std::max(1u, (out.height + 3u) / 4u) * blockBytes;
                if (offset + bytes > file.size())
                    return false;
                out.data.assign(file.begin() + offset, file.begin() + offset + bytes);
                return true;
            }
            // Uncompressed 32-bit with channel masks.
            if (u32(88) != 32u)
                return false;
            const uint32_t masks[4] = {u32(92), u32(96), u32(100), (pfFlags & 0x1u) ? u32(104) : 0u};
            const size_t pixels = size_t(out.width) * out.height;
            if (offset + pixels * 4u > file.size())
                return false;
            out.format = LoadedTexture::Format::RGBA8;
            out.data.resize(pixels * 4u);
            for (size_t i = 0; i < pixels; ++i)
            {
                uint32_t v;
                std::memcpy(&v, file.data() + offset + i * 4u, 4);
                for (int c = 0; c < 4; ++c)
                {
                    const uint32_t m = masks[c];
                    uint8_t value = 0xFFu;
                    if (m)
                    {
                        unsigned shift = 0;
                        while (!((m >> shift) & 1u))
                            ++shift;
                        value = static_cast<uint8_t>((v & m) >> shift);
                    }
                    out.data[i * 4u + c] = value;
                }
            }
            return true;
        }

        Image image = LoadImage(path.c_str());
        if (!image.data)
            return false;
        if (image.format != PIXELFORMAT_UNCOMPRESSED_R8G8B8A8)
            ImageFormat(&image, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8);
        out.width = static_cast<uint32_t>(image.width);
        out.height = static_cast<uint32_t>(image.height);
        out.format = LoadedTexture::Format::RGBA8;
        const auto *bytes = static_cast<const uint8_t *>(image.data);
        out.data.assign(bytes, bytes + size_t(out.width) * out.height * 4u);
        UnloadImage(image);
        return true;
    }
}