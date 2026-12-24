// ps2xTexExtract: finds every texture in a game's Intrinsic Alchemy (.igb) data without running the game,
// and names and writes each one the way PCSX2 dumps it, so a complete set can be upscaled up front.
//
//   ps2xTexExtract <out dir> [--check <PCSX2 dump dir>] <files or folders...>
//
// IGB files are found anywhere inside the given files (archives hold them back to back). Each igImage
// with its igClut is put into a scratch copy of GS memory the way a game would upload it, then named
// with the same code the runtime uses for dumping. --check reports how many names a PCSX2 dump folder
// already has, which shows whether the upload layout guessed here matches the game's.
#include "runtime/gs/gs_texture_hash.h"
#include "runtime/gs/gs_types.h"
#include "runtime/gs/ps2_gs_memory.h"

#include "raylib.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace
{
    uint32_t rd32(const uint8_t *p)
    {
        uint32_t v;
        std::memcpy(&v, p, 4);
        return v;
    }
    uint16_t rd16(const uint8_t *p)
    {
        uint16_t v;
        std::memcpy(&v, p, 2);
        return v;
    }

    struct Field
    {
        uint16_t type, slot, size;
    };
    struct MetaObject
    {
        std::string name;
        std::vector<Field> fields;
    };
    struct Object
    {
        uint32_t type = 0;
        std::vector<uint32_t> values;         // one per field (strings: 0)
        std::vector<std::string> strings;     // one per field
    };

    struct IgbImage
    {
        std::string name, source;
        uint32_t width = 0, height = 0, pfmt = 0, bitsIdx = 0, bytesPerRow = 0, imageSize = 0;
        std::vector<uint8_t> pixels;
        uint32_t clutFormat = 0, clutEntries = 0, clutStride = 0;
        std::vector<uint8_t> clut;
    };

    // One IGB file at data[0, size). Returns false if it does not parse cleanly.
    bool parseIgb(const uint8_t *data, size_t size, const std::string &source, std::vector<IgbImage> &out, size_t &igbSize)
    {
        if (size < 0x30)
            return false;
        uint32_t H[12];
        for (int i = 0; i < 12; ++i)
            H[i] = rd32(data + 4 * i);
        if (H[10] != 0xFADAu || (H[11] & 0xFFFFu) != 6u)
            return false;
        const auto inside = [&](size_t at, size_t n) { return at <= size && n <= size - at; };

        // Meta-fields: records, then names.
        size_t p = 0x30;
        std::vector<std::string> fieldTypes;
        {
            if (!inside(p, H[8]) || H[9] > 4096)
                return false;
            size_t q = p + 12u * H[9];
            for (uint32_t i = 0; i < H[9]; ++i)
            {
                const uint32_t len = rd32(data + p + 12u * i);
                if (!inside(q, len))
                    return false;
                fieldTypes.emplace_back(reinterpret_cast<const char *>(data + q), strnlen(reinterpret_cast<const char *>(data + q), len));
                q += len;
            }
            p += H[8];
        }
        // Memory-type names.
        if (!inside(p, 4))
            return false;
        p += rd32(data + p);
        // Meta-objects: records, then for each its name and field list.
        std::vector<MetaObject> metas;
        {
            if (!inside(p, H[2]) || H[3] > 4096)
                return false;
            size_t q = p + 24u * H[3];
            for (uint32_t i = 0; i < H[3]; ++i)
            {
                const uint8_t *r = data + p + 24u * i;
                const uint32_t len = rd32(r), count = rd32(r + 12);
                if (!inside(q, len + 6u * count))
                    return false;
                MetaObject m;
                m.name.assign(reinterpret_cast<const char *>(data + q), strnlen(reinterpret_cast<const char *>(data + q), len));
                q += len;
                for (uint32_t k = 0; k < count; ++k, q += 6)
                    m.fields.push_back({rd16(data + q), rd16(data + q + 2), rd16(data + q + 4)});
                metas.push_back(std::move(m));
            }
            p += H[2];
        }
        // External directories (only some files), then directory entries.
        const auto walkEntries = [&](size_t at, std::vector<std::pair<uint32_t, size_t>> &ents)
        {
            ents.clear();
            const size_t end = at + H[0];
            while (at < end)
            {
                if (!inside(at, 8))
                    return false;
                const uint32_t t = rd32(data + at), sz = rd32(data + at + 4);
                if (sz < 8 || t >= metas.size())
                    return false;
                ents.push_back({t, at});
                at += sz;
            }
            return at == end;
        };
        std::vector<std::pair<uint32_t, size_t>> ents;
        if (!walkEntries(p, ents))
        {
            if (!inside(p, 4))
                return false;
            p += rd32(data + p);
            if (!walkEntries(p, ents))
                return false;
        }
        p += H[0];
        // Reference index: slot -> entry.
        if (!inside(p, 8))
            return false;
        const uint32_t indexBytes = rd32(data + p), slots = rd32(data + p + 4);
        if (!inside(p + 8, 2u * slots))
            return false;
        std::vector<uint16_t> index(slots);
        for (uint32_t i = 0; i < slots; ++i)
            index[i] = rd16(data + p + 8 + 2 * i);
        p += indexBytes;

        const auto isMemory = [&](uint32_t slot)
        { return slot < slots && index[slot] < ents.size() && metas[ents[index[slot]].first].name == "igMemoryDirEntry"; };

        // Objects, then memory blocks in reference order.
        const auto walkObjects = [&](size_t at, std::vector<Object> &objects)
        {
            objects.clear();
            const size_t end = at + H[4];
            while (at < end)
            {
                if (!inside(at, 8))
                    return false;
                const uint32_t t = rd32(data + at), sz = rd32(data + at + 4);
                if (sz < 8 || t >= metas.size() || !inside(at, sz))
                    return false;
                Object o;
                o.type = t;
                size_t f = at + 8;
                for (const Field &field : metas[t].fields)
                {
                    const std::string &ft = field.type < fieldTypes.size() ? fieldTypes[field.type] : std::string();
                    if (ft == "igStringMetaField")
                    {
                        if (f + 4 > at + sz)
                            return false;
                        const uint32_t len = rd32(data + f);
                        if (f + 4 + len > at + sz)
                            return false;
                        o.values.push_back(0);
                        o.strings.emplace_back(reinterpret_cast<const char *>(data + f + 4), strnlen(reinterpret_cast<const char *>(data + f + 4), len));
                        f += 4 + len;
                    }
                    else
                    {
                        const uint32_t n = std::max<uint32_t>(4u, field.size);
                        if (f + n > at + sz)
                            break; // a field type this reader does not size right; keep what was read
                        o.values.push_back(rd32(data + f));
                        o.strings.emplace_back();
                        f += n;
                    }
                }
                objects.push_back(std::move(o));
                at += sz;
            }
            return at == end;
        };
        std::vector<Object> objects;
        size_t objectsAt = p + 4;
        if (!walkObjects(objectsAt, objects))
        {
            objectsAt = p;
            if (!walkObjects(objectsAt, objects))
                return false;
        }
        const size_t memoryAt = objectsAt + H[4];
        if (!inside(memoryAt, H[6]))
            return false;
        igbSize = memoryAt + H[6];

        // Slot -> object number / memory block.
        std::vector<int> objectOfSlot(slots, -1);
        std::vector<std::pair<size_t, uint32_t>> memoryOfSlot(slots, {0, 0});
        {
            int nextObject = 0;
            size_t memAt = memoryAt;
            for (uint32_t s = 0; s < slots; ++s)
            {
                if (isMemory(s))
                {
                    const uint32_t memSize = rd32(data + ents[index[s]].second + 12);
                    memoryOfSlot[s] = {memAt, memSize};
                    memAt += memSize;
                }
                else
                {
                    objectOfSlot[s] = nextObject++;
                }
            }
            if (memAt != memoryAt + H[6])
                return false;
        }
        const auto memory = [&](uint32_t slot, std::vector<uint8_t> &bytes)
        {
            if (slot >= slots || !isMemory(slot))
                return false;
            const auto [at, n] = memoryOfSlot[slot];
            bytes.assign(data + at, data + at + n);
            return true;
        };

        for (const Object &o : objects)
        {
            if (metas[o.type].name != "igImage" || o.values.size() < 21)
                continue;
            IgbImage img;
            img.source = source;
            img.width = o.values[0];
            img.height = o.values[1];
            img.pfmt = o.values[9];
            img.imageSize = o.values[10];
            img.bitsIdx = o.values[16];
            img.bytesPerRow = o.values[17];
            img.name = o.strings[20];
            if (!memory(o.values[11], img.pixels))
                continue;
            const uint32_t clutSlot = o.values[15];
            if (clutSlot < slots && objectOfSlot[clutSlot] >= 0 && size_t(objectOfSlot[clutSlot]) < objects.size())
            {
                const Object &c = objects[objectOfSlot[clutSlot]];
                if (metas[c.type].name == "igClut" && c.values.size() >= 4)
                {
                    img.clutFormat = c.values[0];
                    img.clutEntries = c.values[1];
                    img.clutStride = c.values[2];
                    memory(c.values[3], img.clut);
                }
            }
            out.push_back(std::move(img));
        }
        return true;
    }

    // The game's own "Q_" containers (card art, dialog faces, some screens): "Q_", u16 count, u32 data
    // offset, count 16-byte rectangles (u32 position, u16 width, u16 height, u32, u32 end offset), a
    // 256-entry 16-bit palette, then 8-bit pixels. Only single-image containers are taken: atlases are
    // composed in GS memory in a way not worked out yet. The game pads each image with index 0 up to its
    // power-of-two texture size and keys out index 0 (pure green) as transparent.
    void scanQContainers(const std::vector<uint8_t> &data, const std::string &file, std::vector<IgbImage> &out)
    {
        for (size_t i = 0; i + 8 <= data.size(); i += 16)
        {
            if (data[i] != 'Q' || data[i + 1] != '_')
                continue;
            const uint32_t count = rd16(data.data() + i + 2);
            const uint32_t dataOffset = rd32(data.data() + i + 4);
            if (count != 1u || dataOffset != 8u + 16u * count + 0x200u)
                continue;
            const uint32_t w = rd16(data.data() + i + 12), h = rd16(data.data() + i + 14);
            // Bigger images (full-screen character art) are drawn as several textures; not handled.
            if (!w || !h || w > 256 || h > 256 || i + dataOffset + size_t(w) * h > data.size())
                continue;
            uint32_t pw = 1, ph = 1;
            while (pw < w)
                pw <<= 1;
            while (ph < h)
                ph <<= 1;
            IgbImage img;
            img.source = file + "@" + std::to_string(i);
            img.name = "Q_ " + std::to_string(w) + "x" + std::to_string(h);
            img.width = pw;
            img.height = ph;
            img.pfmt = 0x10000u;
            img.bitsIdx = 8;
            img.pixels.assign(size_t(pw) * ph, 0);
            for (uint32_t y = 0; y < h; ++y)
                std::memcpy(&img.pixels[size_t(y) * pw], data.data() + i + dataOffset + size_t(y) * w, w);
            img.clut.resize(1024);
            const uint8_t *pal = data.data() + i + 8 + 16 * count;
            for (uint32_t k = 0; k < 256; ++k)
            {
                const uint32_t c = rd16(pal + 2 * k);
                // Written with PC-style alpha (255 opaque) like the IGB palettes; build() halves it.
                const uint32_t rgba = ((c & 0x1Fu) << 3) | (((c >> 5) & 0x1Fu) << 11) | (((c >> 10) & 0x1Fu) << 19) |
                                      (k == 0 ? 0u : 0xFFu << 24);
                std::memcpy(&img.clut[4 * k], &rgba, 4);
            }
            out.push_back(std::move(img));
        }
    }

    uint32_t pow2Up(uint32_t v)
    {
        uint32_t p = 1;
        while (p < v)
            p <<= 1;
        return p;
    }
    uint32_t pow2Down(uint32_t v)
    {
        uint32_t p = 1;
        while (p * 2u <= v)
            p <<= 1;
        return p;
    }

    // Dialog characters are "Q_" containers too, but drawn in two other ways:
    //  - mouth animations (small rectangles): all frames packed into one power-of-two texture;
    //  - full bodies (rectangles over 256 pixels): cut into blocks of a 64-pixel grid. This follows the
    //    game's own routine (0x33C690): scan the grid, skip empty cells, and take the largest block that
    //    has no empty cell, rounded down to powers of two and kept square or 2:1.
    // Battle close-ups and duel portraits (several rectangles, up to 512x512) are packed into one texture
    // whatever their size (0x31B730 -> 0x319B00).
    void scanCharacters(const std::vector<uint8_t> &data, const std::string &file, std::vector<IgbImage> &out)
    {
        for (size_t i = 0; i + 8 <= data.size(); i += 16)
        {
            if (data[i] != 'Q' || data[i + 1] != '_')
                continue;
            const uint32_t count = rd16(data.data() + i + 2);
            const uint32_t dataOffset = rd32(data.data() + i + 4);
            if (!count || count > 256u || dataOffset != 8u + 16u * count + 0x200u || i + dataOffset > data.size())
                continue;
            struct Rect
            {
                uint32_t offset;
                int x, y, w, h;
            };
            std::vector<Rect> rects(count);
            int minX = 0, minY = 0, maxX = 0, maxY = 0;
            bool ok = true, big = false;
            for (uint32_t k = 0; k < count && ok; ++k)
            {
                const uint8_t *r = data.data() + i + 4 + 16 * k;
                const uint32_t packed = rd32(r + 4);
                Rect &rc = rects[k];
                rc.offset = rd32(r);
                rc.x = int(packed >> 20);
                rc.y = int((packed >> 8) & 0xFFFu);
                if (int32_t(packed) < 0 && rc.y)
                    rc.y -= 0x1000;
                rc.w = rd16(r + 8);
                rc.h = rd16(r + 10);
                ok = rc.w && rc.h && rc.w <= 1024 && rc.h <= 1024 && i + rc.offset + size_t(rc.w) * rc.h <= data.size();
                big = big || rc.w > 256 || rc.h > 256;
                minX = k ? std::min(minX, rc.x) : rc.x;
                minY = k ? std::min(minY, rc.y) : rc.y;
                maxX = std::max(maxX, rc.x + rc.w);
                maxY = std::max(maxY, rc.y + rc.h);
            }
            const uint32_t w = uint32_t(maxX - minX), h = uint32_t(maxY - minY);
            const bool portrait = count > 1u && w <= 512u && h <= 512u && file.find("D_CHAR") == std::string::npos;
            const bool whole = !big || portrait || file.find("BTTFAC") != std::string::npos;
            if (!ok || w > 1024 || h > 1024 || (count == 1u && !big))
                continue;
            std::vector<uint8_t> all(size_t(w) * h, 0);
            for (const Rect &rc : rects)
                for (int y = 0; y < rc.h; ++y)
                    std::memcpy(&all[size_t(rc.y - minY + y) * w + (rc.x - minX)],
                                data.data() + i + rc.offset + size_t(y) * rc.w, rc.w);

            std::vector<uint8_t> clut(1024);
            for (uint32_t k = 0; k < 256; ++k)
            {
                // Entries 0 and 1 take entry 2's colour: 0 is transparent, 1 the half-transparent shadow.
                const uint32_t c = rd16(data.data() + i + 8 + 16 * count + 2 * std::max(k, 2u));
                const uint32_t a = k == 0 ? 0u : k == 1 ? 0x7Fu : 0xFFu;
                const uint32_t rgba = ((c & 0x1Fu) << 3) | (((c >> 5) & 0x1Fu) << 11) | (((c >> 10) & 0x1Fu) << 19) | (a << 24);
                std::memcpy(&clut[4 * k], &rgba, 4);
            }
            const auto emit = [&](uint32_t x0, uint32_t y0, uint32_t tw, uint32_t th)
            {
                IgbImage img;
                img.source = file + "@" + std::to_string(i) + "#" + std::to_string(x0) + ":" + std::to_string(y0);
                img.name = "Q_ character " + std::to_string(w) + "x" + std::to_string(h);
                img.width = tw;
                img.height = th;
                img.pfmt = 0x10000u;
                img.bitsIdx = 8;
                img.pixels.assign(size_t(tw) * th, 0);
                for (uint32_t y = 0; y < th && y0 + y < h; ++y)
                    if (x0 < w)
                        std::memcpy(&img.pixels[size_t(y) * tw], &all[size_t(y0 + y) * w + x0], std::min(tw, w - x0));
                img.clut = clut;
                out.push_back(std::move(img));
            };

            if (whole)
            {
                uint32_t pw = pow2Up(w), ph = pow2Up(h);
                ph = std::max(ph, pw / 2u);
                pw = std::max(pw, ph);
                emit(0, 0, pw, ph);
                continue;
            }
            const uint32_t cells = (pow2Up(std::max(w, h)) + 63u) / 64u;
            std::vector<uint8_t> used(size_t(cells) * cells, 0);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x)
                    if (all[size_t(y) * w + x])
                        used[size_t(y / 64u) * cells + x / 64u] = 1;
            for (uint32_t r = 0; r < cells; ++r)
                for (uint32_t c = 0; c < cells; ++c)
                {
                    if (!used[size_t(r) * cells + c])
                        continue;
                    uint32_t right = cells, row = r;
                    for (; row < cells; ++row)
                    {
                        uint32_t end = c;
                        while (end < cells && used[size_t(row) * cells + end])
                            ++end;
                        if (end >= right)
                            continue;
                        if (end - c < row - r)
                            break;
                        right = end;
                    }
                    uint32_t tw = std::min(pow2Down((right - c) * 64u), 512u);
                    uint32_t th = std::min(pow2Down((row - r) * 64u), 512u);
                    th = std::min(th, tw);
                    if (th < tw / 2u)
                        tw = th;
                    else if (th < tw)
                        th = tw / 2u;
                    emit(c * 64u, r * 64u, tw, th);
                    for (uint32_t y = r; y < r + th / 64u; ++y)
                        for (uint32_t x = c; x < c + tw / 64u; ++x)
                            used[size_t(y) * cells + x] = 0;
                }
        }
    }

    void scanFile(const fs::path &path, std::vector<IgbImage> &out, size_t &igbs)
    {
        FILE *f = std::fopen(path.string().c_str(), "rb");
        if (!f)
            return;
        std::fseek(f, 0, SEEK_END);
        const long long n = _ftelli64(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> data(static_cast<size_t>(n));
        const size_t got = std::fread(data.data(), 1, data.size(), f);
        std::fclose(f);
        data.resize(got);
        static const uint8_t magic[4] = {0xDA, 0xFA, 0x00, 0x00};
        size_t at = 0;
        while (at + 4 <= data.size())
        {
            auto it = std::search(data.begin() + at, data.end(), magic, magic + 4);
            if (it == data.end())
                break;
            const size_t m = size_t(it - data.begin());
            size_t igbSize = 0;
            if (m >= 0x28 && parseIgb(data.data() + m - 0x28, data.size() - (m - 0x28),
                                      path.filename().string() + "@" + std::to_string(m - 0x28), out, igbSize))
            {
                ++igbs;
                at = m - 0x28 + igbSize;
            }
            else
            {
                at = m + 4;
            }
        }
        scanQContainers(data, path.filename().string(), out);
        scanCharacters(data, path.filename().string(), out);
    }
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: ps2xTexExtract <out dir> [--check <PCSX2 dump dir>] [--survey] <files or folders...>\n");
        return 1;
    }
    SetTraceLogLevel(LOG_WARNING);
    GSMem::InitLookupTables();
    const std::string outDir = argv[1];
    std::string checkDir;
    bool survey = false;
    std::vector<fs::path> inputs;
    for (int i = 2; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--check") == 0 && i + 1 < argc)
            checkDir = argv[++i];
        else if (std::strcmp(argv[i], "--survey") == 0)
            survey = true;
        else
            inputs.emplace_back(argv[i]);
    }
    std::vector<fs::path> files;
    for (const auto &in : inputs)
    {
        if (fs::is_directory(in))
        {
            for (const auto &e : fs::recursive_directory_iterator(in))
                if (e.is_regular_file())
                    files.push_back(e.path());
        }
        else
        {
            files.push_back(in);
        }
    }

    std::vector<IgbImage> images;
    size_t igbs = 0;
    for (const auto &f : files)
    {
        const size_t before = images.size();
        scanFile(f, images, igbs);
        if (images.size() != before)
            std::printf("%s: %zu images\n", f.filename().string().c_str(), images.size() - before);
    }
    std::printf("%zu IGB files, %zu images\n", igbs, images.size());

    if (survey)
    {
        std::map<std::string, int> kinds;
        for (const auto &img : images)
        {
            char k[160];
            std::snprintf(k, sizeof(k), "pfmt=%x idx=%u bpp=%.2f clut fmt=%u n=%u stride=%u", img.pfmt, img.bitsIdx,
                          img.width && img.height ? double(img.pixels.size()) * 8.0 / (double(img.width) * img.height) : 0.0,
                          img.clutFormat, img.clutEntries, img.clutStride);
            ++kinds[k];
        }
        for (const auto &[k, n] : kinds)
            std::printf("%6d  %s\n", n, k.c_str());
        return 0;
    }
    std::unordered_set<std::string> known;
    if (!checkDir.empty())
    {
        for (const auto &e : fs::recursive_directory_iterator(checkDir))
            if (e.is_regular_file())
                known.insert(e.path().stem().string());
        std::printf("%zu names in %s\n", known.size(), checkDir.c_str());
    }

    // The ways a game might lay a texture out in GS memory; each is tried and the matches counted.
    struct Variant
    {
        bool swapIndex;    // 8-bit indices stored with bits 3 and 4 swapped (pairs with a CSM1-order palette)
        bool swizzledClut; // palette stored in CSM1 order (entries 8-15 and 16-23 of each 32 swapped)
    };
    const Variant variants[] = {{false, false}, {true, true}, {false, true}, {true, false}};
    std::vector<uint8_t> vram(4u * 1024u * 1024u);

    const auto ceilLog2 = [](uint32_t v)
    {
        uint32_t l = 0;
        while ((1u << l) < v)
            ++l;
        return l;
    };
    const auto nameOf = [](const GSTexHash::Name &n)
    {
        char s[64];
        if (n.clutHash)
            std::snprintf(s, sizeof(s), "%llx-%llx-%08x", (unsigned long long)n.texHash, (unsigned long long)n.clutHash, n.bits);
        else
            std::snprintf(s, sizeof(s), "%llx-%08x", (unsigned long long)n.texHash, n.bits);
        return std::string(s);
    };

    // Returns the name and fills rgba; false for formats this does not handle.
    const auto build = [&](const IgbImage &img, const Variant &v, std::string &name, std::vector<uint32_t> &rgba)
    {
        const uint32_t w = img.width, h = img.height;
        if (!w || !h || w > 1024 || h > 1024)
            return false;
        const bool indexed = img.bitsIdx == 8 || img.bitsIdx == 4;
        GSDrawState state{};
        GSTex0Reg &tex = state.context.tex0;
        tex.tw = static_cast<uint8_t>(ceilLog2(w));
        tex.th = static_cast<uint8_t>(ceilLog2(h));
        std::fill(vram.begin(), vram.end(), 0);
        uint32_t clut[256] = {};
        rgba.assign(size_t(w) * h, 0);
        if (indexed)
        {
            const bool four = img.bitsIdx == 4;
            tex.psm = four ? GS_PSM_T4 : GS_PSM_T8;
            uint32_t tbw = std::max<uint32_t>(1u, (w + 63u) / 64u);
            tex.tbw = static_cast<uint8_t>(tbw);
            const size_t need = four ? (size_t(w) * h + 1u) / 2u : size_t(w) * h;
            if (img.pixels.size() < need || img.clut.size() < (four ? 64u : 1024u))
                return false;
            const uint32_t entries = four ? 16u : 256u;
            for (uint32_t i = 0; i < entries; ++i)
            {
                uint32_t j = i;
                if (v.swizzledClut && !four)
                    j = (i & ~0x18u) | ((i & 0x08u) << 1) | ((i & 0x10u) >> 1);
                clut[i] = rd32(img.clut.data() + 4u * j);
                // Stored with PC alpha (0-255); the game uploads PS2 alpha (0-128).
                const uint32_t a = clut[i] >> 24;
                clut[i] = (clut[i] & 0x00FFFFFFu) | (((a + 1u) >> 1) << 24);
            }
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x)
                {
                    const size_t i = size_t(y) * w + x;
                    const uint32_t texel = four ? ((img.pixels[i >> 1] >> ((i & 1u) * 4u)) & 0xFu) : img.pixels[i];
                    const uint32_t stored = (v.swapIndex && !four) ? ((texel & ~0x18u) | ((texel & 0x08u) << 1) | ((texel & 0x10u) >> 1)) : texel;
                    if (four)
                        GSMem::WriteP4(vram.data(), 0, tbw, x, y, stored);
                    else
                        GSMem::WriteP8(vram.data(), 0, tbw, x, y, stored);
                    rgba[i] = clut[texel];
                }
        }
        else if (img.pfmt == 5u && img.pixels.size() >= size_t(w) * h * 3u)
        {
            // 24-bit colour: alpha comes from TEXA.TA0, which this game leaves at 0x80.
            tex.psm = GS_PSM_CT24;
            state.texa.ta0 = 0x80;
            state.texa.ta1 = 0x80;
            const uint32_t tbw = std::max<uint32_t>(1u, (w + 63u) / 64u);
            tex.tbw = static_cast<uint8_t>(tbw);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x)
                {
                    const size_t i = size_t(y) * w + x;
                    const uint8_t *px = img.pixels.data() + 3u * i;
                    const uint32_t rgb = uint32_t(px[0]) | (uint32_t(px[1]) << 8) | (uint32_t(px[2]) << 16);
                    GSMem::WriteCT24(vram.data(), 0, tbw, x, y, rgb);
                    rgba[i] = rgb | 0x80000000u;
                }
        }
        else if (img.pixels.size() >= size_t(w) * h * 4u)
        {
            tex.psm = GS_PSM_CT32;
            const uint32_t tbw = std::max<uint32_t>(1u, (w + 63u) / 64u);
            tex.tbw = static_cast<uint8_t>(tbw);
            for (uint32_t y = 0; y < h; ++y)
                for (uint32_t x = 0; x < w; ++x)
                {
                    const size_t i = size_t(y) * w + x;
                    rgba[i] = rd32(img.pixels.data() + 4u * i);
                    GSMem::WriteCT32(vram.data(), 0, tbw, x, y, rgba[i]);
                }
        }
        else
        {
            return false;
        }
        name = nameOf(GSTexHash::compute(vram.data(), state, indexed ? clut : nullptr));
        return true;
    };

    int matches[4] = {};    size_t handled = 0;
    std::vector<int> bestOf(images.size(), -1);
    for (size_t i = 0; i < images.size(); ++i)
    {
        std::vector<uint32_t> rgba;
        std::string name;
        bool any = false;
        for (int k = 0; k < 4; ++k)
        {
            if (!build(images[i], variants[k], name, rgba))
                break;
            any = true;
            if (known.count(name))
            {
                ++matches[k];
                if (bestOf[i] < 0)
                    bestOf[i] = k;
            }
        }
        handled += any ? 1u : 0u;
    }
    std::printf("%zu images in handled formats\n", handled);
    int best = 0;
    for (int k = 0; k < 4; ++k)
    {
        std::printf("layout %d (swapped indices %d, CSM1 palette %d): %d already in the dump folder\n", k, variants[k].swapIndex,
                    variants[k].swizzledClut, matches[k]);
        if (matches[k] > matches[best])
            best = k;
    }
    size_t matched = 0;
    for (int b : bestOf)
        matched += b >= 0 ? 1u : 0u;
    if (!known.empty())
        std::printf("%zu of %zu images found in the dump folder under some layout\n", matched, handled);

    // Write each texture once, under the layout that matched it (else the best one overall).
    fs::create_directories(outDir);
    FILE *csv = std::fopen((fs::path(outDir) / "index.csv").string().c_str(), "w");
    if (csv)
        std::fprintf(csv, "name,width,height,source,igb\n");
    std::set<std::string> written;
    size_t wrote = 0, fresh = 0;
    for (size_t i = 0; i < images.size(); ++i)
    {
        std::vector<uint32_t> rgba;
        std::string name;
        if (!build(images[i], variants[bestOf[i] >= 0 ? bestOf[i] : best], name, rgba))
            continue;
        const IgbImage &img = images[i];
        // The index lists every place a texture is used, so sprites can be put back together from it.
        if (csv)
            std::fprintf(csv, "%s,%u,%u,\"%s\",%s\n", name.c_str(), img.width, img.height, img.name.c_str(), img.source.c_str());
        if (!written.insert(name).second)
            continue;
        const fs::path file = fs::path(outDir) / (name + ".png");
        if (!fs::exists(file))
        {
            Image out{rgba.data(), int(img.width), int(img.height), 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8};
            ExportImage(out, file.string().c_str());
            ++wrote;
        }
        if (!known.empty() && !known.count(name))
            ++fresh;
    }
    if (csv)
        std::fclose(csv);
    std::printf("%zu distinct textures, %zu files written to %s", written.size(), wrote, outDir.c_str());
    if (!known.empty())
        std::printf(", %zu of them not in the dump folder", fresh);
    std::printf("\n");
    return 0;
}
