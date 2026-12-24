// GPU GS renderer on paraLLEl-GS; see runtime/gs/gs_parallel.h. Every Granite and Vulkan type stays in
// this file. One worker thread owns the Vulkan device and the GSInterface: the GIF arbiter and the
// vblank hook only queue commands for it, so neither waits on the GPU.
#include "runtime/gs/gs_parallel.h"

#include "runtime/ps2_memory.h"
#include "runtime/gs/gs_text_glyphs.h"
#include "runtime/gs/gs_texture_hash.h"
#include "runtime/gs/gs_texture_patch.h"
#include "gs_shadow_vram.h"

#if PS2X_HAS_PARALLEL_GS
#include "context.hpp"
#include "device.hpp"
#include "gs_interface.hpp"
#include "thread_id.hpp"
#endif

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if PS2X_HAS_PARALLEL_GS

namespace
{
    using namespace ParallelGS;

    // The display registers a vblank scans out with (GSRegisters holds atomics, so is not copyable).
    struct DisplayRegs
    {
        uint64_t pmode, smode1, smode2, syncv, dispfb1, display1, dispfb2, display2, extbuf, extdata, extwrite, bgcolor;
    };

    struct Command
    {
        enum class Kind : uint8_t
        {
            Gif,
            Register, // a GS register written outside GIF (HLE library stubs)
            VSync,
        } kind;
        uint8_t path = 0; // Gif: 1..3; Register: the register address
        std::vector<uint8_t> data; // GIF bytes
        DisplayRegs regs{};        // VSync
        uint64_t tick = 0;     // VSync
        uint64_t value = 0;    // Register
    };

    // Texture replacement: substitutes the user's PCSX2-named images for textures as paraLLEl-GS
    // decodes them. Files load on a thread of their own; until one is ready the texture shows as usual.
    class Replacer final : public TextureReplacementHook
    {
    public:
        Replacer(Vulkan::Device &device, const GSShadowVram &vram, std::string dir)
            : m_device(device), m_vram(vram)
        {
            if (!dir.empty())
            {
                m_files = GSTexHash::scanReplacements(dir);
                std::fprintf(stderr, "[gs:replace] %zu replacement textures in %s\n", m_files.size(), dir.c_str());
                m_text.load(dir);
            }
            // Several loaders: a scene change asks for dozens of textures at once, and with one loader most
            // of the wait was queueing behind the others (file reads and PNG decoding run fine side by side).
            const unsigned cores = std::max(2u, std::thread::hardware_concurrency());
            for (unsigned i = 0; i < std::min(4u, cores / 2u); ++i)
                m_threads.emplace_back([this] { loadLoop(); });
        }

        ~Replacer() override
        {
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_quit = true;
            }
            m_wake.notify_all();
            for (auto &thread : m_threads)
                thread.join();
        }

        Vulkan::ImageHandle lookup_replacement(const TextureDescriptor &desc, uint64_t rawTex0, bool &pending) override
        {
            const GSTexHash::Name name = GSTexHash::computeFromRegs(m_vram.data(), rawTex0, desc.texa.bits);
            auto file = m_files.find(name);
            static const std::string kComposed = "(HD text built by letter)", kPatched = "(the game's own, patched)";
            const GSTexPatch::Patch *patch = GSTexPatch::find(name.texHash);
            const bool composed = file == m_files.end() && !patch && m_text.loaded() && queueText(name, rawTex0, desc);
            const std::string &source = file != m_files.end() ? file->second : patch ? kPatched : kComposed;
            if (file == m_files.end() && !patch && !composed)
            {
                // Not replaced: dump it, if dumping (only on paraLLEl-GS's cache misses, so cheap).
                GSTexHash::dumpFromRegs(m_vram.data(), rawTex0, desc.texa.bits);
                return {};
            }
            auto made = m_images.find(name);
            if (made != m_images.end())
                return made->second;

            std::unique_lock<std::mutex> lock(m_mutex);
            auto loaded = m_loaded.find(name);
            if (loaded == m_loaded.end())
            {
                if (m_requested.insert(name).second)
                {
                    Request request{name, file != m_files.end() ? file->second : std::string(), {}, 0u, 0u, patch};
                    // A patch can fall back on the game's own pixels, which are only readable now.
                    if (patch)
                        GSTexHash::decodeFromRegs(m_vram.data(), rawTex0, desc.texa.bits, request.rgba,
                                                  request.width, request.height);
                    m_requests.push_back(std::move(request));
                    m_wake.notify_one();
                }
                pending = true;
                return {};
            }
            GSTexHash::LoadedTexture texture = std::move(loaded->second);
            m_loaded.erase(loaded);
            lock.unlock();

            Vulkan::ImageHandle image = createImage(texture);
            if (!image)
                std::fprintf(stderr, "[gs:replace] could not use %s\n", source.c_str());
            else if (++m_used <= 8u || (m_used % 100u) == 0u)
                std::fprintf(stderr, "[gs:replace] %u replaced, latest %s (%ux%u)\n", m_used,
                             source.c_str(), texture.width, texture.height);
            m_images.emplace(name, image); // a failed one stays null, so it is not tried again
            return image;
        }

    private:
        struct Request
        {
            GSTexHash::Name name;
            std::string path;
            std::vector<uint32_t> rgba; // the game's own pixels, for a message to build by letter or a patch
            uint32_t width, height;
            const GSTexPatch::Patch *patch = nullptr;
        };

        // A message texture the pack does not name: queue it to be built from HD letters. True when it is
        // (or already was) queued; the caller then waits for it like for a file.
        bool queueText(const GSTexHash::Name &name, uint64_t rawTex0, const TextureDescriptor &desc)
        {
            if (m_textQueued.count(name) != 0u)
                return true;
            if (!m_textTried.insert(name).second)
                return false;
            Request request{name, {}, {}, 0u, 0u};
            if (!GSTexHash::decodeFromRegs(m_vram.data(), rawTex0, desc.texa.bits, request.rgba, request.width,
                                           request.height) ||
                !m_text.handles(name, request.width, request.height))
                return false;
            m_textQueued.insert(name);
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_requested.insert(name).second)
            {
                m_requests.push_back(std::move(request));
                m_wake.notify_one();
            }
            return true;
        }

        void loadLoop()
        {
            for (;;)
            {
                Request request;
                {
                    std::unique_lock<std::mutex> lock(m_mutex);
                    m_wake.wait(lock, [&] { return m_quit || !m_requests.empty(); });
                    if (m_quit)
                        return;
                    request = std::move(m_requests.front());
                    m_requests.pop_front();
                }
                GSTexHash::LoadedTexture texture;
                if (request.patch)
                {
                    if (request.path.empty() || !GSTexHash::loadReplacement(request.path, texture) ||
                        !GSTexPatch::toRgba8(texture))
                        texture = GSTexPatch::doubled(request.rgba, request.width, request.height);
                    if (texture.width != 0u)
                        (*request.patch)(texture);
                }
                else if (!request.rgba.empty())
                {
                    uint32_t unknown = 0;
                    if (!m_text.compose(request.rgba, request.width, request.height, texture, unknown))
                        texture.width = 0;
                    else if (unknown != 0u)
                        std::fprintf(stderr, "[text-glyphs] %u letters not in the table in %llx-%llx-%08x\n", unknown,
                                     static_cast<unsigned long long>(request.name.texHash),
                                     static_cast<unsigned long long>(request.name.clutHash), request.name.bits);
                }
                else if (!GSTexHash::loadReplacement(request.path, texture))
                    texture.width = 0; // marks a failure; createImage refuses it
                std::lock_guard<std::mutex> lock(m_mutex);
                m_loaded.emplace(request.name, std::move(texture));
            }
        }

        Vulkan::ImageHandle createImage(const GSTexHash::LoadedTexture &texture)
        {
            if (texture.width == 0u || texture.height == 0u || texture.data.empty())
                return {};
            VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
            uint32_t rowLength = texture.width;
            switch (texture.format)
            {
            case GSTexHash::LoadedTexture::Format::BC1: format = VK_FORMAT_BC1_RGBA_UNORM_BLOCK; break;
            case GSTexHash::LoadedTexture::Format::BC2: format = VK_FORMAT_BC2_UNORM_BLOCK; break;
            case GSTexHash::LoadedTexture::Format::BC3: format = VK_FORMAT_BC3_UNORM_BLOCK; break;
            case GSTexHash::LoadedTexture::Format::BC7: format = VK_FORMAT_BC7_UNORM_BLOCK; break;
            default: break;
            }
            if (format != VK_FORMAT_R8G8B8A8_UNORM)
                rowLength = (texture.width + 3u) & ~3u;
            auto info = Vulkan::ImageCreateInfo::immutable_2d_image(texture.width, texture.height, format);
            Vulkan::ImageInitialData initial = {texture.data.data(), rowLength, (texture.height + 3u) & ~3u};
            if (format == VK_FORMAT_R8G8B8A8_UNORM)
                initial.image_height = texture.height;
            return m_device.create_image(info, &initial);
        }

        Vulkan::Device &m_device;
        const GSShadowVram &m_vram;
        std::unordered_map<GSTexHash::Name, std::string, GSTexHash::NameHash> m_files;
        GSTextGlyphs m_text; // read-only once loaded
        // Worker thread only: messages tried for, and queued for, building by letter.
        std::unordered_set<GSTexHash::Name, GSTexHash::NameHash> m_textTried, m_textQueued;
        // Worker thread only.
        std::unordered_map<GSTexHash::Name, Vulkan::ImageHandle, GSTexHash::NameHash> m_images;
        unsigned m_used = 0;
        // Shared with the loading thread.
        std::mutex m_mutex;
        std::condition_variable m_wake;
        std::deque<Request> m_requests;
        std::unordered_set<GSTexHash::Name, GSTexHash::NameHash> m_requested;
        std::unordered_map<GSTexHash::Name, GSTexHash::LoadedTexture, GSTexHash::NameHash> m_loaded;
        bool m_quit = false;
        std::vector<std::thread> m_threads;
    };

    class Renderer
    {
    public:
        explicit Renderer(SuperSampling ssaa) : m_ssaa(ssaa)
        {
            m_thread = std::thread([this] { run(); });
        }

        ~Renderer()
        {
            {
                std::lock_guard<std::mutex> lock(m_queueMutex);
                m_quit = true;
            }
            m_queueReady.notify_all();
            if (m_thread.joinable())
                m_thread.join();
        }

        void push(Command &&command)
        {
            const size_t bytes = command.data.size() + 64u;
            std::unique_lock<std::mutex> lock(m_queueMutex);
            // Bounded: the producer waits rather than letting the GPU fall arbitrarily far behind.
            // Frames, too: a byte limit alone let the renderer fall up to a second behind the game
            // (64 MB is dozens of frames), so the screen showed old frames and input felt late.
            const bool isVsync = command.kind == Command::Kind::VSync;
            m_queueSpace.wait(lock, [&]
                              { return m_quit || m_failed ||
                                       (m_queuedBytes + bytes <= kMaxQueuedBytes &&
                                        (!isVsync || m_pendingVsyncs < kMaxFramesAhead)); });
            if (isVsync && !m_quit && !m_failed)
                ++m_pendingVsyncs;
            if (m_quit || m_failed)
                return;
            m_queuedBytes += bytes;
            m_queue.push_back(std::move(command));
            lock.unlock();
            m_queueReady.notify_one();
        }

        bool latestFrame(std::vector<uint8_t> &rgba, uint32_t &width, uint32_t &height, uint64_t &serial)
        {
            std::lock_guard<std::mutex> lock(m_frameMutex);
            if (m_frameSerial == 0)
                return false;
            // Hand over by swapping: the caller's old buffer becomes the next frame's storage. A 4x frame
            // is 18 MB, and copying it here on every display refresh held up the renderer.
            if (m_frameSerial != serial)
                rgba.swap(m_frame);
            width = m_frameWidth;
            height = m_frameHeight;
            serial = m_frameSerial;
            return true;
        }

    private:
        static constexpr size_t kMaxQueuedBytes = 64u << 20;
        static constexpr uint32_t kMaxFramesAhead = 2u; // vblanks queued but not yet rendered

        void run()
        {
            Util::register_thread_index(0);
            if (!init())
            {
                std::fprintf(stderr, "[gs:parallel] init failed; no GPU frames will be shown\n");
                std::lock_guard<std::mutex> lock(m_queueMutex);
                m_failed = true;
                m_queue.clear();
                m_queueSpace.notify_all();
                return;
            }
            for (;;)
            {
                Command command;
                {
                    std::unique_lock<std::mutex> lock(m_queueMutex);
                    m_queueReady.wait(lock, [&] { return m_quit || !m_queue.empty(); });
                    if (m_quit)
                        break;
                    command = std::move(m_queue.front());
                    m_queue.pop_front();
                    m_queuedBytes -= command.data.size() + 64u;
                }
                m_queueSpace.notify_all();
                if (command.kind == Command::Kind::Gif)
                {
                    if (m_replacer)
                        m_shadow.process(command.path, command.data.data(), command.data.size(),
                                         [&](const uint8_t *data, size_t size)
                                         { m_iface.gif_transfer(command.path - 1u, data, size); });
                    else
                        m_iface.gif_transfer(command.path - 1u, command.data.data(), command.data.size());
                }
                else if (command.kind == Command::Kind::Register)
                {
                    m_iface.write_register(static_cast<RegisterAddr>(command.path), command.value);
                    if (m_replacer)
                        m_shadow.writeRegister(command.path, command.value);
                }
                else
                {
                    vsync(command.regs);
                    {
                        std::lock_guard<std::mutex> lock(m_queueMutex);
                        --m_pendingVsyncs;
                    }
                    m_queueSpace.notify_all();
                }
            }
            m_iface.set_texture_replacement_hook(nullptr);
            m_device->wait_idle();
            m_replacer.reset();
        }

        bool init()
        {
            if (!Vulkan::Context::init_loader(nullptr))
                return false;
            m_context = std::make_unique<Vulkan::Context>();
            if (!m_context->init_instance_and_device(nullptr, 0, nullptr, 0,
                                                     Vulkan::CONTEXT_CREATION_ENABLE_PUSH_DESCRIPTOR_BIT))
                return false;
            m_device = std::make_unique<Vulkan::Device>();
            m_device->set_context(*m_context);
            m_device->init_frame_contexts(4);
            GSOptions options = {};
            options.super_sampling = m_ssaa;
            if (!m_iface.init(m_device.get(), options))
                return false;
            std::fprintf(stderr, "[gs:parallel] paraLLEl-GS ready on %s, SSAA x%u\n",
                         m_device->get_gpu_properties().deviceName, static_cast<uint32_t>(m_ssaa));
            const char *dir = std::getenv("PS2X_TEX_REPLACE_DIR");
            if ((dir && *dir) || GSTexHash::dumpEnabled() || GSTexPatch::any())
            {
                m_replacer = std::make_unique<Replacer>(*m_device, m_shadow, dir ? dir : "");
                m_iface.set_texture_replacement_hook(m_replacer.get());
                GSTexPatch::setActive(true);
            }
            return true;
        }

        void vsync(const DisplayRegs &regs)
        {
            // The display registers, where paraLLEl-GS keeps them (its copy of the privileged block).
            auto &priv = const_cast<PrivRegisterState &>(m_iface.get_priv_register_state());
            const auto set = [](auto &field, uint64_t value)
            { std::memcpy(&field, &value, sizeof(value)); };
            set(priv.pmode, regs.pmode);
            set(priv.smode1, regs.smode1);
            if (regs.smode1 == 0u)
            {
                // The port's SetGsCrt doesn't write SMODE1 (the BIOS does on hardware); without it
                // paraLLEl-GS finds no video mode and scans out nothing. This game runs NTSC.
                priv.smode1.CMOD = SMODE1Bits::CMOD_NTSC;
                priv.smode1.LC = SMODE1Bits::LC_ANALOG;
            }
            set(priv.smode2, regs.smode2);
            set(priv.syncv, regs.syncv);
            set(priv.dispfb1, regs.dispfb1);
            set(priv.display1, regs.display1);
            set(priv.dispfb2, regs.dispfb2);
            set(priv.display2, regs.display2);
            set(priv.extbuf, regs.extbuf);
            set(priv.extdata, regs.extdata);
            set(priv.extwrite, regs.extwrite);
            set(priv.bgcolor, regs.bgcolor);

            VSyncInfo info = {};
            info.phase = m_field;
            m_field ^= 1u;
            info.dst_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            info.dst_stage = VK_PIPELINE_STAGE_2_COPY_BIT;
            info.dst_access = VK_ACCESS_2_TRANSFER_READ_BIT;
            info.adapt_to_internal_horizontal_resolution = true;
            info.force_progressive = true;
            info.anti_blur = true;
            info.high_resolution_scanout = static_cast<uint32_t>(m_ssaa) >= static_cast<uint32_t>(SuperSampling::X4);
            // PS2X_GS_SCANOUT=4 with PS2X_GS_SSAA=16: every sample of the 4x4 grid becomes a pixel, a
            // true 4x image (2560x1792) instead of 16 samples averaged down to 2x.
            static const bool s_scanout4x = []
            {
                const char *v = std::getenv("PS2X_GS_SCANOUT");
                return v && std::atoi(v) == 4;
            }();
            info.ultra_resolution_scanout = s_scanout4x && m_ssaa == SuperSampling::X16;

            m_iface.flush();
            const ScanoutResult result = m_iface.vsync(info);
            if (result.image)
                readBack(*result.image);
            m_device->next_frame_context();
        }

        void readBack(const Vulkan::Image &image)
        {
            const uint32_t width = image.get_width();
            const uint32_t height = image.get_height();
            const VkDeviceSize bytes = VkDeviceSize(width) * height * 4u;
            if (!m_readback || m_readback->get_create_info().size < bytes)
            {
                Vulkan::BufferCreateInfo info = {};
                info.size = bytes;
                info.domain = Vulkan::BufferDomain::CachedHost;
                info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                m_readback = m_device->create_buffer(info);
            }
            auto cmd = m_device->request_command_buffer();
            cmd->copy_image_to_buffer(*m_readback, image, 0, {}, {width, height, 1}, 0, 0,
                                      {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1});
            cmd->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            Vulkan::Fence fence;
            m_device->submit(cmd, &fence);
            fence->wait();

            const auto *pixels = static_cast<const uint8_t *>(
                m_device->map_host_buffer(*m_readback, Vulkan::MEMORY_ACCESS_READ_BIT, 0, bytes));
            const VkFormat format = image.get_format();
            if (format != m_loggedFormat)
            {
                m_loggedFormat = format;
                std::fprintf(stderr, "[gs:parallel] scanout %ux%u format %d\n", width, height, static_cast<int>(format));
            }
            // Fill a back buffer outside the lock, then publish it by swapping.
            m_backFrame.assign(pixels, pixels + bytes);
            if (format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB)
                for (size_t i = 0; i < m_backFrame.size(); i += 4u)
                    std::swap(m_backFrame[i], m_backFrame[i + 2u]);
            // Alpha is left as the GS wrote it: the window draws the frame with blending off.
            {
                std::lock_guard<std::mutex> lock(m_frameMutex);
                m_frame.swap(m_backFrame);
                m_frameWidth = width;
                m_frameHeight = height;
                ++m_frameSerial;
            }
            m_device->unmap_host_buffer(*m_readback, Vulkan::MEMORY_ACCESS_READ_BIT, 0, bytes);
        }

        SuperSampling m_ssaa;
        std::thread m_thread;
        std::mutex m_queueMutex;
        std::condition_variable m_queueReady, m_queueSpace;
        std::deque<Command> m_queue;
        size_t m_queuedBytes = 0;
        uint32_t m_pendingVsyncs = 0;
        bool m_quit = false;
        bool m_failed = false;

        std::unique_ptr<Vulkan::Context> m_context;
        std::unique_ptr<Vulkan::Device> m_device;
        GSInterface m_iface;
        GSShadowVram m_shadow;
        std::unique_ptr<Replacer> m_replacer;
        Vulkan::BufferHandle m_readback;
        uint32_t m_field = 0;
        VkFormat m_loggedFormat = VK_FORMAT_UNDEFINED;

        std::mutex m_frameMutex;
        std::vector<uint8_t> m_frame;
        std::vector<uint8_t> m_backFrame;
        uint32_t m_frameWidth = 0, m_frameHeight = 0;
        uint64_t m_frameSerial = 0;
    };

    std::unique_ptr<Renderer> &renderer()
    {
        static std::unique_ptr<Renderer> instance;
        return instance;
    }

    SuperSampling ssaaFromEnv()
    {
        const char *value = std::getenv("PS2X_GS_SSAA");
        const int factor = value ? std::atoi(value) : 1;
        switch (factor)
        {
        case 2: return SuperSampling::X2;
        case 4: return SuperSampling::X4;
        case 8: return SuperSampling::X8;
        case 16: return SuperSampling::X16;
        default: return SuperSampling::X1;
        }
    }
}

namespace GSParallel
{
    bool enabled()
    {
        static const bool on = []
        {
            const char *value = std::getenv("PS2X_GS_RENDERER");
            if (!value || std::strcmp(value, "parallel") != 0)
                return false;
            renderer() = std::make_unique<Renderer>(ssaaFromEnv());
            return true;
        }();
        return on;
    }

    void gifPacket(uint8_t path, const uint8_t *data, uint32_t sizeBytes)
    {
        if (!enabled() || path < 1u || path > 3u || sizeBytes < 16u)
            return;
        Command command{Command::Kind::Gif};
        command.path = path;
        command.data.assign(data, data + (sizeBytes & ~15u));
        renderer()->push(std::move(command));
    }

    void registerWrite(uint8_t reg, uint64_t value)
    {
        if (!enabled())
            return;
        Command command{Command::Kind::Register};
        command.path = reg;
        command.value = value;
        renderer()->push(std::move(command));
    }

    void vsync(const GSRegisters &regs, uint64_t tick)
    {
        if (!enabled())
            return;
        Command command{Command::Kind::VSync};
        command.regs.pmode = regs.pmode;
        command.regs.smode1 = regs.smode1;
        command.regs.smode2 = regs.smode2;
        command.regs.syncv = regs.syncv;
        command.regs.dispfb1 = regs.dispfb1;
        command.regs.display1 = regs.display1;
        command.regs.dispfb2 = regs.dispfb2;
        command.regs.display2 = regs.display2;
        command.regs.extbuf = regs.extbuf;
        command.regs.extdata = regs.extdata;
        command.regs.extwrite = regs.extwrite;
        command.regs.bgcolor = regs.bgcolor;
        command.tick = tick;
        renderer()->push(std::move(command));
    }

    bool latestFrame(std::vector<uint8_t> &rgba, uint32_t &width, uint32_t &height, uint64_t &serial)
    {
        return enabled() && renderer()->latestFrame(rgba, width, height, serial);
    }

    void shutdown()
    {
        renderer().reset();
    }
}
#else // built without paraLLEl-GS

namespace GSParallel
{
    bool enabled()
    {
        static const bool warned = []
        {
            const char *value = std::getenv("PS2X_GS_RENDERER");
            if (value && std::strcmp(value, "parallel") == 0)
                std::fprintf(stderr, "[gs:parallel] this build has no paraLLEl-GS (set PS2X_PARALLEL_GS_DIR); using the CPU renderer\n");
            return true;
        }();
        (void)warned;
        return false;
    }
    void gifPacket(uint8_t, const uint8_t *, uint32_t) {}
    void registerWrite(uint8_t, uint64_t) {}
    void vsync(const GSRegisters &, uint64_t) {}
    bool latestFrame(std::vector<uint8_t> &, uint32_t &, uint32_t &, uint64_t &) { return false; }
    void shutdown() {}
}

#endif
