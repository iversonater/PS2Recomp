#include "ps2_audio_stream.h"

#include "ps2_host_backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <string>
#include <thread>

Spu2FrameRing::Spu2FrameRing(size_t capacityFrames, size_t prebufferFrames, size_t maxLatencyFrames, size_t targetLatencyFrames)
    : m_samples((capacityFrames + 1u) * 2u),
      m_capacity(capacityFrames + 1u),
      m_prebuffer(std::min(prebufferFrames, capacityFrames)),
      m_maxLatency(std::min(maxLatencyFrames, capacityFrames)),
      m_targetLatency(std::min(targetLatencyFrames, capacityFrames))
{
}

size_t Spu2FrameRing::available() const noexcept
{
    const size_t write = m_writeIndex.load(std::memory_order_acquire);
    const size_t read = m_readIndex.load(std::memory_order_acquire);
    return (write + m_capacity - read) % m_capacity;
}

size_t Spu2FrameRing::push(const int16_t *samples, size_t frames)
{
    const size_t write = m_writeIndex.load(std::memory_order_relaxed);
    const size_t read = m_readIndex.load(std::memory_order_acquire);
    const size_t free = m_capacity - 1u - (write + m_capacity - read) % m_capacity;
    const size_t count = std::min(frames, free);
    for (size_t i = 0; i < count;)
    {
        const size_t index = (write + i) % m_capacity;
        const size_t run = std::min(count - i, m_capacity - index);
        std::memcpy(&m_samples[index * 2u], samples + i * 2u, run * 2u * sizeof(int16_t));
        i += run;
    }
    m_writeIndex.store((write + count) % m_capacity, std::memory_order_release);
    return count;
}

namespace
{
    // WSOLA time-stretch: output comes in hops of kHop frames, each a crossfade from the audio that naturally
    // follows the last hop into a stretch of input picked near where the playback rate says it should start.
    // Within kSeek frames either side, the start whose waveform best matches the natural continuation wins,
    // so the crossfade joins similar waves and the pitch does not change. ~13 ms hops and +-7 ms search.
    constexpr ptrdiff_t kHop = 640;
    constexpr ptrdiff_t kSeek = 320;
    // Frames kept behind the playback position, for a slower rate to search back into.
    constexpr size_t kHistory = static_cast<size_t>(kHop + kSeek + 64);
}

size_t Spu2FrameRing::pop(int16_t *out, size_t frames)
{
    size_t read = m_readIndex.load(std::memory_order_relaxed);
    const size_t write = m_writeIndex.load(std::memory_order_acquire);
    const size_t queued = (write + m_capacity - read) % m_capacity; // history included
    size_t cursor = std::min(m_cursor, queued);
    size_t ahead = queued - cursor;

    if (m_starving && ahead < m_prebuffer)
    {
        std::memset(out, 0, frames * 2u * sizeof(int16_t));
        return 0u;
    }
    m_starving = false;

    if (ahead > m_maxLatency)
    {
        m_latencyDroppedFrames.fetch_add(ahead - m_maxLatency, std::memory_order_relaxed);
        cursor += ahead - m_maxLatency;
        ahead = m_maxLatency;
        m_nominal = static_cast<double>(cursor);
        m_stageLength = m_stagePosition = 0u;
    }

    // Playback rate: 1.0 within 10% of the target, otherwise up to 5% faster (queue long) or slower
    // (queue short). The rate only moves with the fill level, so steady producers converge quietly.
    double ratio = 1.0;
    if (m_targetLatency != 0u)
    {
        constexpr double kDeadBand = 0.1;
        constexpr double kMaxDeviation = 0.05;
        const double deviation = (static_cast<double>(ahead) - static_cast<double>(m_targetLatency)) /
                                 static_cast<double>(m_targetLatency);
        if (deviation > kDeadBand || deviation < -kDeadBand)
            ratio = 1.0 + std::clamp(deviation, -1.0, 1.0) * kMaxDeviation;
    }

    auto sample = [&](ptrdiff_t frame, size_t channel) -> int32_t
    { return m_samples[((read + static_cast<size_t>(frame)) % m_capacity) * 2u + channel]; };
    auto mono = [&](ptrdiff_t frame) -> int32_t { return sample(frame, 0) + sample(frame, 1); };

    size_t produced = 0u;
    while (produced < frames)
    {
        if (m_stagePosition < m_stageLength)
        {
            const size_t n = std::min(frames - produced, m_stageLength - m_stagePosition);
            std::memcpy(out + produced * 2u, &m_stage[m_stagePosition * 2u], n * 2u * sizeof(int16_t));
            m_stagePosition += n;
            produced += n;
            continue;
        }
        if (ratio == 1.0)
        {
            const size_t n = std::min(frames - produced, queued - cursor);
            if (n == 0u)
                break;
            for (size_t i = 0; i < n; ++i)
                for (size_t channel = 0; channel < 2u; ++channel)
                    out[(produced + i) * 2u + channel] =
                        static_cast<int16_t>(sample(static_cast<ptrdiff_t>(cursor + i), channel));
            cursor += n;
            produced += n;
            m_nominal = static_cast<double>(cursor);
            continue;
        }

        // One stretched hop: crossfade from the natural continuation into the best match near the nominal
        // position, which advances by the rate on its own (snapping to the natural continuation instead
        // would never change speed).
        const ptrdiff_t natural = static_cast<ptrdiff_t>(cursor);
        const ptrdiff_t target = static_cast<ptrdiff_t>(std::lrint(m_nominal));
        const ptrdiff_t lo = std::max<ptrdiff_t>(0, target - kSeek);
        const ptrdiff_t hi = target + kSeek;
        if (std::max(natural, hi) + kHop > static_cast<ptrdiff_t>(queued))
            break;
        ptrdiff_t best = target < lo ? lo : target;
        double bestScore = -1e300;
        for (ptrdiff_t k = lo; k <= hi; k += 2)
        {
            double dot = 0.0, energy = 1.0;
            for (ptrdiff_t i = 0; i < kHop; i += 2)
            {
                const double c = mono(k + i);
                dot += static_cast<double>(mono(natural + i)) * c;
                energy += c * c;
            }
            const double score = dot / std::sqrt(energy);
            if (score > bestScore)
            {
                bestScore = score;
                best = k;
            }
        }
        m_stage.resize(static_cast<size_t>(kHop) * 2u);
        for (ptrdiff_t i = 0; i < kHop; ++i)
        {
            const double w = 0.5 - 0.5 * std::cos(3.14159265358979 * (static_cast<double>(i) + 0.5) / kHop);
            for (size_t channel = 0; channel < 2u; ++channel)
                m_stage[static_cast<size_t>(i) * 2u + channel] = static_cast<int16_t>(std::lrint(
                    sample(natural + i, channel) * (1.0 - w) + sample(best + i, channel) * w));
        }
        m_stageLength = static_cast<size_t>(kHop);
        m_stagePosition = 0u;
        cursor = static_cast<size_t>(best + kHop);
        m_nominal += kHop * ratio;
    }

    if (cursor > kHistory)
    {
        const size_t drop = cursor - kHistory;
        read = (read + drop) % m_capacity;
        cursor -= drop;
        m_nominal -= static_cast<double>(drop);
    }
    m_cursor = cursor;
    m_readIndex.store(read, std::memory_order_release);

    if (produced < frames)
    {
        std::memset(out + produced * 2u, 0, (frames - produced) * 2u * sizeof(int16_t));
        m_starving = true;
        m_stageLength = m_stagePosition = 0u;
        m_underruns.fetch_add(1u, std::memory_order_relaxed);
    }
    return produced;
}

namespace
{
    constexpr unsigned int kSpu2SampleRate = 48000u;
    // 250 ms of headroom, 40 ms to (re)start, playback rate held around 100 ms of queue, and never more
    // than 200 ms behind the game. A 5% rate swing covers the few percent the IOP's emulated 48 kHz
    // drifts from the device (fast at the title, slow when the EE misses vblanks) without cutting audio.
    constexpr size_t kRingFrames = kSpu2SampleRate / 4u;
    constexpr size_t kPrebufferFrames = kSpu2SampleRate / 25u;
    constexpr size_t kTargetLatencyFrames = kSpu2SampleRate / 10u;
    constexpr size_t kMaxLatencyFrames = kSpu2SampleRate / 5u;

    // raylib audio callbacks carry no user pointer.
    std::atomic<Spu2FrameRing *> g_activeRing{nullptr};

#if !defined(PLATFORM_VITA)
    void fillHostAudio(void *buffer, unsigned int frames)
    {
        Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
        if (!ring)
        {
            std::memset(buffer, 0, static_cast<size_t>(frames) * 2u * sizeof(int16_t));
            return;
        }
        ring->pop(static_cast<int16_t *>(buffer), frames);
    }
#endif
}

namespace
{
    std::atomic<uint64_t> g_pushedFrames{0};
}

uint64_t spu2AudioPushedFrames()
{
    return g_pushedFrames.load(std::memory_order_relaxed);
}

uint64_t spu2AudioUnderruns()
{
    const Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
    return ring ? ring->underruns() : 0u;
}

uint64_t spu2AudioLatencyDroppedFrames()
{
    const Spu2FrameRing *ring = g_activeRing.load(std::memory_order_acquire);
    return ring ? ring->latencyDroppedFrames() : 0u;
}

struct Spu2AudioOutput::Impl
{
    Spu2FrameRing ring{kRingFrames, kPrebufferFrames, kMaxLatencyFrames, kTargetLatencyFrames};
    bool started = false;
    bool unavailable = false;
    // Muted runs with PS2X_AUDIO_NULLSINK=1 drain the ring at 48 kHz on a host thread instead of a
    // device, so the [perf] underrun/drop counters mean the same as with sound on.
    std::thread nullSink;
    std::atomic<bool> stopNullSink{false};
#if !defined(PLATFORM_VITA)
    AudioStream stream{};
#endif

    void start()
    {
#if defined(PLATFORM_VITA)
        unavailable = true;
#else
        // PS2X_AUDIO_MUTE=1 keeps the mix off the host device (PS2X_AUDIO_CAPTURE still records it).
        static const bool muted = [] { const char *v = std::getenv("PS2X_AUDIO_MUTE"); return v && *v && *v != '0'; }();
        if (muted)
        {
            static const bool nullSinkWanted = [] { const char *v = std::getenv("PS2X_AUDIO_NULLSINK"); return v && *v && *v != '0'; }();
            if (!nullSinkWanted)
            {
                unavailable = true;
                return;
            }
            g_activeRing.store(&ring, std::memory_order_release);
            nullSink = std::thread([this]()
                                   {
                                       constexpr size_t kChunk = kSpu2SampleRate / 100u;
                                       int16_t buffer[kChunk * 2u];
                                       auto next = std::chrono::steady_clock::now();
                                       while (!stopNullSink.load(std::memory_order_acquire))
                                       {
                                           next += std::chrono::milliseconds(10);
                                           std::this_thread::sleep_until(next);
                                           ring.pop(buffer, kChunk);
                                       } });
            started = true;
            return;
        }
        // The device is opened with the window; until then audio is dropped, like on a muted TV.
        if (!IsAudioDeviceReady())
            return;
        stream = LoadAudioStream(kSpu2SampleRate, 16u, 2u);
        if (!IsAudioStreamValid(stream))
        {
            unavailable = true;
            return;
        }
        g_activeRing.store(&ring, std::memory_order_release);
        SetAudioStreamCallback(stream, &fillHostAudio);
        PlayAudioStream(stream);
        started = true;
#endif
    }

    ~Impl()
    {
#if !defined(PLATFORM_VITA)
        if (nullSink.joinable())
        {
            stopNullSink.store(true, std::memory_order_release);
            nullSink.join();
            g_activeRing.store(nullptr, std::memory_order_release);
            return;
        }
        if (started)
        {
            StopAudioStream(stream);
            g_activeRing.store(nullptr, std::memory_order_release);
            UnloadAudioStream(stream);
        }
#endif
    }
};

Spu2AudioOutput::Spu2AudioOutput() : m_impl(std::make_unique<Impl>())
{
}

Spu2AudioOutput::~Spu2AudioOutput() = default;

namespace
{
    // PS2X_AUDIO_CAPTURE=<file.wav> records the SPU2 mix as the runtime produces it, independent
    // of the host device, so audio regressions can be compared offline.
    class Spu2WavCapture
    {
    public:
        Spu2WavCapture()
        {
            const char *path = std::getenv("PS2X_AUDIO_CAPTURE");
            if (!path || !*path)
                return;
            m_file = std::fopen(path, "wb");
            if (!m_file)
            {
                std::fprintf(stderr, "[audio] PS2X_AUDIO_CAPTURE: cannot open '%s' for writing\n", path);
                return;
            }
            writeHeader();
        }

        ~Spu2WavCapture()
        {
            if (m_file)
                std::fclose(m_file);
        }

        void append(const int16_t *samples, size_t frames)
        {
            if (!m_file || frames == 0u)
                return;
            std::fwrite(samples, sizeof(int16_t) * 2u, frames, m_file);
            m_dataBytes += static_cast<uint32_t>(frames * sizeof(int16_t) * 2u);
            // Keep the header valid so a killed process still leaves a playable file.
            writeHeader();
            std::fseek(m_file, 0, SEEK_END);
        }

    private:
        static void put32(uint8_t *p, uint32_t v)
        {
            p[0] = static_cast<uint8_t>(v);
            p[1] = static_cast<uint8_t>(v >> 8u);
            p[2] = static_cast<uint8_t>(v >> 16u);
            p[3] = static_cast<uint8_t>(v >> 24u);
        }

        void writeHeader()
        {
            uint8_t h[44] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ',
                             16, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 16, 0,
                             'd', 'a', 't', 'a', 0, 0, 0, 0};
            put32(h + 4, 36u + m_dataBytes);
            put32(h + 24, kSpu2SampleRate);
            put32(h + 28, kSpu2SampleRate * 4u);
            put32(h + 40, m_dataBytes);
            std::fseek(m_file, 0, SEEK_SET);
            std::fwrite(h, 1, sizeof(h), m_file);
        }

        std::FILE *m_file = nullptr;
        uint32_t m_dataBytes = 0u;
    };
}

void Spu2AudioOutput::submit(const int16_t *samples, size_t frames)
{
    static Spu2WavCapture capture;
    capture.append(samples, frames);
    g_pushedFrames.fetch_add(frames, std::memory_order_relaxed); // counted even when muted
    if (!m_impl->started && !m_impl->unavailable)
        m_impl->start();
    if (m_impl->started)
    {
        m_impl->ring.push(samples, frames);
    }
}
