#ifndef PS2_VU1_H
#define PS2_VU1_H

#if defined(USE_SSE2NEON)
#include "sse2neon.h"
#else
#include <emmintrin.h>
#endif
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "types.h" // PS2_FORCE_INLINE, PS2_NOINLINE

class GS;
class PS2Memory;

struct VU1State
{
    float vf[32][4];
    int32_t vi[16];
    float acc[4];
    float q;
    float p;
    float i;
    uint32_t r;
    uint32_t pc;
    uint32_t mac;
    uint32_t clip;
    uint32_t status;
    uint64_t cycles;
    bool ebit;
    bool haltAfterDelaySlot;
    bool dBitEnabled;
    bool tBitEnabled;
    bool stoppedByD;
    bool stoppedByT;
    uint32_t top;  // VIF TOP visible to XTOP
    uint32_t itop; // VIF ITOP visible to XITOP

    bool branchPending;
    uint32_t branchTarget;
    uint32_t branchDelay;
};

struct VU1CompiledAccess;

// Passes SSE arguments in registers (the default elsewhere).
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
#define PS2_VECTORCALL __vectorcall
#else
#define PS2_VECTORCALL
#endif

class VU1Interpreter
{
    friend struct VU1CompiledAccess;

public:
    enum class Unit : uint8_t
    {
        VU0,
        VU1
    };

    explicit VU1Interpreter(Unit unit = Unit::VU1);

    void reset();

    void execute(uint8_t *vuCode, uint32_t codeSize,
                 uint8_t *vuData, uint32_t dataSize,
                 GS &gs, PS2Memory *memory = nullptr,
                 uint32_t startPC = 0, uint32_t top = 0, uint32_t itop = 0,
                 uint32_t maxCycles = 65536);

    void resume(uint8_t *vuCode, uint32_t codeSize,
                uint8_t *vuData, uint32_t dataSize,
                GS &gs, PS2Memory *memory = nullptr,
                uint32_t top = 0, uint32_t itop = 0, uint32_t maxCycles = 65536);

    VU1State &state() { return m_state; }
    const VU1State &state() const { return m_state; }

    // Recompiled microcode (see VU1CompiledAccess in src/lib/vu/ps2_vu1_inline.h). Games copy their
    // microcode into VU1 memory from a region of the executable, to whatever address is free. The
    // generator compiles that region in chunks of 64 pairs, addressed by pair index in the region;
    // when the code cache is rebuilt, each loaded pair is matched by content to a region pair
    // (m_pairRegion). A chunk runs from the current pc while the next pair loaded is the next region
    // pair in the chunk, and returns -1 (pc left it), 1 (program ended), 2 (cycle budget used up) or
    // 3 (let the interpreter continue).
    using CompiledChunk = int (*)(VU1Interpreter &vu, uint64_t budgetEnd, uint8_t *vuData, uint32_t dataSize,
                                  GS &gs, PS2Memory *memory);
    static constexpr uint32_t kCompiledChunkPairs = 64u;
    static void registerCompiledRegion(const uint8_t *bytes, uint32_t size);
    static void registerCompiledChunk(uint32_t chunkIndex, CompiledChunk chunk);
    static uint64_t hashCode(const uint8_t *code, uint32_t codeSize);

private:
    enum Pipeline : uint8_t
    {
        PipelineNone = 0,
        PipelineFmac,
        PipelineLsu,
        PipelineFdiv,
        PipelineEfu,
        PipelineIalu,
        PipelineBranch,
        PipelineXgkick
    };

    struct VfAccess
    {
        uint8_t reg = 0;
        uint8_t lanes = 0;
    };

    struct InstructionUsage
    {
        std::array<VfAccess, 2> vfRead{};
        VfAccess vfWrite{};
        uint8_t vfReadCount = 0;
        uint16_t viRead = 0;
        uint16_t viWrite = 0;
        uint8_t accRead = 0;
        uint8_t accWrite = 0;
        uint8_t latency = 0;
        uint8_t vfLatency = 0;
        uint8_t viLatency = 0;
        Pipeline pipeline = PipelineNone;
        bool waitQ = false;
        bool waitP = false;
        bool readsClip = false;
        bool writesClip = false;
        bool delaysNextBranchRead = false;
        bool reserved = false;
    };

    struct DecodedInstructionPair
    {
        uint32_t lower = 0;
        uint32_t upper = 0;
        InstructionUsage lowerUsage{};
        InstructionUsage upperUsage{};
        bool iBit = false;
        bool eBit = false;
        bool mBit = false;
        bool dBit = false;
        bool tBit = false;
        uint8_t upperVfShadowReg = 0;
        uint8_t suppressedLowerVf = 0;
        // False when no flag read can observe this pair's MAC/status write (see computeFlagLiveness).
        bool flagsLive = true;
        // Precomputed from the usages for the per-cycle scheduler (finishDecodedPair).
        uint8_t writtenVi = 0;          // lowest VI register the lower op writes, 0 if none
        uint8_t vfReadCount = 0;        // flattened VF lanes (reg * 4 + lane) the pair reads
        uint8_t vfReadFlat[16]{};
        uint8_t vfReadRegCount = 0;     // distinct VF registers among them
        uint8_t vfReadRegs[4]{};
        uint16_t viReadMask = 0;
        uint8_t accReadLanes = 0;
        uint8_t lowerKind = 0;          // LowerKind: ops run inline by execLowerHot
        uint8_t vfWriteCount = 0;       // flattened VF lanes written, with their ready latency
        uint8_t vfWriteFlat[8]{};
        uint8_t vfWriteLatency[8]{};
    };

    struct FlagPipelineEntry
    {
        uint64_t readyCycle = 0;
        uint64_t issueCycle = 0;
        uint32_t mac = 0;
        uint32_t status = 0;
        uint32_t extraSticky = 0;
        uint32_t clip = 0;
        bool writesMac = false;
        bool writesStatus = false;
        bool writesSticky = false;
        bool writesClip = false;
    };

    struct ScalarPipelineEntry
    {
        uint64_t readyCycle = 0;
        float value = 0.0f;
        uint32_t statusDi = 0;
        bool valid = false;
    };

    struct XgkickPipeline
    {
        static constexpr uint32_t kBufferSize = 0x10000u;
        std::array<uint8_t, kBufferSize> packet{};
        uint32_t sourceAddress = 0;
        uint32_t totalBytes = 0;
        uint32_t copiedBytes = 0;
        uint32_t currentTagEnd = 0;
        uint32_t cycleCredit = 0;
        uint64_t issueCycle = 0;
        bool active = false;
        bool currentTagEop = false;
    };

    static constexpr uint32_t kFmacLatency = 4u;
    static constexpr uint32_t kAccForwardLatency = 1u;
    static constexpr uint32_t kMaxFlagEntries = 8u;
    static constexpr uint32_t kMaxDecodedPairs = 0x4000u / 8u;

    Unit m_unit;
    VU1State m_state;
    std::array<DecodedInstructionPair, kMaxDecodedPairs> m_decodedCodeCache{};
    const uint8_t *m_cachedVuCode = nullptr;
    const PS2Memory *m_cachedMemory = nullptr;
    uint32_t m_cachedCodeSize = 0;
    uint64_t m_cachedCodeGeneration = 0;
    bool m_decodedCodeCacheValid = false;
    // Fast path: when no instruction in the cached microcode reads the MAC/status
    // flags (FSxxx/FMxxx), FMAC ops skip computing them and only clamp values.
    bool m_cachedCodeReadsFlags = true;
    bool m_flagsLive = true;
    DecodedInstructionPair m_uncachedDecoded{};
    std::array<int32_t, kMaxDecodedPairs> m_pairRegion{}; // region pair index loaded at each pair, or -1
    std::array<uint16_t, kMaxDecodedPairs> m_pairRun{};   // how many pairs from here on are consecutive region pairs
    std::array<uint8_t, kMaxDecodedPairs> m_pairFlagsLive{}; // flagsLive of each cached pair, compact for compiled code
    bool m_hasCompiledChunks = false;                      // any pair of the cached code has a compiled chunk
    uint64_t m_cachedCodeHash = 0; // only while PS2X_VU1_CODE_DUMP is set

    // Ring buffer: every entry has the same latency, so they become ready in the order they were queued.
    std::array<FlagPipelineEntry, kMaxFlagEntries> m_flagPipeline{};
    uint32_t m_flagHead = 0;
    uint32_t m_flagCount = 0;
    ScalarPipelineEntry m_fdiv{};
    std::array<ScalarPipelineEntry, 2> m_efu{};
    XgkickPipeline m_xgkick{};
    std::array<std::array<uint64_t, 4>, 32> m_vfReady{};
    // Upper bound of m_vfReady over each register's lanes: lets the stall check skip the lanes.
    std::array<uint64_t, 32> m_vfRegReady{};
    std::array<uint64_t, 16> m_viReady{};
    std::array<uint64_t, 4> m_accReady{};

    uint64_t m_cycle = 0;
    // Earliest readyCycle of any queued pipeline entry (a lower bound). commitReadyPipelines
    // skips its scan until m_cycle reaches it.
    uint64_t m_nextCommitCycle = ~0ull;
    // Occupied-slot bitmask of m_efu, so commits visit only queued entries.
    uint32_t m_efuMask = 0;
    uint64_t m_efuResourceReady = 0;
    uint32_t m_workingClip = 0;
    uint32_t m_currentUpperInstruction = 0;
    int32_t m_viBranchBackupValue = 0;
    uint8_t m_viBranchBackupReg = 0;
    bool m_viBranchBackupValid = false;
    uint8_t *m_activeVuData = nullptr;
    uint32_t m_activeVuDataSize = 0;
    GS *m_activeGs = nullptr;
    PS2Memory *m_activeMemory = nullptr;
    bool m_stopRequested = false;
    bool m_pendingHaltD = false;
    bool m_pendingHaltT = false;

    void run(uint8_t *vuCode, uint32_t codeSize,
             uint8_t *vuData, uint32_t dataSize,
             GS &gs, PS2Memory *memory, uint32_t maxCycles);

    InstructionUsage decodeUpperUsage(uint32_t upper) const;
    InstructionUsage decodeLowerUsage(uint32_t lower) const;
    static void addVfRead(InstructionUsage &usage, uint8_t reg, uint8_t lanes);
    static void addVfWrite(InstructionUsage &usage, uint8_t reg, uint8_t lanes);
    static uint8_t vfReadLanes(const InstructionUsage &usage, uint8_t reg);
    DecodedInstructionPair decodeInstructionPair(const uint8_t *vuCode, uint32_t pc) const;
    const DecodedInstructionPair &getDecodedInstructionPairForPc(const uint8_t *vuCode, uint32_t codeSize, PS2Memory *memory, uint32_t pc);
    void rebuildDecodedCodeCache(const uint8_t *vuCode, uint32_t codeSize, const PS2Memory *memory, uint64_t generation);
    void computeFlagLiveness(uint32_t pairCount);
    void matchCompiledRegion(const uint8_t *vuCode, uint32_t pairCount);
    int runCompiled(uint64_t budgetEnd, uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory);
    static bool codeDumpEnabled();
    static void dumpCodeImage(const uint8_t *code, uint32_t codeSize, uint64_t hash, uint32_t pc);

    void execUpper(uint32_t instr);
    bool execUpperFast(uint32_t instr);
    void execLower(uint32_t instr, uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory, uint32_t upperInstr);
    enum LowerKind : uint8_t
    {
        LowerGeneral = 0,
        LowerNop,
        LowerLqi,
        LowerSqi
    };
    // NOP, LQI and SQI (over half of all pairs in practice) inline; the rest goes to execLower.
    inline void execLowerHot(uint8_t lowerKind, uint32_t instr, uint32_t upperInstr, uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory);

    void applyDest(float *dst, const float *result, uint8_t dest);
    void applyDestAcc(const float *result, uint8_t dest);
    void applyFmacDest(float *dst, float *result, uint8_t dest);
    void applyFmacDestAcc(float *result, uint8_t dest);
    void normalizeFmacResult(float *result, uint8_t dest, uint8_t laneFlags[4]);
    bool calculateFmacExactResult(uint32_t component, long double &result) const;
    uint8_t normalizeFmacExactResult(float &value, long double exactResult) const;
    uint32_t calculateFmacProductSticky(uint8_t dest) const;
    bool fastFmacFlags(const float *result, uint8_t dest, uint8_t laneFlags[4], uint32_t &extraSticky) const;
    void updateFmacFlags(const uint8_t laneFlags[4], uint8_t dest, uint32_t extraSticky);
    bool PS2_VECTORCALL queueFmacFlagsFast(__m128 result, __m128 left, __m128 right, bool productSum, uint8_t dest);
    FlagPipelineEntry *pushFlagEntry(bool upper, uint32_t instruction);
    void queueFsset(uint16_t immediate);
    void queueClip(uint32_t clip);
    void queueFcset(uint32_t clip);
    void queueQ(float value, uint32_t latency, uint32_t statusDi);
    void queueP(float value, uint32_t latency);
    void writeStore(uint32_t address, const uint32_t words[4], uint8_t laneMask);
    void startXgkick(uint32_t qwordAddress);

    void resetScheduler();
    // Runs every emulated cycle: the gate stays inline, the scan does not.
    void commitReadyPipelines()
    {
        if (m_cycle >= m_nextCommitCycle)
            commitDuePipelines();
    }
    void commitDuePipelines();
    static void finishDecodedPair(DecodedInstructionPair &decoded);
    void advanceOneCycle();
    void advanceTo(uint64_t targetCycle);
    void flushPipelines();
    void progressXgkick()
    {
        if (m_xgkick.active)
            progressActiveXgkick();
    }
    void progressActiveXgkick();
    void finishXgkick();
    uint64_t calculatePairReadyCycle(const DecodedInstructionPair &decoded) const;
    enum : int
    {
        kPairContinue = 0,
        kPairEnded = 1,
        kPairBudget = 2,
        kCompiledFallback = 3
    };
    int execPair(const DecodedInstructionPair &decoded, uint64_t budgetEnd,
                 uint8_t *vuData, uint32_t dataSize, GS &gs, PS2Memory *memory, uint32_t codeSize);
    void markPairWrites(const DecodedInstructionPair &decoded);
    void advancePc(uint32_t codeSize);
    bool applyEndBits(bool eBit, bool dBit, bool tBit, bool branchPair);
    bool pipelinesPending() const;

    // Defined here so it inlines into the hot FMAC paths.
    PS2_FORCE_INLINE float normalizeOperand(float value) const
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        const uint32_t exponent = (bits >> 23) & 0xFFu;
        if (exponent == 0u)
            bits &= 0x80000000u;
        else if (exponent == 0xFFu)
            bits = (bits & 0x80000000u) | 0x7F7FFFFFu;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    float normalizeResult(float value, uint32_t &laneFlags) const;
    uint32_t microAddressMask() const;
    int32_t readBranchVi(uint8_t reg) const;
    void recordViWriteForBranch(uint8_t reg, int32_t oldValue);
    void reportReservedInstruction(bool upper, uint32_t instruction);
    float broadcast(const float *vf, uint8_t bc);
};

#endif
