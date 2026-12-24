// Game override: Yu-Gi-Oh! Capsule Monster Coliseum (NTSC-U, SLUS_209.40)
//
// Memory layout problem: this Alchemy-engine game claims almost all of RAM
// through newlib sbrk (0x283360, heap pointer word at 0x3FE4D4, starting at
// &end = 0x50AB80). ALCHEMY.INI asks for a ~26.5MB pool in one sbrk call,
// ending at ~0x1F96B80. The runtime's private guest allocations must not sit
// in that range (they used to start at 0x50AB80 and zeroed the game's
// allocator objects).
//
// The fix has three parts:
//  1. Config patch (merged5/config.toml): crt0 calls SetupHeap(0x000A0000, -1)
//     instead of SetupHeap(&end, -1), so the runtime's private heap lives in the
//     EE kernel's reserved 1MB, which games never use.
//  2. Runtime RPC pools moved from 0x01F00000 to 0x00080000 (Helpers/State.h).
//  3. Here: EndOfHeap returns the real bottom of the main thread stack
//     (crt0 SetupThread: 0x30000 below 0x02000000 = 0x01FD0000) instead of the
//     runtime default 0x01F00000, which is too low for the Alchemy pool.
//     sbrk is wrapped only to log growth and to warn about layout violations.

#include "game_overrides.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "runtime/ps2_display_aspect.h"

#include <cstdio>
#include <cstring>
#include <iostream>

namespace
{
    constexpr uint32_t kSbrkFunc = 0x00283360u;
    constexpr uint32_t kSbrkHeapPtr = 0x003FE4D4u;
    constexpr uint32_t kOriginalHeapStart = 0x0050AB80u;
    constexpr uint32_t kEndOfHeapFunc = 0x00282C40u;
    constexpr uint32_t kGameEndOfHeap = 0x01FD0000u;
    constexpr uint32_t kKernelAreaEnd = 0x00100000u;

    // libkernel's sceSifFreeSysMemory (0x289D30) and sceSifFreeIopHeap (0x289DA8, a wrapper around it)
    // RPC the IOP heap server through the client sceSifInitIopHeap binds. That init and the allocators
    // are runtime stubs, so the client is never bound and every free was lost: the movie player's and
    // the sound driver's IOP buffers leaked until the music stream's buffers came back as address 0.
    constexpr uint32_t kSifFreeSysMemoryFunc = 0x00289D30u;
    constexpr uint32_t kSifFreeIopHeapFunc = 0x00289DA8u;

    void slus20940SifFree(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        (void)rdram;
        const uint32_t address = GPR_U32(ctx, 4);
        SET_GPR_S32(ctx, 2, runtime && runtime->freeIopMemory(address) ? 0 : -1);
        ctx->pc = GPR_U32(ctx, 31);
    }

    PS2Runtime::RecompiledFunction g_slus20940OrigSbrk = nullptr;

    void slus20940EndOfHeap(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        (void)rdram;
        (void)runtime;
        ctx->pc = GPR_U32(ctx, 31);
        SET_GPR_U32(ctx, 2, kGameEndOfHeap);
    }

    void slus20940SbrkWrapper(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        const uint32_t increment = GPR_U32(ctx, 4);
        g_slus20940OrigSbrk(rdram, ctx, runtime);
        const uint32_t result = GPR_U32(ctx, 2);

        // Log non-zero requests (sbrk(0) probes are noise), plus every failure.
        static uint32_t s_logCount = 0;
        if ((increment != 0u && s_logCount < 48u) || result == 0xFFFFFFFFu)
        {
            ++s_logCount;
            std::cerr << "[SLUS_209.40 sbrk] incr=0x" << std::hex << increment
                      << " -> 0x" << result
                      << " (runtime heap end 0x" << (runtime ? runtime->guestHeapEnd() : 0u) << ")"
                      << std::dec << std::endl;
        }

        static bool s_warned = false;
        if (!s_warned && runtime)
        {
            const uint32_t base = runtime->guestHeapBase();
            const uint32_t end = runtime->guestHeapEnd();
            if (base >= kOriginalHeapStart || end > kKernelAreaEnd)
            {
                s_warned = true;
                std::cerr << "[SLUS_209.40] WARNING: runtime guest heap [0x" << std::hex << base
                          << ", 0x" << end << ") is outside the kernel area; is the crt0 SetupHeap"
                          << " patch in the config?" << std::dec << std::endl;
            }
        }
    }

    // Widescreen (PS2X_ASPECT), after PCSX2's 16:9 patch by Arapapa. The 3D half is in the generated
    // FUN_001dafd0 (battlefield X field of view: the constant 1.0 at 0x1db054 becomes widenFactor(); the
    // scratchpad/work script patch_widescreen.py reapplies it after regeneration). The 2D half is here:
    // the game's 2D projection matrix (heap data) gets its X translation (-1.0, at +0x30) and the next
    // matrix's X scale (1.0, at +0x40) narrowed to +-1/widenFactor() whenever the game has (re)written them.
    // PCSX2's patch writes them at 0xA93130/0xA93140, where the matrix sits on a PS2; the heap here is laid
    // out differently, so the matrix is found through the game's own pointer to it at 0x486518.
    constexpr uint32_t k2dMatrixPointer = 0x00486518u;

    void slus20940Widescreen2d(uint8_t *rdram, bool wide)
    {
        uint32_t matrix = 0;
        std::memcpy(&matrix, rdram + k2dMatrixPointer, 4);
        if (matrix < 0x00100000u || matrix > 0x01F00000u || (matrix & 15u) != 0u)
            return;
        static uint32_t s_loggedMatrix = 0;
        if (matrix != s_loggedMatrix)
        {
            s_loggedMatrix = matrix;
            std::fprintf(stderr, "[SLUS_209.40] 2D projection matrix at 0x%08x\n", matrix);
        }
        const uint32_t leftAddress = matrix + 0x30u, rightAddress = matrix + 0x40u;
        // Narrow the bounds while the battlefield is widened; put the originals back otherwise (the
        // window then shows 4:3).
        const float bound = 1.0f / PS2Aspect::widenFactor();
        const uint32_t narrowLeft = PS2Aspect::floatBits(-bound), narrowRight = PS2Aspect::floatBits(bound);
        const uint32_t fromLeft = wide ? 0xBF800000u : narrowLeft, fromRight = wide ? 0x3F800000u : narrowRight;
        const uint32_t toLeft = wide ? narrowLeft : 0xBF800000u, toRight = wide ? narrowRight : 0x3F800000u;
        uint32_t left = 0, right = 0;
        std::memcpy(&left, rdram + leftAddress, 4);
        std::memcpy(&right, rdram + rightAddress, 4);
        if (left != fromLeft || right != fromRight)
            return;
        std::memcpy(rdram + leftAddress, &toLeft, 4);
        std::memcpy(rdram + rightAddress, &toRight, 4);
    }

    // Freeze in battle cutscenes (black screen, music still playing). When a scene object is deleted,
    // 0x2ADB90 empties its slot in the object table and queues the rest of the delete for the loader
    // thread, whose job (0x33BE70, type 1) empties the same slot again. The battle script puts the next
    // battlefield in slot 0 as soon as it sees the slot empty; if the queued job runs after that, it wipes
    // the new battlefield's entry and the script waits for it forever. When the slot already holds another
    // object, point the job at an empty slot, so the second clear touches nothing. (The job uses the slot
    // number only for that clear and for dropping effects attached to the slot.)
    constexpr uint32_t kLoaderJobFunc = 0x0033BE70u;
    constexpr uint32_t kSceneManagerPointer = 0x004869B0u;
    constexpr uint32_t kSceneSlots = 0x6E00u;
    constexpr uint32_t kSceneSlotCount = 0x100u;

    PS2Runtime::RecompiledFunction g_slus20940OrigLoaderJob = nullptr;

    void slus20940KeepReusedSceneSlot(uint8_t *rdram, uint32_t message)
    {
        const auto valid = [](uint32_t address)
        { return address >= 0x00100000u && address < 0x01FF0000u && (address & 3u) == 0u; };
        const auto read = [rdram](uint32_t address)
        {
            uint32_t value = 0;
            std::memcpy(&value, rdram + address, 4);
            return value;
        };
        if (!valid(message) || rdram[message] != 1u)
            return;
        const uint32_t job = read(message + 4u), manager = read(kSceneManagerPointer);
        if (!valid(job) || !valid(manager))
            return;
        const uint32_t object = read(job), slot = read(job + 4u);
        if (slot >= kSceneSlotCount)
            return;
        const uint32_t table = manager + kSceneSlots, current = read(table + slot * 4u);
        if (current == 0u || current == object)
            return;
        for (uint32_t spare = kSceneSlotCount; spare-- > 0u;)
        {
            if (read(table + spare * 4u) != 0u)
                continue;
            std::memcpy(rdram + job + 4u, &spare, 4);
            std::fprintf(stderr, "[SLUS_209.40] late delete of object 0x%08x: kept slot %u, now 0x%08x\n",
                         object, slot, current);
            return;
        }
    }

    void slus20940LoaderJob(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        // Resumes inside the job come back at a later pc; only look at a job that is starting.
        if (ctx->pc == kLoaderJobFunc)
            slus20940KeepReusedSceneSlot(rdram, GPR_U32(ctx, 5));
        g_slus20940OrigLoaderJob(rdram, ctx, runtime);
    }

    void applySlus20940(PS2Runtime &runtime)
    {
        uint8_t *rdram = runtime.memory().getRDRAM();
        if (rdram)
        {
            uint32_t current = 0;
            std::memcpy(&current, rdram + kSbrkHeapPtr, sizeof(current));
            if (current != kOriginalHeapStart)
            {
                std::cerr << "[SLUS_209.40] unexpected sbrk heap pointer 0x" << std::hex << current
                          << std::dec << "; override not applied" << std::endl;
                return;
            }
        }

        g_slus20940OrigSbrk = runtime.lookupFunction(kSbrkFunc);
        if (g_slus20940OrigSbrk)
        {
            runtime.replaceFunction(kSbrkFunc, &slus20940SbrkWrapper);
        }
        runtime.replaceFunction(kEndOfHeapFunc, &slus20940EndOfHeap);
        runtime.replaceFunction(kSifFreeSysMemoryFunc, &slus20940SifFree);
        runtime.replaceFunction(kSifFreeIopHeapFunc, &slus20940SifFree);
        g_slus20940OrigLoaderJob = runtime.lookupFunction(kLoaderJobFunc);
        if (g_slus20940OrigLoaderJob)
        {
            runtime.replaceFunction(kLoaderJobFunc, &slus20940LoaderJob);
        }
        PS2Aspect::setVblankHook(&slus20940Widescreen2d);

        std::cerr << "[SLUS_209.40] game sbrk from 0x" << std::hex << kOriginalHeapStart
                  << ", EndOfHeap 0x" << kGameEndOfHeap << std::dec << std::endl;
    }
}

PS2_REGISTER_GAME_OVERRIDE("Yu-Gi-Oh! Capsule Monster Coliseum memory layout",
                           "SLUS_209.40", 0x002790B8u, 0u, &applySlus20940)
