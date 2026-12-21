#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// Operating-system side of the launcher, kept apart from raylib (whose names clash with <windows.h>).
// All strings are UTF-8.
namespace LauncherPlatform
{
    // Folder that holds the launcher executable.
    std::string executableDir();

    // Starts runner with the game file as its argument, in the game file's folder, with env added to the
    // launcher's own environment. The game's output goes to logPath. Returns false and sets error on failure;
    // on success game identifies the running game for waitForGame / releaseGame.
    bool launchGame(const std::string &runner, const std::string &gameFile,
                    const std::vector<std::pair<std::string, std::string>> &env, const std::string &logPath,
                    std::string &error, uintptr_t &game);

    // Blocks until the game exits (so launchers such as Steam see one running program). Releases game.
    void waitForGame(uintptr_t game);
    // Forgets the game without waiting.
    void releaseGame(uintptr_t game);

    // Native pickers; return an empty string when cancelled or unsupported.
    std::string pickFolder(const std::string &title, const std::string &start);
    std::string pickFile(const std::string &title, const std::string &start);

    // The user's Documents folder (empty if unknown).
    std::string documentsDir();
}
