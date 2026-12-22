// ps2xLauncher: picks the port's settings and starts ps2EntryRunner with them.
//
// Settings are kept in launcher.ini next to the launcher and passed to the game as environment variables:
// resolution (PS2X_GS_SSAA, PS2X_GS_SCANOUT), HD texture pack and button icons (PS2X_TEX_REPLACE_DIR / _SKIP), aspect ratio
// (PS2X_ASPECT, PS2X_ASPECT_MENUS) and fullscreen (PS2X_FULLSCREEN), plus any extra variables typed in.

#include "launcher_platform.h"

#include "imgui.h"
#include "raylib.h"
#include "rlImGui.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace
{
    constexpr const char *kButtonFolderName = "xbox_buttons";

    struct Settings
    {
        std::string gameFile;
        std::string runner;
        int resolution = 5; // index into kResolutions (4x)
        bool hdTextures = true;
        bool xboxButtons = true;
        std::string customTextureDir; // optional extra replacement folder (Advanced)
        std::string memoryCardDir;    // holds mc0 (slot 1) and mc1 (slot 2); empty = per-user default
        int aspect = 0; // index into kAspects
        bool stretchMenus = false;
        bool fullscreen = false;
        bool keepOpen = false;
        bool debugUi = false;
        std::string extraEnv;
    };

    // paraLLEl-GS supersampling: 4 samples and up also doubles the output (high-resolution scanout);
    // the higher counts only smooth edges further. Sizes are this game's 640x448 picture.
    const char *kResolutions[] = {"Original - 640 x 448", "Original, smoothed - 640 x 448", "2x - 1280 x 896",
                                  "2x, smoother - 1280 x 896", "2x, smoothest - 1280 x 896",
                                  "4x - 2560 x 1792"};
    const char *kResolutionValues[] = {"1", "2", "4", "8", "16", "16"};
    // 4x renders the same 16 samples as "2x, smoothest" but shows each one as its own pixel.
    const char *kScanoutValues[] = {"2", "2", "2", "2", "2", "4"};
    const char *kAspects[] = {"4:3 (original)", "16:9 (widescreen)", "21:9 (ultrawide)", "32:9 (super ultrawide)"};
    const char *kAspectValues[] = {"4:3", "16:9", "64:27", "32:9"};

    fs::path pathOf(const std::string &utf8)
    {
        return fs::u8path(utf8);
    }

    std::string utf8Of(const fs::path &path)
    {
        const auto text = path.u8string();
        return std::string(text.begin(), text.end());
    }

    bool exists(const std::string &utf8)
    {
        std::error_code ec;
        return !utf8.empty() && fs::exists(pathOf(utf8), ec);
    }

    std::string iniPath()
    {
        return utf8Of(pathOf(LauncherPlatform::executableDir()) / "launcher.ini");
    }

    // SLUS_209.40 -> SLUS-20940 (the serial PCSX2 names its texture folders after).
    std::string serialOf(const std::string &gameFile)
    {
        std::string name = utf8Of(pathOf(gameFile).filename());
        std::string serial;
        for (char c : name)
        {
            if (c == '_')
                serial += '-';
            else if (c != '.')
                serial += c;
        }
        return serial;
    }

    // Texture sets shipped with the launcher: textures/<serial>/hd (the HD pack) and
    // textures/<serial>/xbox_buttons (Xbox button icons), in PCSX2's replacement format.
    std::string bundledTextures(const std::string &gameFile, const char *set)
    {
        if (gameFile.empty())
            return {};
        return utf8Of(pathOf(LauncherPlatform::executableDir()) / "textures" / pathOf(serialOf(gameFile)) / set);
    }

    // Memory cards live in the user's own Documents, per game (like PCSX2's Documents\PCSX2\memcards),
    // unless a folder is chosen in the launcher.
    std::string memoryCardFolder(const Settings &s)
    {
        if (!s.memoryCardDir.empty())
            return s.memoryCardDir;
        const std::string documents = LauncherPlatform::documentsDir();
        if (documents.empty() || s.gameFile.empty())
            return {};
        return utf8Of(pathOf(documents) / "PS2Recomp" / "memcards" / pathOf(serialOf(s.gameFile)));
    }

    // Earlier builds kept the cards beside the game. The first time the default folder is used, copy them
    // there (copy, never move), so existing progress carries over.
    void adoptOldMemoryCards(const Settings &s, const std::string &folder)
    {
        if (!s.memoryCardDir.empty() || folder.empty() || s.gameFile.empty())
            return;
        std::error_code ec;
        const fs::path from = pathOf(s.gameFile).parent_path(), to = pathOf(folder);
        if (fs::exists(to / "mc0", ec))
            return;
        fs::create_directories(to, ec);
        for (const char *slot : {"mc0", "mc1"})
            if (fs::exists(from / slot, ec))
                fs::copy(from / slot, to / slot, fs::copy_options::recursive | fs::copy_options::skip_existing, ec);
    }

    Settings load()
    {
        Settings s;
        // The runner ships beside the launcher; that copy is the default wherever the folder is installed.
        const std::string bundledRunner = utf8Of(pathOf(LauncherPlatform::executableDir()) /
#if defined(_WIN32)
                                                 "ps2EntryRunner.exe"
#else
                                                 "ps2EntryRunner"
#endif
        );
        s.runner = bundledRunner;
        std::ifstream in(pathOf(iniPath()));
        std::string line;
        while (std::getline(in, line))
        {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            const size_t eq = line.find('=');
            if (eq == std::string::npos || line[0] == '#')
                continue;
            const std::string key = line.substr(0, eq), value = line.substr(eq + 1);
            const bool on = value == "1" || value == "true";
            if (key == "game") s.gameFile = value;
            else if (key == "runner") s.runner = value;
            else if (key == "resolution") s.resolution = std::clamp(std::atoi(value.c_str()), 0, 5);
            else if (key == "hd_textures") s.hdTextures = on;
            else if (key == "xbox_buttons") s.xboxButtons = on;
            else if (key == "custom_textures") s.customTextureDir = value;
            else if (key == "memory_cards") s.memoryCardDir = value;
            else if (key == "aspect") s.aspect = std::clamp(std::atoi(value.c_str()), 0, 3);
            else if (key == "stretch_menus") s.stretchMenus = on;
            else if (key == "fullscreen") s.fullscreen = on;
            else if (key == "keep_open") s.keepOpen = on;
            else if (key == "debug_ui") s.debugUi = on;
            else if (key == "env")
            {
                if (!s.extraEnv.empty())
                    s.extraEnv += "\n";
                s.extraEnv += value;
            }
        }
        // Settings copied from another machine or user may name a runner that is not here.
        if (!exists(s.runner) && exists(bundledRunner))
            s.runner = bundledRunner;
        return s;
    }

    bool save(const Settings &s)
    {
        std::ofstream out(pathOf(iniPath()), std::ios::trunc);
        if (!out)
            return false;
        out << "# ps2xLauncher settings\n"
            << "game=" << s.gameFile << "\n"
            << "runner=" << s.runner << "\n"
            << "resolution=" << s.resolution << "\n"
            << "hd_textures=" << s.hdTextures << "\n"
            << "xbox_buttons=" << s.xboxButtons << "\n"
            << "custom_textures=" << s.customTextureDir << "\n"
            << "memory_cards=" << s.memoryCardDir << "\n"
            << "aspect=" << s.aspect << "\n"
            << "stretch_menus=" << s.stretchMenus << "\n"
            << "fullscreen=" << s.fullscreen << "\n"
            << "keep_open=" << s.keepOpen << "\n"
            << "debug_ui=" << s.debugUi << "\n";
        std::istringstream extra(s.extraEnv);
        std::string line;
        while (std::getline(extra, line))
            if (line.find('=') != std::string::npos)
                out << "env=" << line << "\n";
        return static_cast<bool>(out);
    }

    std::vector<std::pair<std::string, std::string>> environmentFor(const Settings &s)
    {
        std::vector<std::pair<std::string, std::string>> env = {
            {"PS2X_GS_RENDERER", "parallel"},
            {"PS2X_GS_CPU_DRAW", "0"},
            {"PS2X_GS_SSAA", kResolutionValues[s.resolution]},
            {"PS2X_GS_SCANOUT", kScanoutValues[s.resolution]},
            {"PS2X_ASPECT", kAspectValues[s.aspect]},
            {"PS2X_ASPECT_MENUS", s.stretchMenus ? "stretch" : "4:3"},
            {"PS2X_FULLSCREEN", s.fullscreen ? "1" : "0"},
            {"PS2X_DEBUG_UI", s.debugUi ? "1" : "0"},
        };

        // Texture folders, later ones winning: the bundled HD pack, then a custom folder, then the Xbox
        // button icons (so they replace the PlayStation symbols in either). With PlayStation icons, any
        // xbox_buttons subfolder in a custom folder (where PCSX2 packs may keep them) is left out too.
        std::string dirs;
        auto add = [&dirs](const std::string &dir)
        {
            if (!exists(dir))
                return;
            if (!dirs.empty())
                dirs += ";";
            dirs += dir;
        };
        if (s.hdTextures)
        {
            add(bundledTextures(s.gameFile, "hd"));
            // HD letters for messages the pack does not have (text_glyphs.txt/.png, made from the pack).
            add(bundledTextures(s.gameFile, "text_hd"));
        }
        add(s.customTextureDir);
        if (s.xboxButtons)
            add(bundledTextures(s.gameFile, kButtonFolderName));
        env.push_back({"PS2X_TEX_REPLACE_DIR", dirs});
        env.push_back({"PS2X_TEX_REPLACE_SKIP", s.xboxButtons ? "" : kButtonFolderName});
        env.push_back({"PS2X_MEMCARD_DIR", memoryCardFolder(s)});

        std::istringstream extra(s.extraEnv);
        std::string line;
        while (std::getline(extra, line))
        {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            const size_t eq = line.find('=');
            if (eq != std::string::npos && eq > 0)
                env.push_back({line.substr(0, eq), line.substr(eq + 1)});
        }
        return env;
    }

    // Starts the game with these settings; fills status with the outcome and game with the running game.
    bool play(const Settings &s, std::string &status, uintptr_t &game)
    {
        save(s);
        adoptOldMemoryCards(s, memoryCardFolder(s));
        std::string error;
        const std::string log = utf8Of(pathOf(s.gameFile).parent_path() / "ps2x_log.txt");
        if (LauncherPlatform::launchGame(s.runner, s.gameFile, environmentFor(s), log, error, game))
        {
            status = "Game started. Its log is in " + log;
            return true;
        }
        status = "Could not start the game: " + error;
        return false;
    }

    // ImGui text field bound to a std::string.
    bool inputText(const char *label, std::string &value, float width = -1.0f)
    {
        char buffer[1024];
        std::snprintf(buffer, sizeof(buffer), "%s", value.c_str());
        ImGui::SetNextItemWidth(width);
        if (ImGui::InputText(label, buffer, sizeof(buffer)))
        {
            value = buffer;
            return true;
        }
        return false;
    }

    void pathRow(const char *id, std::string &value, bool folder, const char *title)
    {
        ImGui::PushID(id);
        const float buttonWidth = ImGui::CalcTextSize("Browse...").x + ImGui::GetStyle().FramePadding.x * 2.0f;
        inputText("##path", value, ImGui::GetContentRegionAvail().x - buttonWidth - ImGui::GetStyle().ItemSpacing.x);
        ImGui::SameLine();
        if (ImGui::Button("Browse...", ImVec2(buttonWidth, 0.0f)))
        {
            const std::string picked = folder ? LauncherPlatform::pickFolder(title, value)
                                              : LauncherPlatform::pickFile(title, value);
            if (!picked.empty())
                value = picked;
        }
        if (!value.empty() && !exists(value))
            ImGui::TextColored(ImVec4(1.0f, 0.55f, 0.35f, 1.0f), "Not found");
        ImGui::PopID();
    }

    void heading(const char *text)
    {
        ImGui::Spacing();
        ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.35f, 1.0f), "%s", text);
        ImGui::Separator();
    }

    void hint(const char *text)
    {
        ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
        ImGui::TextWrapped("%s", text);
        ImGui::PopStyleColor();
    }

    void applyStyle()
    {
        ImGuiStyle &style = ImGui::GetStyle();
        style.WindowPadding = ImVec2(18.0f, 14.0f);
        style.FramePadding = ImVec2(8.0f, 5.0f);
        style.ItemSpacing = ImVec2(10.0f, 8.0f);
        style.FrameRounding = 4.0f;
        style.GrabRounding = 4.0f;
        ImVec4 *c = style.Colors;
        c[ImGuiCol_WindowBg] = ImVec4(0.09f, 0.08f, 0.12f, 1.0f);
        c[ImGuiCol_FrameBg] = ImVec4(0.17f, 0.15f, 0.23f, 1.0f);
        c[ImGuiCol_FrameBgHovered] = ImVec4(0.24f, 0.21f, 0.33f, 1.0f);
        c[ImGuiCol_FrameBgActive] = ImVec4(0.29f, 0.25f, 0.40f, 1.0f);
        c[ImGuiCol_Button] = ImVec4(0.30f, 0.24f, 0.45f, 1.0f);
        c[ImGuiCol_ButtonHovered] = ImVec4(0.40f, 0.32f, 0.60f, 1.0f);
        c[ImGuiCol_ButtonActive] = ImVec4(0.48f, 0.38f, 0.70f, 1.0f);
        c[ImGuiCol_CheckMark] = ImVec4(0.95f, 0.78f, 0.35f, 1.0f);
        c[ImGuiCol_Header] = ImVec4(0.30f, 0.24f, 0.45f, 1.0f);
        c[ImGuiCol_HeaderHovered] = ImVec4(0.40f, 0.32f, 0.60f, 1.0f);
        c[ImGuiCol_Separator] = ImVec4(0.35f, 0.30f, 0.45f, 1.0f);
    }
}

int main(int argc, char *argv[])
{
    Settings settings = load();

    // --play starts the game with the saved settings, without showing the window.
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--play") == 0)
        {
            std::string status;
            uintptr_t game = 0;
            const bool ok = exists(settings.gameFile) && exists(settings.runner) && play(settings, status, game);
            if (ok)
            {
                LauncherPlatform::waitForGame(game);
                return 0;
            }
            if (status.empty())
                status = "Choose the game file in the launcher first.";
            std::fprintf(stderr, "%s\n", status.c_str());
            break; // show the window so the problem can be fixed
        }
    }

    SetConfigFlags(FLAG_VSYNC_HINT | FLAG_WINDOW_RESIZABLE);
    SetTraceLogLevel(LOG_WARNING);
    InitWindow(700, 740, "PS2Recomp Launcher");
    SetWindowMinSize(560, 480);
    SetExitKey(KEY_NULL);
    {
        // A system UI font at the display's scale; ImGui's built-in font if none is found.
        const float scale = std::max(1.0f, GetWindowScaleDPI().x);
        const int width = static_cast<int>(700 * scale), height = static_cast<int>(740 * scale);
        if (scale > 1.0f && width < GetMonitorWidth(GetCurrentMonitor()) && height < GetMonitorHeight(GetCurrentMonitor()))
            SetWindowSize(width, height);
        rlImGuiBeginInitImGui();
        ImGui::StyleColorsDark();
        ImGuiIO &io = ImGui::GetIO();
        io.IniFilename = nullptr;
        const char *fonts[] = {"C:\\Windows\\Fonts\\segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"};
        bool loaded = false;
        for (const char *font : fonts)
            if (!loaded && exists(font))
                loaded = io.Fonts->AddFontFromFileTTF(font, 18.0f * scale) != nullptr;
        if (!loaded)
        {
            io.Fonts->AddFontDefault();
            io.FontGlobalScale = scale;
        }
        applyStyle();
        ImGui::GetStyle().ScaleAllSizes(scale);
        rlImGuiEndInitImGui();
    }

    std::string status;
    bool statusIsError = false;
    bool quit = false;
    uintptr_t game = 0; // a game this window started and closes for

    while (!quit && !WindowShouldClose())
    {
        BeginDrawing();
        ClearBackground(Color{23, 20, 31, 255});
        rlImGuiBegin();

        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(static_cast<float>(GetScreenWidth()), static_cast<float>(GetScreenHeight())));
        ImGui::Begin("launcher", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);

        const std::string serial = settings.gameFile.empty() ? std::string("no game selected") : serialOf(settings.gameFile);
        ImGui::Text("PS2Recomp Launcher");
        ImGui::SameLine();
        ImGui::TextDisabled("- %s", serial.c_str());

        heading("Game");
        ImGui::TextUnformatted("Game file (the disc's main executable)");
        pathRow("game", settings.gameFile, false, "Choose the game's main executable (for example SLUS_209.40)");


        heading("Graphics");
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 15.0f);
        ImGui::Combo("Resolution", &settings.resolution, kResolutions, IM_ARRAYSIZE(kResolutions));
        hint("Original matches the console. 2x is sharper; smoother settings need a stronger GPU.");
        const bool hasPack = exists(bundledTextures(settings.gameFile, "hd"));
        const bool hasButtons = exists(bundledTextures(settings.gameFile, kButtonFolderName));
        ImGui::BeginDisabled(!hasPack);
        ImGui::Checkbox("HD textures", &settings.hdTextures);
        ImGui::EndDisabled();
        if (!hasPack)
        {
            ImGui::SameLine();
            ImGui::TextDisabled("(not installed)");
        }
        ImGui::BeginDisabled(!hasButtons);
        ImGui::Checkbox("Xbox button icons", &settings.xboxButtons);
        ImGui::EndDisabled();
        if (!hasButtons)
        {
            ImGui::SameLine();
            ImGui::TextDisabled("(not installed)");
        }

        heading("Display");
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 15.0f);
        ImGui::Combo("Aspect ratio", &settings.aspect, kAspects, IM_ARRAYSIZE(kAspects));
        if (settings.aspect != 0)
        {
            ImGui::Checkbox("Stretch menus to fill the screen", &settings.stretchMenus);
            hint("Battles are drawn wide. Menus are shown at 4:3 with side bars unless stretched; a few battle "
                 "menus stay stretched either way for now.");
        }
        ImGui::Checkbox("Fullscreen", &settings.fullscreen);
        ImGui::SameLine();
        ImGui::TextDisabled("(F11 switches while playing)");

        heading("Memory cards");
        ImGui::TextUnformatted("Save folder (leave empty for the default)");
        pathRow("memcards", settings.memoryCardDir, true, "Choose a folder for memory cards");
        {
            const std::string folder = memoryCardFolder(settings);
            if (!folder.empty())
                hint(("Slot 1 is " + utf8Of(pathOf(folder) / "mc0") + ", slot 2 is " + utf8Of(pathOf(folder) / "mc1") +
                      (settings.memoryCardDir.empty() ? std::string(".")
                                                      : std::string(". Saves are not moved for you: copy the mc0 folder "
                                                                    "from the old location to keep your progress.")))
                         .c_str());
        }

        if (ImGui::CollapsingHeader("Advanced"))
        {
            pathRow("runner", settings.runner, false, "Choose ps2EntryRunner");
            ImGui::TextUnformatted("Custom texture folder (optional, PCSX2 format; wins over HD textures)");
            pathRow("custom", settings.customTextureDir, true, "Choose a texture replacement folder");
            ImGui::TextUnformatted("Extra environment variables (NAME=value, one per line)");
            char buffer[4096];
            std::snprintf(buffer, sizeof(buffer), "%s", settings.extraEnv.c_str());
            if (ImGui::InputTextMultiline("##env", buffer, sizeof(buffer), ImVec2(-1.0f, ImGui::GetFontSize() * 5.0f)))
                settings.extraEnv = buffer;
            ImGui::Checkbox("Keep the launcher open after starting the game", &settings.keepOpen);
            ImGui::Checkbox("Show the runtime debugger overlay", &settings.debugUi);
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();
        const bool ready = exists(settings.gameFile) && exists(settings.runner);
        if (!ready)
            ImGui::BeginDisabled();
        if (ImGui::Button("Play", ImVec2(ImGui::GetFontSize() * 7.0f, ImGui::GetFontSize() * 2.2f)))
        {
            uintptr_t started = 0;
            statusIsError = !play(settings, status, started);
            if (!statusIsError && !settings.keepOpen)
            {
                game = started;
                quit = true;
            }
            else
            {
                LauncherPlatform::releaseGame(started);
            }
        }
        if (!ready)
            ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Save", ImVec2(ImGui::GetFontSize() * 5.0f, ImGui::GetFontSize() * 2.2f)))
        {
            statusIsError = !save(settings);
            status = statusIsError ? "Could not write " + iniPath() : std::string("Settings saved.");
        }
        ImGui::SameLine();
        if (ImGui::Button("Quit", ImVec2(ImGui::GetFontSize() * 5.0f, ImGui::GetFontSize() * 2.2f)))
            quit = true;
        if (!ready)
            ImGui::TextColored(ImVec4(1.0f, 0.55f, 0.35f, 1.0f),
                               exists(settings.gameFile) ? "ps2EntryRunner was not found (see Advanced)."
                                                         : "Choose the game file to play.");
        if (!status.empty())
            ImGui::TextColored(statusIsError ? ImVec4(1.0f, 0.45f, 0.4f, 1.0f) : ImVec4(0.6f, 0.9f, 0.6f, 1.0f),
                               "%s", status.c_str());

        ImGui::End();
        rlImGuiEnd();
        EndDrawing();
    }

    save(settings);
    rlImGuiShutdown();
    CloseWindow();
    // Stay running (windowless) until the game exits, so Steam and similar launchers keep their overlay
    // and controller settings for the whole session.
    LauncherPlatform::waitForGame(game);
    return 0;
}
