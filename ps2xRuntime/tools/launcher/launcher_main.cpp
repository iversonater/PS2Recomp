// ps2xLauncher: picks the port's settings and starts ps2EntryRunner with them.
//
// Settings are kept in launcher.ini next to the launcher and passed to the game as environment variables:
// resolution (PS2X_GS_SSAA), HD texture pack and button icons (PS2X_TEX_REPLACE_DIR / _SKIP), aspect ratio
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
        int resolution = 2; // index into kResolutions
        bool hdTextures = true;
        std::string textureDir;
        bool xboxButtons = true;
        std::string buttonDir;
        int aspect = 0; // index into kAspects
        bool stretchMenus = false;
        bool fullscreen = false;
        bool keepOpen = false;
        bool debugUi = false;
        std::string extraEnv;
    };

    const char *kResolutions[] = {"Native (original PS2)", "2x", "4x", "8x"};
    const char *kResolutionValues[] = {"1", "2", "4", "8"};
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

    std::string defaultTextureDir(const std::string &gameFile)
    {
        const std::string documents = LauncherPlatform::documentsDir();
        if (documents.empty() || gameFile.empty())
            return {};
        return utf8Of(pathOf(documents) / "PCSX2" / "textures" / pathOf(serialOf(gameFile)) / "replacements");
    }

    Settings load()
    {
        Settings s;
        s.runner = utf8Of(pathOf(LauncherPlatform::executableDir()) /
#if defined(_WIN32)
                          "ps2EntryRunner.exe"
#else
                          "ps2EntryRunner"
#endif
        );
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
            else if (key == "resolution") s.resolution = std::clamp(std::atoi(value.c_str()), 0, 3);
            else if (key == "hd_textures") s.hdTextures = on;
            else if (key == "texture_dir") s.textureDir = value;
            else if (key == "xbox_buttons") s.xboxButtons = on;
            else if (key == "button_dir") s.buttonDir = value;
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
        if (s.textureDir.empty())
            s.textureDir = defaultTextureDir(s.gameFile);
        if (s.buttonDir.empty() && !s.textureDir.empty())
            s.buttonDir = utf8Of(pathOf(s.textureDir) / kButtonFolderName);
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
            << "texture_dir=" << s.textureDir << "\n"
            << "xbox_buttons=" << s.xboxButtons << "\n"
            << "button_dir=" << s.buttonDir << "\n"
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

    // Whether child sits inside parent (both existing paths).
    bool isInside(const std::string &child, const std::string &parent)
    {
        std::error_code ec;
        const fs::path c = fs::weakly_canonical(pathOf(child), ec), p = fs::weakly_canonical(pathOf(parent), ec);
        auto ci = c.begin();
        for (auto pi = p.begin(); pi != p.end(); ++pi, ++ci)
            if (ci == c.end() || *ci != *pi)
                return false;
        return true;
    }

    std::vector<std::pair<std::string, std::string>> environmentFor(const Settings &s)
    {
        std::vector<std::pair<std::string, std::string>> env = {
            {"PS2X_GS_RENDERER", "parallel"},
            {"PS2X_GS_CPU_DRAW", "0"},
            {"PS2X_GS_SSAA", kResolutionValues[s.resolution]},
            {"PS2X_ASPECT", kAspectValues[s.aspect]},
            {"PS2X_ASPECT_MENUS", s.stretchMenus ? "stretch" : "4:3"},
            {"PS2X_FULLSCREEN", s.fullscreen ? "1" : "0"},
            {"PS2X_DEBUG_UI", s.debugUi ? "1" : "0"},
        };

        // Texture folders: the HD pack and the button icons, either of which may be off. The icons usually
        // sit inside the pack (where PCSX2 finds them too); then the pack alone covers both, and leaving
        // the icons out means skipping their folder.
        const bool pack = s.hdTextures && exists(s.textureDir);
        const bool buttons = s.xboxButtons && exists(s.buttonDir);
        const bool buttonsInPack = exists(s.buttonDir) && exists(s.textureDir) && isInside(s.buttonDir, s.textureDir);
        std::string dirs, skip;
        if (pack)
        {
            dirs = s.textureDir;
            if (buttonsInPack && !buttons)
                skip = utf8Of(pathOf(s.buttonDir).filename());
            else if (buttons && !buttonsInPack)
                dirs += ";" + s.buttonDir;
        }
        else if (buttons)
        {
            dirs = s.buttonDir;
        }
        env.push_back({"PS2X_TEX_REPLACE_DIR", dirs});
        env.push_back({"PS2X_TEX_REPLACE_SKIP", skip});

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

    // Starts the game with these settings; fills status with the outcome.
    bool play(const Settings &s, std::string &status)
    {
        save(s);
        std::string error;
        const std::string log = utf8Of(pathOf(s.gameFile).parent_path() / "ps2x_log.txt");
        if (LauncherPlatform::launchGame(s.runner, s.gameFile, environmentFor(s), log, error))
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
            const bool ok = exists(settings.gameFile) && exists(settings.runner) && play(settings, status);
            if (ok)
                return 0;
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
        if (settings.textureDir.empty() && !settings.gameFile.empty())
        {
            settings.textureDir = defaultTextureDir(settings.gameFile);
            settings.buttonDir = utf8Of(pathOf(settings.textureDir) / kButtonFolderName);
        }

        heading("Graphics");
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 15.0f);
        ImGui::Combo("Resolution", &settings.resolution, kResolutions, IM_ARRAYSIZE(kResolutions));
        hint("Native looks like the original console. Higher is sharper and needs a stronger GPU.");
        ImGui::Checkbox("HD texture pack", &settings.hdTextures);
        if (settings.hdTextures)
            pathRow("pack", settings.textureDir, true, "Choose the texture replacement folder");
        hint("Uses PCSX2-format replacement textures (PNG or DDS), so PCSX2 packs work as they are.");

        ImGui::TextUnformatted("Button icons");
        ImGui::SameLine(ImGui::GetFontSize() * 8.0f);
        int buttons = settings.xboxButtons ? 0 : 1;
        ImGui::RadioButton("Xbox", &buttons, 0);
        ImGui::SameLine();
        ImGui::RadioButton("PlayStation", &buttons, 1);
        settings.xboxButtons = buttons == 0;
        if (settings.xboxButtons)
            pathRow("buttons", settings.buttonDir, true, "Choose the Xbox button texture folder");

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

        if (ImGui::CollapsingHeader("Advanced"))
        {
            pathRow("runner", settings.runner, false, "Choose ps2EntryRunner");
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
            statusIsError = !play(settings, status);
            if (!statusIsError && !settings.keepOpen)
                quit = true;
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
    return 0;
}
