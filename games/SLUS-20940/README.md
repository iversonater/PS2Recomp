# Yu-Gi-Oh! Capsule Monster Coliseum — native PC port

An unofficial native Windows port of **Yu-Gi-Oh! Capsule Monster Coliseum** (PlayStation 2, NTSC-U,
serial **SLUS-20940**), built with [PS2Recomp](https://github.com/ran-j/PS2Recomp).

The game's own program is statically recompiled from the PS2 executable into C++ and runs natively,
with no emulator. A runtime provides the PS2 hardware the code expects, and a launcher handles the
settings. On top of a faithful port it adds HD graphics, true widescreen, Xbox button prompts and
quality-of-life fixes.

> **You must own the game.** This repository contains **no game code, data or disc image**. You
> build the port from your own copy of the disc. Do not ask for ISOs.

## What it does

| Area | What you get |
| --- | --- |
| **Resolution** | Native rendering at 1x, 2x or true **4x (2560 x 1792)** with paraLLEl-GS on the GPU, plus supersampled anti-aliasing. A sharpening present filter (Catmull-Rom + CAS). |
| **HD textures** | Loads PCSX2-format texture replacement packs (same hashes and file names as PCSX2 dumps, PNG or DDS/BC1-BC7). Replacements load on four background threads, so they pop in within a frame or two. |
| **HD 2D sprites** | Replaced UI sprites are sampled per pixel at full replacement resolution instead of snapped to the PS2 texel grid, so menus and text are actually sharp at 4x. |
| **HD message text** | The game draws every dialogue line as its own texture. Lines the HD pack does not cover are rebuilt letter by letter from an HD font table, so all text is sharp. |
| **Widescreen** | 16:9, 21:9 and 32:9. 3D scenes render wide (projection patched in the game). Menus and 2D screens stay 4:3 with side bars, or can be stretched. Switching is per game frame, with no flashing on loading screens. |
| **Xbox buttons** | Every PlayStation button symbol in menus, legends and prompts replaced with Xbox glyphs (A/B/X/Y, LB/RB, Menu), including all colour-cycling variants. Optional. |
| **Audio** | SPU2 audio with time-stretching (WSOLA): when the game slows down, the sound keeps its pitch instead of dropping like a slowing record. |
| **Performance** | Fixes so scenes that ran at 20 fps run at the intended 30, no input lag in long lists, and VU1 microcode recompiled to native code. |
| **Saves** | Memory cards are folders: Documents\PS2Recomp\memcards\SLUS-20940\mc0 (slot 1) and mc1 (slot 2) by default, or any folder chosen in the launcher. PCSX2 saves can be converted with [mymcplus](https://github.com/thestr4ng3r/mymcplus). |
| **Mods** | The launcher can start your own copy of a PCSX2 memory mod together with the game (Windows). See [Mods](#mods). |
| **Exit Game** | An extra entry on the main menu, after Load, that closes the game. Needs the paraLLEl-GS renderer (the launcher uses it). |
| **Launcher** | Resolution, HD textures on/off, Xbox or PlayStation buttons, aspect ratio, menu stretching, fullscreen (F11 while playing), skipping repeated frames, memory card folder, custom texture folder and extra options. Settings are kept in launcher.ini next to it. |

The game itself runs at its original 30 fps; its game speed is tied to the frame rate, so there is no 60 fps mode. Each picture is normally shown twice (60 refreshes a second). If you use a separate frame generation program, turn on *Skip repeated frames* in the launcher so it sees only the real frames.

## What is in this folder

| Path | Purpose |
| --- | --- |
| `recomp/config.toml` | PS2Recomp configuration for SLUS-20940: SDK function bindings, stubs and instruction patches. Edit the three paths at the top. |
| `recomp/functions.csv` | Function boundaries (addresses only, from analysis of the executable), so you do not need Ghidra. |
| `runner/zz_override_SLUS_20940.cpp` | Game-specific runtime hooks (widescreen projection patches and similar). Copied into the generated runner. |
| `runner/zz_exit_menu_SLUS_20940.cpp`, `runner/zz_exit_label.inc` | The Exit Game entry on the main menu and its lettering. Copied into the generated runner. |
| `tools/make_exit_label.py` | Draws that lettering from any serif font (only needed to change it). |
| `tools/vu1rec/` | `genvu3`, which recompiles the game's VU1 microcode into C++ (`build.cmd` builds it). |
| `../../tools/text_glyphs/` | Builds the HD letter table from texture dumps (only needed to extend text coverage). |

## HD texture pack

The HD textures are **not** in this repository (they are several GB). They are attached to this
repository's **Releases** as `textures-SLUS-20940-*.zip`:

1. Unzip parts 1 to 4 into `<build>\ps2xRuntime\Release\textures\`.
2. Then unzip `textures-SLUS-20940-characters-update.zip` into the same folder, **last**, and let it
   overwrite the older files. It removes the squares around characters' mouths and adds missing
   character textures.

`textures\SLUS-20940\` should then contain `hd`, `text_hd` and `xbox_buttons`. The launcher finds
them there.

Any PCSX2 replacement pack for SLUS-20940 also works: point the launcher's custom texture folder at it.

## Building

Windows 10/11 x64, a Vulkan GPU, Visual Studio 2022 (or Build Tools) with C++, CMake 3.20+, Git and
Python 3.

### 1. Get the game files from your disc

Copy the **whole contents** of your SLUS-20940 disc into a folder, for example `C:\Games\CMC\disc\`.
It must contain the executable `SLUS_209.40` and the game's data files. The game runs from this folder.

### 2. Build the tools

```powershell
git clone --recurse-submodules <this repository> PS2Recomp
cd PS2Recomp
```

The GPU renderer is paraLLEl-GS (LGPL-3.0+) with three patches from `ps2xRuntime/patches`:

```powershell
git clone --recurse-submodules https://github.com/Arntzen-Software/parallel-gs ..\parallel-gs
cd ..\parallel-gs
git apply ..\PS2Recomp\ps2xRuntime\patches\parallel-gs-texture-replacement.patch
git apply ..\PS2Recomp\ps2xRuntime\patches\parallel-gs-4x-scanout.patch
git apply ..\PS2Recomp\ps2xRuntime\patches\parallel-gs-hd-sprites.patch
cd ..\PS2Recomp
```

The patches change shaders, so paraLLEl-GS's precompiled shader header (`gs/shaders/slangmosh.hpp`)
must be regenerated with Granite's `slangmosh` tool. See the paraLLEl-GS README.

```powershell
cmake -S . -B out/build -DPS2X_PARALLEL_GS_DIR="$PWD\..\parallel-gs"
cmake --build out/build --config Release --target ps2_recomp
```

### 3. Recompile the game

Edit the three paths at the top of `games/SLUS-20940/recomp/config.toml` (your `SLUS_209.40`, an
output folder, and this folder's `functions.csv`), then:

```powershell
out\build\ps2xRecomp\Release\ps2_recomp.exe games\SLUS-20940\recomp\config.toml
```

Copy everything from the output folder into `ps2xRuntime\src\runner\` (a git-ignored folder, so your
generated code never ends up in a commit), plus the game hooks:

```powershell
Copy-Item C:\path\to\recomp-output\* ps2xRuntime\src\runner\
Copy-Item games\SLUS-20940\runner\* ps2xRuntime\src\runner\
```

### 4. Recompile the VU1 microcode

```powershell
games\SLUS-20940\tools\vu1rec\build.cmd
cd games\SLUS-20940\tools\vu1rec
.\genvu3.exe vu1rec "../lib/vu/ps2_vu1_inline.h" C:\Games\CMC\disc\SLUS_209.40 2d8000 2ed000
Copy-Item vu1rec_*.cpp ..\..\..\..\ps2xRuntime\src\runner\
cd ..\..\..\..
```

(`2d8000`-`2ed000` is the region of the executable the game loads its VU1 programs from.) Without this
step the game still runs, with VU1 interpreted and slower.

### 5. Build the game and launcher

```powershell
$env:CL = "/MP8"
cmake --build out/build --config Release --target ps2EntryRunner ps2xLauncher
```

The generated code is large, so the first build takes a while. Keep `/MP` at 8 or below, or the
compiler can run out of heap.

### 6. Play

Unzip the texture pack (see above), run `out\build\ps2xRuntime\Release\ps2xLauncher.exe`, choose
`SLUS_209.40` in your disc folder, and press Play. `ps2xLauncher.exe --play` starts straight away
with the saved settings, which is handy for a Steam shortcut.

## Mods

Some PCSX2 mods are separate Windows programs that edit the game's memory while it runs. The launcher
can start one with the game. No mods are included or endorsed here: use your own copy from its
official source, and check that its license allows this use.

1. Unzip the mod, keeping its files together.
2. In the launcher, under **Mods**, tick *Start a mod with the game* and browse to the mod's `.exe`.
3. Press Play. The mod opens together with the game; follow its own instructions from there (Alt+Tab
   if the game is fullscreen).

The mod's window closes with the game (unless the launcher is set to stay open: then close it
yourself). Close PCSX2 before playing with a mod, or the mod may attach to PCSX2 instead. Back up your
memory card folder first.

How it works: the port makes its game memory available the same way PCSX2 does (an exported `EEmem`
pointer), and with a mod on, the launcher runs the game under the name `pcsx2-qt.exe` so the mod finds
it. The mod itself is not changed. Only mods that change game data can work: the game's code is
compiled into the port. Please report problems with this port here, not to a mod's author.

## Controls

Keyboard or any controller Windows sees. With Steam Input, add the launcher as a non-Steam game.
F11 toggles fullscreen and F1 the runtime debug overlay (when enabled in the launcher).

## Known limitations

* Some cutscene slide-ins (for example in the shop) are authored for 4:3 and enter from off-screen.
* A few battle menus are stretched in widescreen.
* Text letters not yet in the HD font table fall back to a clean upscale. The game log lists them as
  `[text-glyphs]`, and `tools/text_glyphs` can add them from new texture dumps.

## Credits

* Port by [iversonater](https://github.com/iversonater), developed together with
  [Claude](https://claude.com/claude-code) (Anthropic), which co-authored the code.
* [PS2Recomp](https://github.com/ran-j/PS2Recomp) and its contributors: the recompiler and runtime.
* [paraLLEl-GS](https://github.com/Arntzen-Software/parallel-gs) by Arntzen Software: the GPU renderer (LGPL-3.0+).
* Widescreen hook based on the PCSX2 widescreen patch for SLUS-20940 by Arapapa.
* Texture pack format and hashing compatible with [PCSX2](https://pcsx2.net).

Yu-Gi-Oh! Capsule Monster Coliseum is © Konami. This project is not affiliated with or endorsed by
Konami. It contains no copyrighted game code or data.
