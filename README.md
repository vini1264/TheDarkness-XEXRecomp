# The Darkness - XEX Recomp

An unofficial native PC port of the Xbox 360 version of The Darkness (Starbreeze, 2007), with extended graphics options, full keyboard and mouse controls, working System Link multiplayer and other enhancements.

This port was created using the [Xbox 360 XEX Recomp](https://github.com/TGP482/Xbox360XEX-Recomp) tool.

> [!NOTE]
> This project does not include any game assets. You must provide the files from your own legally acquired copy of the game to install or build.

## Installation
The latest version of [TheDarkness-XEXRecomp](https://github.com/vini1264/TheDarkness-XEXRecomp/releases) can be found in the Releases page.

- Put your game files in the `assets` folder. This can be the disc image (`.iso`), or the extracted files (`default.xex` with the game's folders beside it).
- Optional: put the Title Update #1 package (`TU_1A581VE_0000004000000.0000000000081`) and the DLC packages in the `assets` folder too.
- Run `Darkness.exe`. The first start compiles the game's code for your PC. It only happens once, and again when a Title Update is added or removed.
- Settings can be changed in the game (**Options > Recomp Settings**) or in the **F10** overlay menu.

<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/f06e2775-3303-4b42-b1db-03ca6ce04a5c" />


## Features

### Display
- **Any resolution** - Desktop resolution by default, or any mode the monitor supports, in fullscreen, borderless or windowed mode, on the monitor of your choice.
- **Aspect ratios** - Auto (follows the resolution), 16:9, 16:10 and 21:9. Wider screens see more to the sides (Hor+) and 16:10 keeps the full 16:9 view (Vert+). Menus, HUD and fades stay 16:9, centered.
- **Frame rate limit** - 30, 60, 120, 144, the monitor's refresh rate, a little under it for G-Sync and FreeSync, or unlimited, with VSync on or off.
- **Color blind mode** - Adjusts the colors for protanopia, deuteranopia or tritanopia (off by default).
- **FPS counter** - Drawn in the top left corner with the game's own font.

### Graphics
- **Three renderers** - Direct3D 12, Direct3D 11 and Vulkan, switchable while the game runs.
- **Render resolution** - Internal resolution scaling up to 400%, or down to 50% for slow GPUs.
- **MSAA** - 2x, 4x and 8x.
- **Anisotropic filtering** - Up to 16x.
- **Field of view** - Adjustable from 50 to 110 degrees (the game's default is 70).
- **Motion blur** - Can be turned off (off by default).
- **Background shader building** - Shaders compile without stalling the game. A shader cache (`share`) ships with the port, so most of them are ready from the start.
- **Custom textures** - Load replacement textures from `textures\replacement`, or dump the game's textures to `textures\dumps` as PNG or DDS.
- **Screenshots** - F12 saves a screenshot to the `screenshots` folder.

### Keyboard and Mouse
- **Native PC controls** - Full keyboard and mouse support with raw mouse input and no acceleration, using the PC control scheme the game still contained in it's code.
- **Rebindable keys** - Every action can be rebound, in the game's controls menu or in the F10 menu.
- **Keyboard prompts** - Button prompts, tutorials and the darkling summoning wheel show the bound keys while playing with the keyboard, and switch back to controller icons when a controller is used.
- **Mouse in menus** - Point and click in every menu, including save slots and lists. Right-click goes back.
- **Mouse sensitivity** - Adjustable, independent from the controller sensitivity; the game's look inversion still applies.

### Controller
Supports Xbox, PlayStation and Switch controllers, with hot plugging and rumble.

### Multiplayer
- **System Link** - Host and join System Link matches over the local network.
- **Play over the internet** - Enter the host's IP address (or VPN address) under **System link > Host address** in the F10 menu, then go to **Multiplayer > System Link > Join Game**. The host needs UDP ports 1000, 1001 and 28000 open (forwarded on the router when playing over the internet; not needed with a VPN such as Radmin VPN or ZeroTier).
- **DLC maps** - The DM Haunt multiplayer map is supported when its package is in `assets`.

### General
- **Title Update #1** - Supported. Place the Title Update package in `assets` and the game is recompiled with it on the next start.
- **Achievements** - Unlocked as on the console and saved with your profile, with an optional pop-up showing the achievement's picture and name.
- **Language** - English, French, German, Italian or Spanish text and subtitles, following the system language by default. Applied on the next start.
- **Fast walking** - Optionally makes walking straight as fast as walking diagonally, which is 41% faster in the original game (off by default, campaign only).
- **Skip intro** - Start straight at the main menu, skipping the legal screen, warnings and logo videos.
- **Developer console** - The game's command console works again, with its output restored. Open and close it with **Ctrl + Alt + '** (the key below Esc).
- **autoexec.txt** - Place an `autoexec.txt` beside the exe with one console command per line (for example `xr_lodscale -1`, which removes the LOD pop-in) and they run at every start.
- **Pause in background** - Optionally pauses the game when the window loses focus.
- **Audio output** - Automatic, stereo, surround or mono.
- **Performance** - Smooth streaming, no hitches on 4-core CPUs, and fast level loads.

### Miscellaneous
- **F10 menu** - An overlay with every port setting, available at any time, even in a match.
- **Boot Splash** - Place a `splash.png` (or `.bmp`) beside the exe to display a splash screen at launch.

## System Requirements

### Minimum
- **OS**
  - Windows 10 64-bit
- **CPU** with support for SSE4.2 and POPCNT
  - Intel Nehalem (Intel Core 1st Generation)
  - AMD Bulldozer (AMD FX series)
- **GPU** with support for Direct3D 12, Direct3D 11 or Vulkan 1.3
  - NVIDIA GeForce GT 630 (Kepler)
  - AMD Radeon HD 7750
  - Intel HD Graphics 510 (Skylake)
- **Memory**
  - 4 GB
- **Storage**
  - 7 GB for the game files, the compiled game code, saves and shader cache

## Building

### 1. Clone the Repository
Clone this repository using [Git](https://git-scm.com/).

### 2. Add the Required Game Files
Place your extracted game data files in the `assets` folder. `default.xex` must be there, with the game's folders beside it.

### 3. Install Dependencies
Install Visual Studio 2022 with **Desktop development with C++**, **C++ Clang tools for Windows** and **C++ CMake tools for Windows** (`build.bat` offers to add the last two).

### 4. Build the Project
Run `build.bat`. The first build recompiles the game and takes a while. The exe is written to `out\build\release`, with the shader cache from the `share` folder beside it. The first run compiles the game's own shaders to D3D11, D3D12 and Vulkan.

### 5. Make a Release (optional)
Run `release.bat` (needs [7-Zip](https://www.7-zip.org/) on the `PATH`). It writes `Darkness.zip` with the exe, the shader cache and an empty `assets` folder.

## Credits

- [Xbox 360 XEX Recomp](https://github.com/TGP482/Xbox360XEX-Recomp), the recompiler and runtime this is built on.
- [toml++](https://github.com/marzer/tomlplusplus) for the configs, [Dear ImGui](https://github.com/ocornut/imgui) for the settings overlay and [SDL](https://github.com/libsdl-org/SDL) for the window, input and controllers.
- [FFmpeg](https://ffmpeg.org/) for decoding the game's XMA and WMA audio.
