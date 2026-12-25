# Xbox 360 XEX Recomp
A tool for creating unofficial native PC ports of Xbox 360 games via static recompilation. The game's PowerPC code is translated to C++ ahead of time and built into a 64 bit Windows executable, the Xbox 360 kernel, Direct3D and XAudio calls are implemented on Windows, and everything is drawn with Direct3D 12, Direct3D 11 or Vulkan and played through XAudio2.

For original Xbox games, see [Xbox XBE Recomp](https://github.com/TGP482/XboxXBE-Recomp).

This tool was originally created for porting [Far Cry Instincts: Predator](https://github.com/TGP482/FCIP-XEXRecomp) and was later used to port:
- [Saints Row](https://github.com/TGP482/SaintsRow-XEXRecomp)
- [Call of Duty 3](https://github.com/TGP482/CallofDuty3-XEXRecomp)

> [!NOTE]
> This project does not include any game assets. You must provide the files from your own legally acquired copy of the game to install or build.

## Installation
This tool is for making your own port. If you just want to play one, use the links above.

- Copy the `templates/game` folder to a new repository. It has everything needed to start a port.
- Place this repository inside it as `sdk`, or beside it as `Xbox360XEX-Recomp`. If neither is there, it's downloaded when you build.

## Game Setup
### 1. Name Your Port
The first build reads the game's name from its `.xex` and uses it for the exe, the window title and the release zip.

- If the game's main `.xex` isn't `default.xex`, set `GAME_XEX` at the top of `build.bat`.
- To change the names after the first build, edit `title_name` (window title) and `library` (exe name, written as `<exe>.dll`) in `config\game.toml` and build again.
- Fill in `src/common/game_info.cpp`, which holds the languages the game ships with and the game's own settings.

### 2. Add the Required Game Files
Place your extracted game data files in the `assets` folder, with the game's `.xex` and its folders beside it. Never upload game files, keys or generated code to your repository.

> [!NOTE]
> Building does not support the ISO format, so the files must be extracted. ISOs only work for playing.

Xbox Live Arcade games don't have to be extracted. Place the package the console downloaded in the `assets` folder, on its own or in its title ID folder.

### 3. Install Dependencies
Install [Visual Studio 2022](https://visualstudio.microsoft.com/downloads/) and select the following **Workloads** and **Individual components**:
- Desktop development with C++
- C++ Clang tools for Windows
- C++ CMake tools for Windows

> [!TIP]
> `build.bat` offers to install the Clang and CMake components for you if they're missing.

### 4. Build the Project
- Run `build.bat`. The first build recompiles the entire game and can take 30 to 90 minutes on weaker systems.
- The first build also runs `xex_symbols`, which finds the Xbox 360 library functions in your game and writes them to `config\game.toml`. Any it couldn't find are listed and set to 0, and the game stops with an error if it calls one. For one it is unsure about, it prints a `maybe` line with an address to check. You can fill these in by hand.
- After an SDK update, `build.bat` scans the game again and adds any names it can find now. Your own changes are kept, and only a `0` marked `# not found` is filled in, so remove that comment if a name should stay at 0.
- When it finishes, run the exe in `out\build\release`.
- If the game reaches code the recompiler missed, it closes and leaves the address in `missed.txt` beside the exe. Run `build.bat` again to add it, which happens by itself if you started the game from there. The addresses are kept in `config\missed.txt`, so include it in your repository.

### 5. Change the Game's Code
Changes to the game go in `src/game`.

- Define `PPC_FUNC(sub_XXXXXXXX)` to replace the function at that address, and call `__imp__sub_XXXXXXXX` to run the original.
- Add a `[[hook]]` to the config to call your own code at any instruction.
- To look through the game in Ghidra, run these after a build. They make an exe Ghidra can open, with the recompiled functions already marked:
```
xex_symbols --image assets\default.xex --out image.bin
python sdk/tools/symbols/xex2pe.py config/game.toml image.bin game.exe
```

### Games With More Than One XEX
Give each `.xex` its own config and `add_xex_image` line. Run `xex_symbols` with `--name` to set the folder its generated code goes in, which is also the last value in `add_xex_image`, and with `--library` to give its exe a name of its own. If the game loads its own DLLs while it runs, list them under `modules` in the config's `[xex]` section.

### Title Updates and DLC
Both go in the `assets` folder as the packages the console downloads. DLC is installed when the game starts, but a Title Update has to be added to the config first:
- `[[update]]` with `sha1 = "<the package's SHA-1>"` allows the game to be built with that update.
- `[update.addresses]` corrects any address that couldn't be matched to the updated game, written as `base = update`.
- `[update.data]` sets any `[data]` value the update changed, written as `name = value`.

To look through the updated game in Ghidra, add `--update assets\<package>` to the `xex_symbols --image` command.

### Demos and Other Regions
Another release of the same game can run on the same exe:
- Give it its own config with `release_of = "game.toml"`, the same `library` and its own addresses under the same names.
- List that config under `releases` in the main config's `[xex]` section.
- Add it to `releases` in `src/common/game_info.cpp`, with its xex, SHA-1, config, name and folder.

If more than one release is found, the player picks which one to start.

### Supported XDK Versions
Games built with the following XDK versions are supported: 2099, 2417, 2920, 3215, 3424, 3529, 7645, 7978, 9328, 15574, 20135, 20500, 20764, 21173 and 21250.

With any other version, `xex_symbols` works out where Direct3D keeps its data from the closest version it knows, and writes it to `[layout]` in `config\game.toml`. It lists the values it isn't sure about, which you should check by hand.

To add the version to the SDK, move that `[layout]` to a `layout.toml` in its own folder in `xdk`, and set `xdk` in the config's `[xex]` section to the version. Then make its signatures from the finished config:
```
xex_symbols --sign config/game.toml --out sdk/xdk/<version>/signatures.toml
```
Signatures only store the length and hashes of each function, never any library code.

## Features
### Display
- **Monitor** - Picks the monitor the game shows on, for Fullscreen and Borderless (and where Windowed opens). Lists every connected monitor by its Windows number and desktop resolution.
- **Display Mode** - Switch between Fullscreen, Borderless and Windowed.
- **Resolution** - Lists every mode your monitor reports and defaults to your desktop resolution, replacing the original 1280x720 resolution.
- **Render Resolution** - Renders the game at 20% to 200% of the output resolution, allowing supersampling or downscaling independent of the window size.
- **V-Sync** - Reduces screen tearing.
- **HDR Output** - Enables HDR10 output on displays with Windows HDR turned on, detected automatically. Highlights extend up to the display's peak brightness.
- **Max Frame Rate** - Caps the frame rate to your monitor's refresh rate or a custom value, or removes the cap entirely.
- **Colour Blind Mode** - Adjusts the colours for Protanopia, Deuteranopia or Tritanopia.

### Graphics
- **Renderer** - Choose between DirectX 12, DirectX 11 and Vulkan, which can be switched while the game is running. Defaults to the best one for your PC, and falls back to another if it fails to start.
- **Multisample Antialiasing (MSAA)** - Enables 2x, 4x or 8x MSAA to smooth jagged edges while preserving a sharp image, for games that use MSAA on the Xbox 360.
- **Anisotropic Filtering** - Forces the selected anisotropic filtering level on all textures.

### Textures
- **Texture Replacement** - Replaces the game's textures with the `.dds` or `.png` images in the `textures\replacement` folder beside the exe.
- **Texture Dumping** - Saves every texture the game uses into the `textures\dumps` folder beside the exe as you play.
- **Dump Format** - Choose between PNG or DDS, which keeps the original compression and mipmaps.

### Input
- **Controller** - Supports Xbox, PlayStation and Switch controllers through SDL3, with hot plugging and rumble.
- **Input Devices** - Picks which controller each player uses.

### General
- **Settings Overlay** - Opened with F10, and lets you change these settings while the game is running. Your port can give it the game's own colours and add its own pages.
- **Pause On Focus Loss** - Pauses the game and its sound while the window is in the background or minimized.
- **Language** - Choose between Automatic, which follows the Windows display language, and the languages the game ships with.
- **Audio Output** - Choose between Automatic, which follows the speakers set up in Windows, Mono, 2.0 Stereo and 5.1 Surround.
- **Voice Chat** - Uses your PC's microphone and speakers as the Xbox 360 headset, with a choice of microphone and push to talk if your port sets a key for it.
- **System Link** - System Link can be played over LAN, or by directly connecting to a friend's IP address.
- **Achievements** - Saves the achievements you unlock on your PC.
- **Custom Music** - Put your own songs in a `music` folder beside the exe to play them in games that support the Xbox 360's music player. Each folder inside it is a playlist.
- **Title Update and DLC Support** - Plays with or without a Title Update, and installs DLC packages from the `assets` folder.
- **ISO Support** - Plays from an ISO in the `assets` folder, or from the extracted data files.
- **Xbox Live Arcade Support** - Builds and plays from the package in the `assets` folder. The game starts as the full version, unless the package is a trial.

### Miscellaneous
- **Boot Splash** - Place a `splash.png` (or `.bmp`) beside the exe to display a splash screen at launch.
- **Crash Dumps** - Writes crash dumps to a `CrashDumps` folder beside the exe.
- **Frame Capture** - Press F3 to save everything the game drew in a frame, along with its textures, Direct3D calls, threads and memory. Files go in the `captures` folder, or wherever `XEX_CAPTURE_DIR` points.
- **Sound Capture** - Press F4 to start saving every call the game makes to its audio library, how each sound was played, its samples, each submix and the mix as `.wav` files, along with levels, threads and memory, and again to stop. Files go in the same folder. Drop the `sound.capture` it makes onto the game's exe to mix the same sound again with a newer build.
- **Debug Options** - In a debug build, set `XEX_PERF` to log frame timing, `XEX_D3D12_DEBUG` to turn on the Direct3D 12 debug layer, or `XEX_VULKAN_DEBUG` to turn on Vulkan's validation layer.
- **SDK Sync** - Compares the `sdk` folders in your game repositories with this one and copies changes either way, with `tools/sdk_sync`.

### Recompiler
- **Automatic Function Search** - Finds the game's functions and switch tables for you, and adds any it missed once the game reaches them. Anything else it gets wrong can be corrected in the config with `[[function]]`, `[[switch]]` and `data_ranges`.
- **Automatic XDK Setup** - Finds the Xbox 360 library functions in a new game and writes its config.
- **Full CPU Support** - Translates the Xbox 360's integer, floating point, VMX and VMX128 instructions, with the same rounding as the console. C++ exceptions and the ones the game raises itself work as they do on the Xbox 360.
- **Replaceable Functions** - Any function in the game can be replaced or hooked without editing the generated code.
- **Faster Rebuilds** - Only files that changed are written again, so small config changes don't rebuild the whole game.
- **No Game Code in Releases** - Releases ship without any of the game's code. The first start compiles it from the player's own copy.

### Xbox 360 Support
- **XEX Loading** - Reads retail `.xex` files as they are on the disc, so they don't need to be decrypted or unpacked first.
- **Kernel and XAM** - Implements the threads, files, memory, crypto, saves and profiles that games use.
- **Direct3D 9** - Implements the Xbox 360's version of Direct3D 9. The game's shaders are translated to HLSL, and drawing runs on its own thread.
- **Custom Rendering** - Your port can add its own passes, render targets and shader changes on every renderer through `gpu::RenderHooks`.
- **XAudio and XAudio2** - Implements both of the Xbox 360's audio engines, with XMA decoded through FFmpeg.
- **Switching Between XEXs** - Starts the matching exe when the game loads another `.xex`, and keeps the picture on screen while it does.

## Credits
- [XenonRecomp](https://github.com/hedge-dev/XenonRecomp) for the overridable function layout and instruction hooks this follows.
- [toml++](https://github.com/marzer/tomlplusplus) for the configs, [Dear ImGui](https://github.com/ocornut/imgui) for the settings overlay, [SDL](https://github.com/libsdl-org/SDL) for the window, input and controllers and [FFmpeg](https://ffmpeg.org)'s libavcodec for decoding XMA.
