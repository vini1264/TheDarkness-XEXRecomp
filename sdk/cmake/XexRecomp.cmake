# Xbox 360 static recompilation, add_xex_image()
include_guard(GLOBAL)

get_filename_component(XEX_SDK_DIR ${CMAKE_CURRENT_LIST_DIR}/.. ABSOLUTE)
# build scripts find the SDK's xdk folder and THIRD_PARTY.txt through this
file(TO_NATIVE_PATH "${XEX_SDK_DIR}" XEX_SDK_DIR_NATIVE)
file(WRITE ${CMAKE_BINARY_DIR}/sdk_dir.txt "${XEX_SDK_DIR_NATIVE}\n")

include(FetchContent)
FetchContent_Declare(tomlplusplus GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git GIT_TAG v3.4.0
    GIT_SHALLOW TRUE)
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.91.0 GIT_SHALLOW TRUE)
# SDL3 for controllers, static so it links into the exe
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_RENDER OFF CACHE BOOL "" FORCE)
set(SDL_GPU OFF CACHE BOOL "" FORCE)
set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
# guest threads read the pads, which SDL's debug-only main thread checks reject
set(SDL_ASSERTIONS release CACHE STRING "" FORCE)
FetchContent_Declare(SDL3 GIT_REPOSITORY https://github.com/libsdl-org/SDL.git GIT_TAG release-3.4.16 GIT_SHALLOW TRUE)
# FFmpeg LGPL shared build for XMA, headers match its DLLs
FetchContent_Declare(ffmpeg
    URL https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-lgpl-shared-8.1.zip)
# the Vulkan renderer loads vulkan-1.dll at run time: the headers alone
FetchContent_Declare(vulkan_headers GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git GIT_TAG v1.4.304
    GIT_SHALLOW TRUE)
# Microsoft's DXC: the Windows SDK's has no SPIR-V
FetchContent_Declare(dxc
    URL https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.8.2505.1/dxc_2025_07_14.zip
    URL_HASH SHA256=9ad895a6b039e3a8f8c22a1009f866800b840a74b50db9218d13319e215ea8a4
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(tomlplusplus imgui SDL3 ffmpeg vulkan_headers dxc)
file(GLOB XEX_FFMPEG_DLLS ${ffmpeg_SOURCE_DIR}/bin/avcodec-*.dll ${ffmpeg_SOURCE_DIR}/bin/avutil-*.dll
    ${ffmpeg_SOURCE_DIR}/bin/swresample-*.dll)

# functions the sources replace, written only on change
set(XEX_OVERRIDES ${CMAKE_BINARY_DIR}/overrides.txt)
add_custom_target(xex_overrides
    COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/src -DOUT=${XEX_OVERRIDES}
            -P ${XEX_SDK_DIR}/cmake/Overrides.cmake
    BYPRODUCTS ${XEX_OVERRIDES}
    VERBATIM)

# code xex_recomp missed, left there by the last run
if(EXISTS ${CMAKE_BINARY_DIR}/missed.txt)
    file(READ ${CMAKE_BINARY_DIR}/missed.txt missed)
    file(APPEND ${CMAKE_CURRENT_SOURCE_DIR}/config/missed.txt "${missed}")
    file(REMOVE ${CMAKE_BINARY_DIR}/missed.txt)
endif()

# What the player's PC needs to build the game code
set(XEX_COMPILER_DIR ${CMAKE_BINARY_DIR}/compiler)
get_filename_component(XEX_LLVM_BIN ${CMAKE_CXX_COMPILER} DIRECTORY)
file(GLOB XEX_GAME_CONFIGS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/config/*.toml
    ${CMAKE_CURRENT_SOURCE_DIR}/config/missed.txt)
set(XEX_COMPILER_HEADERS ${XEX_SDK_DIR}/runtime/cpu/ppc_ops.h ${XEX_SDK_DIR}/runtime/cpu/ppc_vmx.h
    ${XEX_SDK_DIR}/runtime/cpu/ppc_context.h)
file(GLOB XEX_FREESTANDING_HEADERS CONFIGURE_DEPENDS ${XEX_SDK_DIR}/runtime/cpu/freestanding/*)
file(GLOB XEX_LAYOUTS CONFIGURE_DEPENDS ${XEX_SDK_DIR}/xdk/*/layout.toml)
set(XEX_COPY_LAYOUTS)
foreach(layout ${XEX_LAYOUTS})
    get_filename_component(build_dir ${layout} DIRECTORY)
    get_filename_component(build ${build_dir} NAME)
    list(APPEND XEX_COPY_LAYOUTS COMMAND ${CMAKE_COMMAND} -E make_directory ${XEX_COMPILER_DIR}/xdk/${build}
         COMMAND ${CMAKE_COMMAND} -E copy_if_different ${layout} ${XEX_COMPILER_DIR}/xdk/${build})
endforeach()
add_custom_target(compiler_files ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${XEX_COMPILER_DIR}/config ${XEX_COMPILER_DIR}/include/cpu
            ${XEX_COMPILER_DIR}/include/freestanding
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XEX_LLVM_BIN}/clang.exe ${XEX_LLVM_BIN}/lld-link.exe
            ${XEX_SDK_DIR}/tools/LLVM-LICENSE.txt ${XEX_COMPILER_DIR}
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XEX_GAME_CONFIGS} ${XEX_COMPILER_DIR}/config
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XEX_COMPILER_HEADERS} ${XEX_COMPILER_DIR}/include/cpu
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XEX_FREESTANDING_HEADERS} ${XEX_COMPILER_DIR}/include/freestanding
    ${XEX_COPY_LAYOUTS}
    VERBATIM)

# PowerPC to C++ recompiler, with the runtime's XEX loader
file(GLOB XEX_RECOMP_SOURCES CONFIGURE_DEPENDS ${XEX_SDK_DIR}/tools/recomp/*.cpp ${XEX_SDK_DIR}/runtime/xex/*.cpp
    ${XEX_SDK_DIR}/runtime/kernel/crypto.cpp)
add_executable(xex_recomp ${XEX_RECOMP_SOURCES})
set_target_properties(xex_recomp PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${XEX_COMPILER_DIR})
target_include_directories(xex_recomp PRIVATE ${XEX_SDK_DIR}/runtime ${XEX_SDK_DIR}/tools/recomp)
target_compile_definitions(xex_recomp PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(xex_recomp PRIVATE tomlplusplus::tomlplusplus)

# XDK signature scanner that writes a new title's config
add_executable(xex_symbols ${XEX_SDK_DIR}/tools/symbols/main.cpp ${XEX_SDK_DIR}/runtime/xex/xex.cpp
    ${XEX_SDK_DIR}/runtime/xex/lzx.cpp ${XEX_SDK_DIR}/runtime/xex/package.cpp)
target_include_directories(xex_symbols PRIVATE ${XEX_SDK_DIR}/runtime)
target_compile_definitions(xex_symbols PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(xex_symbols PRIVATE tomlplusplus::tomlplusplus)

# The target `symbols`: writes the config or adds to it
function(add_xex_scan xex config)
    set(path ${CMAKE_CURRENT_SOURCE_DIR}/config/${config})
    set(stamp ${CMAKE_BINARY_DIR}/${config}.scanned)
    file(GLOB sets CONFIGURE_DEPENDS ${XEX_SDK_DIR}/xdk/*/*.toml)
    if(EXISTS ${path})
        list(APPEND sets ${path})
    endif()
    add_custom_command(
        OUTPUT ${stamp}
        COMMAND xex_symbols ${CMAKE_CURRENT_SOURCE_DIR}/assets/${xex} ${XEX_SDK_DIR}/xdk --out ${path}
        COMMAND ${CMAKE_COMMAND} -E touch ${stamp}
        DEPENDS xex_symbols ${sets}
        COMMENT "Scanning ${xex}"
        VERBATIM)
    add_custom_target(symbols DEPENDS ${stamp})
endfunction()

set(XEX_IMGUI_SOURCES
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_dx11.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_dx12.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)

file(GLOB XEX_RUNTIME_SOURCES CONFIGURE_DEPENDS ${XEX_SDK_DIR}/runtime/*/*.cpp)
# a library for what only some games use, the rest never link it
list(FILTER XEX_RUNTIME_SOURCES EXCLUDE REGEX "/app/panel\\.cpp$")
add_library(xex_optional STATIC ${XEX_SDK_DIR}/runtime/app/panel.cpp)
target_include_directories(xex_optional PRIVATE ${XEX_SDK_DIR}/runtime)
target_include_directories(xex_optional SYSTEM PRIVATE ${imgui_SOURCE_DIR})
target_compile_options(xex_optional PRIVATE -fno-strict-aliasing)
target_compile_definitions(xex_optional PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)

# the release's DXC DLLs unless XEX_DXC_DIR says
if(NOT XEX_DXC_DIR)
    set(XEX_DXC_DIR ${dxc_SOURCE_DIR}/bin/x64)
endif()
# SDL headers for input and voice, FFmpeg for the decoders
set_source_files_properties(${XEX_SDK_DIR}/runtime/core/input.cpp ${XEX_SDK_DIR}/runtime/xam/voice.cpp PROPERTIES
    INCLUDE_DIRECTORIES "${sdl3_SOURCE_DIR}/include")
set_source_files_properties(${XEX_SDK_DIR}/runtime/audio/libav.cpp ${XEX_SDK_DIR}/runtime/audio/xma_decoder.cpp
    ${XEX_SDK_DIR}/runtime/audio/wma_decoder.cpp PROPERTIES INCLUDE_DIRECTORIES "${ffmpeg_SOURCE_DIR}/include")

# same flags as runtime/app/game_code.cpp: fma is explicit, no __chkstk
function(add_xex_code library name gen target)
    add_library(${library} SHARED ${ARGN})
    set_target_properties(${library} PROPERTIES OUTPUT_NAME ${name} CXX_EXTENSIONS OFF)
    set_source_files_properties(${ARGN} PROPERTIES GENERATED TRUE)
    target_include_directories(${library} PRIVATE ${XEX_SDK_DIR}/runtime ${gen})
    target_include_directories(${library} SYSTEM PRIVATE ${XEX_SDK_DIR}/runtime/cpu/freestanding)
    target_compile_definitions(${library} PRIVATE PPC_GAME_CODE)
    target_compile_options(${library} PRIVATE -fms-compatibility-version=19.40 -O2 -march=native -ffp-contract=off
        -fno-math-errno -mno-stack-arg-probe -fno-strict-aliasing -nostdinc -nostdinc++ -w
        "SHELL:-mllvm -inline-threshold=500")
    target_link_libraries(${library} PRIVATE ${target})
    # relinked after the executable, an older DLL is rebuilt
    set_target_properties(${library} PROPERTIES LINK_DEPENDS $<TARGET_FILE:${target}>)
    target_link_options(${library} PRIVATE -fuse-ld=lld -Wl,/noentry,/nodefaultlib,/opt:noicf
        -Wl,/def:${gen}/exports.def)
endfunction()

# the generated sources of an image in partitions files
function(xex_gen_sources out gen partitions)
    set(sources ${gen}/ppc_func_mapping.cpp)
    math(EXPR last "${partitions} - 1")
    foreach(i RANGE ${last})
        list(APPEND sources ${gen}/ppc_recomp.${i}.cpp)
    endforeach()
    set(${out} ${sources} PARENT_SCOPE)
endfunction()

# A value of a config's [xex] table, empty when missing
function(xex_config_value out config key)
    set(value)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/config/${config})
        file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/config/${config} line REGEX "^${key} *=" LIMIT_COUNT 1 ENCODING UTF-8)
        string(REPLACE "\\;" ";" line "${line}")  # file(STRINGS) escapes semicolons
        if(line MATCHES "= *\"([^\"]*)\"")
            set(value "${CMAKE_MATCH_1}")
        elseif(line MATCHES "= *([0-9]+)")
            set(value "${CMAKE_MATCH_1}")
        endif()
    endif()
    set(${out} "${value}" PARENT_SCOPE)
endfunction()

# The game's folder, from the config's [xex] path
function(xex_assets_dir out config)
    set(dir assets)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/config/${config})
        file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/config/${config} line REGEX "^path *=" LIMIT_COUNT 1)
        if(line MATCHES "\"([^/\"]+)/")
            set(dir ${CMAKE_MATCH_1})
        endif()
    endif()
    set(${out} ${CMAKE_CURRENT_SOURCE_DIR}/${dir} PARENT_SCOPE)
endfunction()

# The xex, or the arcade packages when it is missing
function(xex_source_file out assets xex)
    set(files ${assets}/${xex})
    if(NOT EXISTS ${files})
        file(GLOB packages LIST_DIRECTORIES false CONFIGURE_DEPENDS ${assets}/* ${assets}/*/000D0000/*)
        foreach(package ${packages})
            file(READ ${package} magic LIMIT 4 HEX)
            if(magic MATCHES "^(4c495645|50495253|434f4e20)$")  # LIVE, PIRS, CON
                list(APPEND found ${package})
            endif()
        endforeach()
        if(found)
            set(files ${found})
        endif()
    endif()
    set(${out} ${files} PARENT_SCOPE)
endfunction()

# Title DLLs ([xex] modules) to modules/<name>.dll
function(add_xex_modules target config game_dir)
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/config/${config} text)
    string(REGEX REPLACE "#[^\n]*" "" text "${text}")
    if(NOT text MATCHES "\nmodules *= *\\[([^]]*)\\]")
        return()
    endif()
    string(REGEX MATCHALL "\"[^\"]+\"" paths "${CMAKE_MATCH_1}")
    set(partitions 16)
    if(text MATCHES "\nmodule_partitions *= *([0-9]+)")
        set(partitions ${CMAKE_MATCH_1})
    endif()
    xex_assets_dir(assets ${config})
    foreach(path ${paths})
        string(REPLACE "\"" "" path ${path})
        set(dll ${assets}/${path})
        if(NOT EXISTS ${dll})
            message(WARNING "${dll} is missing, its code is not built")
            continue()
        endif()
        get_filename_component(name ${path} NAME_WE)
        set(gen ${CMAKE_CURRENT_SOURCE_DIR}/generated/${game_dir}/modules/${name})
        xex_gen_sources(sources ${gen} ${partitions})
        add_custom_command(
            OUTPUT ${gen}/codegen.stamp
            BYPRODUCTS ${sources} ${gen}/ppc_recomp_shared.h ${gen}/exports.def ${gen}/imports.def
            COMMAND xex_recomp config/${config} ${dll} ${gen} --module --xdk ${XEX_SDK_DIR}/xdk
            COMMAND ${CMAKE_COMMAND} -E touch ${gen}/codegen.stamp
            DEPENDS xex_recomp ${CMAKE_CURRENT_SOURCE_DIR}/config/${config} ${dll}
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            COMMENT "Recompiling ${path}"
            VERBATIM)
        add_custom_target(recompile_${target}_${name} DEPENDS ${gen}/codegen.stamp)
        add_xex_code(${target}_${name} ${name} ${gen} ${target} ${sources})
        add_dependencies(${target}_${name} recompile_${target}_${name})
        set_target_properties(${target}_${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/modules)
        add_custom_command(TARGET ${target}_${name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E rm -f $<TARGET_FILE_DIR:${target}_${name}>/${name}_built.txt)
    endforeach()
endfunction()

# The game's shaders ([xex] shader_files and the xex) to generated/<game>/shader_cache.cpp, part of the executable
function(add_xex_shaders target config xex)
    set(tool xex_shaders)
    if(TARGET ${tool})
        set(tool xex_shaders_${target})  # the generated headers are the image's
    endif()
    file(GLOB sources CONFIGURE_DEPENDS ${XEX_SDK_DIR}/tools/shaders/*.cpp ${XEX_SDK_DIR}/runtime/xex/*.cpp)
    set(runtime ${XEX_SDK_DIR}/runtime)
    add_executable(${tool} ${sources} ${runtime}/gpu/shaders.cpp ${runtime}/gpu/compiler.cpp ${runtime}/gpu/recipes.cpp
        ${runtime}/gpu/embedded.cpp ${runtime}/xdk/shader_files.cpp ${runtime}/kernel/crypto.cpp)
    add_dependencies(${tool} recompile_${target})
    target_include_directories(${tool} PRIVATE ${runtime} ${GEN})
    target_compile_options(${tool} PRIVATE -fno-strict-aliasing)
    target_compile_definitions(${tool} PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
    target_link_libraries(${tool} PRIVATE tomlplusplus::tomlplusplus d3dcompiler ole32)
    add_custom_command(TARGET ${tool} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XEX_DXC_DIR}/dxcompiler.dll ${XEX_DXC_DIR}/dxil.dll
                $<TARGET_FILE_DIR:${tool}>)

    xex_assets_dir(assets ${config})
    set(files)
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/config/${config} text)
    if(text MATCHES "\nshader_files *= *\\[([^]]*)\\]")
        string(REGEX MATCHALL "\"[^\"]+\"" paths "${CMAKE_MATCH_1}")
        foreach(path ${paths})
            string(REPLACE "\"" "" path ${path})
            if(EXISTS ${assets}/${path})
                list(APPEND files ${assets}/${path})
            endif()
        endforeach()
    endif()
    set(pipelines ${CMAKE_CURRENT_SOURCE_DIR}/config/pipelines.txt)
    if(EXISTS ${pipelines})
        list(APPEND files ${pipelines})
    endif()
    # its folder keeps what is compiled, so later builds only do what changed
    add_custom_command(
        OUTPUT ${GEN}/shader_cache.stamp
        BYPRODUCTS ${GEN}/shader_cache.cpp
        COMMAND ${tool} --config ${CMAKE_CURRENT_SOURCE_DIR}/config/${config} --assets ${assets} --xex ${xex}
                --pipelines ${pipelines} --folder ${CMAKE_BINARY_DIR}/shaders_${target} --out ${GEN}/shader_cache.cpp
        COMMAND ${CMAKE_COMMAND} -E touch ${GEN}/shader_cache.stamp
        DEPENDS ${tool} ${CMAKE_CURRENT_SOURCE_DIR}/config/${config} ${xex} ${files}
        COMMENT "Building the game's shaders, some minutes the first time"
        USES_TERMINAL VERBATIM)
    add_custom_target(shaders_${target} DEPENDS ${GEN}/shader_cache.stamp)
    set_source_files_properties(${GEN}/shader_cache.cpp PROPERTIES GENERATED TRUE COMPILE_OPTIONS "-O0;-g0")
endfunction()

# One executable per image, its game code in <target>.dll
function(add_xex_image target xex config partitions game_dir)
    set(GEN ${CMAKE_CURRENT_SOURCE_DIR}/generated/${game_dir})
    xex_assets_dir(assets ${config})
    file(GLOB update_file CONFIGURE_DEPENDS ${assets}/TU_*)
    list(SORT update_file)
    list(SUBLIST update_file 0 1 update_file)
    set(update_arg)
    if(update_file)
        set(update_arg --update ${update_file})
    endif()
    xex_source_file(xex_file ${assets} ${xex})
    xex_gen_sources(GEN_SOURCES ${GEN} ${partitions})
    file(GLOB configs CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/config/*.toml
         ${CMAKE_CURRENT_SOURCE_DIR}/config/missed.txt ${XEX_SDK_DIR}/xdk/*/*.toml)
    get_filename_component(config_name ${config} NAME_WE)
    add_custom_command(
        OUTPUT ${GEN}/codegen.stamp
        BYPRODUCTS ${GEN_SOURCES} ${GEN}/host_bodies.cpp ${GEN}/ppc_recomp_shared.h ${GEN}/image_symbols.h
                   ${GEN}/hook_exports.h ${GEN}/exports.def ${GEN}/imports.def ${GEN}/code.lib ${GEN}/overrides.txt
                   ${GEN}/stubs.txt ${GEN}/image_sha1.cpp
        COMMAND xex_recomp config/${config} --xdk ${XEX_SDK_DIR}/xdk ${update_arg}
        # the executable's own recompile has no src to find overrides in
        COMMAND ${CMAKE_COMMAND} -E make_directory ${XEX_COMPILER_DIR}/config
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${GEN}/overrides.txt
                ${XEX_COMPILER_DIR}/config/${config_name}.overrides
        # and the base functions a release's build names its own after
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${GEN}/stubs.txt ${XEX_COMPILER_DIR}/config/${config_name}.stubs
        COMMAND ${XEX_LLVM_BIN}/lld-link.exe /lib /machine:x64 /def:${GEN}/imports.def /out:${GEN}/code.lib
        COMMAND ${CMAKE_COMMAND} -E touch ${GEN}/codegen.stamp
        DEPENDS xex_recomp ${configs} ${xex_file} ${update_file} ${XEX_OVERRIDES}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Recompiling ${xex}"
        VERBATIM)
    add_custom_target(recompile_${target} DEPENDS ${GEN}/codegen.stamp)
    file(GLOB GAME_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/${game_dir}/*.cpp)
    # bodies the executable calls and the xex's SHA-1
    set_source_files_properties(${GEN}/host_bodies.cpp ${GEN}/image_sha1.cpp PROPERTIES GENERATED TRUE)
    add_xex_shaders(${target} ${config} ${xex_file})
    add_executable(${target} WIN32 ${XEX_RUNTIME_SOURCES} ${XEX_HOST_SOURCES} ${GAME_SOURCES} ${XEX_IMGUI_SOURCES}
        ${GEN}/image_sha1.cpp ${GEN}/host_bodies.cpp ${GEN}/shader_cache.cpp)
    add_dependencies(${target} recompile_${target} shaders_${target} compiler_files)
    # the import library goes to the compiler folder
    set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON ARCHIVE_OUTPUT_DIRECTORY ${XEX_COMPILER_DIR})
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${XEX_SDK_DIR}/runtime ${GEN})
    target_include_directories(${target} SYSTEM PRIVATE ${imgui_SOURCE_DIR})
    target_compile_options(${target} PRIVATE -fno-strict-aliasing)
    target_compile_definitions(${target} PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS IMGUI_IMPL_VULKAN_NO_PROTOTYPES)
    target_link_libraries(${target} PRIVATE xex_optional tomlplusplus::tomlplusplus Vulkan::Headers
        $<LINK_ONLY:SDL3::SDL3-static> d3d11 d3d12 dxgi dxguid d3dcompiler xaudio2 ole32 windowscodecs dbghelp
        winmm dwmapi ws2_32 mfplat mfreadwrite mfuuid shlwapi)
    target_link_libraries(${target} PRIVATE ${GEN}/code.lib delayimp)
    target_link_options(${target} PRIVATE -fuse-ld=lld -g -Wl,/delayload:${target}.dll)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XEX_FFMPEG_DLLS} $<TARGET_FILE_DIR:${target}>
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ffmpeg_SOURCE_DIR}/LICENSE.txt
                $<TARGET_FILE_DIR:${target}>/FFmpeg-LICENSE.txt)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XEX_DXC_DIR}/dxcompiler.dll ${XEX_DXC_DIR}/dxil.dll
                $<TARGET_FILE_DIR:${target}>)

    add_xex_code(${target}_code ${target} ${GEN} ${target} ${GEN_SOURCES})
    add_dependencies(${target}_code recompile_${target})
    # an earlier build's stamp would outrank this DLL
    add_custom_command(TARGET ${target}_code POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E rm -f $<TARGET_FILE_DIR:${target}_code>/${target}_built.txt)
    add_xex_modules(${target} ${config} ${game_dir})
endfunction()
