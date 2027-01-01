#include "app/app.h"
#include "game/menu.h"
#include "game/options.h"
#include "game/shadow_volumes.h"

const app::GameInfo app::kGame = {
    .title = L"The Darkness",
    .short_title = L"Darkness",
    .name = L"Darkness",
    .log = "Darkness",
    .settings = "settings.toml",
    .splash = L"splash",
    .missing = L"Put the game in the assets folder: its disc image (.iso), or default.xex with its folders beside it.",
    .images = {{"default.xex", "Darkness"}},
    .options = {
        {"motion_blur", &options::motion_blur, nullptr},
        {"skip_intro", &options::skip_intro, nullptr},
        {"fov", nullptr, &options::fov},
        {"fps_counter", &options::fps_counter, nullptr},
        {"mouse_sensitivity", nullptr, &options::mouse_sensitivity},
        {"aspect_ratio", nullptr, &options::aspect_ratio},
        {"button_icons", nullptr, &options::button_icons},
        {"subtitle_size", nullptr, &options::subtitle_size},
        {"subtitle_center", &options::subtitle_center, nullptr},
        {"fast_walking", &options::fast_walking, nullptr},
    },
    .load = key_binds::Load,
    .save = nullptr,
    .init = nullptr,
    .loaded = nullptr,
    .window = pc_controls::Start,
    .message = menu::Message,
    .ui = menu::Ui,
    .pad = menu::Pad,
    .rumble = nullptr,
    .compiler_colours = {},
    .shader_files = {"System\\Xenon\\ProgramCache.xpc"},
    .language_files = {
        {app::kEnglish, "English", "Content_Eng"},
        {app::kFrench, "French", "Content_Fre"},
        {app::kGerman, "German", "Content_Ger"},
        {app::kItalian, "Italian", "Content_Ita"},
        {app::kSpanish, "Spanish", "Content_Spa"},
    },
    .frame_aspect = aspect::DisplayAspect,
    .title_depth = true,
    .no_gamma_textures = true,
    .volume = shadow_volumes::Space,
};
