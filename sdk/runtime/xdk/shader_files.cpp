#include "xdk/shader_files.h"

#include "xdk/layout.h"

namespace d3d {

void ForEachShaderContainer(const std::vector<uint8_t>& file,
                            const std::function<void(gpu::ShaderStage, const std::vector<uint32_t>&, int8_t)>& f) {
    constexpr uint32_t kMaxBytes = 0x100000;
    auto be = [&](size_t at) -> uint32_t {
        if (at + 4 > file.size()) return 0;
        return uint32_t(file[at]) << 24 | uint32_t(file[at + 1]) << 16 | uint32_t(file[at + 2]) << 8 | file[at + 3];
    };
    for (size_t c = 0; c + 0x20 <= file.size(); c++) {
        uint32_t magic = be(c);
        if (magic >> 8 != XDK_Shader_Magic || (magic & 0xFF) > 1) continue;
        bool vertex = (magic & 0xFF) == 1;
        uint32_t virtual_size = be(c + 4);
        uint32_t info_at = be(c + XDK_Shader_Info);
        if (virtual_size > kMaxBytes || info_at >= virtual_size) continue;
        size_t info = c + info_at;
        size_t code_at = c + virtual_size;
        uint32_t code_bytes = 0;
        if (XDK_ShaderInfo_Code != xdk::kUnknown) {
            code_at += be(info + XDK_ShaderInfo_Code);
            code_bytes = be(info + XDK_ShaderInfo_CodeSize);
        } else {
            code_bytes = be(c + XDK_Shader_CodeSize);
        }
        if (!code_bytes || code_bytes > kMaxBytes || code_bytes % 4 || code_at + code_bytes > file.size()) continue;
        std::vector<uint32_t> code(code_bytes / 4);
        for (size_t i = 0; i < code.size(); i++) code[i] = be(code_at + i * 4);
        int8_t vpos = -1;
        if (!vertex && be(info + XDK_ShaderInfo_ProgramControl) >> 18 & 1) {
            vpos = int8_t(be(info + XDK_ShaderInfo_ContextMisc) >> 8 & 0xFF);
        }
        f(vertex ? gpu::ShaderStage::Vertex : gpu::ShaderStage::Pixel, code, vpos);
    }
}

}  // namespace d3d
