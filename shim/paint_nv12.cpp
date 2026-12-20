// Direct GLES 3.00 NV12 (GL_R8 + GL_RG8) OpenGL cover renderer, GL_EXT_memory_object_fd
// OPAQUE_FD interop, and GLsync token retirement for Hyprland's RT_GL backend.
//
// CPU NV12 frames use adaptive 1-slot immutable R8 + RG8 textures backed by a non-blocking
// GLsync fence issued after each draw: when the previous draw has completed (99.9% of
// 24-60 fps single-stream frames), slot 0 is updated in place at 1.5 Bpp without stalling
// or triggering NVIDIA ghosting; if a draw is still in flight, slot 1 is lazily allocated
// for ping-pong and reclaimed after 5s unused.
//
// GPU 2-plane NV12 frames import either DRM DMA-BUFs (DRM_FORMAT_R8 + DRM_FORMAT_GR88 via
// EGLImage) or Vulkan VK_IMAGE_TILING_OPTIMAL OPAQUE_FDs (via GL_EXT_memory_object_fd) into
// a 6-slot LRU per cover keyed by buffer_id, with strict GL error checks and immediate
// eviction when the decoder trims buffers.

#include "paint_nv12.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <drm_fourcc.h>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Compositor.hpp"
#include "helpers/cm/ColorManagement.hpp"
#include "render/OpenGL.hpp"
#include "render/Renderer.hpp"
#include "render/Shader.hpp"
#include "render/pass/PassElement.hpp"

#include <hyprutils/utils/ScopeGuard.hpp>

#pragma GCC visibility push(hidden)
namespace nsc::nv12 {

    namespace {

        constexpr uint32_t MAX_TEX_DIM             = 16384;
        constexpr size_t   MAX_BUFFER_TEXTURES     = 6;
        constexpr size_t   MAX_PENDING_SYNCS       = 64;
        constexpr int      MAX_GL_ERR_DRAIN        = 16;
        constexpr auto     CPU_SLOT1_RECLAIM_AFTER = std::chrono::seconds(5);

        constexpr const char* NV12_VERT_SRC = R"glsl(#version 300 es
precision highp float;

uniform mat3 proj;

in vec2 pos;
in vec2 texcoord;

out vec2 v_texcoord;

void main() {
    gl_Position = vec4(proj * vec3(pos, 1.0), 1.0);
    v_texcoord  = texcoord;
}
)glsl";

        // Matches Hyprland's rounding.glsl.inc (SMOOTHING_CONSTANT = M_PI / 5.34665792551)
        // and surface.frag.inc premultiplied alpha output.
        constexpr const char* NV12_FRAG_SRC = R"glsl(#version 300 es
precision highp float;

in vec2 v_texcoord;

uniform sampler2D tex;
uniform sampler2D u_texUV;
uniform mat3      u_yuvMat;
uniform vec3      u_yuvOff;
uniform vec2      u_uvScale;
uniform vec2      u_uvMax;
uniform vec2      u_filterOff;

uniform float alpha;
uniform float radius;
uniform float roundingPower;
uniform vec2  topLeft;
uniform vec2  fullSize;

layout(location = 0) out vec4 fragColor;

#define M_PI               3.1415926535897932384626433832795
#define SMOOTHING_CONSTANT (M_PI / 5.34665792551)

float distanceWithRounding(vec2 coords, float power) {
    vec2 c = max(coords, vec2(0.0));
    return pow(pow(c.x, power) + pow(c.y, power), 1.0 / power);
}

vec4 applyRounding(vec4 color, float r, float power, vec2 tl, vec2 size) {
    vec2 pixCoord = gl_FragCoord.xy;
    pixCoord -= tl + size * 0.5;
    pixCoord *= vec2(lessThan(pixCoord, vec2(0.0))) * -2.0 + 1.0;
    pixCoord -= size * 0.5 - r;
    pixCoord += vec2(1.0, 1.0) / size;

    if (pixCoord.x + pixCoord.y > r) {
        float dist = distanceWithRounding(pixCoord, power);
        if (dist > r + SMOOTHING_CONSTANT)
            discard;
        float normalized = 1.0 - smoothstep(0.0, 1.0, (dist - r + SMOOTHING_CONSTANT) / (SMOOTHING_CONSTANT * 2.0));
        color *= normalized;
    }

    return color;
}

void main() {
    float y;
    if (u_filterOff.x > 0.0 || u_filterOff.y > 0.0) {
        vec2 o = u_filterOff;
        y      = 0.25 * (texture(tex, v_texcoord + vec2(-o.x, -o.y)).r +
                         texture(tex, v_texcoord + vec2(o.x, -o.y)).r +
                         texture(tex, v_texcoord + vec2(-o.x, o.y)).r +
                         texture(tex, v_texcoord + vec2(o.x, o.y)).r);
    } else {
        y = texture(tex, v_texcoord).r;
    }
    vec2  uvCoord = clamp(v_texcoord * u_uvScale, vec2(0.0), u_uvMax);
    vec2  uv      = texture(u_texUV, uvCoord).rg;
    vec3  rgb     = clamp(u_yuvMat * (vec3(y, uv) + u_yuvOff), 0.0, 1.0);
    vec4  color   = vec4(rgb, 1.0);
    if (radius > 0.0)
        color = applyRounding(color, radius, roundingPower, topLeft, fullSize);
    fragColor = color * alpha;
}
)glsl";

        struct SCpuSlot {
            GLuint texY  = 0;
            GLuint texUV = 0;
        };

        struct SCpuCover {
            SCpuSlot                              slots[2]      = {};
            GLsync                                lastDrawSync  = nullptr;
            std::chrono::steady_clock::time_point slot1LastUsed = {};
            uint32_t                              w             = 0;
            uint32_t                              h             = 0;
            uint32_t                              uvW           = 0;
            uint32_t                              uvH           = 0;
            uint64_t                              generation    = 0;
            uint8_t                               colorMatrix   = NSC_COLOR_MATRIX_BT709;
            uint8_t                               colorRange    = NSC_COLOR_RANGE_LIMITED;
            uint8_t                               activeSlot    = 0;
            uint8_t                               lastDrawSlot  = 0;
            bool                                  hasFrame      = false;
        };

        struct SDmaSlot {
            uint64_t    bufferId    = 0;
            EGLImageKHR imgY        = EGL_NO_IMAGE_KHR;
            EGLImageKHR imgUV       = EGL_NO_IMAGE_KHR;
            GLuint      memY        = 0;
            GLuint      memUV       = 0;
            GLuint      texY        = 0;
            GLuint      texUV       = 0;
            uint32_t    w           = 0;
            uint32_t    h           = 0;
            uint32_t    uvW         = 0;
            uint32_t    uvH         = 0;
            uint64_t    modifier    = DRM_FORMAT_MOD_INVALID;
            bool        isOpaqueFd  = false;
            uint8_t     colorMatrix = NSC_COLOR_MATRIX_BT709;
            uint8_t     colorRange  = NSC_COLOR_RANGE_LIMITED;
        };

        struct SDmaCover {
            uint32_t              w          = 0;
            uint32_t              h          = 0;
            uint64_t              modifier   = DRM_FORMAT_MOD_INVALID;
            bool                  isOpaqueFd = false;
            // Ordered from least-recently-used (front) to most-recently-used (back).
            std::vector<SDmaSlot> slots;
            SDmaSlot              unkeyed;
            bool                  hasUnkeyed = false;
        };

        struct SPendingSync {
            uint64_t coverId = 0;
            uint64_t token   = 0;
            GLsync   sync    = nullptr;
        };

        struct SMemObjProcs {
            bool                                resolved               = false;
            bool                                supported              = false;
            PFNGLGETUNSIGNEDBYTEVEXTPROC        getUnsignedBytevEXT    = nullptr;
            PFNGLGETUNSIGNEDBYTEI_VEXTPROC      getUnsignedBytei_vEXT  = nullptr;
            PFNGLCREATEMEMORYOBJECTSEXTPROC     createMemoryObjectsEXT = nullptr;
            PFNGLDELETEMEMORYOBJECTSEXTPROC     deleteMemoryObjectsEXT = nullptr;
            PFNGLMEMORYOBJECTPARAMETERIVEXTPROC memoryObjectParamivEXT = nullptr;
            PFNGLIMPORTMEMORYFDEXTPROC          importMemoryFdEXT      = nullptr;
            PFNGLTEXSTORAGEMEM2DEXTPROC         texStorageMem2DEXT     = nullptr;
        };

        struct SShaderUniformCache {
            bool     texUvSet    = false;
            bool     yuvSet      = false;
            bool     scaleSet    = false;
            bool     filterSet   = false;
            uint8_t  colorMatrix = 0;
            uint8_t  colorRange  = 0;
            uint32_t yuvHeight   = 0;
            uint32_t w           = 0;
            uint32_t h           = 0;
            uint32_t uvW         = 0;
            uint32_t uvH         = 0;
            float    filterOffX  = 0.0f;
            float    filterOffY  = 0.0f;
        };

        std::unordered_map<uint64_t, SCpuCover> g_cpuCovers;
        std::unordered_map<uint64_t, SDmaCover> g_dmaCovers;
        std::vector<SPendingSync>               g_pendingSyncs;
        void (*g_lastReleaseFn)(uint64_t, uint64_t) = nullptr;

        // Heap-allocated SP<CShader> handle so we only invoke CShader::destroy() / ~CShader()
        // while the GL context is alive: Hyprland's CShader::destroy() calls bindArrayBuffer(0)
        // and glDeleteProgram() unconditionally without checking m_isShuttingDown.
        SP<CShader>*          g_shaderHolder       = nullptr;
        bool                  g_shaderFailed       = false;
        GLint                 g_locTexUV           = -1;
        GLint                 g_locYuvMat          = -1;
        GLint                 g_locYuvOff          = -1;
        GLint                 g_locUvScale         = -1;
        GLint                 g_locUvMax           = -1;
        GLint                 g_locFilterOff       = -1;
        SShaderUniformCache   g_uniformCache       = {};

        PFNGLTEXSTORAGE2DPROC g_glTexStorage2D     = nullptr;
        bool                  g_texStorageResolved = false;
        SMemObjProcs          g_memObj             = {};

        bool glRendererActive() {
            if (!g_pCompositor || g_pCompositor->m_isShuttingDown)
                return false;
            if (!g_pHyprRenderer || g_pHyprRenderer->type() != Render::IHyprRenderer::RT_GL)
                return false;
            const auto* gl = Render::GL::g_pHyprOpenGL.get();
            if (!gl || gl->m_eglDisplay == EGL_NO_DISPLAY || gl->m_eglContext == EGL_NO_CONTEXT)
                return false;
            return gl->m_eglContextVersion >= Render::GL::CHyprOpenGLImpl::EGL_CONTEXT_GLES_3_0;
        }

        bool ensureGLCurrent() {
            if (!glRendererActive())
                return false;
            auto* gl = Render::GL::g_pHyprOpenGL.get();
            if (eglGetCurrentContext() != gl->m_eglContext)
                gl->makeEGLCurrent();
            return eglGetCurrentContext() == gl->m_eglContext;
        }

        void drainGlErrors() {
            for (int i = 0; i < MAX_GL_ERR_DRAIN && glGetError() != GL_NO_ERROR; ++i) {}
        }

        bool hadGlError() {
            bool had = false;
            for (int i = 0; i < MAX_GL_ERR_DRAIN; ++i) {
                if (glGetError() == GL_NO_ERROR)
                    break;
                had = true;
            }
            return had;
        }

        bool hasGlExtension(std::string_view name) {
            GLint numExts = 0;
            glGetIntegerv(GL_NUM_EXTENSIONS, &numExts);
            if (numExts > 0) {
                for (GLint i = 0; i < numExts; ++i) {
                    const auto* ext = reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, GLuint(i)));
                    if (ext && name == ext)
                        return true;
                }
                return false;
            }
            const auto* all = reinterpret_cast<const char*>(glGetString(GL_EXTENSIONS));
            if (!all)
                return false;
            std::string_view s{all};
            while (!s.empty()) {
                const size_t sp  = s.find(' ');
                const auto   tok = sp == std::string_view::npos ? s : s.substr(0, sp);
                if (tok == name)
                    return true;
                if (sp == std::string_view::npos)
                    break;
                s.remove_prefix(sp + 1);
            }
            return false;
        }

        void resolveTexStorageOnce() {
            if (g_texStorageResolved)
                return;
            g_texStorageResolved = true;
            g_glTexStorage2D     = reinterpret_cast<PFNGLTEXSTORAGE2DPROC>(eglGetProcAddress("glTexStorage2D"));
        }

        bool ensureMemObjProcs() {
            if (g_memObj.resolved)
                return g_memObj.supported;
            if (!ensureGLCurrent())
                return false;
            g_memObj.resolved  = true;
            g_memObj.supported = false;

            if (!hasGlExtension("GL_EXT_memory_object") || !hasGlExtension("GL_EXT_memory_object_fd"))
                return false;

            g_memObj.getUnsignedBytevEXT    = reinterpret_cast<PFNGLGETUNSIGNEDBYTEVEXTPROC>(eglGetProcAddress("glGetUnsignedBytevEXT"));
            g_memObj.getUnsignedBytei_vEXT  = reinterpret_cast<PFNGLGETUNSIGNEDBYTEI_VEXTPROC>(eglGetProcAddress("glGetUnsignedBytei_vEXT"));
            g_memObj.createMemoryObjectsEXT = reinterpret_cast<PFNGLCREATEMEMORYOBJECTSEXTPROC>(eglGetProcAddress("glCreateMemoryObjectsEXT"));
            g_memObj.deleteMemoryObjectsEXT = reinterpret_cast<PFNGLDELETEMEMORYOBJECTSEXTPROC>(eglGetProcAddress("glDeleteMemoryObjectsEXT"));
            g_memObj.memoryObjectParamivEXT = reinterpret_cast<PFNGLMEMORYOBJECTPARAMETERIVEXTPROC>(eglGetProcAddress("glMemoryObjectParameterivEXT"));
            g_memObj.importMemoryFdEXT      = reinterpret_cast<PFNGLIMPORTMEMORYFDEXTPROC>(eglGetProcAddress("glImportMemoryFdEXT"));
            g_memObj.texStorageMem2DEXT     = reinterpret_cast<PFNGLTEXSTORAGEMEM2DEXTPROC>(eglGetProcAddress("glTexStorageMem2DEXT"));

            g_memObj.supported = g_memObj.getUnsignedBytevEXT && g_memObj.getUnsignedBytei_vEXT && g_memObj.createMemoryObjectsEXT && g_memObj.deleteMemoryObjectsEXT &&
                g_memObj.memoryObjectParamivEXT && g_memObj.importMemoryFdEXT && g_memObj.texStorageMem2DEXT;
            return g_memObj.supported;
        }

        void destroyCpuSlot(SCpuSlot& s, bool canTouchGL) {
            if (canTouchGL) {
                if (s.texY != 0)
                    glDeleteTextures(1, &s.texY);
                if (s.texUV != 0)
                    glDeleteTextures(1, &s.texUV);
            }
            s.texY  = 0;
            s.texUV = 0;
        }

        void destroyCpuCover(SCpuCover& c, bool canTouchGL) {
            if (canTouchGL && c.lastDrawSync != nullptr)
                glDeleteSync(c.lastDrawSync);
            c.lastDrawSync  = nullptr;
            c.slot1LastUsed = {};
            destroyCpuSlot(c.slots[0], canTouchGL);
            destroyCpuSlot(c.slots[1], canTouchGL);
            c.w            = 0;
            c.h            = 0;
            c.uvW          = 0;
            c.uvH          = 0;
            c.generation   = 0;
            c.activeSlot   = 0;
            c.lastDrawSlot = 0;
            c.hasFrame     = false;
        }

        void destroyDmaSlot(Render::GL::CHyprOpenGLImpl* gl, SDmaSlot& s, bool canTouchGL) {
            if (canTouchGL) {
                // Always delete textures BEFORE deleting backing memory objects / EGLImages.
                if (s.texY != 0)
                    glDeleteTextures(1, &s.texY);
                if (s.texUV != 0)
                    glDeleteTextures(1, &s.texUV);
                if (g_memObj.deleteMemoryObjectsEXT) {
                    if (s.memY != 0)
                        g_memObj.deleteMemoryObjectsEXT(1, &s.memY);
                    if (s.memUV != 0)
                        g_memObj.deleteMemoryObjectsEXT(1, &s.memUV);
                }
                if (gl && gl->m_proc.eglDestroyImageKHR && gl->m_eglDisplay != EGL_NO_DISPLAY) {
                    if (s.imgY != EGL_NO_IMAGE_KHR)
                        gl->m_proc.eglDestroyImageKHR(gl->m_eglDisplay, s.imgY);
                    if (s.imgUV != EGL_NO_IMAGE_KHR)
                        gl->m_proc.eglDestroyImageKHR(gl->m_eglDisplay, s.imgUV);
                }
            }
            s = SDmaSlot{};
        }

        void destroyDmaCover(Render::GL::CHyprOpenGLImpl* gl, SDmaCover& c, bool canTouchGL) {
            for (auto& s : c.slots)
                destroyDmaSlot(gl, s, canTouchGL);
            c.slots.clear();
            if (c.hasUnkeyed) {
                destroyDmaSlot(gl, c.unkeyed, canTouchGL);
                c.hasUnkeyed = false;
            }
            c.w          = 0;
            c.h          = 0;
            c.modifier   = DRM_FORMAT_MOD_INVALID;
            c.isOpaqueFd = false;
        }

        bool allocImmutablePlane(GLuint& outTex, GLenum internalFormat, GLenum uploadFormat, uint32_t w, uint32_t h) {
            outTex     = 0;
            GLuint tex = 0;
            glGenTextures(1, &tex);
            if (tex == 0)
                return false;

            glBindTexture(GL_TEXTURE_2D, tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);

            drainGlErrors();
            if (g_glTexStorage2D)
                g_glTexStorage2D(GL_TEXTURE_2D, 1, internalFormat, GLsizei(w), GLsizei(h));
            else
                glTexImage2D(GL_TEXTURE_2D, 0, GLint(internalFormat), GLsizei(w), GLsizei(h), 0, uploadFormat, GL_UNSIGNED_BYTE, nullptr);

            if (hadGlError()) {
                glBindTexture(GL_TEXTURE_2D, 0);
                glDeleteTextures(1, &tex);
                return false;
            }

            outTex = tex;
            return true;
        }

        bool importSinglePlane(Render::GL::CHyprOpenGLImpl* gl, uint32_t w, uint32_t h, uint32_t drmFourcc, const nsc_plane& plane, uint64_t modifier, EGLImageKHR& outImg,
                               GLuint& outTex) {
            outImg = EGL_NO_IMAGE_KHR;
            outTex = 0;

            std::array<EGLint, 21> attribs{};
            size_t                 i = 0;
            attribs[i++]             = EGL_WIDTH;
            attribs[i++]             = EGLint(w);
            attribs[i++]             = EGL_HEIGHT;
            attribs[i++]             = EGLint(h);
            attribs[i++]             = EGL_LINUX_DRM_FOURCC_EXT;
            attribs[i++]             = EGLint(drmFourcc);
            attribs[i++]             = EGL_DMA_BUF_PLANE0_FD_EXT;
            attribs[i++]             = EGLint(plane.fd);
            attribs[i++]             = EGL_DMA_BUF_PLANE0_OFFSET_EXT;
            attribs[i++]             = EGLint(plane.offset);
            attribs[i++]             = EGL_DMA_BUF_PLANE0_PITCH_EXT;
            attribs[i++]             = EGLint(plane.stride);
            if (modifier != DRM_FORMAT_MOD_INVALID && gl->m_exts.EXT_image_dma_buf_import_modifiers) {
                attribs[i++] = EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT;
                attribs[i++] = EGLint(modifier & 0xFFFFFFFFull);
                attribs[i++] = EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT;
                attribs[i++] = EGLint(modifier >> 32);
            }
            attribs[i++] = EGL_IMAGE_PRESERVED_KHR;
            attribs[i++] = EGL_TRUE;
            attribs[i++] = EGL_NONE;

            EGLImageKHR img = gl->m_proc.eglCreateImageKHR(gl->m_eglDisplay, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr, attribs.data());
            if (img == EGL_NO_IMAGE_KHR)
                return false;

            GLuint tex = 0;
            glGenTextures(1, &tex);
            if (tex == 0) {
                gl->m_proc.eglDestroyImageKHR(gl->m_eglDisplay, img);
                return false;
            }

            gl->setActiveTexture(GL_TEXTURE0);
            drainGlErrors();
            glBindTexture(GL_TEXTURE_2D, tex);
            gl->m_proc.glEGLImageTargetTexture2DOES(GL_TEXTURE_2D, img);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glBindTexture(GL_TEXTURE_2D, 0);

            if (hadGlError()) {
                glDeleteTextures(1, &tex);
                gl->m_proc.eglDestroyImageKHR(gl->m_eglDisplay, img);
                return false;
            }

            outImg = img;
            outTex = tex;
            return true;
        }

        bool importOpaqueMemObject(int srcFd, uint64_t allocSize, bool dedicated, GLuint& outMem) {
            outMem = 0;
            // glImportMemoryFdEXT closes fd on success and leaves it open on error
            // (GL_EXT_memory_object_fd Issue 1). Duplicate so Rust keeps sole ownership of srcFd.
            const int dupFd = fcntl(srcFd, F_DUPFD_CLOEXEC, 0);
            if (dupFd < 0)
                return false;

            GLuint mem = 0;
            drainGlErrors();
            g_memObj.createMemoryObjectsEXT(1, &mem);
            if (mem == 0 || hadGlError()) {
                if (mem != 0)
                    g_memObj.deleteMemoryObjectsEXT(1, &mem);
                close(dupFd);
                return false;
            }

            const GLint dedicatedFlag = dedicated ? GL_TRUE : GL_FALSE;
            g_memObj.memoryObjectParamivEXT(mem, GL_DEDICATED_MEMORY_OBJECT_EXT, &dedicatedFlag);
            if (hadGlError()) {
                g_memObj.deleteMemoryObjectsEXT(1, &mem);
                close(dupFd);
                return false;
            }

            g_memObj.importMemoryFdEXT(mem, GLuint64(allocSize), GL_HANDLE_TYPE_OPAQUE_FD_EXT, dupFd);
            if (hadGlError()) {
                g_memObj.deleteMemoryObjectsEXT(1, &mem);
                close(dupFd);
                return false;
            }

            outMem = mem;
            return true;
        }

        bool bindOpaqueMemTexture(Render::GL::CHyprOpenGLImpl* gl, GLuint mem, uint64_t offset, uint32_t w, uint32_t h, GLenum internalFormat, GLuint& outTex) {
            outTex     = 0;
            GLuint tex = 0;
            glGenTextures(1, &tex);
            if (tex == 0)
                return false;

            gl->setActiveTexture(GL_TEXTURE0);
            drainGlErrors();
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_TILING_EXT, GL_OPTIMAL_TILING_EXT);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
            g_memObj.texStorageMem2DEXT(GL_TEXTURE_2D, 1, internalFormat, GLsizei(w), GLsizei(h), mem, GLuint64(offset));
            glBindTexture(GL_TEXTURE_2D, 0);

            if (hadGlError()) {
                glDeleteTextures(1, &tex);
                return false;
            }

            outTex = tex;
            return true;
        }

        // Returns true if the target framebuffer / monitor requires color management
        // (HDR PQ/HLG, linear/scRGB, wide-gamut primaries, or an ICC 3D LUT).
        // Returning true makes drawCover() decline so paint.cpp falls back to Hyprland's
        // RGBA8 CTexPassElement with full CM/tonemapping.
        bool targetNeedsCM(const Render::CRenderContext& ctx) {
            NColorManagement::PImageDescription dst;
            if (ctx.m_data.currentFB)
                dst = ctx.m_data.currentFB->imageDescription();
            if (dst.expired()) {
                if (const auto mon = ctx.m_data.pMonitor.lock())
                    dst = mon->m_imageDescription;
            }
            if (dst.expired())
                return false;

            const auto& d = dst->value();
            if (d.icc.present || d.isWindows)
                return true;
            if (d.transferFunction != NColorManagement::CM_TRANSFER_FUNCTION_SRGB && d.transferFunction != NColorManagement::CM_TRANSFER_FUNCTION_GAMMA22)
                return true;
            if (std::abs(d.transferFunctionPower - 1.0f) > 1e-4f)
                return true;
            if (!(d.getPrimaries() == NColorManagement::NColorPrimaries::BT709))
                return true;
            if (d.luminances.reference > 100)
                return true;
            return false;
        }

        // Compute column-major 3x3 YUV->RGB matrix and offset vector for normalized [0, 1] GL samples.
        void computeYuvMatrix(uint8_t matrix, uint8_t range, uint32_t height, std::array<GLfloat, 9>& outMatColMajor, std::array<GLfloat, 3>& outOff) {
            double kr = 0.2126;
            double kb = 0.0722;
            switch (matrix) {
                case NSC_COLOR_MATRIX_BT601:
                    kr = 0.299;
                    kb = 0.114;
                    break;
                case NSC_COLOR_MATRIX_BT709:
                    kr = 0.2126;
                    kb = 0.0722;
                    break;
                case NSC_COLOR_MATRIX_BT2020:
                    kr = 0.2627;
                    kb = 0.0593;
                    break;
                default:
                    if (height < 720) {
                        kr = 0.299;
                        kb = 0.114;
                    }
                    break;
            }
            const double kg = 1.0 - kr - kb;

            const bool   full = (range == NSC_COLOR_RANGE_FULL);
            const double ys   = full ? 1.0 : (255.0 / 219.0);
            const double cs   = full ? 1.0 : (255.0 / 224.0);

            const double rv = 2.0 * (1.0 - kr) * cs;
            const double gu = 2.0 * (1.0 - kb) * (kb / kg) * cs;
            const double gv = 2.0 * (1.0 - kr) * (kr / kg) * cs;
            const double bu = 2.0 * (1.0 - kb) * cs;

            // Column-major order for glUniformMatrix3fv(..., GL_FALSE, ...):
            //   col0 * y' + col1 * u' + col2 * v'
            outMatColMajor = {
                GLfloat(ys), GLfloat(ys),  GLfloat(ys),  // col 0 (Y)
                0.0f,        GLfloat(-gu), GLfloat(bu),  // col 1 (U)
                GLfloat(rv), GLfloat(-gv), 0.0f,         // col 2 (V)
            };
            outOff = {
                full ? 0.0f : (-16.0f / 255.0f),
                -128.0f / 255.0f,
                -128.0f / 255.0f,
            };
        }

        WP<CShader> ensureShader() {
            if (g_shaderHolder && *g_shaderHolder && (*g_shaderHolder)->program() != 0)
                return *g_shaderHolder;
            if (g_shaderFailed || !ensureGLCurrent())
                return {};

            auto* gl = Render::GL::g_pHyprOpenGL.get();
            auto  sh = makeShared<CShader>();
            // dynamic=true guarantees compilation/link failures return false instead of calling assertImpl.
            if (!sh->createProgram(NV12_VERT_SRC, NV12_FRAG_SRC, /*dynamic=*/true, /*silent=*/false)) {
                glBindVertexArray(0);
                gl->bindArrayBuffer(0);
                g_shaderFailed = true;
                NSC_TRACE("nv12: shader compilation failed, falling back to RGBA8\n");
                return {};
            }
            glBindVertexArray(0);
            gl->bindArrayBuffer(0);

            const GLuint prog = sh->program();
            const GLint  vao  = sh->getUniformLocation(SHADER_SHADER_VAO);
            g_locTexUV        = glGetUniformLocation(prog, "u_texUV");
            g_locYuvMat       = glGetUniformLocation(prog, "u_yuvMat");
            g_locYuvOff       = glGetUniformLocation(prog, "u_yuvOff");
            g_locUvScale      = glGetUniformLocation(prog, "u_uvScale");
            g_locUvMax        = glGetUniformLocation(prog, "u_uvMax");
            g_locFilterOff    = glGetUniformLocation(prog, "u_filterOff");
            g_uniformCache    = {};

            if (prog == 0 || vao <= 0 || g_locTexUV < 0 || g_locYuvMat < 0 || g_locYuvOff < 0 || g_locUvScale < 0 || g_locUvMax < 0 || g_locFilterOff < 0 ||
                sh->getUniformLocation(SHADER_PROJ) < 0 || sh->getUniformLocation(SHADER_TEX) < 0 || sh->getUniformLocation(SHADER_ALPHA) < 0) {
                sh->destroy();
                g_locTexUV = g_locYuvMat = g_locYuvOff = g_locUvScale = g_locUvMax = g_locFilterOff = -1;
                g_shaderFailed                                                                      = true;
                NSC_TRACE("nv12: shader uniform lookup failed, falling back to RGBA8\n");
                return {};
            }

            g_shaderHolder = new SP<CShader>(std::move(sh));
            return *g_shaderHolder;
        }

        class CNv12PassElement : public IPassElement {
          public:
            struct SData {
                GLuint         texY          = 0;
                GLuint         texUV         = 0;
                uint32_t       w             = 0;
                uint32_t       h             = 0;
                uint32_t       uvW           = 0;
                uint32_t       uvH           = 0;
                uint8_t        colorMatrix   = NSC_COLOR_MATRIX_BT709;
                uint8_t        colorRange    = NSC_COLOR_RANGE_LIMITED;
                CBox           box;
                // Non-owning pointer valid for the synchronous g_pHyprRenderer->draw() call.
                const CRegion* clip          = nullptr;
                float          rounding      = 0.0f;
                float          roundingPower = 2.0f;
                float          alpha         = 1.0f;
            };

            explicit CNv12PassElement(SData data) : m_data(std::move(data)) {}

            std::vector<UP<IPassElement>> draw(Render::CRenderContext& ctx) override {
                m_ok = false;
                if (!ensureGLCurrent())
                    return {};

                const auto shader = ensureShader();
                if (shader.expired())
                    return {};

                CBox newBox = m_data.box;
                ctx.m_data.renderModif.applyToBox(newBox);
                if (!std::isfinite(newBox.x) || !std::isfinite(newBox.y) || !std::isfinite(newBox.w) || !std::isfinite(newBox.h) || newBox.w < 1.0 || newBox.h < 1.0) {
                    m_ok = true;
                    return {};
                }

                // Zero-copy clip fast path when caller passed a non-empty clip and no extra transform/clipBox applies.
                const bool     hasRenderModif = ctx.m_data.renderModif.enabled && !ctx.m_data.renderModif.modifs.empty();
                CRegion        tmpDamage;
                const CRegion* drawRegion = nullptr;
                if (m_data.clip && !m_data.clip->empty() && !hasRenderModif && ctx.m_data.clipBox.empty()) {
                    drawRegion = m_data.clip;
                } else {
                    if (!m_data.clip || m_data.clip->empty()) {
                        const double x1 = std::floor(newBox.x);
                        const double y1 = std::floor(newBox.y);
                        const double x2 = std::ceil(newBox.x + newBox.w);
                        const double y2 = std::ceil(newBox.y + newBox.h);
                        tmpDamage       = CRegion{CBox{x1, y1, std::max(0.0, x2 - x1), std::max(0.0, y2 - y1)}};
                    } else {
                        tmpDamage = *m_data.clip;
                        ctx.m_data.renderModif.applyToRegion(tmpDamage);
                    }
                    if (!ctx.m_data.clipBox.empty())
                        tmpDamage.intersect(ctx.m_data.clipBox);
                    if (tmpDamage.empty()) {
                        m_ok = true;
                        return {};
                    }
                    drawRegion = &tmpDamage;
                }

                auto* const  gl             = Render::GL::g_pHyprOpenGL.get();
                const Mat3x3 glMatrix       = g_pHyprRenderer->projectBoxToTarget(ctx, newBox, HYPRUTILS_TRANSFORM_NORMAL);
                const float  maxRound       = float(std::min(newBox.w, newBox.h)) * 0.5f;
                const float  effectiveRound = m_data.rounding > 0.0f ? std::min(m_data.rounding, maxRound) : 0.0f;

                const bool prevBlend = gl->blendEnabled();
                const bool needBlend = effectiveRound > 0.0f || m_data.alpha < 1.0f;

                const Hyprutils::Utils::CScopeGuard restoreGL{[&] {
                    glBindVertexArray(0);
                    gl->bindArrayBuffer(0);
                    gl->setActiveTexture(GL_TEXTURE1);
                    glBindTexture(GL_TEXTURE_2D, 0);
                    gl->setActiveTexture(GL_TEXTURE0);
                    glBindTexture(GL_TEXTURE_2D, 0);
                    gl->disableScissor();
                    gl->blend(prevBlend);
                }};

                gl->blend(needBlend);
                if (needBlend)
                    gl->blendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

                gl->setActiveTexture(GL_TEXTURE0);
                glBindTexture(GL_TEXTURE_2D, m_data.texY);

                gl->setActiveTexture(GL_TEXTURE1);
                glBindTexture(GL_TEXTURE_2D, m_data.texUV);

                gl->useShader(shader);

                shader->setUniformMatrix3fv(SHADER_PROJ, 1, GL_TRUE, glMatrix.getMatrix());
                shader->setUniformInt(SHADER_TEX, 0);

                // GL program uniforms persist across glUseProgram switches; cache custom uniforms on g_shader.
                if (!g_uniformCache.texUvSet) {
                    glUniform1i(g_locTexUV, 1);
                    g_uniformCache.texUvSet = true;
                }
                const uint32_t yuvKeyHeight = (m_data.colorMatrix <= NSC_COLOR_MATRIX_BT2020) ? 0u : m_data.h;
                if (!g_uniformCache.yuvSet || g_uniformCache.colorMatrix != m_data.colorMatrix || g_uniformCache.colorRange != m_data.colorRange ||
                    g_uniformCache.yuvHeight != yuvKeyHeight) {
                    std::array<GLfloat, 9> yuvMat{};
                    std::array<GLfloat, 3> yuvOff{};
                    computeYuvMatrix(m_data.colorMatrix, m_data.colorRange, m_data.h, yuvMat, yuvOff);
                    glUniformMatrix3fv(g_locYuvMat, 1, GL_FALSE, yuvMat.data());
                    glUniform3fv(g_locYuvOff, 1, yuvOff.data());
                    g_uniformCache.yuvSet      = true;
                    g_uniformCache.colorMatrix = m_data.colorMatrix;
                    g_uniformCache.colorRange  = m_data.colorRange;
                    g_uniformCache.yuvHeight   = yuvKeyHeight;
                }
                if (!g_uniformCache.scaleSet || g_uniformCache.w != m_data.w || g_uniformCache.h != m_data.h || g_uniformCache.uvW != m_data.uvW ||
                    g_uniformCache.uvH != m_data.uvH) {
                    const float uvScaleX = float(m_data.w) / (2.0f * float(m_data.uvW));
                    const float uvScaleY = float(m_data.h) / (2.0f * float(m_data.uvH));
                    const float uvMaxX   = (float(m_data.uvW) - 0.5f) / float(m_data.uvW);
                    const float uvMaxY   = (float(m_data.uvH) - 0.5f) / float(m_data.uvH);
                    glUniform2f(g_locUvScale, uvScaleX, uvScaleY);
                    glUniform2f(g_locUvMax, uvMaxX, uvMaxY);
                    g_uniformCache.scaleSet = true;
                    g_uniformCache.w        = m_data.w;
                    g_uniformCache.h        = m_data.h;
                    g_uniformCache.uvW      = m_data.uvW;
                    g_uniformCache.uvH      = m_data.uvH;
                }
                // 1-tap hardware GL_LINEAR is Nyquist-optimal up to 2x shrink; beyond 2x,
                // sample the 4 destination-pixel quadrants with GL_LINEAR for a crisp 4x4 box filter.
                const float filterOffX = (double(m_data.w) > 2.0 * newBox.w) ? float(0.25 / newBox.w) : 0.0f;
                const float filterOffY = (double(m_data.h) > 2.0 * newBox.h) ? float(0.25 / newBox.h) : 0.0f;
                if (!g_uniformCache.filterSet || g_uniformCache.filterOffX != filterOffX || g_uniformCache.filterOffY != filterOffY) {
                    glUniform2f(g_locFilterOff, filterOffX, filterOffY);
                    g_uniformCache.filterSet  = true;
                    g_uniformCache.filterOffX = filterOffX;
                    g_uniformCache.filterOffY = filterOffY;
                }

                shader->setUniformFloat(SHADER_ALPHA, m_data.alpha);
                shader->setUniformFloat(SHADER_RADIUS, effectiveRound);
                shader->setUniformFloat(SHADER_ROUNDING_POWER, m_data.roundingPower);
                shader->setUniformFloat2(SHADER_TOP_LEFT, float(newBox.x), float(newBox.y));
                shader->setUniformFloat2(SHADER_FULL_SIZE, float(newBox.w), float(newBox.h));

                glBindVertexArray(GLuint(shader->getUniformLocation(SHADER_SHADER_VAO)));

                drawRegion->forEachRect([&](const pixman_box32_t& rect) {
                    if (rect.x2 <= rect.x1 || rect.y2 <= rect.y1)
                        return;
                    gl->scissor(ctx, &rect, ctx.m_data.transformDamage);
                    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                });

                m_ok = true;
                return {};
            }

            bool needsLiveBlur(Render::CRenderContext&) override {
                return false;
            }
            bool needsPrecomputeBlur(Render::CRenderContext&) override {
                return false;
            }
            const char* passName() override {
                return "CNv12PassElement";
            }
            ePassElementType type() override {
                return EK_CUSTOM;
            }

            bool succeeded() const {
                return m_ok;
            }

          private:
            SData m_data;
            bool  m_ok = false;
        };

        std::vector<uint64_t> queryNonExternalModifiers(EGLDisplay dpy, PFNEGLQUERYDMABUFMODIFIERSEXTPROC fn, EGLint fmt) {
            EGLint count = 0;
            if (!fn(dpy, fmt, 0, nullptr, nullptr, &count) || count <= 0)
                return {};
            if (count > 4096)
                count = 4096;

            std::vector<EGLuint64KHR> mods(size_t(count), DRM_FORMAT_MOD_INVALID);
            std::vector<EGLBoolean>   extOnly(size_t(count), EGL_TRUE);
            EGLint                    outCount = 0;
            if (!fn(dpy, fmt, count, mods.data(), extOnly.data(), &outCount) || outCount <= 0)
                return {};

            const size_t          n = size_t(std::min(outCount, count));
            std::vector<uint64_t> out;
            out.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                const uint64_t mod = uint64_t(mods[i]);
                if (extOnly[i] == EGL_FALSE && mod != DRM_FORMAT_MOD_INVALID)
                    out.push_back(mod);
            }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
            return out;
        }

    } // namespace

    bool supported() {
        return !g_shaderFailed && glRendererActive();
    }

    std::vector<uint64_t> queryDmaBufModifiers() {
        if (!supported())
            return {};
        const auto* gl = Render::GL::g_pHyprOpenGL.get();
        if (!gl->m_exts.EXT_image_dma_buf_import || !gl->m_exts.EXT_image_dma_buf_import_modifiers)
            return {};
        if (!gl->m_proc.eglQueryDmaBufModifiersEXT || !gl->m_proc.eglCreateImageKHR || !gl->m_proc.eglDestroyImageKHR || !gl->m_proc.glEGLImageTargetTexture2DOES)
            return {};

        // Optional format pre-check when eglQueryDmaBufFormatsEXT is exposed.
        if (gl->m_proc.eglQueryDmaBufFormatsEXT) {
            EGLint fmtCount = 0;
            if (gl->m_proc.eglQueryDmaBufFormatsEXT(gl->m_eglDisplay, 0, nullptr, &fmtCount) && fmtCount > 0) {
                if (fmtCount > 4096)
                    fmtCount = 4096;
                std::vector<EGLint> fmts(size_t(fmtCount), 0);
                EGLint              outCount = 0;
                if (gl->m_proc.eglQueryDmaBufFormatsEXT(gl->m_eglDisplay, fmtCount, fmts.data(), &outCount) && outCount > 0) {
                    const size_t n      = size_t(std::min(outCount, fmtCount));
                    const auto   end    = fmts.begin() + ptrdiff_t(n);
                    const bool   hasR8  = std::find(fmts.begin(), end, EGLint(DRM_FORMAT_R8)) != end;
                    const bool   hasGR8 = std::find(fmts.begin(), end, EGLint(DRM_FORMAT_GR88)) != end;
                    if (!hasR8 || !hasGR8)
                        return {};
                }
            }
        }

        const auto r8   = queryNonExternalModifiers(gl->m_eglDisplay, gl->m_proc.eglQueryDmaBufModifiersEXT, EGLint(DRM_FORMAT_R8));
        const auto gr88 = queryNonExternalModifiers(gl->m_eglDisplay, gl->m_proc.eglQueryDmaBufModifiersEXT, EGLint(DRM_FORMAT_GR88));
        if (r8.empty() || gr88.empty())
            return {};

        std::vector<uint64_t> common;
        common.reserve(std::min(r8.size(), gr88.size()));
        std::set_intersection(r8.begin(), r8.end(), gr88.begin(), gr88.end(), std::back_inserter(common));
        return common;
    }

    SGlUuids queryGlUuids() {
        SGlUuids out{};
        if (!supported() || !ensureGLCurrent() || !ensureMemObjProcs())
            return out;

        drainGlErrors();
        g_memObj.getUnsignedBytevEXT(GL_DRIVER_UUID_EXT, out.driver.data());

        GLint numDevices = 0;
        glGetIntegerv(GL_NUM_DEVICE_UUIDS_EXT, &numDevices);
        if (hadGlError() || numDevices <= 0)
            return {};

        const GLint clamped = std::min<GLint>(numDevices, 32);
        out.devices.resize(size_t(clamped));
        for (GLint i = 0; i < clamped; ++i)
            g_memObj.getUnsignedBytei_vEXT(GL_DEVICE_UUID_EXT, GLuint(i), out.devices[size_t(i)].data());
        if (hadGlError())
            return {};

        const bool driverNonZero = std::any_of(out.driver.begin(), out.driver.end(), [](uint8_t b) { return b != 0; });
        if (!driverNonZero)
            return {};

        out.valid = true;
        return out;
    }

    bool uploadCpu(uint64_t coverId, const nsc_frame& f) {
        if (!supported())
            return false;
        if (f.kind != NSC_FRAME_CPU || f.fourcc != DRM_FORMAT_NV12 || !f.pixels || f.plane_count < 2)
            return false;
        if (f.width == 0 || f.height == 0 || f.width > MAX_TEX_DIM || f.height > MAX_TEX_DIM)
            return false;

        const uint32_t uvW      = (f.width + 1u) / 2u;
        const uint32_t uvH      = (f.height + 1u) / 2u;
        const uint32_t yOffset  = f.planes[0].offset;
        const uint32_t yStride  = f.planes[0].stride ? f.planes[0].stride : f.stride;
        const uint32_t uvOffset = f.planes[1].offset;
        const uint32_t uvStride = f.planes[1].stride;
        if (yStride < f.width || uvStride < uvW * 2u || (uvStride & 1u) != 0u)
            return false;

        if (!ensureGLCurrent())
            return false;
        auto* const gl = Render::GL::g_pHyprOpenGL.get();

        // Drop any DMA-BUF / OPAQUE_FD cache for the same cover before switching to CPU upload.
        if (const auto dmaIt = g_dmaCovers.find(coverId); dmaIt != g_dmaCovers.end()) {
            destroyDmaCover(gl, dmaIt->second, /*canTouchGL=*/true);
            g_dmaCovers.erase(dmaIt);
        }

        auto& c = g_cpuCovers[coverId];
        if (c.hasFrame && c.generation == f.generation && c.w == f.width && c.h == f.height && c.slots[c.activeSlot].texY != 0 && c.slots[c.activeSlot].texUV != 0) {
            c.colorMatrix = f.color_matrix;
            c.colorRange  = f.color_range;
            return true;
        }

        if (c.w != f.width || c.h != f.height)
            destroyCpuCover(c, /*canTouchGL=*/true);

        resolveTexStorageOnce();

        // Adaptive 1-slot + non-blocking GLsync: update slot 0 in place when the previous
        // draw is already signaled; lazily allocate slot 1 only when the GPU draw is still
        // in flight, and reclaim unused slot 1 after CPU_SLOT1_RECLAIM_AFTER.
        bool lastDrawIdle = true;
        if (c.lastDrawSync != nullptr) {
            const GLenum status = glClientWaitSync(c.lastDrawSync, 0, 0);
            if (status == GL_ALREADY_SIGNALED || status == GL_CONDITION_SATISFIED || status == GL_WAIT_FAILED) {
                glDeleteSync(c.lastDrawSync);
                c.lastDrawSync = nullptr;
                lastDrawIdle   = true;
            } else {
                lastDrawIdle = false;
            }
        }

        const auto    now      = std::chrono::steady_clock::now();
        const uint8_t nextSlot = (!c.hasFrame || lastDrawIdle) ? 0u : uint8_t(1u - c.lastDrawSlot);
        if (nextSlot == 0u && lastDrawIdle && (c.slots[1].texY != 0 || c.slots[1].texUV != 0) && c.slot1LastUsed != std::chrono::steady_clock::time_point{} &&
            now - c.slot1LastUsed >= CPU_SLOT1_RECLAIM_AFTER) {
            destroyCpuSlot(c.slots[1], /*canTouchGL=*/true);
            c.slot1LastUsed = {};
        }
        auto& slot = c.slots[nextSlot];

        gl->setActiveTexture(GL_TEXTURE0);
        const Hyprutils::Utils::CScopeGuard restorePixelStore{[&] {
            glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
            glBindTexture(GL_TEXTURE_2D, 0);
        }};

        if (slot.texY == 0 || slot.texUV == 0) {
            destroyCpuSlot(slot, /*canTouchGL=*/true);
            if (!allocImmutablePlane(slot.texY, GL_R8, GL_RED, f.width, f.height) || !allocImmutablePlane(slot.texUV, GL_RG8, GL_RG, uvW, uvH)) {
                destroyCpuSlot(slot, /*canTouchGL=*/true);
                if (!c.hasFrame)
                    g_cpuCovers.erase(coverId);
                return false;
            }
        }

        drainGlErrors();
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

        glBindTexture(GL_TEXTURE_2D, slot.texY);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, yStride != f.width ? GLint(yStride) : 0);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GLsizei(f.width), GLsizei(f.height), GL_RED, GL_UNSIGNED_BYTE, f.pixels + yOffset);

        glBindTexture(GL_TEXTURE_2D, slot.texUV);
        glPixelStorei(GL_UNPACK_ROW_LENGTH, uvStride != uvW * 2u ? GLint(uvStride / 2u) : 0);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GLsizei(uvW), GLsizei(uvH), GL_RG, GL_UNSIGNED_BYTE, f.pixels + uvOffset);

        if (hadGlError()) {
            destroyCpuSlot(slot, /*canTouchGL=*/true);
            if (!c.hasFrame)
                g_cpuCovers.erase(coverId);
            return false;
        }

        c.w           = f.width;
        c.h           = f.height;
        c.uvW         = uvW;
        c.uvH         = uvH;
        c.generation  = f.generation;
        c.colorMatrix = f.color_matrix;
        c.colorRange  = f.color_range;
        c.activeSlot  = nextSlot;
        c.hasFrame    = true;
        if (nextSlot == 1u)
            c.slot1LastUsed = now;
        return true;
    }

    bool importDmaBuf(uint64_t coverId, const nsc_frame& f) {
        if (!supported())
            return false;
        if (f.kind != NSC_FRAME_DMABUF || f.fourcc != DRM_FORMAT_NV12 || f.plane_count != 2)
            return false;
        if (f.width == 0 || f.height == 0 || f.width > MAX_TEX_DIM || f.height > MAX_TEX_DIM)
            return false;

        const uint32_t uvW = (f.width + 1u) / 2u;
        const uint32_t uvH = (f.height + 1u) / 2u;
        if (f.planes[0].fd < 0 || f.planes[1].fd < 0)
            return false;
        if (f.planes[0].stride < f.width || f.planes[1].stride < uvW * 2u)
            return false;

        if (!ensureGLCurrent())
            return false;
        auto* const gl = Render::GL::g_pHyprOpenGL.get();
        if (!gl->m_exts.EXT_image_dma_buf_import || !gl->m_proc.eglCreateImageKHR || !gl->m_proc.eglDestroyImageKHR || !gl->m_proc.glEGLImageTargetTexture2DOES)
            return false;
        if (f.modifier != DRM_FORMAT_MOD_INVALID && !gl->m_exts.EXT_image_dma_buf_import_modifiers)
            return false;

        // Drop any CPU NV12 cache for the same cover before switching to DMA-BUF.
        if (const auto cpuIt = g_cpuCovers.find(coverId); cpuIt != g_cpuCovers.end()) {
            destroyCpuCover(cpuIt->second, /*canTouchGL=*/true);
            g_cpuCovers.erase(cpuIt);
        }

        auto& c = g_dmaCovers[coverId];
        if (c.isOpaqueFd || c.w != f.width || c.h != f.height || c.modifier != f.modifier)
            destroyDmaCover(gl, c, /*canTouchGL=*/true);

        if (f.buffer_id != 0) {
            if (c.hasUnkeyed) {
                destroyDmaSlot(gl, c.unkeyed, /*canTouchGL=*/true);
                c.hasUnkeyed = false;
            }
            const auto it = std::find_if(c.slots.begin(), c.slots.end(), [&](const SDmaSlot& s) { return s.bufferId == f.buffer_id; });
            if (it != c.slots.end()) {
                if (!it->isOpaqueFd && it->texY != 0 && it->texUV != 0 && it->w == f.width && it->h == f.height && it->modifier == f.modifier) {
                    it->colorMatrix = f.color_matrix;
                    it->colorRange  = f.color_range;
                    if (std::next(it) != c.slots.end())
                        std::rotate(it, std::next(it), c.slots.end());
                    return true;
                }
                destroyDmaSlot(gl, *it, /*canTouchGL=*/true);
                c.slots.erase(it);
            }
        } else {
            // buffer_id == 0 means the producer did not assign a stable handle: drop old pinned buffers.
            destroyDmaCover(gl, c, /*canTouchGL=*/true);
        }

        SDmaSlot imported;
        imported.bufferId    = f.buffer_id;
        imported.w           = f.width;
        imported.h           = f.height;
        imported.uvW         = uvW;
        imported.uvH         = uvH;
        imported.modifier    = f.modifier;
        imported.isOpaqueFd  = false;
        imported.colorMatrix = f.color_matrix;
        imported.colorRange  = f.color_range;

        if (!importSinglePlane(gl, f.width, f.height, DRM_FORMAT_R8, f.planes[0], f.modifier, imported.imgY, imported.texY)) {
            if (c.slots.empty() && !c.hasUnkeyed)
                g_dmaCovers.erase(coverId);
            return false;
        }
        if (!importSinglePlane(gl, uvW, uvH, DRM_FORMAT_GR88, f.planes[1], f.modifier, imported.imgUV, imported.texUV)) {
            destroyDmaSlot(gl, imported, /*canTouchGL=*/true);
            if (c.slots.empty() && !c.hasUnkeyed)
                g_dmaCovers.erase(coverId);
            return false;
        }

        c.w          = f.width;
        c.h          = f.height;
        c.modifier   = f.modifier;
        c.isOpaqueFd = false;

        if (f.buffer_id != 0) {
            while (c.slots.size() >= MAX_BUFFER_TEXTURES) {
                destroyDmaSlot(gl, c.slots.front(), /*canTouchGL=*/true);
                c.slots.erase(c.slots.begin());
            }
            c.slots.push_back(imported);
        } else {
            c.unkeyed    = imported;
            c.hasUnkeyed = true;
        }
        return true;
    }

    bool importOpaqueFd(uint64_t coverId, const nsc_frame& f) {
        if (!supported() || !ensureMemObjProcs())
            return false;
        if (f.kind != NSC_FRAME_OPAQUE_FD || f.fourcc != DRM_FORMAT_NV12 || f.plane_count != 2)
            return false;
        if (f.width == 0 || f.height == 0 || f.width > MAX_TEX_DIM || f.height > MAX_TEX_DIM)
            return false;

        const uint32_t uvW        = (f.width + 1u) / 2u;
        const uint32_t uvH        = (f.height + 1u) / 2u;
        const uint64_t allocSizeY = uint64_t(f.planes[0].stride);
        const uint64_t allocSizeU = uint64_t(f.planes[1].stride);
        if (f.planes[0].fd < 0 || f.planes[1].fd < 0 || allocSizeY == 0 || allocSizeU == 0)
            return false;
        if (uint64_t(f.planes[0].offset) >= allocSizeY || uint64_t(f.planes[1].offset) >= allocSizeU)
            return false;

        if (!ensureGLCurrent())
            return false;
        auto* const gl        = Render::GL::g_pHyprOpenGL.get();
        const bool  dedicated = (f.modifier & 1ull) != 0ull;

        // Drop any CPU NV12 cache for the same cover before switching to OPAQUE_FD.
        if (const auto cpuIt = g_cpuCovers.find(coverId); cpuIt != g_cpuCovers.end()) {
            destroyCpuCover(cpuIt->second, /*canTouchGL=*/true);
            g_cpuCovers.erase(cpuIt);
        }

        auto& c = g_dmaCovers[coverId];
        if (!c.isOpaqueFd || c.w != f.width || c.h != f.height || c.modifier != f.modifier)
            destroyDmaCover(gl, c, /*canTouchGL=*/true);

        if (f.buffer_id != 0) {
            if (c.hasUnkeyed) {
                destroyDmaSlot(gl, c.unkeyed, /*canTouchGL=*/true);
                c.hasUnkeyed = false;
            }
            const auto it = std::find_if(c.slots.begin(), c.slots.end(), [&](const SDmaSlot& s) { return s.bufferId == f.buffer_id; });
            if (it != c.slots.end()) {
                if (it->isOpaqueFd && it->texY != 0 && it->texUV != 0 && it->w == f.width && it->h == f.height && it->modifier == f.modifier) {
                    it->colorMatrix = f.color_matrix;
                    it->colorRange  = f.color_range;
                    if (std::next(it) != c.slots.end())
                        std::rotate(it, std::next(it), c.slots.end());
                    return true;
                }
                destroyDmaSlot(gl, *it, /*canTouchGL=*/true);
                c.slots.erase(it);
            }
        } else {
            destroyDmaCover(gl, c, /*canTouchGL=*/true);
        }

        SDmaSlot imported;
        imported.bufferId    = f.buffer_id;
        imported.w           = f.width;
        imported.h           = f.height;
        imported.uvW         = uvW;
        imported.uvH         = uvH;
        imported.modifier    = f.modifier;
        imported.isOpaqueFd  = true;
        imported.colorMatrix = f.color_matrix;
        imported.colorRange  = f.color_range;

        const bool sharedMem = !dedicated && f.planes[0].fd == f.planes[1].fd && allocSizeY == allocSizeU;
        if (!importOpaqueMemObject(f.planes[0].fd, allocSizeY, dedicated, imported.memY) ||
            !bindOpaqueMemTexture(gl, imported.memY, f.planes[0].offset, f.width, f.height, GL_R8, imported.texY)) {
            destroyDmaSlot(gl, imported, /*canTouchGL=*/true);
            if (c.slots.empty() && !c.hasUnkeyed)
                g_dmaCovers.erase(coverId);
            return false;
        }

        GLuint uvMem = imported.memY;
        if (!sharedMem) {
            if (!importOpaqueMemObject(f.planes[1].fd, allocSizeU, dedicated, imported.memUV)) {
                destroyDmaSlot(gl, imported, /*canTouchGL=*/true);
                if (c.slots.empty() && !c.hasUnkeyed)
                    g_dmaCovers.erase(coverId);
                return false;
            }
            uvMem = imported.memUV;
        }

        if (!bindOpaqueMemTexture(gl, uvMem, f.planes[1].offset, uvW, uvH, GL_RG8, imported.texUV)) {
            destroyDmaSlot(gl, imported, /*canTouchGL=*/true);
            if (c.slots.empty() && !c.hasUnkeyed)
                g_dmaCovers.erase(coverId);
            return false;
        }

        c.w          = f.width;
        c.h          = f.height;
        c.modifier   = f.modifier;
        c.isOpaqueFd = true;

        if (f.buffer_id != 0) {
            while (c.slots.size() >= MAX_BUFFER_TEXTURES) {
                destroyDmaSlot(gl, c.slots.front(), /*canTouchGL=*/true);
                c.slots.erase(c.slots.begin());
            }
            c.slots.push_back(imported);
        } else {
            c.unkeyed    = imported;
            c.hasUnkeyed = true;
        }
        return true;
    }

    bool drawCover(Render::CRenderContext& ctx, uint64_t coverId, const CBox& box, const CRegion& clip, float rounding, float roundingPower, float alpha, bool isDmaBuf,
                   uint64_t bufferId) {
        if (!supported() || ctx.m_data.pMonitor.expired())
            return false;
        if (!std::isfinite(box.x) || !std::isfinite(box.y) || !std::isfinite(box.w) || !std::isfinite(box.h) || box.w < 1.0 || box.h < 1.0)
            return false;
        if (!std::isfinite(rounding) || !std::isfinite(roundingPower) || !std::isfinite(alpha))
            return false;

        // Decline when MRT mirror output or non-sRGB/HDR/ICC color management is active so
        // paint_media.cpp falls back cleanly to Hyprland's RGBA8 CTexPassElement.
        if (ctx.m_data.currentFB && ctx.m_data.currentFB->getMirrorTexture())
            return false;
        if (targetNeedsCM(ctx))
            return false;

        CNv12PassElement::SData data;
        SCpuCover*              cpuCover = nullptr;
        if (isDmaBuf) {
            const auto it = g_dmaCovers.find(coverId);
            if (it == g_dmaCovers.end())
                return false;
            const auto&     c    = it->second;
            const SDmaSlot* slot = nullptr;
            if (bufferId != 0) {
                const auto sIt = std::find_if(c.slots.begin(), c.slots.end(), [&](const SDmaSlot& s) { return s.bufferId == bufferId; });
                if (sIt != c.slots.end())
                    slot = &(*sIt);
            } else if (c.hasUnkeyed) {
                slot = &c.unkeyed;
            } else if (!c.slots.empty()) {
                slot = &c.slots.back();
            }
            if (!slot || slot->texY == 0 || slot->texUV == 0 || slot->w == 0 || slot->h == 0 || slot->uvW == 0 || slot->uvH == 0)
                return false;
            data.texY        = slot->texY;
            data.texUV       = slot->texUV;
            data.w           = slot->w;
            data.h           = slot->h;
            data.uvW         = slot->uvW;
            data.uvH         = slot->uvH;
            data.colorMatrix = slot->colorMatrix;
            data.colorRange  = slot->colorRange;
        } else {
            const auto it = g_cpuCovers.find(coverId);
            if (it == g_cpuCovers.end() || !it->second.hasFrame)
                return false;
            cpuCover         = &it->second;
            const auto& slot = cpuCover->slots[cpuCover->activeSlot];
            if (slot.texY == 0 || slot.texUV == 0 || cpuCover->w == 0 || cpuCover->h == 0 || cpuCover->uvW == 0 || cpuCover->uvH == 0)
                return false;
            data.texY        = slot.texY;
            data.texUV       = slot.texUV;
            data.w           = cpuCover->w;
            data.h           = cpuCover->h;
            data.uvW         = cpuCover->uvW;
            data.uvH         = cpuCover->uvH;
            data.colorMatrix = cpuCover->colorMatrix;
            data.colorRange  = cpuCover->colorRange;
        }

        const float clampedAlpha = std::clamp(alpha, 0.0f, 1.0f);
        if (clampedAlpha <= 0.0f)
            return true;

        data.box           = box;
        data.clip          = &clip;
        data.rounding      = std::max(rounding, 0.0f);
        data.roundingPower = std::max(roundingPower, 0.01f);
        data.alpha         = clampedAlpha;

        auto elem = makeShared<CNv12PassElement>(std::move(data));
        if (clip.empty()) {
            const CRegion boxArea{box};
            g_pHyprRenderer->draw(ctx, WP<IPassElement>{elem}, boxArea);
        } else {
            g_pHyprRenderer->draw(ctx, WP<IPassElement>{elem}, clip);
        }
        if (!elem->succeeded())
            return false;

        // Track completion of the GPU draw for adaptive 1-slot CPU NV12 reuse.
        if (cpuCover && ensureGLCurrent()) {
            if (cpuCover->lastDrawSync != nullptr)
                glDeleteSync(cpuCover->lastDrawSync);
            cpuCover->lastDrawSync = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            cpuCover->lastDrawSlot = cpuCover->activeSlot;
        }
        return true;
    }

    void evictBufferIds(const uint64_t* ids, size_t count) {
        if (!ids || count == 0 || g_dmaCovers.empty())
            return;

        const auto matches = [&](uint64_t id) {
            if (id == 0)
                return false;
            for (size_t i = 0; i < count; ++i) {
                if (ids[i] == id)
                    return true;
            }
            return false;
        };

        bool anyMatch = false;
        for (const auto& [coverId, cover] : g_dmaCovers) {
            for (const auto& slot : cover.slots) {
                if (matches(slot.bufferId)) {
                    anyMatch = true;
                    break;
                }
            }
            if (anyMatch)
                break;
        }
        if (!anyMatch)
            return;

        const bool canTouchGL = ensureGLCurrent();
        auto*      gl         = canTouchGL ? Render::GL::g_pHyprOpenGL.get() : nullptr;

        for (auto it = g_dmaCovers.begin(); it != g_dmaCovers.end();) {
            auto& slots = it->second.slots;
            for (auto sIt = slots.begin(); sIt != slots.end();) {
                if (matches(sIt->bufferId)) {
                    destroyDmaSlot(gl, *sIt, canTouchGL);
                    sIt = slots.erase(sIt);
                } else {
                    ++sIt;
                }
            }
            if (slots.empty() && !it->second.hasUnkeyed)
                it = g_dmaCovers.erase(it);
            else
                ++it;
        }
    }

    void evictCover(uint64_t coverId) {
        const auto cpuIt = g_cpuCovers.find(coverId);
        const auto dmaIt = g_dmaCovers.find(coverId);
        if (cpuIt == g_cpuCovers.end() && dmaIt == g_dmaCovers.end())
            return;

        const bool canTouchGL = ensureGLCurrent();
        auto*      gl         = canTouchGL ? Render::GL::g_pHyprOpenGL.get() : nullptr;

        if (cpuIt != g_cpuCovers.end()) {
            destroyCpuCover(cpuIt->second, canTouchGL);
            g_cpuCovers.erase(cpuIt);
        }
        if (dmaIt != g_dmaCovers.end()) {
            destroyDmaCover(gl, dmaIt->second, canTouchGL);
            g_dmaCovers.erase(dmaIt);
        }
    }

    bool hasPendingTokens() {
        return !g_pendingSyncs.empty();
    }

    void fenceDmaBufUse(uint64_t coverId, uint64_t token) {
        if (token == 0)
            return;

        if (g_pendingSyncs.size() >= MAX_PENDING_SYNCS && g_lastReleaseFn)
            pollCompletedTokens(g_lastReleaseFn);

        const bool canTouchGL = ensureGLCurrent();
        if (g_pendingSyncs.size() >= MAX_PENDING_SYNCS) {
            const SPendingSync oldest = g_pendingSyncs.front();
            g_pendingSyncs.erase(g_pendingSyncs.begin());
            if (canTouchGL && oldest.sync)
                glDeleteSync(oldest.sync);
            if (g_lastReleaseFn)
                g_lastReleaseFn(oldest.coverId, oldest.token);
        }

        GLsync sync = canTouchGL ? glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0) : nullptr;
        g_pendingSyncs.push_back(SPendingSync{.coverId = coverId, .token = token, .sync = sync});
    }

    void pollCompletedTokens(void (*releaseFn)(uint64_t coverId, uint64_t token)) {
        if (releaseFn)
            g_lastReleaseFn = releaseFn;
        if (g_pendingSyncs.empty())
            return;

        const bool                                 shuttingDown = !g_pCompositor || g_pCompositor->m_isShuttingDown;
        const bool                                 canTouchGL   = !shuttingDown && ensureGLCurrent();
        std::vector<std::pair<uint64_t, uint64_t>> completed;
        std::vector<SPendingSync>                  remaining;
        remaining.reserve(g_pendingSyncs.size());

        for (auto& entry : g_pendingSyncs) {
            if (entry.sync == nullptr) {
                completed.emplace_back(entry.coverId, entry.token);
                continue;
            }
            if (shuttingDown) {
                completed.emplace_back(entry.coverId, entry.token);
                continue;
            }
            if (!canTouchGL) {
                remaining.push_back(entry);
                continue;
            }
            const GLenum status = glClientWaitSync(entry.sync, 0, 0);
            if (status == GL_ALREADY_SIGNALED || status == GL_CONDITION_SATISFIED || status == GL_WAIT_FAILED) {
                glDeleteSync(entry.sync);
                entry.sync = nullptr;
                completed.emplace_back(entry.coverId, entry.token);
            } else {
                remaining.push_back(entry);
            }
        }

        g_pendingSyncs = std::move(remaining);
        if (releaseFn) {
            for (const auto& [coverId, token] : completed)
                releaseFn(coverId, token);
        }
    }

    void releaseAll() {
        const bool hasWork = !g_cpuCovers.empty() || !g_dmaCovers.empty() || !g_pendingSyncs.empty() || g_shaderHolder != nullptr;
        if (!hasWork) {
            g_shaderFailed       = false;
            g_glTexStorage2D     = nullptr;
            g_texStorageResolved = false;
            g_memObj             = {};
            return;
        }

        const bool canTouchGL = ensureGLCurrent();
        auto*      gl         = canTouchGL ? Render::GL::g_pHyprOpenGL.get() : nullptr;

        auto pending = std::move(g_pendingSyncs);
        g_pendingSyncs.clear();
        for (auto& entry : pending) {
            if (canTouchGL && entry.sync)
                glDeleteSync(entry.sync);
            if (g_lastReleaseFn)
                g_lastReleaseFn(entry.coverId, entry.token);
        }

        for (auto& [coverId, cover] : g_cpuCovers)
            destroyCpuCover(cover, canTouchGL);
        g_cpuCovers.clear();

        for (auto& [coverId, cover] : g_dmaCovers)
            destroyDmaCover(gl, cover, canTouchGL);
        g_dmaCovers.clear();

        if (g_shaderHolder) {
            if (canTouchGL) {
                // Reset Hyprland's shadowed m_currentProgram to 0 before deleting our program
                // so a future shader reusing the same GL program ID is never skipped.
                auto zeroShader = makeShared<CShader>();
                gl->useShader(zeroShader);
                if (*g_shaderHolder)
                    (*g_shaderHolder)->destroy();
                delete g_shaderHolder;
            }
            // During compositor shutdown (!canTouchGL), intentionally avoid running ~CShader(),
            // which calls CShader::destroy() -> g_pHyprOpenGL->bindArrayBuffer(0) + glDeleteProgram().
            g_shaderHolder = nullptr;
        }

        g_locTexUV           = -1;
        g_locYuvMat          = -1;
        g_locYuvOff          = -1;
        g_locUvScale         = -1;
        g_locUvMax           = -1;
        g_locFilterOff       = -1;
        g_uniformCache       = {};
        g_shaderFailed       = false;
        g_glTexStorage2D     = nullptr;
        g_texStorageResolved = false;
        g_memObj             = {};
    }

} // namespace nsc::nv12
#pragma GCC visibility pop
