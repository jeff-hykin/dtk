#!/bin/bash
# Builds libnative_canvas.so (DjDeveloperr/skia_canvas 0.5.8, the native half of jsr:@gfx/canvas) for linux-aarch64,
# which upstream doesn't ship; markup_image downloads the result from this repo's skia-canvas-0.5.8 release.
# Run on an arm64 machine (Apple Silicon runs it natively), ~10 min with 16 cores:
#   git clone https://github.com/DjDeveloperr/skia_canvas && (cd skia_canvas && git checkout 0.5.8)
#   docker volume create skia_arm64_build
#   docker run --rm --platform linux/arm64 -v "$PWD":/work -v skia_arm64_build:/build ubuntu:20.04 bash /work/build_skia_canvas_linux_aarch64.sh
# Output: ./out/libnative_canvas.so (needs glibc >= 2.29; libstdc++ is linked in). Differences from upstream's recipe:
# a missing /usr/share/fonts no longer aborts the process, no X11/EGL (so no libGL at run time; the GPU canvas is
# unavailable), and the GPU/RAW-photo deps aren't fetched.
set -euxo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -yq --no-install-recommends ca-certificates git python3 wget gnupg lsb-release software-properties-common ninja-build cmake make unzip file binutils libfontconfig1-dev
wget -qO /tmp/llvm.sh https://apt.llvm.org/llvm.sh && bash /tmp/llvm.sh 16
ln -sf /usr/bin/clang-16 /usr/local/bin/clang && ln -sf /usr/bin/clang++-16 /usr/local/bin/clang++
[ -d /build/skia_canvas ] || cp -a /work/skia_canvas /build/; cd /build/skia_canvas
if [ ! -d skia/.git ] && [ ! -f skia/.git ]; then
    git config --global --add safe.directory '*'
    git submodule update --init --depth 1 skia || (cd skia && git fetch --depth 1 origin 2290b0b75a8abb80e23d9cb9aced5b5cebbf702d && git checkout FETCH_HEAD)
fi
cd skia
python3 - <<'PY'
import re
deps = open("DEPS").read()
drop = ["angle2", "dawn", "swiftshader", "emsdk", "perfetto", "vulkan-deps", "spirv-cross", "spirv-headers", "spirv-tools", "vulkan-tools", "piet-gpu", "libjxl", "oboe", "imgui", "microhttpd", "d3d12allocator", "sfntly", "piex", "dng_sdk", "vulkanmemoryallocator"]
for name in drop:
    deps = re.sub(r'\n\s*"third_party/externals/%s"[^\n]*' % re.escape(name), "", deps)
open("DEPS", "w").write(deps)
PY
python3 tools/git-sync-deps
ARGS='cc="clang" cxx="clang++" is_official_build=false werror=false is_debug=false is_component_build=false
skia_use_system_harfbuzz=false skia_use_system_libpng=false skia_use_system_libwebp=false skia_use_system_zlib=false
skia_use_system_icu=false skia_use_system_expat=false skia_use_system_libjpeg_turbo=false skia_use_system_freetype2=false
skia_use_lua=false skia_use_piex=false skia_use_dng_sdk=false skia_use_vulkan=false skia_use_dawn=false skia_use_angle=false skia_enable_gpu=true skia_use_gl=true skia_use_x11=false skia_use_egl=false
skia_use_icu=true skia_use_libjpeg_turbo_decode=true skia_use_libjpeg_turbo_encode=true skia_use_libheif=true
skia_use_libwebp_decode=true skia_use_libwebp_encode=true skia_use_freetype=true skia_use_freetype_woff2=true
skia_use_fontconfig=false skia_enable_skottie=false skia_enable_tools=false skia_use_sfntly=false
paragraph_gms_enabled=false paragraph_tests_enabled=false skia_enable_android_utils=false skia_enable_discrete_gpu=true
skia_enable_particles=true skia_enable_pdf=true skia_enable_skshaper=true skia_enable_svg=true skia_enable_skparagraph=true
skia_enable_sktext=true skia_pdf_subset_harfbuzz=true skia_use_expat=true skia_use_wuffs=true target_cpu="arm64"
extra_cflags=["-fPIC"] extra_cflags_cc=["-std=c++17","-fno-exceptions","-fPIC","-DSK_FORCE_RASTER_PIPELINE_BLITTER","-DSK_ENABLE_SVG","-DSK_RELEASE","-DSK_DISABLE_TRACING","-DSK_ENCODE_WEBP","-DSK_CODEC_DECODES_WEBP","-DSK_ENCODE_PNG","-DSK_CODEC_DECODES_PNG","-DSK_ENCODE_JPEG","-DSK_CODEC_DECODES_JPEG","-DSK_HAS_HEIF_LIBRARY","-DSK_SHAPER_HARFBUZZ_AVAILABLE"]'
bin/gn gen out/Release --args="$(echo $ARGS | tr '\n' ' ')"
ninja -j 16 -C out/Release
cd /build/skia_canvas
# upstream's load_system_fonts aborts the process when /usr/share/fonts is missing (headless boards): skip unreadable dirs instead
python3 - <<'PY'
path = "native/src/font.cpp"
source = open(path).read()
old = "for (std::filesystem::recursive_directory_iterator i(path), end; i != end; ++i) {"
new = ("std::error_code ec;\n    std::filesystem::recursive_directory_iterator i(path, std::filesystem::directory_options::skip_permission_denied, ec), end;\n"
       "    for (; !ec && i != end; i.increment(ec)) {")
if old in source:
    open(path, "w").write(source.replace(old, new))
PY
rm -rf native/build && mkdir -p native/build && cd native/build
CC=clang CXX=clang++ cmake .. -DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc"
cmake --build . --config Release -j 16
strip libnative_canvas.so
file libnative_canvas.so
ldd libnative_canvas.so
objdump -T libnative_canvas.so | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -3
mkdir -p /work/out && cp libnative_canvas.so /work/out/
