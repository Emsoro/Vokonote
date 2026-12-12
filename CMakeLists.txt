# SPDX-License-Identifier: MIT
# Offline simultaneous interpreter — pure C++ runtime.
# The Werfs framework is consumed as source; nothing is installed on the
# customer machine except the produced folder (exe + DLLs + WAML + models).
cmake_minimum_required(VERSION 3.25)
project(Vokonote VERSION 1.4.0 LANGUAGES CXX)

# 所有目标统一使用静态 CRT：exe 本身不再依赖 vcruntime140.dll / msvcp140.dll。
# 注意 onnxruntime.dll 仍动态依赖 VC++ 运行库，目标机仍建议安装 VC++ 2015-2022 x64。
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")

# Moonshine is the only ASR backend; its runtime files are copied unconditionally.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /permissive- /utf-8 /EHsc /Zc:__cplusplus /Zc:preprocessor)
    add_compile_definitions(UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# Default to the sibling Werfs checkout so the tree builds on any drive layout;
# -DWUI_ROOT=... still overrides it (it is a CACHE entry).
get_filename_component(_werfs_default "${CMAKE_CURRENT_SOURCE_DIR}/../Werfs" ABSOLUTE)
set(WUI_ROOT "${_werfs_default}" CACHE PATH "Root of the Werfs UI framework")

# ---------------------------------------------------------------------------
# Vendored SVG rasteriser (same wiring as the framework's own CMakeLists.txt).
#
# Werfs' Controls.cpp has included <lunasvg.h> since 0.14.2.0 (SvgImage), so a
# consumer that compiles the framework sources must also build lunasvg and link it
# into the framework target -- otherwise the target does not compile at all.
# ---------------------------------------------------------------------------
set(LUNASVG_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(PLUTOVG_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LUNASVG_DISABLE_LOAD_SYSTEM_FONTS ON CACHE BOOL "" FORCE)
set(PLUTOVG_DISABLE_FONT_FACE_CACHE_LOAD ON CACHE BOOL "" FORCE)
add_subdirectory("${WUI_ROOT}/third_party/lunasvg" "${CMAKE_CURRENT_BINARY_DIR}/lunasvg" EXCLUDE_FROM_ALL)
if(MSVC)
    target_compile_options(lunasvg PRIVATE /W0)
    target_compile_options(plutovg PRIVATE /W0)
endif()

# ---------------------------------------------------------------------------
# Werfs framework (same source list as the framework's own CMakeLists.txt)
# ---------------------------------------------------------------------------
set(FRAMEWORK_SRC
    framework/src/core/Core.cpp
    framework/src/core/Widget.cpp
    framework/src/core/Types.cpp
    framework/src/core/Controls.cpp
    framework/src/core/Chart.cpp
    framework/src/core/ChartData.cpp
    framework/src/core/Overlay.cpp
    framework/src/core/Animation.cpp
    framework/src/core/VisualStates.cpp
    framework/src/core/TextInput.cpp
    framework/src/core/TextBuffer.cpp
    framework/src/core/Theme.cpp
    framework/src/core/Highlight.cpp
    framework/src/core/Navigation.cpp
    framework/src/mvvm/Binding.cpp
    framework/src/mvvm/Converters.cpp
    framework/src/waml/Diagnostics.cpp
    framework/src/waml/Parser.cpp
    framework/src/waml/StyleTriggers.cpp
    framework/src/render/SoftwareRender.cpp
    framework/src/platform/Resources.cpp
    framework/src/platform/FileDialogWin32.cpp
    framework/src/platform/Image.cpp
    framework/src/platform/ImageWin32.cpp
    framework/src/platform/TextInputWin32.cpp
)
list(TRANSFORM FRAMEWORK_SRC PREPEND "${WUI_ROOT}/")

add_library(wui_framework STATIC ${FRAMEWORK_SRC})
target_include_directories(wui_framework PUBLIC
    ${WUI_ROOT}/framework/src
    ${WUI_ROOT}/framework/src/core
    ${WUI_ROOT}/framework/src/mvvm
    ${WUI_ROOT}/framework/src/waml
    ${WUI_ROOT}/framework/src/render
    ${WUI_ROOT}/framework/src/platform
)
target_link_libraries(wui_framework PUBLIC lunasvg d2d1 dwrite windowscodecs ole32 version)
target_compile_definitions(wui_framework PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)

add_library(wui_render_d2d STATIC
    ${WUI_ROOT}/framework/src/render/D2DRender.cpp
    ${WUI_ROOT}/framework/src/platform/AppWindowWin32.cpp)
target_link_libraries(wui_render_d2d PUBLIC wui_framework d2d1 dwrite windowscodecs ole32)

# ---------------------------------------------------------------------------
# ONNX Runtime
#   默认：deps/onnxruntime 里的 C API 头文件 + 导入库 + DLL（动态）
#   -DUSE_VCPKG_ORT=ON：从 vcpkg 取静态 ONNX Runtime（x64-windows-static）
# ---------------------------------------------------------------------------
option(USE_VCPKG_ORT "Link ONNX Runtime from vcpkg (static triplet)" OFF)
if(USE_VCPKG_ORT)
    find_package(onnxruntime CONFIG REQUIRED)
    set(ORT_LIB onnxruntime::onnxruntime)
    # vcpkg 的 onnxruntime::onnxruntime 是 INTERFACE 链接目标，不导出头文件路径；
    # 从同包的 model_package 目标取安装根目录，补上我们代码用的扁平头文件目录。
    get_target_property(ORT_INCLUDE_ROOT onnxruntime::model_package INTERFACE_INCLUDE_DIRECTORIES)
    set(ORT_INCLUDES "${ORT_INCLUDE_ROOT}/onnxruntime"
                     "${ORT_INCLUDE_ROOT}/onnxruntime/core/session")
else()
    set(ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/deps/onnxruntime")
    set(ORT_LIB "${ORT_DIR}/lib/onnxruntime.lib")
endif()

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
set(APP_SRC
    ${WUI_ROOT}/samples/shared/SampleHost.cpp
    src/main.cpp
    src/VokonoteVm.cpp
    src/asr.h
    src/moonshine.cpp
    src/engine.cpp
    src/audio_source.cpp
    src/vad.cpp
    src/translator.cpp
    src/tokenizer.cpp
    src/onnx_model.cpp
    src/util.cpp
)

add_executable(Vokonote WIN32 ${APP_SRC} resources/app.rc)
target_include_directories(Vokonote PRIVATE
    src
    ${WUI_ROOT}/samples/shared
    ${WUI_ROOT}/framework/src
    ${WUI_ROOT}/framework/src/core
    ${WUI_ROOT}/framework/src/mvvm
    ${WUI_ROOT}/framework/src/waml
    ${WUI_ROOT}/framework/src/render
    ${WUI_ROOT}/framework/src/platform
)
if(USE_VCPKG_ORT)
    target_include_directories(Vokonote PRIVATE ${ORT_INCLUDES})
else()
    target_include_directories(Vokonote PRIVATE ${ORT_DIR}/include)
endif()
target_link_libraries(Vokonote PRIVATE wui_render_d2d ${ORT_LIB} shcore)
target_link_options(Vokonote PRIVATE
    "/MANIFESTINPUT:${CMAKE_CURRENT_SOURCE_DIR}/resources/app.manifest")

set(OUT "$<TARGET_FILE_DIR:Vokonote>")
# WAML 内嵌在 exe 资源里，不需要随程序分发。
# CPU EP 不加载 onnxruntime_providers_shared.dll（只有多 EP 共享代码时才需要）。
if(NOT USE_VCPKG_ORT)
    add_custom_command(TARGET Vokonote POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ORT_DIR}/lib/onnxruntime.dll" "${OUT}")
endif()
add_custom_command(TARGET Vokonote POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/diag.ps1" "${OUT}")
add_custom_command(TARGET Vokonote POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/resources/moonshine_vocab.tsv" "${OUT}")
# Only the files the C++ runtime actually opens are shipped. Tokenizer sources
# (source.spm / vocab.json / tokenizer.json, etc.) are build-time inputs for
# tools/make_vocab.py and stay in the developer's models/ tree.
set(RUNTIME_MODEL_FILES
    MoonshineStreamingMedium/encoder_model_quantized.onnx
    MoonshineStreamingMedium/decoder_model_merged_quantized.onnx
    silero-vad-onnx/silero_vad.onnx
    opus-mt-en-zh-onnx/onnx/encoder_model.onnx
    opus-mt-en-zh-onnx/onnx/decoder_model_merged.onnx
    opus-mt-en-zh-onnx/source_vocab.tsv
    opus-mt-en-zh-onnx/target_vocab.tsv
)
foreach(rel IN LISTS RUNTIME_MODEL_FILES)
    get_filename_component(subdir "${rel}" DIRECTORY)
    add_custom_command(TARGET Vokonote POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${OUT}/models/${subdir}")
    add_custom_command(TARGET Vokonote POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/models/${rel}" "${OUT}/models/${rel}")
endforeach()
# Diagnostic audio: the "测试音频" button plays this through the real pipeline.
add_custom_command(TARGET Vokonote POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/models/test_output.wav" "${OUT}/models/test_output.wav")

# Dev-only console harness for verifying ASR + translation without a microphone.
add_executable(PipelineTest
    tools/PipelineTest.cpp
    src/audio_source.cpp
    src/engine.cpp
    src/moonshine.cpp
    src/translator.cpp
    src/tokenizer.cpp
    src/onnx_model.cpp
    src/vad.cpp
    src/util.cpp
)
target_include_directories(PipelineTest PRIVATE src)
if(USE_VCPKG_ORT)
    target_include_directories(PipelineTest PRIVATE ${ORT_INCLUDES})
else()
    target_include_directories(PipelineTest PRIVATE ${ORT_DIR}/include)
endif()
target_link_libraries(PipelineTest PRIVATE ${ORT_LIB} ole32)
if(NOT USE_VCPKG_ORT)
    add_custom_command(TARGET PipelineTest POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ORT_DIR}/lib/onnxruntime.dll" "$<TARGET_FILE_DIR:PipelineTest>")
endif()

# 独立诊断程序：0xc0000142 发生在 DLL 初始化阶段，早于 Vokonote 的日志，
# 需要这个控制台程序把系统信息、依赖加载结果和目标进程退出码写进日志。
add_executable(VokonoteDiag tools/Diag.cpp)
