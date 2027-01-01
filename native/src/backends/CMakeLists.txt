cmake_minimum_required(VERSION 3.24)

project(atelier_engines_backends LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(ENGINE_PROJECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(ENGINE_RUNTIME "${ENGINE_PROJECT_ROOT}/runtime/bin" CACHE PATH "New bridge DLL output directory")
set(ENGINE_DEPENDENCIES "" CACHE PATH "Root containing prebuilt upstream libraries and headers")
if(NOT ENGINE_DEPENDENCIES)
    message(FATAL_ERROR "Set ENGINE_DEPENDENCIES to the upstream dependency bundle")
endif()
set(ENGINE_CPP_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}")

set(LLAMA_ROOT "${ENGINE_DEPENDENCIES}/third_party/src/llama.cpp-master")
set(LLAMA_BUILD "${ENGINE_DEPENDENCIES}/build/llama")
option(ENGINE_LLAMA_CUDA "Link the prebuilt CUDA llama.cpp libraries from build/llama-cuda" OFF)
set(LLAMA_LINK_BUILD "${LLAMA_BUILD}")
if(ENGINE_LLAMA_CUDA)
    set(LLAMA_LINK_BUILD "${ENGINE_DEPENDENCIES}/build/llama-cuda")
    if(NOT DEFINED ENGINE_CUDA_LIB_DIR)
        if(DEFINED ENV{CUDA_PATH})
            set(ENGINE_CUDA_LIB_DIR "$ENV{CUDA_PATH}/lib/x64")
        else()
            message(FATAL_ERROR "ENGINE_LLAMA_CUDA=ON requires -DENGINE_CUDA_LIB_DIR=<CUDA lib/x64>")
        endif()
    endif()
endif()
set(WHISPER_ROOT "${ENGINE_DEPENDENCIES}/third_party/src/whisper.cpp-master")
set(WHISPER_BUILD "${ENGINE_DEPENDENCIES}/build/whisper")
set(SD_ROOT "${ENGINE_DEPENDENCIES}/third_party/src/stable-diffusion.cpp-master")
set(SD_BUILD "${ENGINE_DEPENDENCIES}/build/stable-diffusion")
set(AUDIO_ROOT "${ENGINE_DEPENDENCIES}/third_party/src/audio.cpp-main")
set(AUDIO_BUILD "${ENGINE_DEPENDENCIES}/build/audio")
set(VISP_ROOT "${ENGINE_DEPENDENCIES}/third_party/src/visioncpp-release")
set(ORT_ROOT "${ENGINE_DEPENDENCIES}/third_party/src/onnxruntime-win-x64-1.32.0")

file(MAKE_DIRECTORY "${ENGINE_RUNTIME}")

function(engine_bridge_common target)
    target_include_directories(${target} PRIVATE "${ENGINE_CPP_INCLUDE}")
    target_compile_options(${target} PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/utf-8 /EHsc /W3 /MP>
    )
    target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    set_target_properties(${target} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${ENGINE_RUNTIME}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${ENGINE_RUNTIME}"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${ENGINE_RUNTIME}"
        PDB_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/pdb"
    )
endfunction()

# ---------------- llama.cpp ----------------
add_library(atelier_backend_llama SHARED llama/bridge.cpp)
engine_bridge_common(atelier_backend_llama)
target_include_directories(atelier_backend_llama PRIVATE
    "${LLAMA_ROOT}/include"
    "${LLAMA_ROOT}/ggml/include"
)
target_link_libraries(atelier_backend_llama PRIVATE
    "${LLAMA_LINK_BUILD}/src/Release/llama.lib"
    "${LLAMA_LINK_BUILD}/ggml/src/Release/ggml.lib"
    "${LLAMA_LINK_BUILD}/ggml/src/Release/ggml-base.lib"
    "${LLAMA_LINK_BUILD}/ggml/src/Release/ggml-cpu.lib"
    ws2_32 advapi32 shell32
)
if(ENGINE_LLAMA_CUDA)
    target_link_libraries(atelier_backend_llama PRIVATE
        "${LLAMA_LINK_BUILD}/ggml/src/ggml-cuda/Release/ggml-cuda.lib"
        "${ENGINE_CUDA_LIB_DIR}/cublas.lib"
        "${ENGINE_CUDA_LIB_DIR}/cublasLt.lib"
        "${ENGINE_CUDA_LIB_DIR}/cudart.lib"
        "${ENGINE_CUDA_LIB_DIR}/cuda.lib"
    )
endif()

# ---------------- whisper.cpp ----------------
add_library(atelier_backend_whisper SHARED whisper/bridge.cpp)
engine_bridge_common(atelier_backend_whisper)
target_include_directories(atelier_backend_whisper PRIVATE
    "${WHISPER_ROOT}/include"
    "${WHISPER_ROOT}/ggml/include"
)
target_link_libraries(atelier_backend_whisper PRIVATE
    "${WHISPER_BUILD}/src/Release/whisper.lib"
    "${WHISPER_BUILD}/ggml/src/Release/ggml.lib"
    "${WHISPER_BUILD}/ggml/src/Release/ggml-base.lib"
    "${WHISPER_BUILD}/ggml/src/Release/ggml-cpu.lib"
    ws2_32 advapi32 shell32
)

# ---------------- stable-diffusion.cpp ----------------
add_library(atelier_backend_stable_diffusion SHARED diffusion/bridge.cpp)
engine_bridge_common(atelier_backend_stable_diffusion)
target_include_directories(atelier_backend_stable_diffusion PRIVATE
    "${SD_ROOT}/include"
    "${SD_ROOT}/ggml/include"
)
target_link_libraries(atelier_backend_stable_diffusion PRIVATE
    "${SD_BUILD}/Release/stable-diffusion.lib"
    "${SD_BUILD}/ggml/src/Release/ggml.lib"
    "${SD_BUILD}/ggml/src/Release/ggml-base.lib"
    "${SD_BUILD}/ggml/src/Release/ggml-cpu.lib"
    "${SD_BUILD}/thirdparty/onig.dir/Release/onig.lib"
    "${SD_BUILD}/thirdparty/sd-utf8proc.dir/Release/sd-utf8proc.lib"
    "${SD_BUILD}/thirdparty/zip.dir/Release/zip.lib"
    ws2_32 advapi32 shell32 userenv
)

# ---------------- audio.cpp ----------------
add_library(atelier_backend_audio SHARED audio/bridge.cpp)
engine_bridge_common(atelier_backend_audio)
target_compile_definitions(atelier_backend_audio PRIVATE AUDIOCPP_USE_DLL)
target_include_directories(atelier_backend_audio PRIVATE "${AUDIO_ROOT}/include")
target_link_libraries(atelier_backend_audio PRIVATE
    "${AUDIO_BUILD}/bin/Release/audiocpp.lib"
)

# ---------------- vision.cpp ----------------
list(APPEND CMAKE_PREFIX_PATH "${VISP_ROOT}")
include(CMakeFindDependencyMacro)
find_package(visioncpp CONFIG REQUIRED)
add_library(atelier_backend_vision SHARED vision/bridge.cpp)
engine_bridge_common(atelier_backend_vision)
target_link_libraries(atelier_backend_vision PRIVATE visioncpp)

# ---------------- ONNX Runtime ----------------
add_library(atelier_backend_onnx SHARED onnx/bridge.cpp)
engine_bridge_common(atelier_backend_onnx)
target_include_directories(atelier_backend_onnx PRIVATE "${ORT_ROOT}/include")
target_link_libraries(atelier_backend_onnx PRIVATE "${ORT_ROOT}/lib/onnxruntime.lib")
