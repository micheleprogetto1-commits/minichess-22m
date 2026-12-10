cmake_minimum_required(VERSION 3.24)
project(minichess_uci LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

set(ORT_VERSION "1.32.0" CACHE STRING "ONNX Runtime GPU Windows version (CUDA 13 + cuDNN 9)")
set(ORT_NUGET_URL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/${ORT_VERSION}/microsoft.ml.onnxruntime.gpu.windows.${ORT_VERSION}.nupkg")

message(STATUS "Fetching ONNX Runtime GPU Windows v${ORT_VERSION} (CUDA/TensorRT EP)...")
FetchContent_Declare(
    onnxruntime_gpu
    URL "${ORT_NUGET_URL}"
    DOWNLOAD_NAME "onnxruntime-win-x64-gpu-${ORT_VERSION}.zip"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(onnxruntime_gpu)

if(EXISTS "${onnxruntime_gpu_SOURCE_DIR}/buildTransitive/native/include/onnxruntime_cxx_api.h")
    set(ORT_INCLUDE_DIR "${onnxruntime_gpu_SOURCE_DIR}/buildTransitive/native/include")
elseif(EXISTS "${onnxruntime_gpu_SOURCE_DIR}/build/native/include/onnxruntime_cxx_api.h")
    set(ORT_INCLUDE_DIR "${onnxruntime_gpu_SOURCE_DIR}/build/native/include")
else()
    set(ORT_INCLUDE_DIR "${onnxruntime_gpu_SOURCE_DIR}/include")
endif()
set(ORT_LIB_DIR "${onnxruntime_gpu_SOURCE_DIR}/runtimes/win-x64/native")

if(NOT EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "onnxruntime_cxx_api.h non trovato in ${ORT_INCLUDE_DIR}")
endif()
if(NOT EXISTS "${ORT_LIB_DIR}/onnxruntime.lib")
    message(FATAL_ERROR "onnxruntime.lib non trovato in ${ORT_LIB_DIR}")
endif()

# Nota: tbprobe.c include direttamente "tbchess.c"; manteniamo tbchess.c tracciato
# nel target CMake come HEADER_FILE_ONLY e compiliamo tbprobe.c come C puro.
set_source_files_properties(third_party/fathom/tbprobe.c PROPERTIES LANGUAGE C)
set_source_files_properties(third_party/fathom/tbchess.c PROPERTIES LANGUAGE C HEADER_FILE_ONLY TRUE)

add_executable(minichess_uci
    main.cpp
    chess.hpp
    third_party/fathom/tbprobe.c
    third_party/fathom/tbchess.c
)

target_include_directories(minichess_uci PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/fathom"
    "${ORT_INCLUDE_DIR}"
)

target_link_libraries(minichess_uci PRIVATE
    "${ORT_LIB_DIR}/onnxruntime.lib"
)

if(MSVC)
    target_compile_definitions(minichess_uci PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    target_compile_options(minichess_uci PRIVATE
        /W3
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
        /utf-8
        $<$<CONFIG:Release>:/O2 /Oi /Ot /GL /arch:AVX2 /DNDEBUG /fp:fast>
    )
    target_link_options(minichess_uci PRIVATE
        $<$<CONFIG:Release>:/LTCG /OPT:REF /OPT:ICF>
    )
endif()

# Posiziona minichess_uci.exe direttamente in engine_native/
set_target_properties(minichess_uci PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_CURRENT_SOURCE_DIR}"
)

file(GLOB ORT_DLLS "${ORT_LIB_DIR}/*.dll")
foreach(DLL_FILE IN LISTS ORT_DLLS)
    add_custom_command(TARGET minichess_uci POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${DLL_FILE}"
            "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Copia DLL ONNX Runtime GPU: ${DLL_FILE}"
    )
endforeach()
