cmake_minimum_required(VERSION 3.25.2)
project(mastermind)

# Plain command-line configures get no build type, which means no optimization. Default to Release.
get_property(IS_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if (NOT IS_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif ()

execute_process(
        COMMAND git rev-parse --abbrev-ref HEAD
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE GIT_BRANCH
        OUTPUT_STRIP_TRAILING_WHITESPACE
)

execute_process(
        COMMAND git log -1 --format=%h
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE GIT_COMMIT_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
)

execute_process(
        COMMAND git log -1 --format=%cd --date=iso
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE GIT_COMMIT_DATE
        OUTPUT_STRIP_TRAILING_WHITESPACE
)

configure_file(
        "${PROJECT_SOURCE_DIR}/mastermind_config.h.in"
        "${PROJECT_SOURCE_DIR}/mastermind_config.h"
)

set(MASTERMIND_SOURCES_LIST
        ${PROJECT_SOURCE_DIR}/main.cpp
        ${PROJECT_SOURCE_DIR}/score.cpp
        ${PROJECT_SOURCE_DIR}/utils.cpp
        )

add_executable(mastermind ${MASTERMIND_SOURCES_LIST})
target_include_directories(mastermind PRIVATE ${PROJECT_SOURCE_DIR})
set_target_properties(mastermind PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        )
target_compile_options(mastermind PRIVATE
        -march=native
        -fno-omit-frame-pointer
        )

# https://github.com/anrieff/libcpuid to get CPU info like number of processors, L1 cache size, etc.
# On Ubuntu: sudo apt install cpuidtool libcpuid15 libcpuid-dev
# Only used on Linux; macOS gets the same info from sysctl.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_library(LIBCPUID_LIBRARY NAMES cpuid)
    find_path(LIBCPUID_INCLUDE_DIR NAMES libcpuid)
    include(FindPackageHandleStandardArgs)
    find_package_handle_standard_args(LIBCPUID
            FOUND_VAR LIBCPUID_FOUND
            REQUIRED_VARS LIBCPUID_LIBRARY LIBCPUID_INCLUDE_DIR
            )
    if (LIBCPUID_FOUND AND NOT TARGET LIBCPUID)
        add_library(LIBCPUID UNKNOWN IMPORTED)
        set_target_properties(LIBCPUID PROPERTIES
                IMPORTED_LOCATION "${LIBCPUID_LIBRARY}"
                INTERFACE_INCLUDE_DIRECTORIES "${LIBCPUID_INCLUDE_DIR}/libcpuid"
                )
        target_link_libraries(mastermind PUBLIC LIBCPUID)
    endif ()
endif ()

include(FetchContent)

# Older releases declare cmake_minimum_required(VERSION 3.1), which CMake 4 (bundled with CLion) rejects.
FetchContent_Declare(json
        URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
        URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
        )
FetchContent_MakeAvailable(json)
target_link_libraries(mastermind PRIVATE nlohmann_json::nlohmann_json)

include(CheckLanguage)
check_language(CUDA)

if (CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set_source_files_properties(${MASTERMIND_SOURCES_LIST} PROPERTIES LANGUAGE CUDA)
    # Built for compute capability 8.9 (RTX 4090) only. Use "86" for Ampere (RTX 3070/3090), or "86;89" for both.
    # This overrides CMAKE_CUDA_ARCHITECTURES, which CMake caches as nvcc's default.
    set_target_properties(mastermind PROPERTIES
            CXX_STANDARD 20
            CUDA_STANDARD 20
            CUDA_STANDARD_REQUIRED ON
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_ARCHITECTURES "89")
    target_compile_options(mastermind PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
            --generate-line-info
            --use_fast_math
            --relocatable-device-code=true
            --default-stream per-thread
            -fno-omit-frame-pointer
            --extended-lambda
            -dc
            --std=c++20
            --forward-unknown-to-host-compiler -march=native
            >)
endif ()
