cmake_minimum_required(VERSION 3.21)

project(ncnn_moe_runtime VERSION 0.1.0 LANGUAGES CXX)

# ==============================================================================
# Build options
# ==============================================================================
# NCNN_MOE_USE_* requests backends; NCNN_MOE_WITH_* records capabilities.
option(NCNN_BUILD_MOE_RUNTIME "Build the ncnn MoE transformer runtime" ON)
option(NCNN_MOE_BUILD_TESTS "Build ncnn_moe tests" ON)
option(NCNN_MOE_BUILD_EXAMPLES "Build ncnn_moe examples" ON)
option(NCNN_MOE_BUILD_VISION "Build image and video encoders and the visual decoder" ON)
option(NCNN_MOE_BUILD_AUDIO "Build the audio encoder" ON)
option(NCNN_MOE_ENABLE_MSVC_MP "Enable MSVC multiprocessor compilation" ON)
option(NCNN_MOE_ENABLE_LTO "Enable Release LTO (smaller worker, much larger static .lib)" OFF)
option(NCNN_MOE_SIZE_OPTIMIZE_COLD_PATHS "Compile loading, planning and worker code for size in Release" ON)
set(NCNN_MOE_OPT_LEVEL "O3" CACHE STRING "Release optimization level: O0, O1, O2, O3, or Os")
# Optional CPU ISA extensions. Disable these for portable/minimal builds; the
# runtime selector falls back to scalar kernels when they are off.
option(NCNN_MOE_ENABLE_X86_SIMD "Build optional AVX2/AVX512 x86 kernels" ON)
option(NCNN_MOE_ENABLE_ARM_SVE2 "Build optional ARM SVE2 MXFP4 kernels" ON)
option(NCNN_MOE_ENABLE_OPENMP "Enable OpenMP CPU parallelism when the toolchain provides it" ON)
set(NCNN_MOE_USE_VULKAN_DEFAULT ON)
option(NCNN_MOE_USE_VULKAN "Build ncnn with Vulkan support" ${NCNN_MOE_USE_VULKAN_DEFAULT})

string(TOUPPER "${NCNN_MOE_OPT_LEVEL}" _NCNN_MOE_OPT_LEVEL)
if(_NCNN_MOE_OPT_LEVEL MATCHES "^[0123]$")
    set(NCNN_MOE_OPT_LEVEL "O${_NCNN_MOE_OPT_LEVEL}")
elseif(_NCNN_MOE_OPT_LEVEL STREQUAL "S")
    set(NCNN_MOE_OPT_LEVEL "Os")
elseif(_NCNN_MOE_OPT_LEVEL MATCHES "^O[0123]$")
    set(NCNN_MOE_OPT_LEVEL "${_NCNN_MOE_OPT_LEVEL}")
elseif(_NCNN_MOE_OPT_LEVEL STREQUAL "OS")
    set(NCNN_MOE_OPT_LEVEL "Os")
else()
    message(FATAL_ERROR "NCNN_MOE_OPT_LEVEL must be O0, O1, O2, O3, or Os (got: ${NCNN_MOE_OPT_LEVEL})")
endif()
set(NCNN_MOE_OPT_LEVEL "${NCNN_MOE_OPT_LEVEL}" CACHE STRING "Release optimization level: O0, O1, O2, O3, or Os" FORCE)
set_property(CACHE NCNN_MOE_OPT_LEVEL PROPERTY STRINGS O0 O1 O2 O3 Os)

include(GNUInstallDirs)

# Keep Release artifacts small without changing -O level: one section per
# function/data plus LTO lets the linker drop unreferenced operator paths.
function(ncnn_moe_optimize_target target)
    if(NOT TARGET ${target})
        return()
    endif()
    if(MSVC)
        if(NCNN_MOE_OPT_LEVEL STREQUAL "O0")
            target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:/Od>)
        elseif(NCNN_MOE_OPT_LEVEL STREQUAL "O1")
            target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:/O1>)
        elseif(NCNN_MOE_OPT_LEVEL STREQUAL "O2")
            target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:/O2>)
        elseif(NCNN_MOE_OPT_LEVEL STREQUAL "O3")
            # /Ob3 and /Ot are the closest MSVC equivalent of -O3.
            target_compile_options(${target} PRIVATE
                $<$<CONFIG:Release>:/O2>
                $<$<CONFIG:Release>:/Ob3>
                $<$<CONFIG:Release>:/Ot>)
        else()
            target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:/O1>)
        endif()
        target_compile_options(${target} PRIVATE
            $<$<CONFIG:Release>:/Gy>
            $<$<CONFIG:Release>:/Gw>)
        target_link_options(${target} PRIVATE
            $<$<CONFIG:Release>:/OPT:REF>
            $<$<CONFIG:Release>:/OPT:ICF>)
    else()
        if(NCNN_MOE_OPT_LEVEL STREQUAL "O0")
            target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:-O0>)
        elseif(NCNN_MOE_OPT_LEVEL STREQUAL "O1")
            target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:-O1>)
        elseif(NCNN_MOE_OPT_LEVEL STREQUAL "O2")
            target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:-O2>)
        elseif(NCNN_MOE_OPT_LEVEL STREQUAL "O3")
            target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:-O3>)
        else()
            target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:-Os>)
        endif()
        target_compile_options(${target} PRIVATE
            $<$<CONFIG:Release>:-ffunction-sections>
            $<$<CONFIG:Release>:-fdata-sections>)
        if(APPLE)
            target_link_options(${target} PRIVATE $<$<CONFIG:Release>:-Wl,-dead_strip>)
        elseif(UNIX)
            target_link_options(${target} PRIVATE $<$<CONFIG:Release>:-Wl,--gc-sections>)
        endif()
    endif()
    if(NCNN_MOE_ENABLE_LTO)
        if(NOT DEFINED NCNN_MOE_IPO_SUPPORTED)
            include(CheckIPOSupported)
            check_ipo_supported(RESULT NCNN_MOE_IPO_SUPPORTED
                OUTPUT NCNN_MOE_IPO_ERROR LANGUAGES CXX)
            set(NCNN_MOE_IPO_SUPPORTED ${NCNN_MOE_IPO_SUPPORTED} CACHE INTERNAL
                "ncnn_moe toolchain LTO support")
        endif()
        if(NCNN_MOE_IPO_SUPPORTED)
            set_property(TARGET ${target} PROPERTY
                INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
        endif()
    endif()
endfunction()

if(MSVC)
    # Set CRT and link policy before creating runtime/ncnn targets.
    include(third_party/Mile.Windows.UniCrt/Mile.Windows.UniCrt.cmake)
endif()

if(MSVC AND NCNN_MOE_ENABLE_MSVC_MP)
    add_compile_options(/MP)
endif()

if(NOT NCNN_BUILD_MOE_RUNTIME)
    return()
endif()

# ==============================================================================
# Runtime library
# ==============================================================================
# Runtime sources (Vulkan backend or stub.cpp is attached after NCNN_MOE_WITH_VULKAN resolves).
set(NCNN_MOE_SOURCES
    src/backends/capabilities.cpp
    src/backends/dispatch.cpp
    src/backends/vulkan/expert/host_offload.cpp
    src/backends/vulkan/layer/qsalayout.cpp
    # Execution
    src/engine/cpu.cpp
    src/engine/executor.cpp
    src/engine/executor_speculative.cpp
    src/engine/expert.cpp
    src/engine/expertbackend.cpp
    src/engine/generator.cpp
    src/engine/memorysnapshot.cpp
    src/engine/modelloader.cpp
    src/engine/platform.cpp
    src/engine/runtime.cpp
    src/engine/sampler.cpp
    src/engine/scheduler.cpp
    src/engine/session.cpp
    # Graph
    src/graph/compiler.cpp
    src/graph/compiler_attention.cpp
    src/graph/compiler_ffn.cpp
    src/graph/compiler_speculative.cpp
    src/graph/graphmemory.cpp
    src/graph/memoryplan.cpp
    src/graph/resourceplan.cpp
    src/engine/graphresources.cpp
    src/graph/router.cpp
    # Kernels
    src/kernels/attention.cpp
    src/kernels/attention_sdpa.cpp
    src/kernels/bfloat16.cpp
    src/kernels/float8.cpp
    src/kernels/gateddeltanet.cpp
    src/kernels/mamba2.cpp
    src/kernels/gatedresidual.cpp
    src/kernels/hyperconnection.cpp
    src/kernels/latentattention.cpp
    src/kernels/mxfp4.cpp
    src/kernels/ops.cpp
    src/kernels/activation.cpp
    src/kernels/norm.cpp
    src/kernels/embedding.cpp
    src/kernels/linear.cpp
    src/kernels/float8_ops.cpp
    src/kernels/fused.cpp
    src/kernels/mxfp4_experts.cpp
    src/kernels/ple.cpp
    src/kernels/qnk.cpp
    src/kernels/qnk_format.cpp
    src/kernels/int4.cpp
    src/kernels/statecache.cpp
    src/kernels/vector.cpp
    src/kernels/cpu/cpu_dispatch.cpp
    src/kernels/cpu/ncnn/ncnn_macro.cpp
    src/kernels/cpu/scalar/vector_scalar.cpp
    src/kernels/cpu/scalar/bfloat16_scalar.cpp
    src/kernels/cpu/scalar/float8_scalar.cpp
    src/kernels/cpu/scalar/mxfp4_scalar.cpp
    src/kernels/cpu/scalar/qnk_scalar.cpp
    src/kernels/cpu/x86/register_x86.cpp
    src/kernels/cpu/arm/register_arm.cpp
    # Models and package I/O
    src/models/modeladapter.cpp
    src/models/modeladapter_gptoss.cpp
    src/models/modeladapter_deepseekv4.cpp
    src/models/modeladapter_gemma4.cpp
    src/models/modeladapter_qwen3.cpp
    src/models/modeladapter_qwen3_5.cpp
    src/models/modeladapter_qwen4exp.cpp
    src/models/modeladapter_phimoe.cpp
    src/models/modeladapter_ling.cpp
    src/models/modeladapter_nemotronh.cpp
    src/models/safetensors.cpp
    src/models/gguf.cpp
    src/models/ggufmodel.cpp
    src/models/ggufmodel_gptoss.cpp
    src/models/ggufmodel_qwen.cpp
    src/models/ggufmodel_qwen3.cpp
    src/models/tokenizer.cpp
    # Storage
    src/storage/expertcache.cpp
    src/storage/expertresidency.cpp
    src/storage/expertcache_victim.cpp
    src/storage/filepath.cpp
    src/storage/mappedfile.cpp
    src/storage/weightstore.cpp
)

add_library(ncnn_moe STATIC ${NCNN_MOE_SOURCES})
ncnn_moe_optimize_target(ncnn_moe)

# Optimize the worker protocol, loading and memory planning for size.
# Keep the execution engine and kernels at the target's Release optimization.
if(NCNN_MOE_SIZE_OPTIMIZE_COLD_PATHS AND NOT NCNN_MOE_OPT_LEVEL STREQUAL "O0")
    set(NCNN_MOE_COLD_SOURCES
        examples/ncnn_moe_worker.cpp
        src/backends/vulkan/net/memory.cpp
        src/engine/memorysnapshot.cpp
        src/engine/modelloader.cpp
        src/engine/runtime.cpp
        src/graph/compiler.cpp
        src/graph/compiler_attention.cpp
        src/graph/compiler_ffn.cpp
        src/graph/compiler_speculative.cpp
        src/graph/graphmemory.cpp
        src/graph/memoryplan.cpp
        src/graph/resourceplan.cpp
        src/models/gguf.cpp
        src/models/ggufmodel.cpp
        src/models/ggufmodel_gptoss.cpp
        src/models/ggufmodel_qwen.cpp
        src/models/ggufmodel_qwen3.cpp
        src/models/modeladapter.cpp
        src/models/modeladapter_deepseekv4.cpp
        src/models/modeladapter_gemma4.cpp
        src/models/modeladapter_gptoss.cpp
        src/models/modeladapter_ling.cpp
        src/models/modeladapter_nemotronh.cpp
        src/models/modeladapter_phimoe.cpp
        src/models/modeladapter_qwen3.cpp
        src/models/modeladapter_qwen3_5.cpp
        src/models/modeladapter_qwen4exp.cpp
        src/models/safetensors.cpp
        src/models/tokenizer.cpp
        src/storage/mappedfile.cpp
        src/storage/weightstore.cpp
    )
    if(MSVC)
        set(_ncnn_moe_cold_size_option "$<$<CONFIG:Release>:/Os>")
    else()
        set(_ncnn_moe_cold_size_option "$<$<CONFIG:Release>:-Os>")
    endif()
    set_property(SOURCE ${NCNN_MOE_COLD_SOURCES} APPEND PROPERTY
        COMPILE_OPTIONS ${_ncnn_moe_cold_size_option})
endif()
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" FILES ${NCNN_MOE_SOURCES})

if(MSVC)
    # Preserve UTF-8 tokenizer literals.
    set_property(SOURCE src/models/tokenizer.cpp tests/test_tokenizer.cpp APPEND PROPERTY COMPILE_OPTIONS /utf-8)
endif()
install(FILES src/models/unicode.LICENSE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/ncnn-moe-runtime/licenses)

if(APPLE)
    # Static SDK consumers also need the Accelerate link dependency.
    target_link_libraries(ncnn_moe PRIVATE "-framework Accelerate")
endif()

# ==============================================================================
# Architecture-specific compilation
# ==============================================================================
# Keep ISA flags local so baseline code remains portable.
function(ncnn_moe_add_cpu_isa_sources)
    cmake_parse_arguments(ARG "" "TARGET;ISA" "SOURCES" ${ARGN})
    if(NOT ARG_TARGET OR NOT ARG_ISA OR NOT ARG_SOURCES)
        message(FATAL_ERROR "ncnn_moe_add_cpu_isa_sources requires TARGET, ISA, and SOURCES")
    endif()

    set(_has_x86 OFF)
    set(_has_arm64 OFF)
    set(_is_apple_universal OFF)
    if(APPLE AND CMAKE_OSX_ARCHITECTURES)
        list(LENGTH CMAKE_OSX_ARCHITECTURES _osx_arch_count)
        if(_osx_arch_count GREATER 1)
            set(_is_apple_universal ON)
        endif()
        foreach(_arch IN LISTS CMAKE_OSX_ARCHITECTURES)
            if(_arch MATCHES "^(x86_64|AMD64|amd64|X86|x86|x64|i[3-6]86)$")
                set(_has_x86 ON)
            elseif(_arch MATCHES "^(aarch64|arm64|ARM64)$")
                set(_has_arm64 ON)
            endif()
        endforeach()
    else()
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|X86|x86|x64|i[3-6]86)$"
           OR CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(x86_64|AMD64|amd64|X86|x86|x64|i[3-6]86)$")
            set(_has_x86 ON)
        endif()
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$"
           OR CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(aarch64|arm64|ARM64)$")
            set(_has_arm64 ON)
        endif()
    endif()

    if(ARG_ISA STREQUAL "AVX2" OR ARG_ISA STREQUAL "AVX512")
        if(NOT NCNN_MOE_ENABLE_X86_SIMD OR NOT _has_x86)
            return()
        endif()
        target_sources(${ARG_TARGET} PRIVATE ${ARG_SOURCES})
        source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" FILES ${ARG_SOURCES})
        if(MSVC)
            if(ARG_ISA STREQUAL "AVX2")
                set_source_files_properties(${ARG_SOURCES} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
            else()
                set_source_files_properties(${ARG_SOURCES} PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
            endif()
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT _is_apple_universal)
            if(ARG_ISA STREQUAL "AVX2")
                set_source_files_properties(${ARG_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
            else()
                set_source_files_properties(${ARG_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl")
            endif()
        endif()
    elseif(ARG_ISA STREQUAL "ARM_NEON")
        if(NOT _has_arm64)
            return()
        endif()
        target_sources(${ARG_TARGET} PRIVATE ${ARG_SOURCES})
        source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" FILES ${ARG_SOURCES})
    elseif(ARG_ISA MATCHES "^ARM_(FP16|DOTPROD|BF16|I8MM|SVE2)$")
        if(NOT _has_arm64 OR MSVC
           OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            return()
        endif()
        if(ARG_ISA STREQUAL "ARM_SVE2" AND NOT NCNN_MOE_ENABLE_ARM_SVE2)
            return()
        endif()
        if(ARG_ISA STREQUAL "ARM_FP16")
            set(_arm_flag "-march=armv8.2-a+fp16")
        elseif(ARG_ISA STREQUAL "ARM_DOTPROD")
            set(_arm_flag "-march=armv8.2-a+dotprod")
        elseif(ARG_ISA STREQUAL "ARM_BF16")
            set(_arm_flag "-march=armv8.6-a+bf16")
        elseif(ARG_ISA STREQUAL "ARM_I8MM")
            set(_arm_flag "-march=armv8.6-a+dotprod+i8mm")
        else()
            set(_arm_flag "-march=armv8.2-a+sve2")
        endif()
        include(CheckCXXCompilerFlag)
        if(_is_apple_universal)
            check_cxx_compiler_flag("-Xarch_arm64 ${_arm_flag}" NCNN_MOE_HAS_${ARG_ISA}_UNI)
            if(NCNN_MOE_HAS_${ARG_ISA}_UNI)
                target_sources(${ARG_TARGET} PRIVATE ${ARG_SOURCES})
                source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" FILES ${ARG_SOURCES})
                set_source_files_properties(${ARG_SOURCES} PROPERTIES
                    COMPILE_OPTIONS "SHELL:-Xarch_arm64 ${_arm_flag};SHELL:-Xarch_arm64 -fno-lto")
                target_compile_definitions(${ARG_TARGET} PRIVATE NCNN_MOE_${ARG_ISA}_KERNEL=1)
            endif()
        else()
            check_cxx_compiler_flag("${_arm_flag}" NCNN_MOE_HAS_${ARG_ISA})
            if(NCNN_MOE_HAS_${ARG_ISA})
                target_sources(${ARG_TARGET} PRIVATE ${ARG_SOURCES})
                source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" FILES ${ARG_SOURCES})
                set_source_files_properties(${ARG_SOURCES} PROPERTIES
                    COMPILE_OPTIONS "${_arm_flag};-fno-lto")
                target_compile_definitions(${ARG_TARGET} PRIVATE NCNN_MOE_${ARG_ISA}_KERNEL=1)
            endif()
        endif()
    else()
        message(FATAL_ERROR "Unsupported ISA '${ARG_ISA}' in ncnn_moe_add_cpu_isa_sources")
    endif()
endfunction()

ncnn_moe_add_cpu_isa_sources(
    TARGET ncnn_moe
    ISA AVX2
    SOURCES
        src/kernels/cpu/x86/vector_avx2.cpp
        src/kernels/cpu/x86/bfloat16_avx2.cpp
        src/kernels/cpu/x86/float8_avx2.cpp
        src/kernels/cpu/x86/mxfp4_avx2.cpp
        src/kernels/cpu/x86/qnk_avx2.cpp
)
ncnn_moe_add_cpu_isa_sources(
    TARGET ncnn_moe
    ISA AVX512
    SOURCES
        src/kernels/cpu/x86/vector_avx512.cpp
        src/kernels/cpu/x86/bfloat16_avx512.cpp
        src/kernels/cpu/x86/float8_avx512.cpp
        src/kernels/cpu/x86/mxfp4_avx512.cpp
        src/kernels/cpu/x86/qnk_avx512.cpp
)
ncnn_moe_add_cpu_isa_sources(
    TARGET ncnn_moe
    ISA ARM_NEON
    SOURCES
        src/kernels/cpu/arm/vector_neon.cpp
        src/kernels/cpu/arm/bfloat16_neon.cpp
        src/kernels/cpu/arm/mxfp4_neon.cpp
        src/kernels/cpu/arm/qnk_neon.cpp
)
ncnn_moe_add_cpu_isa_sources(
    TARGET ncnn_moe
    ISA ARM_FP16
    SOURCES src/kernels/cpu/arm/vector_neon_fp16.cpp
)
ncnn_moe_add_cpu_isa_sources(
    TARGET ncnn_moe
    ISA ARM_DOTPROD
    SOURCES src/kernels/cpu/arm/qnk_neon_dotprod.cpp
)
ncnn_moe_add_cpu_isa_sources(
    TARGET ncnn_moe
    ISA ARM_BF16
    SOURCES src/kernels/cpu/arm/bfloat16_neon_bf16.cpp
)
ncnn_moe_add_cpu_isa_sources(
    TARGET ncnn_moe
    ISA ARM_I8MM
    SOURCES src/kernels/cpu/arm/qnk_neon_i8mm.cpp
)
ncnn_moe_add_cpu_isa_sources(
    TARGET ncnn_moe
    ISA ARM_SVE2
    SOURCES src/kernels/cpu/arm/mxfp4_sve2.cpp
)

if(NCNN_MOE_ENABLE_X86_SIMD AND MSVC AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64")
    target_compile_definitions(ncnn_moe PRIVATE NCNN_MOE_X86_SIMD=1)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(NCNN_MOE_TARGET_HAS_X86 OFF)
    if(APPLE AND CMAKE_OSX_ARCHITECTURES)
        # Universal builds may include x86 on ARM hosts.
        foreach(NCNN_MOE_ARCH IN LISTS CMAKE_OSX_ARCHITECTURES)
            if(NCNN_MOE_ARCH MATCHES "^(x86_64|AMD64|amd64|X86|x86|x64|i[3-6]86)$")
                set(NCNN_MOE_TARGET_HAS_X86 ON)
            endif()
        endforeach()
    elseif(
        CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|X86|x86|x64|i[3-6]86)$"
        OR CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "^(x86_64|AMD64|amd64|X86|x86|x64|i[3-6]86)$"
    )
        set(NCNN_MOE_TARGET_HAS_X86 ON)
    endif()

    if(NCNN_MOE_TARGET_HAS_X86 AND NCNN_MOE_ENABLE_X86_SIMD)
        target_compile_definitions(ncnn_moe PRIVATE NCNN_MOE_X86_SIMD=1)
    endif()
endif()

# ==============================================================================
# Public target interface
# ==============================================================================
add_library(ncnn::moe_core ALIAS ncnn_moe)
set_target_properties(ncnn_moe PROPERTIES EXPORT_NAME moe_core)

target_compile_features(ncnn_moe PUBLIC cxx_std_11)
target_include_directories(ncnn_moe
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# --- OpenMP dependency --------------------------------------------------------
# Discover OpenMP before ncnn so both share the imported target.
set(NCNN_MOE_WITH_OPENMP OFF)
if(NCNN_MOE_ENABLE_OPENMP)
    include(cmake/ncnn_moe_openmp.cmake)
    if(TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(ncnn_moe PUBLIC OpenMP::OpenMP_CXX)
        set(NCNN_MOE_WITH_OPENMP ON)
        message(STATUS "ncnn_moe OpenMP expert parallelism enabled")
    else()
        message(STATUS "ncnn_moe OpenMP unavailable; expert groups use one CPU thread")
    endif()
else()
    message(STATUS "ncnn_moe OpenMP disabled by NCNN_MOE_ENABLE_OPENMP=OFF")
endif()

# ==============================================================================
# Bundled ncnn and Vulkan configuration
# ==============================================================================

set(NCNN_MOE_WITH_NCNN ON)
set(NCNN_MOE_WITH_VULKAN OFF)
if(APPLE)
    set(NCNN_MOE_MOLTENVK_LIBRARY "" CACHE FILEPATH
        "Path to libMoltenVK.dylib used by ncnn_moe on macOS")
endif()
if(APPLE AND NCNN_MOE_USE_VULKAN)
    message(STATUS
        "macOS Vulkan support uses MoltenVK. Build the bundled ncnn submodule "
        "with a local MoltenVK installation.")
    if(NOT NCNN_MOE_MOLTENVK_LIBRARY)
        set(_ncnn_moe_moltenvk_prefixes)
        if(DEFINED ENV{HOMEBREW_PREFIX})
            list(APPEND _ncnn_moe_moltenvk_prefixes "$ENV{HOMEBREW_PREFIX}/opt/molten-vk")
        endif()
        list(APPEND _ncnn_moe_moltenvk_prefixes
            "/opt/homebrew/opt/molten-vk"
            "/usr/local/opt/molten-vk"
        )
        find_library(_ncnn_moe_moltenvk_library
            NAMES MoltenVK
            HINTS ${_ncnn_moe_moltenvk_prefixes}
            PATH_SUFFIXES lib
            NO_DEFAULT_PATH
        )
        if(_ncnn_moe_moltenvk_library)
            set(NCNN_MOE_MOLTENVK_LIBRARY
                "${_ncnn_moe_moltenvk_library}"
                CACHE FILEPATH
                "Path to libMoltenVK.dylib used by ncnn_moe on macOS"
                FORCE
            )
        endif()
    endif()
    if(NOT NCNN_MOE_MOLTENVK_LIBRARY)
        message(FATAL_ERROR
            "macOS Vulkan requires libMoltenVK.dylib. Install MoltenVK or set "
            "-DNCNN_MOE_MOLTENVK_LIBRARY=/absolute/path/to/libMoltenVK.dylib.")
    endif()

    # ncnn simplevk uses this path for its Apple loader fallback.
    set(Vulkan_LIBRARY "${NCNN_MOE_MOLTENVK_LIBRARY}" CACHE FILEPATH
        "Vulkan loader library used by bundled ncnn" FORCE)
endif()
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn/CMakeLists.txt")
    message(FATAL_ERROR
        "Bundled ncnn is unavailable. Initialize the submodule with "
        "'git submodule update --init --recursive'.")
endif()

include(cmake/ncnn_moe_prepare_ncnn.cmake)
ncnn_moe_prepare_ncnn("${CMAKE_CURRENT_SOURCE_DIR}/third_party/ncnn"
    "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/third_party/patches/ncnn"
    NCNN_MOE_NCNN_SOURCE_DIR)

# Force runtime-owned options when reconfiguring an existing cache.
set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "Build ncnn benchmark")
# Runtime never uses ncnn's layer timing; keep the timestamp API and the
# string support it requires out of the build.
set(NCNN_BENCHMARK OFF CACHE BOOL "Build ncnn with benchmark timestamp support" FORCE)
set(NCNN_BUILD_TESTS OFF CACHE BOOL "Build ncnn tests")
set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "Build ncnn examples")
set(NCNN_BUILD_TOOLS OFF CACHE BOOL "Build ncnn tools")
set(NCNN_VULKAN ${NCNN_MOE_USE_VULKAN} CACHE BOOL "Build ncnn with Vulkan support" FORCE)
set(NCNN_BF16 ON CACHE BOOL "Build ncnn with bfloat16 support")
# Quantized runtime kernels do not use ncnn's INT8 operators.
set(NCNN_INT8 OFF CACHE BOOL "Build ncnn with int8 inference" FORCE)
# The runtime never loads or draws images; drop ncnn's pixel pipeline.
set(NCNN_PIXEL OFF CACHE BOOL "Build ncnn with image pixel conversion" FORCE)
set(NCNN_PIXEL_ROTATE OFF CACHE BOOL "Build ncnn with image pixel rotate" FORCE)
set(NCNN_PIXEL_AFFINE OFF CACHE BOOL "Build ncnn with image pixel affine" FORCE)
set(NCNN_PIXEL_DRAWING OFF CACHE BOOL "Build ncnn with image pixel drawing" FORCE)
# Runtime layers use numeric IDs and ParamDict entries, not text graphs.
set(NCNN_STRING OFF CACHE BOOL "Build ncnn with string support" FORCE)

# Disable unneeded upstream layers to keep the dependency small. Packing,
# Flatten and Softmax are instantiated by ncnn's Vulkan helpers; the other
# entries are created directly by the Vulkan operators. Cast is required by
# VkTransfer::record_upload, which converts FP32 host weights to FP16/BF16
# when the Vulkan option enables those storage formats.
set(NCNN_MOE_REQUIRED_LAYERS
    binaryop cast flatten gemm innerproduct layernorm packing permute reshape rmsnorm
    rotaryembed sdpa slice softmax swish)
file(STRINGS "${NCNN_MOE_NCNN_SOURCE_DIR}/src/CMakeLists.txt"
    NCNN_MOE_LAYER_DECLARATIONS REGEX [=[^ncnn_add_layer\(]=])
foreach(NCNN_MOE_LAYER_DECLARATION IN LISTS NCNN_MOE_LAYER_DECLARATIONS)
    string(REGEX MATCH [=[^ncnn_add_layer\(([A-Za-z0-9_]+)]=]
        NCNN_MOE_LAYER_MATCH "${NCNN_MOE_LAYER_DECLARATION}")
    string(TOLOWER "${CMAKE_MATCH_1}" NCNN_MOE_LAYER_NAME)
    if(NCNN_MOE_LAYER_NAME IN_LIST NCNN_MOE_REQUIRED_LAYERS)
        set(WITH_LAYER_${NCNN_MOE_LAYER_NAME} ON CACHE BOOL
            "build with layer ${NCNN_MOE_LAYER_NAME}" FORCE)
    else()
        set(WITH_LAYER_${NCNN_MOE_LAYER_NAME} OFF CACHE BOOL
            "build with layer ${NCNN_MOE_LAYER_NAME}" FORCE)
    endif()
endforeach()
add_subdirectory("${NCNN_MOE_NCNN_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/third_party/ncnn")

# Drop CMake's explicit /Ob2 before applying /Ob3 to the runtime and worker.
# /O2 already implies /Ob2. Keep the bundled ncnn flags unchanged.
if(MSVC AND NCNN_MOE_OPT_LEVEL STREQUAL "O3")
    string(REGEX REPLACE "(^|[ \t])[-/]Ob2([ \t]|$)" " "
        CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
endif()

if(TARGET ncnn)
    if(NCNN_OPENMP AND NOT NCNN_SIMPLEOMP AND TARGET OpenMP::OpenMP_CXX
        AND NOT OpenMP_CXX_FOUND AND NOT OPENMP_FOUND)
        # Apple fallback targets may exist even when FindOpenMP reports failure.
        target_link_libraries(ncnn PUBLIC OpenMP::OpenMP_CXX)
    endif()
    target_link_libraries(ncnn_moe PUBLIC ncnn)
    if(NCNN_MOE_USE_VULKAN AND NOT NCNN_VULKAN)
        message(FATAL_ERROR
            "NCNN_MOE_USE_VULKAN is ON, but bundled ncnn was configured with "
            "NCNN_VULKAN=OFF. Reconfigure with -DNCNN_MOE_USE_VULKAN=ON."
        )
    endif()
    if(NCNN_MOE_USE_VULKAN AND NCNN_VULKAN)
        target_compile_definitions(ncnn_moe PRIVATE NCNN_MOE_WITH_VULKAN=1)
        target_include_directories(ncnn_moe PRIVATE
            ${NCNN_MOE_NCNN_SOURCE_DIR}/src/layer)
        set(NCNN_MOE_WITH_VULKAN ON)
        set(NCNN_MOE_VULKAN_BACKEND_SOURCES
            src/backends/vulkan/core/context.cpp
            src/backends/vulkan/core/kv_alloc.cpp
            src/backends/vulkan/core/memory.cpp
            src/backends/vulkan/core/tensor.cpp
            src/backends/vulkan/core/transfer.cpp
            src/backends/vulkan/linear/linear.cpp
            src/backends/vulkan/linear/bf16.cpp
            src/backends/vulkan/linear/float8.cpp
            src/backends/vulkan/linear/mxfp4.cpp
            src/backends/vulkan/linear/qnk.cpp
            src/backends/vulkan/layer/attention_vulkan.cpp
            src/backends/vulkan/layer/attentiondecode_vulkan.cpp
            src/backends/vulkan/layer/latentattention_vulkan.cpp
            src/backends/vulkan/layer/gateddeltanet_vulkan.cpp
            src/backends/vulkan/layer/mamba2_vulkan.cpp
            src/backends/vulkan/layer/qsaattention_vulkan.cpp
            src/backends/vulkan/layer/gatedresidual_vulkan.cpp
            src/backends/vulkan/layer/hyperconnection_vulkan.cpp
            src/backends/vulkan/layer/moecombine_vulkan.cpp
            src/backends/vulkan/layer/router_vulkan.cpp
            src/backends/vulkan/layer/rmsnorm_vulkan.cpp
            src/backends/vulkan/layer/layernorm_vulkan.cpp
            src/backends/vulkan/expert/backend.cpp
            src/backends/vulkan/expert/bank.cpp
            src/backends/vulkan/expert/dispatch.cpp
            src/backends/vulkan/expert/ffn_region.cpp
            src/backends/vulkan/expert/shared_ffn.cpp
            src/backends/vulkan/net/layer_head.cpp
            src/backends/vulkan/net/latent_layer.cpp
            src/backends/vulkan/net/memory.cpp
            src/backends/vulkan/net/model.cpp
            src/backends/vulkan/net/residual_layer.cpp
            src/backends/vulkan/net/segment.cpp
            src/backends/vulkan/net/workspaceplan.cpp
        )
        target_sources(ncnn_moe PRIVATE ${NCNN_MOE_VULKAN_BACKEND_SOURCES})
        source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" FILES ${NCNN_MOE_VULKAN_BACKEND_SOURCES})
        if(APPLE)
            target_compile_definitions(ncnn_moe PRIVATE
                NCNN_MOE_MOLTENVK_LIBRARY_PATH="${NCNN_MOE_MOLTENVK_LIBRARY}"
            )
        endif()
    endif()
endif()
if(NOT NCNN_MOE_WITH_VULKAN)
    target_sources(ncnn_moe PRIVATE src/backends/vulkan/stub.cpp)
    source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/src" FILES src/backends/vulkan/stub.cpp)
endif()

# Encoders use the runtime's existing tensor readers and CPU operators. Core
# clients can supply embeddings directly without linking any media code.
add_library(ncnn_moe_embeddings STATIC src/multimodal/embeddings.cpp)
if(NCNN_MOE_BUILD_VISION)
    target_sources(ncnn_moe_embeddings PRIVATE src/multimodal/mm.cpp src/multimodal/vit.cpp)
endif()
if(NCNN_MOE_BUILD_AUDIO)
    target_sources(ncnn_moe_embeddings PRIVATE src/multimodal/audio.cpp)
endif()
target_include_directories(ncnn_moe_embeddings PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(ncnn_moe_embeddings
    PRIVATE
        NCNN_MOE_WITH_NCNN=$<BOOL:${NCNN_MOE_WITH_NCNN}>
        NCNN_MOE_WITH_VULKAN=$<BOOL:${NCNN_MOE_WITH_VULKAN}>
    PUBLIC
        NCNN_MOE_WITH_VISION=$<BOOL:${NCNN_MOE_BUILD_VISION}>
        NCNN_MOE_WITH_AUDIO=$<BOOL:${NCNN_MOE_BUILD_AUDIO}>)
target_link_libraries(ncnn_moe_embeddings PUBLIC ncnn::moe_core)
ncnn_moe_optimize_target(ncnn_moe_embeddings)
add_library(ncnn::moe_embeddings ALIAS ncnn_moe_embeddings)
set_target_properties(ncnn_moe_embeddings PROPERTIES EXPORT_NAME moe_embeddings)

# Preserve the original SDK target for consumers of Model::encode_*.
add_library(ncnn_moe_sdk INTERFACE)
target_link_libraries(ncnn_moe_sdk INTERFACE ncnn::moe_embeddings)
add_library(ncnn::moe ALIAS ncnn_moe_sdk)
set_target_properties(ncnn_moe_sdk PROPERTIES EXPORT_NAME moe)

# ==============================================================================
# Runtime Vulkan shaders
# ==============================================================================
# Embed GLSL for runtime compilation.
if(NCNN_MOE_WITH_VULKAN)
    set(NCNN_MOE_VULKAN_SHADER_SOURCES
        src/kernels/vulkan/attn_decode_merge.comp
        src/kernels/vulkan/attention_decode_sdpa.comp
        src/kernels/vulkan/attn_decode_split.comp
        src/kernels/vulkan/attn_decode_gqa.comp
        src/kernels/vulkan/attn_decode_gqa_vec.comp
        src/kernels/vulkan/attn_decode_gqa_share.comp
        src/kernels/vulkan/attn_prefill.comp
        src/kernels/vulkan/attn_prefill_cm2.comp
        src/kernels/vulkan/attn_prefill_cm2_merge.comp
        src/kernels/vulkan/attention_gqa_matrix.comp
        src/kernels/vulkan/attention_gqa_reduce.comp
        src/kernels/vulkan/attention_gqa_subgroup.comp
        src/kernels/vulkan/attention_output_gate.comp
        src/kernels/vulkan/attention_qkv_norm_rope.comp
        src/kernels/vulkan/attention_qkv_rope.comp
        src/kernels/vulkan/attention_ring_append.comp
        src/kernels/vulkan/attention_ring_zero.comp
        src/kernels/vulkan/bfloat16_cooperative_projection.comp
        src/kernels/vulkan/bfloat16_gemm_cm2.comp
        src/kernels/vulkan/bfloat16_projection.comp
        src/kernels/vulkan/bfloat16_rms_norm_projection.comp
        src/kernels/vulkan/bfloat16_row_rms.comp
        src/kernels/vulkan/bfloat16_swiglu_down.comp
        src/kernels/vulkan/bfloat16_tile.comp
        src/kernels/vulkan/fp32_to_bf16.comp
        src/kernels/vulkan/float8_projection.comp
        src/kernels/vulkan/float8_quantize.comp
        src/kernels/vulkan/float8_rms_norm_quantize.comp
        src/kernels/vulkan/float8_swiglu_quantize.comp
        src/kernels/vulkan/projection_matvec.comp
        src/kernels/vulkan/gated_delta_conv.comp
        src/kernels/vulkan/gated_delta_conv_history.comp
        src/kernels/vulkan/gated_delta_conv_parallel.comp
        src/kernels/vulkan/gated_delta_rule.comp
        src/kernels/vulkan/gated_delta_rule_fast.comp
        src/kernels/vulkan/gated_delta_rule_reg.comp
        src/kernels/vulkan/gated_delta_qk.comp
        src/kernels/vulkan/gated_delta_norm.comp
        src/kernels/vulkan/mamba2_conv.comp
        src/kernels/vulkan/mamba2_ssm.comp
        src/kernels/vulkan/mamba2_group_norm.comp
        src/kernels/vulkan/residual_ple.comp
        src/kernels/vulkan/gated_residual_up_gate.comp
        src/kernels/vulkan/gated_residual_post_norm.comp
        src/kernels/vulkan/qsa_norm_rope.comp
        src/kernels/vulkan/qsa_pair_rotate_cache.comp
        src/kernels/vulkan/qsa_cache_write.comp
        src/kernels/vulkan/qsa_pool.comp
        src/kernels/vulkan/qsa_scores.comp
        src/kernels/vulkan/qsa_select.comp
        src/kernels/vulkan/qsa_attention.comp
        src/kernels/vulkan/qsa_attention_prefill.comp
        src/kernels/vulkan/qsa_attention_merge.comp
        src/kernels/vulkan/activation_rms_norm.comp
        src/kernels/vulkan/hyper_connection_project.comp
        src/kernels/vulkan/hyper_connection_mix.comp
        src/kernels/vulkan/hyper_connection_reduce.comp
        src/kernels/vulkan/hyper_connection_post.comp
        src/kernels/vulkan/router_select.comp
        src/kernels/vulkan/router_select_raw.comp
        src/kernels/vulkan/expertbank.comp
        src/kernels/vulkan/expertbank_combine.comp
        src/kernels/vulkan/latent_attention_transform.comp
        src/kernels/vulkan/latent_attention_compress.comp
        src/kernels/vulkan/latent_attention_index_score.comp
        src/kernels/vulkan/latent_attention_index_topk.comp
        src/kernels/vulkan/latent_attention_index_sort.comp
        src/kernels/vulkan/latent_attention_index_merge.comp
        src/kernels/vulkan/latent_attention_cache_append.comp
        src/kernels/vulkan/latent_attention_core.comp
        src/kernels/vulkan/latent_attention_score.comp
        src/kernels/vulkan/latent_attention_scored_core.comp
        src/kernels/vulkan/latent_attention_query.comp
        src/kernels/vulkan/expert_gather.comp
        src/kernels/vulkan/moe_combine.comp
        src/kernels/vulkan/moe_combine_single_row.comp
        src/kernels/vulkan/mxfp4_gate_up.comp
        src/kernels/vulkan/mxfp4_row_tile.comp
        src/kernels/vulkan/mxfp4_indexed.comp
        src/kernels/vulkan/mxfp4_projection.comp
        src/kernels/vulkan/mxfp4_route_aggregation.comp
        src/kernels/vulkan/qnk_projection.comp
        src/kernels/vulkan/qnk_expert_grouped.comp
        src/kernels/vulkan/qnk_expert_gemm.comp
        src/kernels/vulkan/ggml_q8_0_matmul.comp
        src/kernels/vulkan/qnk_decode_q8.comp
        src/kernels/vulkan/qnk_decode_bf16.comp
        src/kernels/vulkan/float16_gemm_cm2.comp
        src/kernels/vulkan/fp32_to_f16.comp
        src/kernels/vulkan/qnk_matrix_decode_f16.comp
        src/kernels/vulkan/qnk_swiglu.comp
        src/kernels/vulkan/host_offload.comp
        src/kernels/vulkan/host_offload_accum.comp
    )

    set(NCNN_MOE_VULKAN_SHADER_HEADERS)
    foreach(NCNN_MOE_SHADER_SOURCE IN LISTS NCNN_MOE_VULKAN_SHADER_SOURCES)
        get_filename_component(
            NCNN_MOE_SHADER_NAME
            "${NCNN_MOE_SHADER_SOURCE}"
            NAME_WE)
        if(IS_ABSOLUTE "${NCNN_MOE_SHADER_SOURCE}")
            set(NCNN_MOE_SHADER_PATH "${NCNN_MOE_SHADER_SOURCE}")
        else()
            set(NCNN_MOE_SHADER_PATH "${CMAKE_CURRENT_SOURCE_DIR}/${NCNN_MOE_SHADER_SOURCE}")
        endif()
        set(NCNN_MOE_SHADER_HEADER
            "${CMAKE_CURRENT_BINARY_DIR}/kernels/vulkan/${NCNN_MOE_SHADER_NAME}.comp.hex.h")
        # Inline local GLSL helpers so the runtime compiler needs no source files.
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${NCNN_MOE_SHADER_PATH}")
        get_filename_component(NCNN_MOE_SHADER_DIR "${NCNN_MOE_SHADER_PATH}" DIRECTORY)
        file(STRINGS "${NCNN_MOE_SHADER_PATH}" NCNN_MOE_SHADER_INCLUDES
            REGEX "^#include \"[a-zA-Z0-9_]+[.]glsl\"$")
        list(TRANSFORM NCNN_MOE_SHADER_INCLUDES REPLACE "^#include \"(.*)\"$" "${NCNN_MOE_SHADER_DIR}/\\1")
        add_custom_command(
            OUTPUT "${NCNN_MOE_SHADER_HEADER}"
            COMMAND ${CMAKE_COMMAND}
                -DSHADER_SRC=${NCNN_MOE_SHADER_PATH}
                "-DSHADER_INCLUDES=${NCNN_MOE_SHADER_INCLUDES}"
                -DSHADER_COMP_HEADER=${NCNN_MOE_SHADER_HEADER}
                -DSHADER_VARIABLE=${NCNN_MOE_SHADER_NAME}_shader
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ncnn_moe_generate_shader_comp_header.cmake"
            DEPENDS
                "${NCNN_MOE_SHADER_PATH}"
                ${NCNN_MOE_SHADER_INCLUDES}
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ncnn_moe_generate_shader_comp_header.cmake"
            COMMENT "Preprocessing MoE Vulkan shader ${NCNN_MOE_SHADER_NAME}.comp"
            VERBATIM
        )
        set_source_files_properties("${NCNN_MOE_SHADER_HEADER}" PROPERTIES GENERATED TRUE)
        list(APPEND NCNN_MOE_VULKAN_SHADER_HEADERS "${NCNN_MOE_SHADER_HEADER}")
    endforeach()
    set_source_files_properties(
        ${NCNN_MOE_VULKAN_SHADER_SOURCES}
        PROPERTIES HEADER_FILE_ONLY TRUE)

    target_sources(
        ncnn_moe
        PRIVATE
            ${NCNN_MOE_VULKAN_SHADER_SOURCES}
            ${NCNN_MOE_VULKAN_SHADER_HEADERS})
    target_include_directories(ncnn_moe PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    add_custom_target(
        ncnn-moe-generate-vulkan-shaders
        DEPENDS ${NCNN_MOE_VULKAN_SHADER_HEADERS})
    add_dependencies(ncnn_moe ncnn-moe-generate-vulkan-shaders)
endif()

# ==============================================================================
# Tests: framework, quantization and model-level precision checks only
# ==============================================================================
# Per-kernel Vulkan and micro-benchmark tests are deliberately not registered;
# they duplicate the model-level coverage below and dominate build time.
if(NCNN_MOE_BUILD_TESTS)
    enable_testing()

    add_library(ncnn_moe_testutil STATIC
        tests/testutil.cpp
        tests/modeladapter_fixture.cpp
    )
    target_link_libraries(ncnn_moe_testutil PUBLIC ncnn::moe_core)
    target_include_directories(ncnn_moe_testutil PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_compile_definitions(ncnn_moe_testutil PUBLIC
        NCNN_MOE_WITH_NCNN=$<BOOL:${NCNN_MOE_WITH_NCNN}>
        NCNN_MOE_WITH_VULKAN=$<BOOL:${NCNN_MOE_WITH_VULKAN}>
    )

    macro(ncnn_moe_add_test name)
        add_executable(ncnn_moe_${name}_test tests/test_${name}.cpp)
        target_link_libraries(ncnn_moe_${name}_test PRIVATE ncnn_moe_testutil)
        add_test(NAME ncnn_moe_${name} COMMAND ncnn_moe_${name}_test)
    endmacro()

    ncnn_moe_add_test(linear)
    ncnn_moe_add_test(attention)
    ncnn_moe_add_test(format_quant)
    # CPU reference checks for shader math and weight layouts, also on CPU-only builds.
    ncnn_moe_add_test(vulkan_numerics)
    ncnn_moe_add_test(storage_cache)
    ncnn_moe_add_test(memory)
    ncnn_moe_add_test(session)
    # Keep the allocation failure simulation in its own executable.
    ncnn_moe_add_test(session_alloc)
    set_tests_properties(ncnn_moe_session_alloc PROPERTIES TIMEOUT 60)
    ncnn_moe_add_test(models)
    if(NCNN_MOE_BUILD_VISION AND NCNN_MOE_BUILD_AUDIO)
        ncnn_moe_add_test(multimodal)
        target_link_libraries(ncnn_moe_multimodal_test PRIVATE ncnn::moe_embeddings)
    endif()

    foreach(NCNN_MOE_MODEL_TEST IN ITEMS qwen3 qwen_dense gguf_tokenizer)
        add_executable(ncnn_moe_${NCNN_MOE_MODEL_TEST}_test tests/test_${NCNN_MOE_MODEL_TEST}.cpp)
        target_link_libraries(ncnn_moe_${NCNN_MOE_MODEL_TEST}_test PRIVATE ncnn::moe_core)
        target_compile_features(ncnn_moe_${NCNN_MOE_MODEL_TEST}_test PRIVATE cxx_std_11)
        target_compile_definitions(ncnn_moe_${NCNN_MOE_MODEL_TEST}_test PRIVATE
            NCNN_MOE_WITH_NCNN=$<BOOL:${NCNN_MOE_WITH_NCNN}>
            NCNN_MOE_WITH_VULKAN=$<BOOL:${NCNN_MOE_WITH_VULKAN}>
        )
        target_include_directories(ncnn_moe_${NCNN_MOE_MODEL_TEST}_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        if(MSVC AND NCNN_MOE_MODEL_TEST STREQUAL "gguf_tokenizer")
            target_compile_options(ncnn_moe_${NCNN_MOE_MODEL_TEST}_test PRIVATE /utf-8)
        endif()
        add_test(NAME ncnn_moe_${NCNN_MOE_MODEL_TEST} COMMAND ncnn_moe_${NCNN_MOE_MODEL_TEST}_test)
    endforeach()
    if(NCNN_MOE_WITH_VULKAN)
        add_test(NAME ncnn_moe_qwen3_vulkan COMMAND ncnn_moe_qwen3_test --vulkan)
        set_tests_properties(ncnn_moe_qwen3_vulkan PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(ncnn_moe_public_api_test tests/public_api/main.cpp)
    target_link_libraries(ncnn_moe_public_api_test PRIVATE ncnn::moe)
    add_test(NAME ncnn_moe_public_api_test COMMAND ncnn_moe_public_api_test)
    set_tests_properties(ncnn_moe_public_api_test PROPERTIES TIMEOUT 60)

    # Python CLI/TUI and NDJSON client checks; skipped without an interpreter.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME ncnn_moe_python_cli
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_worker_python.py)
        add_test(NAME ncnn_moe_multimodal_preprocess
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_multimodal_preprocess.py)
    endif()

    # Model-driven JSONL harness; run manually against a tokenizer package.
    add_executable(ncnn_moe_tokenizer_test tests/test_tokenizer.cpp)
    target_link_libraries(ncnn_moe_tokenizer_test PRIVATE ncnn::moe_core)
    target_include_directories(ncnn_moe_tokenizer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

    add_test(
        NAME ncnn_moe_style
        COMMAND ${CMAKE_COMMAND}
            -DNCNN_MOE_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_style.cmake
    )

    # Keep temporary fixtures in the build tree.
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/test-tmp")
    get_property(NCNN_MOE_TESTS DIRECTORY PROPERTY TESTS)
    set_property(TEST ${NCNN_MOE_TESTS} APPEND PROPERTY ENVIRONMENT
        "TEMP=${CMAKE_CURRENT_BINARY_DIR}/test-tmp"
        "TMP=${CMAKE_CURRENT_BINARY_DIR}/test-tmp"
        "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}/test-tmp")
endif()

# ==============================================================================
# Tools and optional reference runners
# ==============================================================================

if(NCNN_MOE_BUILD_EXAMPLES)
    add_executable(
        ncnn_moe_worker
        examples/ncnn_moe_worker.cpp
        examples/internal/gputelemetry.cpp)
    target_link_libraries(
        ncnn_moe_worker
        PRIVATE ncnn::moe)
    target_compile_features(
        ncnn_moe_worker
        PRIVATE cxx_std_11)
    target_include_directories(
        ncnn_moe_worker
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

    if(WIN32)
        # Worker telemetry uses Windows process APIs.
        target_link_libraries(ncnn_moe_worker PRIVATE psapi)
    endif()
    if(CMAKE_DL_LIBS)
        target_link_libraries(ncnn_moe_worker PRIVATE ${CMAKE_DL_LIBS})
    endif()
    ncnn_moe_optimize_target(ncnn_moe_worker)
    install(TARGETS ncnn_moe_worker
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(APPLE AND TARGET ncnn_moe_worker)
    target_link_options(ncnn_moe_worker PRIVATE
        "$<$<CONFIG:Release>:LINKER:-dead_strip>")
endif()

# ==============================================================================
# Installed SDK
# ==============================================================================
# Export public SDK headers and transitive link dependencies.
include(CMakePackageConfigHelpers)
set(NCNN_MOE_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/ncnn_moe")

configure_package_config_file(
    cmake/ncnn_moeConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/ncnn_moeConfig.cmake"
    INSTALL_DESTINATION "${NCNN_MOE_INSTALL_CMAKEDIR}"
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/ncnn_moeConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(TARGETS ncnn_moe ncnn_moe_embeddings ncnn_moe_sdk
    EXPORT ncnn_moeTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(FILES
    include/ncnn/moe/compat.h
    include/ncnn/moe/modeladapter.h
    include/ncnn/moe/modeldescriptor.h
    include/ncnn/moe/model.h
    include/ncnn/moe/multimodal.h
    include/ncnn/moe/option.h
    include/ncnn/moe/platform.h
    include/ncnn/moe/result.h
    include/ncnn/moe/runtime.h
    include/ncnn/moe/sampler.h
    include/ncnn/moe/scheduler.h
    include/ncnn/moe/session.h
    include/ncnn/moe/statistics.h
    include/ncnn/moe/types.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/ncnn/moe
)
install(EXPORT ncnn_moeTargets
    NAMESPACE ncnn::
    DESTINATION "${NCNN_MOE_INSTALL_CMAKEDIR}"
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/ncnn_moeConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/ncnn_moeConfigVersion.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ncnn_moe_openmp.cmake"
    DESTINATION "${NCNN_MOE_INSTALL_CMAKEDIR}"
)
