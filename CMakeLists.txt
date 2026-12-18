cmake_minimum_required(VERSION 3.21)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

project(rnnoise VERSION 0.2.0 LANGUAGES C)

include(FetchContent)
include(CheckCSourceCompiles)

option(RNNOISE_BUILD_TESTS "Build RNNoise SIMD validation tests" ${PROJECT_IS_TOP_LEVEL})
option(RNNOISE_BUILD_BENCH "Build RNNoise SIMD micro-benchmark" ${PROJECT_IS_TOP_LEVEL})
option(RNNOISE_ENABLE_TEST_HOOKS "Enable runtime architecture override hooks for testing" OFF)
option(RNNOISE_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(RNNOISE_ENABLE_TSAN "Enable ThreadSanitizer" OFF)

set(RNNOISE_MODEL_DIR "" CACHE PATH "Optional directory containing pre-extracted rnnoise_data.c and rnnoise_data.h")
set(RNNOISE_MODEL_SHA256
    "0a8755f8e2d834eff6a54714ecc7d75f9932e845df35f8b59bc52a7cfe6e8b37"
    CACHE STRING "Expected SHA256 of the RNNoise 0.2 model archive")
set(RNNOISE_MODEL_URL
    "https://media.xiph.org/rnnoise/models/rnnoise_data-${RNNOISE_MODEL_SHA256}.tar.gz"
    CACHE STRING "URL of the RNNoise 0.2 model archive")

if(RNNOISE_BUILD_TESTS OR RNNOISE_BUILD_BENCH)
    set(_rnnoise_test_hooks ON)
else()
    set(_rnnoise_test_hooks ${RNNOISE_ENABLE_TEST_HOOKS})
endif()

if(RNNOISE_MODEL_DIR)
    if(EXISTS "${RNNOISE_MODEL_DIR}/rnnoise_data.c" AND EXISTS "${RNNOISE_MODEL_DIR}/rnnoise_data.h")
        set(_rnnoise_model_src_dir "${RNNOISE_MODEL_DIR}")
    elseif(EXISTS "${RNNOISE_MODEL_DIR}/src/rnnoise_data.c" AND EXISTS "${RNNOISE_MODEL_DIR}/src/rnnoise_data.h")
        set(_rnnoise_model_src_dir "${RNNOISE_MODEL_DIR}/src")
    else()
        message(FATAL_ERROR "RNNOISE_MODEL_DIR does not contain rnnoise_data.c and rnnoise_data.h: ${RNNOISE_MODEL_DIR}")
    endif()
else()
    FetchContent_Declare(
        rnnoise_model
        URL "${RNNOISE_MODEL_URL}"
        URL_HASH "SHA256=${RNNOISE_MODEL_SHA256}"
    )
    FetchContent_MakeAvailable(rnnoise_model)
    set(_rnnoise_model_src_dir "${rnnoise_model_SOURCE_DIR}/src")
endif()

add_library(rnnoise STATIC
    src/celt_lpc.c
    src/denoise.c
    src/kiss_fft.c
    src/nnet.c
    src/nnet_default.c
    src/parse_lpcnet_weights.c
    src/pitch.c
    src/rnn.c
    src/rnnoise_tables.c
    "${_rnnoise_model_src_dir}/rnnoise_data.c"
)
add_library(rnnoise::rnnoise ALIAS rnnoise)

target_include_directories(rnnoise
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${_rnnoise_model_src_dir}"
)

set_target_properties(rnnoise PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
    C_VISIBILITY_PRESET hidden
)

target_compile_definitions(rnnoise PRIVATE
    RNNOISE_BUILD
    DISABLE_DEBUG_FLOAT
)

if(_rnnoise_test_hooks)
    target_compile_definitions(rnnoise PRIVATE RNNOISE_ENABLE_TEST_HOOKS)
endif()

set(_rnnoise_is_x86_64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
        AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64"
        AND NOT ANDROID_ABI MATCHES "^arm")
    set(_rnnoise_is_x86_64 TRUE)
endif()

set(_rnnoise_is_arm64 FALSE)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$"
        OR CMAKE_OSX_ARCHITECTURES MATCHES "arm64"
        OR ANDROID_ABI STREQUAL "arm64-v8a")
    set(_rnnoise_is_arm64 TRUE)
endif()

set(_rnnoise_have_avx_vnni FALSE)
set(_rnnoise_have_avx512_vnni FALSE)

if(_rnnoise_is_x86_64)
    target_sources(rnnoise PRIVATE
        src/rtcd_x86.c
        src/x86/nnet_sse4_1.c
        src/x86/nnet_avx2.c
    )
    target_compile_definitions(rnnoise PRIVATE RNN_ENABLE_X86_RTCD)

    if(MSVC AND CMAKE_C_COMPILER_ID STREQUAL "Clang")
        set_source_files_properties(src/x86/nnet_sse4_1.c PROPERTIES
            COMPILE_OPTIONS "/clang:-march=x86-64;/clang:-mssse3;/clang:-msse4.1")
        set_source_files_properties(src/x86/nnet_avx2.c PROPERTIES
            COMPILE_OPTIONS "/clang:-march=x86-64;/clang:-mavx2;/clang:-mfma")
    elseif(MSVC)
        set_source_files_properties(src/x86/nnet_sse4_1.c PROPERTIES
            COMPILE_DEFINITIONS "OPUS_X86_MAY_HAVE_SSE4_1")
        set_source_files_properties(src/x86/nnet_avx2.c PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
            COMPILE_DEFINITIONS "__FMA__")
    else()
        # Pin portable x86-64 baseline on the library so inherited -march=native
        # or -march=znver* flags from parent projects cannot leak higher ISAs
        # into baseline/RTCD objects or cross-contaminate VEX/EVEX backends.
        target_compile_options(rnnoise PRIVATE -march=x86-64)
        set_source_files_properties(src/x86/nnet_sse4_1.c PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-mssse3;-msse4.1;-mno-sse4.2;-mno-avx;-mno-fma")
        set_source_files_properties(src/x86/nnet_avx2.c PROPERTIES
            COMPILE_OPTIONS "-march=x86-64;-mavx2;-mfma;-mno-avx512f")

        set(CMAKE_REQUIRED_FLAGS "-march=x86-64 -mavx2 -mfma -mavxvnni -mno-avx512f")
        check_c_source_compiles("
            #include <immintrin.h>
            #if !defined(__AVX2__) || !defined(__AVXVNNI__) || defined(__AVX512F__)
            #error missing AVX-VNNI
            #endif
            __m256i f(__m256i a, __m256i b, __m256i c) {
                return _mm256_dpbusds_epi32(a, b, c);
            }
            int main(void) { return 0; }
        " RNNOISE_CC_HAS_AVX_VNNI)
        set(CMAKE_REQUIRED_FLAGS "")
        if(RNNOISE_CC_HAS_AVX_VNNI)
            target_sources(rnnoise PRIVATE src/x86/nnet_avx_vnni.c)
            target_compile_definitions(rnnoise PRIVATE RNN_HAVE_AVX_VNNI)
            set_source_files_properties(src/x86/nnet_avx_vnni.c PROPERTIES
                COMPILE_OPTIONS "-march=x86-64;-mavx2;-mfma;-mavxvnni;-mno-avx512f")
            set(_rnnoise_have_avx_vnni TRUE)
        endif()

        set(CMAKE_REQUIRED_FLAGS "-march=x86-64 -mavx2 -mfma -mavx512f -mavx512vl -mavx512vnni -mno-avxvnni")
        check_c_source_compiles("
            #include <immintrin.h>
            #if !defined(__AVX2__) || !defined(__AVX512VNNI__) || !defined(__AVX512VL__) || defined(__AVXVNNI__)
            #error missing AVX-512-VNNI
            #endif
            __m256i f(__m256i a, __m256i b, __m256i c) {
                return _mm256_dpbusds_epi32(a, b, c);
            }
            int main(void) { return 0; }
        " RNNOISE_CC_HAS_AVX512_VNNI)
        set(CMAKE_REQUIRED_FLAGS "")
        if(RNNOISE_CC_HAS_AVX512_VNNI)
            target_sources(rnnoise PRIVATE src/x86/nnet_avx512_vnni.c)
            target_compile_definitions(rnnoise PRIVATE RNN_HAVE_AVX512_VNNI)
            set_source_files_properties(src/x86/nnet_avx512_vnni.c PROPERTIES
                COMPILE_OPTIONS "-march=x86-64;-mavx2;-mfma;-mavx512f;-mavx512vl;-mavx512vnni;-mno-avxvnni")
            set(_rnnoise_have_avx512_vnni TRUE)
        endif()
    endif()

    set(_rnnoise_simd_desc "C/SSE2 + SSE4.1 + AVX2+FMA")
    if(_rnnoise_have_avx_vnni)
        string(APPEND _rnnoise_simd_desc " + AVX-VNNI")
    endif()
    if(_rnnoise_have_avx512_vnni)
        string(APPEND _rnnoise_simd_desc " + AVX-512-VNNI")
    endif()
    message(STATUS "RNNoise SIMD: x86_64 RTCD enabled (${_rnnoise_simd_desc})")
elseif(_rnnoise_is_arm64)
    # On AArch64 (Linux, macOS Apple Silicon, Android arm64-v8a, Windows ARM64),
    # __ARM_NEON is defined by the compiler and src/vec.h selects src/vec_neon.h
    # automatically inside src/nnet_default.c.
    if(_rnnoise_test_hooks)
        target_sources(rnnoise PRIVATE src/rtcd_generic.c)
    endif()
    message(STATUS "RNNoise SIMD: ARM64 NEON enabled (src/vec_neon.h)")
else()
    if(_rnnoise_test_hooks)
        target_sources(rnnoise PRIVATE src/rtcd_generic.c)
    endif()
    message(STATUS "RNNoise SIMD: generic C fallback")
endif()

if(MSVC)
    target_compile_definitions(rnnoise PRIVATE _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS)
    target_compile_options(rnnoise PRIVATE /W0)
else()
    target_compile_options(rnnoise PRIVATE -w)
    find_library(RNNOISE_LIBM m)
    if(RNNOISE_LIBM)
        target_link_libraries(rnnoise PUBLIC ${RNNOISE_LIBM})
    endif()
endif()

set(_rnnoise_san_flags "")
if(RNNOISE_ENABLE_SANITIZERS AND RNNOISE_ENABLE_TSAN)
    message(FATAL_ERROR "RNNOISE_ENABLE_SANITIZERS and RNNOISE_ENABLE_TSAN are mutually exclusive")
endif()
if(RNNOISE_ENABLE_SANITIZERS)
    if(MSVC)
        message(FATAL_ERROR "RNNOISE_ENABLE_SANITIZERS is only supported on GCC/Clang")
    endif()
    set(_rnnoise_san_flags -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_compile_options(rnnoise PRIVATE ${_rnnoise_san_flags})
    target_link_options(rnnoise PUBLIC ${_rnnoise_san_flags})
    message(STATUS "RNNoise Sanitizers: ASan + UBSan enabled")
elseif(RNNOISE_ENABLE_TSAN)
    if(MSVC)
        message(FATAL_ERROR "RNNOISE_ENABLE_TSAN is only supported on GCC/Clang")
    endif()
    set(_rnnoise_san_flags -fsanitize=thread -fno-omit-frame-pointer)
    target_compile_options(rnnoise PRIVATE ${_rnnoise_san_flags})
    target_link_options(rnnoise PUBLIC ${_rnnoise_san_flags})
    message(STATUS "RNNoise Sanitizers: TSan enabled")
endif()

if(RNNOISE_BUILD_TESTS)
    enable_testing()
    find_package(Threads)

    add_executable(test_rtcd tests/test_rtcd.c)
    target_link_libraries(test_rtcd PRIVATE rnnoise::rnnoise)
    if(Threads_FOUND)
        target_link_libraries(test_rtcd PRIVATE Threads::Threads)
        target_compile_definitions(test_rtcd PRIVATE RNNOISE_HAVE_THREADS=1)
    endif()
    target_include_directories(test_rtcd PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    set_target_properties(test_rtcd PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
    if(_rnnoise_san_flags)
        target_compile_options(test_rtcd PRIVATE ${_rnnoise_san_flags})
    endif()
    add_test(NAME rnnoise_rtcd COMMAND test_rtcd)

    add_executable(test_diff_simd tests/test_diff_simd.c)
    target_link_libraries(test_diff_simd PRIVATE rnnoise::rnnoise)
    if(Threads_FOUND)
        target_link_libraries(test_diff_simd PRIVATE Threads::Threads)
        target_compile_definitions(test_diff_simd PRIVATE RNNOISE_HAVE_THREADS=1)
    endif()
    target_include_directories(test_diff_simd PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    set_target_properties(test_diff_simd PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
    if(_rnnoise_san_flags)
        target_compile_options(test_diff_simd PRIVATE ${_rnnoise_san_flags})
    endif()
    add_test(NAME rnnoise_diff_simd COMMAND test_diff_simd)

    if(UNIX)
        add_executable(test_guard_pages tests/test_guard_pages.c)
        target_link_libraries(test_guard_pages PRIVATE rnnoise::rnnoise)
        target_include_directories(test_guard_pages PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        set_target_properties(test_guard_pages PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
        if(_rnnoise_san_flags)
            target_compile_options(test_guard_pages PRIVATE ${_rnnoise_san_flags})
        endif()
        add_test(NAME rnnoise_guard_pages COMMAND test_guard_pages)
    endif()

    if((_rnnoise_is_x86_64 OR _rnnoise_is_arm64) AND UNIX AND NOT APPLE
            AND NOT RNNOISE_ENABLE_SANITIZERS AND NOT RNNOISE_ENABLE_TSAN)
        find_package(Python3 COMPONENTS Interpreter)
        if(CMAKE_OBJDUMP)
            set(OBJDUMP_EXECUTABLE "${CMAKE_OBJDUMP}")
        else()
            find_program(OBJDUMP_EXECUTABLE objdump)
        endif()
        if(Python3_FOUND AND OBJDUMP_EXECUTABLE)
            set(_isa_args
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_isa.py"
                --objdump "${OBJDUMP_EXECUTABLE}"
                --archive $<TARGET_FILE:rnnoise>
            )
            if(_rnnoise_is_arm64)
                list(APPEND _isa_args --arch aarch64)
            else()
                list(APPEND _isa_args --arch x86_64)
                if(_rnnoise_have_avx_vnni)
                    list(APPEND _isa_args --expect-avx-vnni)
                endif()
                if(_rnnoise_have_avx512_vnni)
                    list(APPEND _isa_args --expect-avx512-vnni)
                endif()
            endif()
            add_test(
                NAME rnnoise_isa_check
                COMMAND ${Python3_EXECUTABLE} ${_isa_args}
            )
        endif()
    endif()
endif()

if(RNNOISE_BUILD_BENCH)
    add_executable(bench_rnnoise tests/bench_rnnoise.c)
    target_link_libraries(bench_rnnoise PRIVATE rnnoise::rnnoise)
    target_include_directories(bench_rnnoise PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    set_target_properties(bench_rnnoise PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
    if(_rnnoise_san_flags)
        target_compile_options(bench_rnnoise PRIVATE ${_rnnoise_san_flags})
    endif()
endif()
