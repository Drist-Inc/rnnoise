cmake_minimum_required(VERSION 3.21)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

project(rnnoise VERSION 0.2.0 LANGUAGES C)

include(cmake/ReproducibleBuild.cmake)
include(FetchContent)
include(CheckCCompilerFlag)
include(CheckCSourceCompiles)
include(CMakePushCheckState)

option(RNNOISE_BUILD_TESTS "Build RNNoise SIMD validation tests" ${PROJECT_IS_TOP_LEVEL})
option(RNNOISE_BUILD_BENCH "Build RNNoise SIMD micro-benchmark" ${PROJECT_IS_TOP_LEVEL})
option(RNNOISE_ENABLE_TEST_HOOKS "Enable runtime architecture override hooks for testing" OFF)
option(RNNOISE_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(RNNOISE_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(RNNOISE_REQUIRE_Z3 "Fail configure if Python z3-solver is unavailable for Layer 5 formal SIMD checks" OFF)

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/model_version" _rnnoise_default_model_sha256)
string(STRIP "${_rnnoise_default_model_sha256}" _rnnoise_default_model_sha256)

set(RNNOISE_MODEL_DIR "" CACHE PATH "Optional directory containing pre-extracted rnnoise_data.c and rnnoise_data.h")
set(RNNOISE_MODEL_SHA256
    "${_rnnoise_default_model_sha256}"
    CACHE STRING "Expected SHA256 of the RNNoise 0.2 model archive")
set(RNNOISE_MODEL_URL
    ""
    CACHE STRING "Optional override URL of the RNNoise 0.2 model archive")

if(RNNOISE_MODEL_URL)
    set(_rnnoise_model_url "${RNNOISE_MODEL_URL}")
else()
    set(_rnnoise_model_url "https://media.xiph.org/rnnoise/models/rnnoise_data-${RNNOISE_MODEL_SHA256}.tar.gz")
endif()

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
        URL "${_rnnoise_model_url}"
        TIMEOUT 300
        INACTIVITY_TIMEOUT 30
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
    src/rnnoise_data_aligned.c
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
        src/x86/pitch_avx2.c
    )
    target_compile_definitions(rnnoise PRIVATE RNN_ENABLE_X86_RTCD)

    if(MSVC AND CMAKE_C_COMPILER_ID STREQUAL "Clang")
        target_compile_options(rnnoise PRIVATE
            /clang:-fno-lto /clang:-march=x86-64 /clang:-mno-sse3 /clang:-mno-ssse3
            /clang:-mno-sse4.1 /clang:-mno-sse4.2 /clang:-mno-avx
            /clang:-mno-avx2 /clang:-mno-fma /clang:-mno-avx512f)
        set_source_files_properties(src/x86/nnet_sse4_1.c PROPERTIES
            COMPILE_OPTIONS "/clang:-march=x86-64;/clang:-mssse3;/clang:-msse4.1;/clang:-mno-sse4.2;/clang:-mno-avx;/clang:-mno-fma")
        set_source_files_properties(src/x86/nnet_avx2.c src/x86/pitch_avx2.c PROPERTIES
            COMPILE_OPTIONS "/clang:-march=x86-64;/clang:-mavx2;/clang:-mfma;/clang:-mno-avx512f")
    elseif(MSVC)
        target_compile_options(rnnoise PRIVATE /GL-)
        # MSVC x64 always guarantees SSE2, but does not predefine __SSE2__/__SSSE3__.
        set_source_files_properties(src/nnet_default.c PROPERTIES
            COMPILE_DEFINITIONS "__SSE2__")
        set_source_files_properties(src/x86/nnet_sse4_1.c PROPERTIES
            COMPILE_DEFINITIONS "OPUS_X86_MAY_HAVE_SSE4_1")
        set_source_files_properties(src/x86/nnet_avx2.c src/x86/pitch_avx2.c PROPERTIES
            COMPILE_OPTIONS "/arch:AVX2"
            COMPILE_DEFINITIONS "__FMA__")
    else()
        # Pin portable x86-64 baseline AND explicitly disable higher standalone
        # -m* flags so inherited parent flags (-march=native, -mavx2, -mfma,
        # -mavxvnni, -mbmi2, -mpopcnt, etc.) cannot leak into baseline/RTCD TUs
        # or cross-contaminate VEX/EVEX SIMD backends.
        set(_rnnoise_base_no_isa
            -march=x86-64
            -mno-sse3 -mno-ssse3 -mno-sse4.1 -mno-sse4.2
            -mno-avx -mno-avx2 -mno-fma -mno-avx512f
            -mno-bmi -mno-bmi2 -mno-popcnt -mno-aes -mno-pclmul
        )
        check_c_compiler_flag("-mno-avxvnni" RNNOISE_CC_HAS_NO_AVX_VNNI)
        if(RNNOISE_CC_HAS_NO_AVX_VNNI)
            list(APPEND _rnnoise_base_no_isa -mno-avxvnni)
        endif()

        # Keep the inspected baseline and specialized objects separate at link time.
        target_compile_options(rnnoise PRIVATE -fno-lto ${_rnnoise_base_no_isa})

        set(_rnnoise_sse41_opts
            -march=x86-64 -mssse3 -msse4.1
            -mno-sse4.2 -mno-avx -mno-avx2 -mno-fma -mno-avx512f
            -mno-bmi -mno-bmi2 -mno-popcnt -mno-aes -mno-pclmul
        )
        set(_rnnoise_avx2_opts
            -march=x86-64 -mavx2 -mfma
            -mno-avx512f -mno-bmi -mno-bmi2 -mno-popcnt -mno-aes -mno-pclmul
        )
        if(RNNOISE_CC_HAS_NO_AVX_VNNI)
            list(APPEND _rnnoise_sse41_opts -mno-avxvnni)
            list(APPEND _rnnoise_avx2_opts -mno-avxvnni)
        endif()
        set_source_files_properties(src/x86/nnet_sse4_1.c PROPERTIES
            COMPILE_OPTIONS "${_rnnoise_sse41_opts}")
        set_source_files_properties(src/x86/nnet_avx2.c src/x86/pitch_avx2.c PROPERTIES
            COMPILE_OPTIONS "${_rnnoise_avx2_opts}")

        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_FLAGS "-march=x86-64 -mavx2 -mfma -mavxvnni -mno-avx512f -mno-bmi -mno-bmi2 -mno-popcnt")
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
        cmake_pop_check_state()
        if(RNNOISE_CC_HAS_AVX_VNNI)
            target_sources(rnnoise PRIVATE src/x86/nnet_avx_vnni.c)
            target_compile_definitions(rnnoise PRIVATE RNN_HAVE_AVX_VNNI)
            set_source_files_properties(src/x86/nnet_avx_vnni.c PROPERTIES
                COMPILE_OPTIONS "-march=x86-64;-mavx2;-mfma;-mavxvnni;-mno-avx512f;-mno-bmi;-mno-bmi2;-mno-popcnt;-mno-aes;-mno-pclmul")
            set(_rnnoise_have_avx_vnni TRUE)
        endif()

        cmake_push_check_state(RESET)
        set(CMAKE_REQUIRED_FLAGS "-march=x86-64 -mavx2 -mfma -mavx512f -mavx512vl -mavx512vnni -mno-avxvnni -mno-bmi -mno-bmi2 -mno-popcnt")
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
        cmake_pop_check_state()
        if(RNNOISE_CC_HAS_AVX512_VNNI)
            set(_rnnoise_avx512_opts
                -march=x86-64 -mavx2 -mfma -mavx512f -mavx512vl -mavx512vnni
                -mno-avxvnni -mno-bmi -mno-bmi2 -mno-popcnt -mno-aes -mno-pclmul
            )
            check_c_compiler_flag("-mprefer-vector-width=256" RNNOISE_CC_HAS_PREFER_256)
            if(RNNOISE_CC_HAS_PREFER_256)
                list(APPEND _rnnoise_avx512_opts -mprefer-vector-width=256)
            endif()
            target_sources(rnnoise PRIVATE src/x86/nnet_avx512_vnni.c)
            target_compile_definitions(rnnoise PRIVATE RNN_HAVE_AVX512_VNNI)
            set_source_files_properties(src/x86/nnet_avx512_vnni.c PROPERTIES
                COMPILE_OPTIONS "${_rnnoise_avx512_opts}")
            set(_rnnoise_have_avx512_vnni TRUE)
        endif()
    endif()

    # Pitch correlations must round each product before the add, as on SSE2.
    if(MSVC)
        set_property(SOURCE src/x86/pitch_avx2.c APPEND PROPERTY COMPILE_OPTIONS /fp:precise)
    else()
        set_property(SOURCE src/x86/pitch_avx2.c APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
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
    # __ARM_NEON selects src/vec_neon.h inside src/nnet_default.c.
    if(MSVC)
        target_compile_definitions(rnnoise PRIVATE __ARM_NEON)
    endif()
    if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android)$")
        # Clang retains CPU features across -march, and GCC requires a matching pair.
        target_compile_options(rnnoise PRIVATE -fno-lto -mcpu=generic -march=armv8-a)
        set(_rnnoise_dotprod_opts -mcpu=generic+dotprod -march=armv8-a+dotprod)
        cmake_push_check_state(RESET)
        string(JOIN " " CMAKE_REQUIRED_FLAGS -fno-lto ${_rnnoise_dotprod_opts})
        check_c_source_compiles("
            #include <arm_neon.h>
            #include <sys/auxv.h>
            #include <asm/hwcap.h>
            int main(void) {
                int8x16_t x = vdupq_n_s8(1);
                return vgetq_lane_s32(vdotq_laneq_s32(vdupq_n_s32(0), x, x, 0), 0)
                    + (getauxval(AT_HWCAP) & HWCAP_ASIMDDP);
            }
        " RNNOISE_CC_HAS_DOTPROD)
        cmake_pop_check_state()
        if(RNNOISE_CC_HAS_DOTPROD)
            message(STATUS "RNNoise SIMD: runtime ARM dotprod detection enabled")
            target_sources(rnnoise PRIVATE src/nnet_dotprod.c)
            set_source_files_properties(src/nnet_dotprod.c PROPERTIES COMPILE_OPTIONS "${_rnnoise_dotprod_opts}")
            target_compile_definitions(rnnoise PRIVATE RNN_HAVE_DOTPROD)
        endif()
    endif()
    if(_rnnoise_test_hooks OR RNNOISE_CC_HAS_DOTPROD)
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
    if(_rnnoise_is_arm64 AND RNNOISE_CC_HAS_DOTPROD)
        target_compile_definitions(test_rtcd PRIVATE RNN_HAVE_DOTPROD)
    endif()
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
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT _rnnoise_san_flags)
        target_compile_definitions(test_diff_simd PRIVATE RNNOISE_WRAP_HEAP)
        target_link_options(test_diff_simd PRIVATE
            LINKER:--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free
            LINKER:--wrap=aligned_alloc,--wrap=posix_memalign)
    endif()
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
    set_tests_properties(rnnoise_rtcd rnnoise_diff_simd PROPERTIES TIMEOUT 180)

    if(UNIX)
        add_executable(test_guard_pages tests/test_guard_pages.c)
        target_link_libraries(test_guard_pages PRIVATE rnnoise::rnnoise)
        target_include_directories(test_guard_pages PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        set_target_properties(test_guard_pages PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
        if(_rnnoise_san_flags)
            target_compile_options(test_guard_pages PRIVATE ${_rnnoise_san_flags})
        endif()
        add_test(NAME rnnoise_guard_pages COMMAND test_guard_pages)
        set_tests_properties(rnnoise_guard_pages PROPERTIES TIMEOUT 60)
    endif()

    find_package(Python3 COMPONENTS Interpreter)

    if((_rnnoise_is_x86_64 OR _rnnoise_is_arm64) AND UNIX AND NOT APPLE
            AND NOT RNNOISE_ENABLE_SANITIZERS AND NOT RNNOISE_ENABLE_TSAN)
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
            set_tests_properties(rnnoise_isa_check PROPERTIES TIMEOUT 180)
        endif()
    endif()

    if(Python3_FOUND AND NOT RNNOISE_ENABLE_SANITIZERS AND NOT RNNOISE_ENABLE_TSAN)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import z3"
            RESULT_VARIABLE _rnnoise_z3_rc
            OUTPUT_QUIET
            ERROR_QUIET
        )
        if(_rnnoise_z3_rc EQUAL 0)
            set(_z3_args
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify_simd_z3.py"
            )
            if((_rnnoise_is_x86_64 OR _rnnoise_is_arm64) AND UNIX AND NOT APPLE AND OBJDUMP_EXECUTABLE)
                list(APPEND _z3_args
                    --objdump "${OBJDUMP_EXECUTABLE}"
                    --archive $<TARGET_FILE:rnnoise>
                )
                if(_rnnoise_is_arm64)
                    list(APPEND _z3_args --arch aarch64)
                else()
                    list(APPEND _z3_args --arch x86_64)
                endif()
            endif()
            add_test(
                NAME rnnoise_z3_simd
                COMMAND "${Python3_EXECUTABLE}" ${_z3_args}
            )
            set_tests_properties(rnnoise_z3_simd PROPERTIES TIMEOUT 180)
            message(STATUS "RNNoise Formal SIMD Verification: Z3 enabled (rnnoise_z3_simd)")
        elseif(RNNOISE_REQUIRE_Z3)
            message(FATAL_ERROR "RNNOISE_REQUIRE_Z3=ON, but Python module 'z3' is not installed")
        else()
            message(STATUS "RNNoise Formal SIMD Verification: Python z3 not found, skipping rnnoise_z3_simd")
        endif()
    elseif(RNNOISE_REQUIRE_Z3 AND NOT RNNOISE_ENABLE_SANITIZERS AND NOT RNNOISE_ENABLE_TSAN)
        message(FATAL_ERROR "RNNOISE_REQUIRE_Z3=ON, but Python3 interpreter was not found")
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
