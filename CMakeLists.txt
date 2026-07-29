cmake_minimum_required(VERSION 3.22)
project(fast2power LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(
    FAST2POWER_BUILD_CUDA_SEARCH
    "Build the CUDA exhaustive-search executable"
    ON
)
option(
    FAST2POWER_BUILD_VALIDATION_TOOLS
    "Build the standard CPU correctness tools"
    ON
)
set(
    FAST2POWER_CUDA_ARCHITECTURES
    ""
    CACHE STRING
    "CUDA architecture list, for example 120 for an RTX 5090"
)

include(CTest)

function(fast2power_configure_cpp_target target)
    target_include_directories("${target}" PRIVATE include)
    target_compile_features("${target}" PRIVATE cxx_std_20)
    target_compile_definitions(
        "${target}"
        PRIVATE
            NOMINMAX
            WIN32_LEAN_AND_MEAN
    )
    if(MSVC)
        target_compile_options("${target}" PRIVATE /W4 /utf-8)
    else()
        target_compile_options("${target}" PRIVATE -Wall -Wextra)
    endif()
endfunction()

add_library(fast2power_core STATIC src/number_theory.cpp)
fast2power_configure_cpp_target(fast2power_core)

if(FAST2POWER_BUILD_CUDA_SEARCH)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    find_package(CUDAToolkit REQUIRED)
    find_package(Threads REQUIRED)

    add_executable(cubic_form_bench
        src/cubic_form_bench.cu
        src/cuda_rough_filter.cu
        src/cuda_easy_chain.cu
    )
    target_include_directories(cubic_form_bench PRIVATE include)
    target_compile_definitions(
        cubic_form_bench
        PRIVATE
            NOMINMAX
            WIN32_LEAN_AND_MEAN
    )
    target_link_libraries(
        cubic_form_bench
        PRIVATE
            fast2power_core
            CUDA::cudart
            Threads::Threads
    )
    set_target_properties(
        cubic_form_bench
        PROPERTIES
            CUDA_SEPARABLE_COMPILATION OFF
            CUDA_RUNTIME_LIBRARY None
    )

    if(FAST2POWER_CUDA_ARCHITECTURES)
        set_target_properties(
            cubic_form_bench
            PROPERTIES
                CUDA_ARCHITECTURES
                "${FAST2POWER_CUDA_ARCHITECTURES}"
        )
    elseif(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
        set_target_properties(
            cubic_form_bench
            PROPERTIES
                CUDA_ARCHITECTURES native
        )
    else()
        message(
            FATAL_ERROR
            "CMake < 3.24 cannot use CUDA_ARCHITECTURES=native. "
            "Configure with -DFAST2POWER_CUDA_ARCHITECTURES=<value>; "
            "use 120 for an RTX 5090."
        )
    endif()

    if(MSVC)
        target_compile_options(cubic_form_bench PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CUDA>:--prec-div=true>
            $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        )
    else()
        target_compile_options(cubic_form_bench PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CUDA>:--prec-div=true>
            $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
        )
    endif()

    include(GNUInstallDirs)
    install(
        TARGETS cubic_form_bench
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
endif()

if(FAST2POWER_BUILD_VALIDATION_TOOLS)
    add_executable(check_tower_cache tools/check_tower_cache.cpp)
    target_link_libraries(check_tower_cache PRIVATE fast2power_core)
    fast2power_configure_cpp_target(check_tower_cache)

    add_executable(
        independent_exact_probe
        tools/independent_exact_probe.cpp
    )
    target_link_libraries(independent_exact_probe PRIVATE fast2power_core)
    fast2power_configure_cpp_target(independent_exact_probe)

    if(BUILD_TESTING)
        add_test(
            NAME tower_cache_100k
            COMMAND check_tower_cache 100000
        )
        add_test(
            NAME tower_cache_overflow_guard
            COMMAND check_tower_cache --overflow-test
        )

        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            execute_process(
                COMMAND
                    "${Python3_EXECUTABLE}"
                    -c
                    "import sympy"
                RESULT_VARIABLE FAST2POWER_SYMPY_STATUS
                OUTPUT_QUIET
                ERROR_QUIET
            )
            if(FAST2POWER_SYMPY_STATUS EQUAL 0)
                add_test(
                    NAME independent_exact_oracle
                    COMMAND
                        "${Python3_EXECUTABLE}"
                        "${CMAKE_CURRENT_SOURCE_DIR}/tools/independent_exact_oracle.py"
                        --probe
                        "$<TARGET_FILE:independent_exact_probe>"
                )
            endif()
            add_test(
                NAME cubic_form_oracle_smoke
                COMMAND
                    "${Python3_EXECUTABLE}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/tools/validate_cubic_forms.py"
                    --limit
                    200000
                    --high-k-limit
                    2000000
            )
        endif()
    endif()
endif()
