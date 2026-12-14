# engine/cmake/strata_fork.cmake - Strata8GB fork-only CTest budget harness & smoke gates.
#
# Included via a single `include(cmake/strata_fork.cmake OPTIONAL)` hook in engine/CMakeLists.txt
# so upstream rebases against Niko1221/Strata stay conflict-free. All fork CTest targets are
# registered under the `fork-8gb-guard` label (and sanitizer-compatible targets also carry
# `offload-sanitizer`).

if(STRATA_BUILD_TESTS)
  set(_strata_fork_guard_targets)

  # 1. Combined 8 GB VRAM / 30.5 GiB host RAM / 262K KV / ExpertPool P/E & L3 prefetch / PLE paging guard
  if(STRATA_NATIVE_EXPERTS AND TARGET strata_kernels_cpu)
    find_package(Threads REQUIRED)
    add_executable(deep_context_8gb_guard
      bench/budget/deep_context_8gb_guard.cpp
      src/core/conversation_memory.cpp
      src/ngram/ple_reader.cpp
      src/platform/direct_file.cpp
      src/platform/memory.cpp
    )
    target_include_directories(deep_context_8gb_guard PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/q4lite"
    )
    target_compile_features(deep_context_8gb_guard PRIVATE cxx_std_17)
    target_link_libraries(deep_context_8gb_guard PRIVATE strata_kernels_cpu Threads::Threads)
    add_test(NAME deep_context_8gb_guard
      COMMAND deep_context_8gb_guard --arena-mb 64 --json "${CMAKE_CURRENT_BINARY_DIR}/deep_context_8gb_guard.json"
    )
    set_tests_properties(deep_context_8gb_guard PROPERTIES
      TIMEOUT 300
      RUN_SERIAL TRUE
      LABELS "fork-8gb-guard;offload-sanitizer"
    )
    list(APPEND _strata_fork_guard_targets deep_context_8gb_guard)
  endif()

  # 2. Bounded bwg_pool_bench smoke gate on x86 hosts (64 MiB arena, 50 calls, FNV-1a sum)
  if(STRATA_CPU_X86 AND TARGET bwg_pool_bench)
    add_test(NAME bwg_pool_bench_smoke
      COMMAND bwg_pool_bench --arena-mb 64 --calls 50 --warm 5 --sum 1
    )
    set_tests_properties(bwg_pool_bench_smoke PROPERTIES
      TIMEOUT 120
      LABELS "fork-8gb-guard"
    )
    list(APPEND _strata_fork_guard_targets bwg_pool_bench)
  endif()

  # 3. Lightweight engine/bench wiring & dangling bench/micro/* audit (read-only; preserves upstream CMake)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/budget/audit_bench_wiring.py")
    add_test(NAME fork_bench_wiring_audit
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/bench/budget/audit_bench_wiring.py"
              --engine-dir "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_tests_properties(fork_bench_wiring_audit PROPERTIES
      TIMEOUT 30
      LABELS "fork-8gb-guard"
    )
  endif()

  # Meta-target for CMakePresets.fork.json and tools/check across x86_64 and ARM64 hosts.
  if(_strata_fork_guard_targets)
    add_custom_target(fork_8gb_guard_all DEPENDS ${_strata_fork_guard_targets})
  else()
    add_custom_target(fork_8gb_guard_all)
  endif()
endif()
