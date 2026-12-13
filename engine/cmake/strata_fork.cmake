# engine/cmake/strata_fork.cmake - Strata8GB fork build, test, and CTest label overlay.
# Included from engine/CMakeLists.txt via a single optional include() hook so upstream syncs stay conflict-free.

# ---- Fork conversation/memory guard tests (CPU / mocked CUDA, no GPU) ----
if(STRATA_BUILD_CONVERSATION_TESTS)
  enable_testing()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/memory_guard_test.cpp" AND NOT TARGET memory_guard_test)
    add_executable(memory_guard_test tests/core/memory_guard_test.cpp src/core/conversation_memory.cpp)
    target_include_directories(memory_guard_test PRIVATE include)
    add_test(NAME memory_guard_test COMMAND memory_guard_test)
    set_tests_properties(memory_guard_test PROPERTIES TIMEOUT 60)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/batch_ram_and_raii_kv_test.cpp" AND NOT TARGET batch_ram_and_raii_kv_test)
    add_executable(batch_ram_and_raii_kv_test tests/core/batch_ram_and_raii_kv_test.cpp)
    target_include_directories(batch_ram_and_raii_kv_test PRIVATE tests/core/mock_cuda include)
    target_link_libraries(batch_ram_and_raii_kv_test PRIVATE Threads::Threads)
    add_test(NAME batch_ram_and_raii_kv_test COMMAND batch_ram_and_raii_kv_test)
    set_tests_properties(batch_ram_and_raii_kv_test PROPERTIES TIMEOUT 60)
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cuda/qi21_dit_alloc_test.cpp" AND NOT TARGET qi21_dit_alloc_test)
    add_executable(qi21_dit_alloc_test
      tests/cuda/qi21_dit_alloc_test.cpp
      src/image/dit/qi21_rope.cpp
      src/image/te/te_dequant_host.cpp)
    target_include_directories(qi21_dit_alloc_test PRIVATE tests/core/mock_cuda tests/core src/image/dit include)
    add_test(NAME qi21_dit_alloc_test COMMAND qi21_dit_alloc_test)
    set_tests_properties(qi21_dit_alloc_test PROPERTIES TIMEOUT 60)
  endif()
  # The production session code (layer.cpp, session.cpp) against a pinned-memory ceiling, CUDA mocked: a --batch slot
  # never spends the pinned headroom, a session copy's release never frees the original's layer state.  The kernel
  # entry points session_init does not reach stay unresolved (GNU ld), so Linux only.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/pinned_session_policy_test.cpp" AND NOT TARGET pinned_session_policy_test)
    add_executable(pinned_session_policy_test tests/core/pinned_session_policy_test.cpp src/core/layer.cpp src/core/session.cpp)
    target_include_directories(pinned_session_policy_test PRIVATE tests/core/mock_cuda include)
    target_link_libraries(pinned_session_policy_test PRIVATE Threads::Threads)
    # (a position-dependent executable: there the unreached entry points are plain zero addresses, no PLT slots)
    target_compile_options(pinned_session_policy_test PRIVATE -fno-pie)
    target_link_options(pinned_session_policy_test PRIVATE -no-pie "LINKER:--unresolved-symbols=ignore-all")
    foreach(scenario staging kv copy)
      add_test(NAME pinned_session_policy_${scenario} COMMAND pinned_session_policy_test ${scenario})
      set_tests_properties(pinned_session_policy_${scenario} PROPERTIES TIMEOUT 60)
    endforeach()
  endif()
endif()

# ---- Fork CPU, Q36, Q4Lite, and backend flag parity tests (no GPU) ----
if(STRATA_BUILD_TESTS)
  enable_testing()
  # RAII GPU/USM handle wrappers: partial init refusal, multi-device teardown, secondary stream sync, non-owning borrow, pre-free hooks, exception-tolerant SYCL destruction (no GPU)
  if(NOT TARGET gpu_handles_test)
    add_executable(gpu_handles_test tests/core/gpu_handles_test.cpp)
    target_include_directories(gpu_handles_test PRIVATE include)
    add_test(NAME gpu_handles_test COMMAND gpu_handles_test)
  endif()
  if(NOT TARGET gpu_handles_cuda_header_test)
    add_executable(gpu_handles_cuda_header_test tests/core/gpu_handles_headers_test.cpp)
    target_compile_definitions(gpu_handles_cuda_header_test PRIVATE TEST_CUDA_HEADERS=1)
    target_include_directories(gpu_handles_cuda_header_test PRIVATE tests/core/mock_gpu include)
    add_test(NAME gpu_handles_cuda_header_test COMMAND gpu_handles_cuda_header_test)
  endif()
  if(NOT TARGET gpu_handles_sycl_header_test)
    add_executable(gpu_handles_sycl_header_test tests/core/gpu_handles_headers_test.cpp)
    target_compile_definitions(gpu_handles_sycl_header_test PRIVATE TEST_SYCL_HEADERS=1)
    target_include_directories(gpu_handles_sycl_header_test PRIVATE tests/core/mock_gpu sycl/include include)
    add_test(NAME gpu_handles_sycl_header_test COMMAND gpu_handles_sycl_header_test)
  endif()
  # 0.2.7 (#3911, #4590): the qwen35 host sampler's penalties on a short (draft-vocab) logit row and reply-only penalty history; header-only, CPU
  if(NOT TARGET qwen35_sampling_test)
    add_executable(qwen35_sampling_test src/qwen35/sampling_test.cpp)
    target_include_directories(qwen35_sampling_test PRIVATE include)
    add_test(NAME qwen35_sampling_test COMMAND qwen35_sampling_test)
  endif()
  # exact speculative sampling for qwen35/q36 (STRATA_Q36_MTP_SAMPLED): sample() parity, fast top-k, spec_row(), speculative loops; header-only, CPU
  if(NOT TARGET qwen35_spec_sample_test)
    add_executable(qwen35_spec_sample_test src/qwen35/spec_sample_test.cpp)
    target_include_directories(qwen35_spec_sample_test PRIVATE include)
    add_test(NAME qwen35_spec_sample_test COMMAND qwen35_spec_sample_test)
  endif()
  # owned-prefill chunk step-down and budget policy (auto-cache fallbacks + serve step-down): header-only, no GPU
  if(NOT TARGET owned_prefill_policy_test)
    add_executable(owned_prefill_policy_test tests/program/owned_prefill_policy_test.cpp)
    target_include_directories(owned_prefill_policy_test PRIVATE include)
    add_test(NAME owned_prefill_policy_test COMMAND owned_prefill_policy_test)
  endif()
  # strata-q36 pin budget, multi-slot GDN checkpoint admission, k8v4 layout/math, and --kv-resident streaming geometry (no GPU)
  if(NOT TARGET q36_memory_policy_test)
    add_executable(q36_memory_policy_test tests/program/q36_memory_policy_test.cpp src/core/conversation_memory.cpp)
    target_include_directories(q36_memory_policy_test PRIVATE include)
    add_test(NAME q36_memory_policy_test COMMAND q36_memory_policy_test)
  endif()
  # strata-q36 --kv-resident ring bookkeeping: chunk cap, contiguous host mirror, eviction boundary from the highest
  # written cell, rollbacks (a CPU model of the ring and the host mirror; no GPU)
  if(NOT TARGET q36_kv_ring_test)
    add_executable(q36_kv_ring_test tests/program/q36_kv_ring_test.cpp)
    target_include_directories(q36_kv_ring_test PRIVATE include)
    add_test(NAME q36_kv_ring_test COMMAND q36_kv_ring_test)
  endif()
  # strata-q36 optional pinned buffers against the pinned-memory headroom, and the HIP shim's host flags (cuda_stub: no GPU)
  if(NOT TARGET q36_host_pin_test)
    add_executable(q36_host_pin_test tests/program/q36_host_pin_test.cpp)
    target_include_directories(q36_host_pin_test BEFORE PRIVATE tests/program/cuda_stub include)
    target_compile_definitions(q36_host_pin_test PRIVATE STRATA_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME q36_host_pin_test COMMAND q36_host_pin_test)
  endif()
  # Qwen3.6 MTP draft-count clamping near ctx and kVerify, warmup/CLI room checks, and flush_mtp fix-row clamping (no GPU)
  if(NOT TARGET q36_mtp_bounds_test)
    add_executable(q36_mtp_bounds_test tests/core/q36_mtp_bounds_test.cpp)
    target_include_directories(q36_mtp_bounds_test PRIVATE include)
    add_test(NAME q36_mtp_bounds_test COMMAND q36_mtp_bounds_test)
  endif()
  # Q4Lite MTP CPU tests: reserve ladder, Q4_G64 GEMV lane math, numeric progression / suffix drafter, and SpecStats bounds (no GPU)
  if(NOT TARGET q4_mtp_reserve_test)
    add_executable(q4_mtp_reserve_test tests/q4lite/q4_mtp_reserve_test.cpp)
    target_include_directories(q4_mtp_reserve_test PRIVATE src/q4lite)
    add_test(NAME q4_mtp_reserve_test COMMAND q4_mtp_reserve_test)
  endif()
  if(NOT TARGET q4_mtp_q4math_test)
    add_executable(q4_mtp_q4math_test tests/q4lite/q4_mtp_q4math_test.cpp)
    target_include_directories(q4_mtp_q4math_test PRIVATE src/q4lite)
    add_test(NAME q4_mtp_q4math_test COMMAND q4_mtp_q4math_test)
  endif()
  if(NOT TARGET q4_draft_test)
    add_executable(q4_draft_test src/q4lite/q4_draft_test.cpp src/q4lite/q4_draft.cpp src/spec/suffix_drafter.cpp)
    target_include_directories(q4_draft_test PRIVATE include src/q4lite)
    add_test(NAME q4_draft_test COMMAND q4_draft_test)
  endif()
  if(NOT TARGET q4_mtp_stats_test)
    add_executable(q4_mtp_stats_test tests/q4lite/q4_mtp_stats_test.cpp)
    target_include_directories(q4_mtp_stats_test PRIVATE src/q4lite)
    add_test(NAME q4_mtp_stats_test COMMAND q4_mtp_stats_test)
  endif()
  # #4474: automatic expert cache VRAM budget planner & fallback rules; header-only, no GPU
  if(NOT TARGET auto_cache_test)
    add_executable(auto_cache_test src/core/auto_cache_test.cpp)
    target_include_directories(auto_cache_test PRIVATE include)
    add_test(NAME auto_cache_test COMMAND auto_cache_test)
  endif()
  # Unified adaptive cache policy resolver (mid-coverage + tiny-cache precedence + profile pinning): header-only, no GPU
  if(NOT TARGET adapt_cache_policy_test)
    add_executable(adapt_cache_policy_test src/core/adapt_cache_policy_test.cpp)
    target_include_directories(adapt_cache_policy_test PRIVATE include)
    add_test(NAME adapt_cache_policy_test COMMAND adapt_cache_policy_test)
  endif()
  # Shared backend flag parity tests: DFlash2 draft cap, SYCL PLE madvise, memory limit guard, unsupported CUDA-only flag warnings (no GPU)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/backend_flag_parity_test.cpp" AND NOT TARGET backend_flag_parity_test)
    add_executable(backend_flag_parity_test
                   tests/core/backend_flag_parity_test.cpp
                   src/core/conversation_memory.cpp
                   sycl/src/ngram/ple_reader.cpp
                   sycl/src/platform/direct_file.cpp)
    target_include_directories(backend_flag_parity_test PRIVATE include)
    target_link_libraries(backend_flag_parity_test PRIVATE Threads::Threads)
    add_test(NAME backend_flag_parity_test COMMAND backend_flag_parity_test)
    set_tests_properties(backend_flag_parity_test PROPERTIES TIMEOUT 60)
  endif()
endif()

# ---- Fork CUDA host-guard options and macros (formerly inline in cmake/backends/cuda.cmake) ----
option(STRATA_CUDA_SPILL_GUARD "Register the cuda_spill_guard CTest check for CUDA kernel libraries" ON)
option(STRATA_Q4_8GB_PARITY_TEST "Build and register q4_8gb_budget_parity_test (the 8 GB KV sizing mirror against the engine's own sizing)" OFF)

macro(strata_q4_8gb_budget_parity)
if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906 AND (STRATA_BUILD_TESTS OR STRATA_Q4_8GB_PARITY_TEST) AND TARGET strata_engine)
  enable_testing()
  if(NOT TARGET q4_8gb_budget_parity_test)
    add_executable(q4_8gb_budget_parity_test tests/q4lite/q4_8gb_budget_parity_test.cpp)
    target_link_libraries(q4_8gb_budget_parity_test PRIVATE strata_engine)
    add_test(NAME q4_8gb_budget_parity_test COMMAND q4_8gb_budget_parity_test)
    # plain arithmetic on the host: no GPU, so it runs with the host guards (ctest --preset cuda-test-host)
    set_tests_properties(q4_8gb_budget_parity_test PROPERTIES TIMEOUT 120 LABELS "host-guard")
  endif()
endif()
endmacro()

if(STRATA_ENABLE_CUDA AND STRATA_CUDA_SPILL_GUARD AND NOT STRATA_ENABLE_HIP AND NOT STRATA_HIP_GFX906)
  enable_testing()
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    if(NOT TEST cuda_spill_guard)
      # static archives only: each member keeps its own per-image ptxas note, which the toolkit-scoped baseline needs. A
      # device-linked (-rdc) image or a linked executable can merge several objects' notes (tools/check_cuda_spills.py, Limit)
      set(_strata_spill_libs)
      foreach(_t strata_kernels strata_core strata_engine strata_prefill strata_qwen35 strata_pf_own strata_pf_fp4)
        if(TARGET ${_t})
          # a host-only stub (the FP4 kernels on a build without sm_120/121) has no SASS to judge: passing it would turn the
          # whole check into "skipped" (77) and hide the other libraries' verdict
          get_target_property(_strata_t_sources ${_t} SOURCES)
          if(NOT _strata_t_sources MATCHES "moe_fp4_tc_absent\\.cpp")
            list(APPEND _strata_spill_libs $<TARGET_FILE:${_t}>)
          endif()
        endif()
      endforeach()
      add_test(NAME cuda_spill_guard COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/check_cuda_spills.py
               --cuobjdump ${CUDAToolkit_BIN_DIR}/cuobjdump${CMAKE_EXECUTABLE_SUFFIX} ${_strata_spill_libs})
      set_tests_properties(cuda_spill_guard PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 LABELS "host-guard")
    endif()
    if(NOT WIN32)   # its stand-in demanglers are sh scripts
      if(NOT TEST check_cuda_spills_unit)
        add_test(NAME check_cuda_spills_unit COMMAND ${Python3_EXECUTABLE} -m unittest tools.test_check_cuda_spills
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
      endif()
      # its real-object tests build with the toolkit (and host compiler) CMake selected for this build, not whichever nvcc
      # comes first on PATH: on a machine with CUDA 12.x on PATH and 13.x selected they would otherwise skip or judge
      # another toolkit's objects
      set(_strata_spill_unit_env "STRATA_TEST_CUDA_BIN=${CUDAToolkit_BIN_DIR}")
      if(CMAKE_CUDA_HOST_COMPILER)
        list(APPEND _strata_spill_unit_env "STRATA_TEST_NVCC_CCBIN=${CMAKE_CUDA_HOST_COMPILER}")
      endif()
      set_tests_properties(check_cuda_spills_unit PROPERTIES LABELS "host-guard" ENVIRONMENT "${_strata_spill_unit_env}")
    endif()
  endif()
endif()

strata_q4_8gb_budget_parity()

# ---- Post-hoc CTest LABELS assignment (host-guard vs gpu-device) ----
get_property(_strata_fork_dir_tests DIRECTORY PROPERTY TESTS)
set(_strata_host_guard_tests
    no_mmq_symbols
    no_ggml_symbols
    iq_nibble_parity_header
    cuda_spill_guard
    check_cuda_spills_unit
    q4_8gb_budget_parity_test)
set(_strata_gpu_device_exact_tests
    iq_nibble_parity_synthetic
    native_dense_parity
    native_dense_types_parity
    prefill_decode_golden
    prefill_fused_moe_test
    prefill_expert_paths_bench
    prefill_fp4_tc_test
    vhead_bitplane_test
    dense_i8_tc_test
    moe_w64_tc_test
    tree_verify_parity
    nvfp4_decode_sm120_test)

foreach(_t IN LISTS _strata_fork_dir_tests)
  if(_t IN_LIST _strata_host_guard_tests)
    set_tests_properties(${_t} PROPERTIES LABELS "host-guard")
  elseif(_t IN_LIST _strata_gpu_device_exact_tests
         OR _t MATCHES "^native_expert_parity_"
         OR _t MATCHES "^prefill_fused_iq_test"
         OR _t MATCHES "^prefill_fused_iq_down$"
         OR _t MATCHES "^prefill_fused_q36_test")
    set_tests_properties(${_t} PROPERTIES LABELS "gpu-device")
  endif()
endforeach()

# Pack tests return 77 when skipped at runtime (e.g., unsupported ISA or missing pack fixture).
foreach(_t expert_parity pool_test)
  if(TEST ${_t})
    set_tests_properties(${_t} PROPERTIES SKIP_RETURN_CODE 77)
  endif()
endforeach()
