# engine/cmake/q4lite_cpu_tests.cmake
#
# Shared registration of pure-CPU q4lite regression tests (no CUDA/HIP toolkit, GPU driver, or GPU libs required).
# Included by:
#   - engine/cmake/backends/cpu.cmake (root engine build)
#   - engine/src/q4lite/CMakeLists.txt (standalone q4lite build)
#   - engine/src/q4lite/kexp_tests/CMakeLists.txt (standalone KEXP / codec tests)
#
# Usage:
#   q4lite_register_cpu_tests(
#     ENGINE_ROOT <path>
#     [CORE_LIB <target>]         # provides all q4lite CPU sources (e.g. q4lite_core)
#     [CODEC_LIB <target>]        # provides strata_reader + direct_file + q4_moe_cpu + ling32_cpu_expert + zstd (e.g. q4k_core)
#     [MOE_CPU_LIB <target>]      # provides q4_moe_cpu* (e.g. strata_kernels_cpu or q4lite_cpu_test_moe)
#     [ARTIFACT_LIB <target>]     # optional strata_artifact interface target
#     [ZSTD_LIB <lib-or-target>]  # zstd library when compiling strata_reader.cpp directly
#     [ZSTD_INCLUDE_DIR <dir>]    # optional zstd include directory
#     [MOE_LIB_HAS_READER]        # set when MOE_CPU_LIB already compiles strata_reader.cpp and links zstd
#     [CODEC_ONLY]                # only register q4_codec_test (for kexp_tests)
#     [INCLUDE_SYCL_PORT_PLE]     # also register q4_ple_sycl_port_test
#     [INCLUDE_MOCK_CUDA_TESTS]   # also register q4_kv_elastic_test (uses tests/core/mock_cuda)
#   )
include_guard(GLOBAL)

function(q4lite_register_cpu_tests)
  set(_opts MOE_LIB_HAS_READER CODEC_ONLY INCLUDE_SYCL_PORT_PLE INCLUDE_MOCK_CUDA_TESTS)
  set(_one ENGINE_ROOT CORE_LIB CODEC_LIB MOE_CPU_LIB ARTIFACT_LIB ZSTD_LIB ZSTD_INCLUDE_DIR)
  cmake_parse_arguments(Q4T "${_opts}" "${_one}" "" ${ARGN})

  if(NOT Q4T_ENGINE_ROOT)
    message(FATAL_ERROR "q4lite_register_cpu_tests: ENGINE_ROOT is required")
  endif()

  set(_eng "${Q4T_ENGINE_ROOT}")
  set(_q4_src "${_eng}/src/q4lite")
  set(_l32_src "${_eng}/src/ling32")
  set(_tests_dir "${_eng}/tests/q4lite")

  if(MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
    set(_q4_strict_fp "/fp:precise;/clang:-ffp-contract=off")
  elseif(MSVC)
    set(_q4_strict_fp "/fp:precise")
  else()
    set(_q4_strict_fp "-ffp-contract=off")
  endif()

  # --- q4_codec_test (E8P codebook, golden decode, q4_expf, fwht128, Ling-3.2 CPU cross-check, Q8 vs float) ---
  if(NOT TARGET q4_codec_test AND EXISTS "${_tests_dir}/q4_codec_test.cpp")
    if(Q4T_CODEC_LIB)
      add_executable(q4_codec_test "${_tests_dir}/q4_codec_test.cpp")
      target_link_libraries(q4_codec_test PRIVATE ${Q4T_CODEC_LIB})
    elseif(Q4T_CORE_LIB)
      add_executable(q4_codec_test
        "${_tests_dir}/q4_codec_test.cpp"
        "${_l32_src}/ling32_cpu_expert.cpp")
      target_include_directories(q4_codec_test PRIVATE "${_eng}/include" "${_q4_src}" "${_l32_src}")
      target_link_libraries(q4_codec_test PRIVATE ${Q4T_CORE_LIB})
      if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC AND NOT STRATA_PORTABLE)
        set_property(SOURCE "${_l32_src}/ling32_cpu_expert.cpp" APPEND PROPERTY COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;${_q4_strict_fp}")
      else()
        set_property(SOURCE "${_l32_src}/ling32_cpu_expert.cpp" APPEND PROPERTY COMPILE_OPTIONS "${_q4_strict_fp}")
      endif()
    elseif(Q4T_MOE_CPU_LIB)
      set(_codec_srcs
        "${_tests_dir}/q4_codec_test.cpp"
        "${_l32_src}/ling32_cpu_expert.cpp"
        "${_eng}/src/platform/direct_file.cpp")
      if(NOT Q4T_MOE_LIB_HAS_READER)
        list(APPEND _codec_srcs "${_eng}/src/artifact/strata_reader.cpp")
      endif()
      add_executable(q4_codec_test ${_codec_srcs})
      target_include_directories(q4_codec_test PRIVATE "${_eng}/include" "${_q4_src}" "${_l32_src}")
      if(Q4T_ZSTD_INCLUDE_DIR)
        target_include_directories(q4_codec_test PRIVATE "${Q4T_ZSTD_INCLUDE_DIR}")
      endif()
      target_link_libraries(q4_codec_test PRIVATE ${Q4T_MOE_CPU_LIB} Threads::Threads)
      if(NOT Q4T_MOE_LIB_HAS_READER AND Q4T_ZSTD_LIB)
        target_link_libraries(q4_codec_test PRIVATE ${Q4T_ZSTD_LIB})
      endif()
      if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC AND NOT STRATA_PORTABLE)
        set_property(SOURCE "${_l32_src}/ling32_cpu_expert.cpp" APPEND PROPERTY COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;${_q4_strict_fp}")
      else()
        set_property(SOURCE "${_l32_src}/ling32_cpu_expert.cpp" APPEND PROPERTY COMPILE_OPTIONS "${_q4_strict_fp}")
      endif()
    endif()
    if(TARGET q4_codec_test)
      if(MSVC)
        target_compile_options(q4_codec_test PRIVATE ${_q4_strict_fp})
      endif()
      set(_q4_golden "${_tests_dir}/data/golden_codec.bin")
      if(EXISTS "${_q4_golden}")
        add_test(NAME q4_codec_test COMMAND q4_codec_test "${_q4_golden}" $ENV{Q4_COMPACT_FILE})
      endif()
    endif()
  endif()

  if(Q4T_CODEC_ONLY)
    return()
  endif()

  # --- Header-only pure-CPU q4lite tests ---
  foreach(_hdr_test
      q4_mtp_reserve_test
      q4_mtp_q4math_test
      q4_mtp_stats_test
      q4_sealkv_math_test
      q4_qsa_env_math_test
      q4_bw_headroom_test
      q4_mixed_logits_test
      q4_spec_math_test
      q4_graph_epoch_test)
    if(NOT TARGET ${_hdr_test} AND EXISTS "${_tests_dir}/${_hdr_test}.cpp")
      add_executable(${_hdr_test} "${_tests_dir}/${_hdr_test}.cpp")
      target_include_directories(${_hdr_test} PRIVATE "${_q4_src}")
      add_test(NAME ${_hdr_test} COMMAND ${_hdr_test})
    endif()
  endforeach()

  if(NOT TARGET q4_dflash2_draft_limit_test AND EXISTS "${_tests_dir}/q4_dflash2_draft_limit_test.cpp")
    add_executable(q4_dflash2_draft_limit_test "${_tests_dir}/q4_dflash2_draft_limit_test.cpp")
    target_include_directories(q4_dflash2_draft_limit_test PRIVATE "${_eng}/include")
    add_test(NAME q4_dflash2_draft_limit_test COMMAND q4_dflash2_draft_limit_test)
    add_test(NAME q4_dflash2_draft_limit_env_test COMMAND q4_dflash2_draft_limit_test)
    set_tests_properties(q4_dflash2_draft_limit_env_test PROPERTIES ENVIRONMENT "STRATA_DF2_MAX_DRAFTS=4")
  endif()

  foreach(_inc_hdr_test q4_8gb_budget_test q4_elastic_pin_plan_test)
    if(NOT TARGET ${_inc_hdr_test} AND EXISTS "${_tests_dir}/${_inc_hdr_test}.cpp")
      add_executable(${_inc_hdr_test} "${_tests_dir}/${_inc_hdr_test}.cpp")
      target_include_directories(${_inc_hdr_test} PRIVATE "${_eng}/include" "${_q4_src}")
      add_test(NAME ${_inc_hdr_test} COMMAND ${_inc_hdr_test})
    endif()
  endforeach()

  if(Q4T_INCLUDE_MOCK_CUDA_TESTS AND NOT TARGET q4_kv_elastic_test AND EXISTS "${_tests_dir}/q4_kv_elastic_test.cpp")
    add_executable(q4_kv_elastic_test "${_tests_dir}/q4_kv_elastic_test.cpp")
    target_include_directories(q4_kv_elastic_test BEFORE PRIVATE "${_eng}/tests/core/mock_cuda")
    target_include_directories(q4_kv_elastic_test PRIVATE "${_eng}/include" "${_q4_src}" "${_l32_src}")
    add_test(NAME q4_kv_elastic_test COMMAND q4_kv_elastic_test)
  endif()

  # --- q4_draft_test (numeric progression + suffix drafter) ---
  if(NOT TARGET q4_draft_test AND EXISTS "${_q4_src}/q4_draft_test.cpp")
    if(Q4T_CORE_LIB)
      add_executable(q4_draft_test "${_q4_src}/q4_draft_test.cpp")
      target_include_directories(q4_draft_test PRIVATE "${_eng}/include" "${_q4_src}")
      target_link_libraries(q4_draft_test PRIVATE ${Q4T_CORE_LIB})
    else()
      add_executable(q4_draft_test
        "${_q4_src}/q4_draft_test.cpp"
        "${_q4_src}/q4_draft.cpp"
        "${_eng}/src/spec/suffix_drafter.cpp")
      target_include_directories(q4_draft_test PRIVATE "${_eng}/include" "${_q4_src}")
    endif()
    add_test(NAME q4_draft_test COMMAND q4_draft_test)
  endif()

  # --- q4_host_budget_test ---
  if(NOT TARGET q4_host_budget_test AND EXISTS "${_tests_dir}/q4_host_budget_test.cpp")
    if(Q4T_CORE_LIB)
      add_executable(q4_host_budget_test "${_tests_dir}/q4_host_budget_test.cpp")
      target_include_directories(q4_host_budget_test PRIVATE "${_q4_src}")
      target_link_libraries(q4_host_budget_test PRIVATE ${Q4T_CORE_LIB})
    else()
      add_executable(q4_host_budget_test
        "${_tests_dir}/q4_host_budget_test.cpp"
        "${_eng}/src/core/conversation_memory.cpp")
      target_include_directories(q4_host_budget_test PRIVATE "${_eng}/include" "${_q4_src}")
    endif()
    add_test(NAME q4_host_budget_test COMMAND q4_host_budget_test)
  endif()

  # --- q4_ple_test (and optional q4_ple_sycl_port_test) ---
  if(NOT TARGET q4_ple_test AND EXISTS "${_tests_dir}/q4_ple_test.cpp")
    if(Q4T_CORE_LIB)
      add_executable(q4_ple_test "${_tests_dir}/q4_ple_test.cpp")
      target_link_libraries(q4_ple_test PRIVATE ${Q4T_CORE_LIB})
    else()
      add_executable(q4_ple_test
        "${_tests_dir}/q4_ple_test.cpp"
        "${_q4_src}/q4_ple.cpp"
        "${_eng}/src/kernels/ngram.cpp"
        "${_eng}/src/ngram/ple_reader.cpp"
        "${_eng}/src/platform/direct_file.cpp"
        "${_eng}/src/platform/memory.cpp")
      target_include_directories(q4_ple_test PRIVATE "${_eng}/include")
      if(Q4T_ARTIFACT_LIB)
        target_link_libraries(q4_ple_test PRIVATE ${Q4T_ARTIFACT_LIB})
      endif()
      target_link_libraries(q4_ple_test PRIVATE Threads::Threads)
    endif()
    add_test(NAME q4_ple_test COMMAND q4_ple_test)
  endif()

  if(Q4T_INCLUDE_SYCL_PORT_PLE AND NOT TARGET q4_ple_sycl_port_test AND EXISTS "${_q4_src}/sycl/port/q4_ple.cpp")
    add_executable(q4_ple_sycl_port_test
      "${_tests_dir}/q4_ple_test.cpp"
      "${_q4_src}/sycl/port/q4_ple.cpp"
      "${_eng}/src/kernels/ngram.cpp"
      "${_eng}/src/ngram/ple_reader.cpp"
      "${_eng}/src/platform/direct_file.cpp"
      "${_eng}/src/platform/memory.cpp")
    target_include_directories(q4_ple_sycl_port_test PRIVATE "${_eng}/include")
    if(Q4T_ARTIFACT_LIB)
      target_link_libraries(q4_ple_sycl_port_test PRIVATE ${Q4T_ARTIFACT_LIB})
    endif()
    target_link_libraries(q4_ple_sycl_port_test PRIVATE Threads::Threads)
    add_test(NAME q4_ple_sycl_port_test COMMAND q4_ple_sycl_port_test)
  endif()

  # --- q4_vision_prompt_test (placeholder expansion, M-RoPE layout; no GPU, no weights) ---
  if(NOT TARGET q4_vision_prompt_test AND EXISTS "${_tests_dir}/q4_vision_prompt_test.cpp")
    if(Q4T_CORE_LIB)
      add_executable(q4_vision_prompt_test "${_tests_dir}/q4_vision_prompt_test.cpp")
      target_link_libraries(q4_vision_prompt_test PRIVATE ${Q4T_CORE_LIB})
    else()
      set(_vis_srcs
        "${_tests_dir}/q4_vision_prompt_test.cpp"
        "${_l32_src}/ling32_vision.cpp")
      if(NOT Q4T_MOE_LIB_HAS_READER)
        list(APPEND _vis_srcs "${_eng}/src/artifact/strata_reader.cpp")
      endif()
      add_executable(q4_vision_prompt_test ${_vis_srcs})
      target_include_directories(q4_vision_prompt_test PRIVATE "${_eng}/include")
      if(Q4T_MOE_LIB_HAS_READER AND Q4T_MOE_CPU_LIB)
        target_link_libraries(q4_vision_prompt_test PRIVATE ${Q4T_MOE_CPU_LIB})
      elseif(Q4T_ZSTD_LIB)
        if(Q4T_ZSTD_INCLUDE_DIR)
          target_include_directories(q4_vision_prompt_test PRIVATE "${Q4T_ZSTD_INCLUDE_DIR}")
        endif()
        target_link_libraries(q4_vision_prompt_test PRIVATE ${Q4T_ZSTD_LIB})
      endif()
    endif()
    add_test(NAME q4_vision_prompt_test COMMAND q4_vision_prompt_test)
  endif()

  # --- q4_specmoeoff_cpu_test (SpecMoEOff++ CPU SIMD parity against scalar tier, 0 ULP, codes 1..8) ---
  if(NOT TARGET q4_specmoeoff_cpu_test AND EXISTS "${_tests_dir}/q4_specmoeoff_cpu_test.cpp")
    if(Q4T_CORE_LIB)
      add_executable(q4_specmoeoff_cpu_test "${_tests_dir}/q4_specmoeoff_cpu_test.cpp")
      target_include_directories(q4_specmoeoff_cpu_test PRIVATE "${_q4_src}")
      target_link_libraries(q4_specmoeoff_cpu_test PRIVATE ${Q4T_CORE_LIB})
      add_test(NAME q4_specmoeoff_cpu_test COMMAND q4_specmoeoff_cpu_test)
    elseif(Q4T_MOE_CPU_LIB)
      add_executable(q4_specmoeoff_cpu_test "${_tests_dir}/q4_specmoeoff_cpu_test.cpp")
      target_include_directories(q4_specmoeoff_cpu_test PRIVATE "${_eng}/include" "${_q4_src}")
      target_link_libraries(q4_specmoeoff_cpu_test PRIVATE ${Q4T_MOE_CPU_LIB} Threads::Threads)
      add_test(NAME q4_specmoeoff_cpu_test COMMAND q4_specmoeoff_cpu_test)
    endif()
  endif()

  # --- q4_attn_sizing_test (pure-C++ host attention scratch sizing & elastic ix_pooled KV pool specs) ---
  if(NOT TARGET q4_attn_sizing_test AND EXISTS "${_tests_dir}/q4_attn_sizing_test.cpp")
    if(Q4T_CORE_LIB)
      add_executable(q4_attn_sizing_test "${_tests_dir}/q4_attn_sizing_test.cpp")
      target_include_directories(q4_attn_sizing_test PRIVATE "${_q4_src}")
      target_link_libraries(q4_attn_sizing_test PRIVATE ${Q4T_CORE_LIB})
    else()
      add_executable(q4_attn_sizing_test
        "${_tests_dir}/q4_attn_sizing_test.cpp"
        "${_q4_src}/q4_attn_sizing.cpp")
      target_include_directories(q4_attn_sizing_test PRIVATE "${_eng}/include" "${_q4_src}")
    endif()
    add_test(NAME q4_attn_sizing_test COMMAND q4_attn_sizing_test)
  endif()
endfunction()
