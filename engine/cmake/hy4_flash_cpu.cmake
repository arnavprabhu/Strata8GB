# Pure-CPU Hy4-Flash row kernels, expert pool, and host-guard unit tests.
# Included when STRATA_NATIVE_EXPERTS=ON and either STRATA_BUILD_TESTS=ON or (STRATA_ENABLE_CUDA AND STRATA_BUILD_HY4_FLASH).
# Never defines STRATA_HAVE_HY4_FLASH or STRATA_HY4_FLASH_RUNS on the strata executable.
if(TARGET strata_hy4_flash_cpu)
  return()
endif()

option(STRATA_HY4_FLASH_SHARED_POOL "Route Hy4-Flash CPU experts through shared strata::kernels::cpu::ExpertPool" OFF)
add_library(strata_hy4_flash_cpu STATIC
    src/hy4flash_gguf/host_memory.cpp src/hy4flash_gguf/cpu/expert_layout.cpp
    src/hy4flash_gguf/cpu/native_expert.cpp src/hy4flash_gguf/cpu/own_rows.cpp)
if(STRATA_HY4_FLASH_SHARED_POOL)
  target_compile_definitions(strata_hy4_flash_cpu PUBLIC STRATA_HY4_FLASH_SHARED_POOL=1)
else()
  target_sources(strata_hy4_flash_cpu PRIVATE src/hy4flash_gguf/cpu/pool.cpp)
endif()
# Strata's own CPU row kernels (cpu/own_rows.hpp): no ggml. The float sequence of every tier is the same fixed one (32 lane partials, explicit fused multiply-adds, the GPU decode kernels butterfly) with
# no fused multiply-add, so contraction is off for every file of the row kernels (and the glue that does the SwiGLU).
target_include_directories(strata_hy4_flash_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash_gguf)
if(NOT MSVC)
  set_source_files_properties(src/hy4flash_gguf/cpu/own_rows.cpp src/hy4flash_gguf/cpu/native_expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
if(STRATA_CPU_X86)
  target_compile_definitions(strata_hy4_flash_cpu PUBLIC STRATA_OWN_ROWS_X86=1)
  target_sources(strata_hy4_flash_cpu PRIVATE src/hy4flash_gguf/cpu/own_rows_avx2.cpp src/hy4flash_gguf/cpu/own_rows_vnni.cpp)
  if(MSVC)
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_avx2.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx2;-mf16c;-mfma;-ffp-contract=off")
    set_source_files_properties(src/hy4flash_gguf/cpu/own_rows_vnni.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx2;-mf16c;-mfma;-mavx512f;-mavx512vl;-mavx512bw;-mavx512dq;-mavx512vnni;-ffp-contract=off")
  endif()
endif()
target_link_libraries(strata_hy4_flash_cpu PUBLIC strata_kernels_cpu)

if(STRATA_BUILD_TESTS)
  # why rule E: the activation block rules against the exact float64 product on real Q4_K blocks (host only)
  add_executable(hy4_flash_act_rule_accuracy_test tests/hy4flash_gguf/act_rule_accuracy_test.cpp)
  target_include_directories(hy4_flash_act_rule_accuracy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/hy4flash_gguf)
  target_compile_definitions(hy4_flash_act_rule_accuracy_test PRIVATE STRATA_PGEMM_VECTORS="${CMAKE_CURRENT_SOURCE_DIR}/tests/hy4flash_gguf/format-vectors")
  add_test(NAME hy4_flash_act_rule_accuracy_test COMMAND hy4_flash_act_rule_accuracy_test)
  set_tests_properties(hy4_flash_act_rule_accuracy_test PROPERTIES LABELS "host-guard")

  add_executable(hy4_flash_sampler_test tests/hy4flash_gguf/sampler_test.cpp src/hy4flash_gguf/sampler.cpp)
  target_include_directories(hy4_flash_sampler_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME hy4_flash_sampler_test COMMAND hy4_flash_sampler_test)
  set_tests_properties(hy4_flash_sampler_test PROPERTIES LABELS "host-guard")

  add_executable(hy4_flash_expert_resources_test tests/hy4flash_gguf/expert_resources_test.cpp)
  target_link_libraries(hy4_flash_expert_resources_test PRIVATE strata_hy4_flash_cpu)
  add_test(NAME hy4_flash_expert_resources_test COMMAND hy4_flash_expert_resources_test)
  set_tests_properties(hy4_flash_expert_resources_test PROPERTIES LABELS "host-guard")

  add_executable(hy4_flash_cpu_split_fit_test tests/hy4flash_gguf/cpu_split_fit_test.cpp)
  target_include_directories(hy4_flash_cpu_split_fit_test PRIVATE include src/hy4flash_gguf)
  add_test(NAME hy4_flash_cpu_split_fit_test COMMAND hy4_flash_cpu_split_fit_test)
  set_tests_properties(hy4_flash_cpu_split_fit_test PROPERTIES LABELS "host-guard")

  # the confidence-gated Dfly window: its choices, censored labels and costs (no model, no GPU)
  add_executable(hy4_flash_dfly_policy_test tests/hy4flash_gguf/dfly_policy_test.cpp src/hy4flash_gguf/dfly_policy.cpp)
  target_include_directories(hy4_flash_dfly_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME hy4_flash_dfly_policy_test COMMAND hy4_flash_dfly_policy_test)
  set_tests_properties(hy4_flash_dfly_policy_test PROPERTIES LABELS "host-guard")

  # the model's shape from its metadata, on synthetic files (no model, no GPU); --real SHARD reads a real one
  add_executable(hy4_flash_geometry_test tests/hy4flash_gguf/geometry_test.cpp src/hy4flash_gguf/geometry.cpp)
  target_link_libraries(hy4_flash_geometry_test PRIVATE strata_artifact)
  add_test(NAME hy4_flash_geometry_test COMMAND hy4_flash_geometry_test)
  set_tests_properties(hy4_flash_geometry_test PROPERTIES LABELS "host-guard")

  # index.txt v3 / v4: the columns a wrong version would misread (no model, no GPU)
  add_executable(hy4_flash_pack_index_test tests/hy4flash_gguf/pack_index_test.cpp src/core/weights_index.cpp)
  target_link_libraries(hy4_flash_pack_index_test PRIVATE strata_artifact)
  add_test(NAME hy4_flash_pack_index_test COMMAND hy4_flash_pack_index_test)
  set_tests_properties(hy4_flash_pack_index_test PROPERTIES LABELS "host-guard")

  # Strata's own CPU rows and experts against the float64 oracle written from FORMAT-SPEC.md (no ggml, no model, no GPU)
  add_executable(hy4_flash_cpu_experts_test tests/hy4flash_gguf/cpu_experts_test.cpp
                 src/hy4flash_gguf/cpu_experts.cpp)
  target_link_libraries(hy4_flash_cpu_experts_test PRIVATE strata_hy4_flash_cpu)
  add_test(NAME hy4_flash_cpu_experts_test COMMAND hy4_flash_cpu_experts_test)
  set_tests_properties(hy4_flash_cpu_experts_test PROPERTIES LABELS "host-guard")

  add_executable(hy4_flash_own_rows_test tests/hy4flash_gguf/own_rows_test.cpp)
  target_link_libraries(hy4_flash_own_rows_test PRIVATE strata_hy4_flash_cpu)
  target_compile_definitions(hy4_flash_own_rows_test PRIVATE
                             STRATA_FORMAT_VECTORS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/hy4flash_gguf/format-vectors")
  add_test(NAME hy4_flash_own_rows_test COMMAND hy4_flash_own_rows_test)
  set_tests_properties(hy4_flash_own_rows_test PROPERTIES LABELS "host-guard")

  # speed of one expert through CpuExperts and, per tier, through the row kernels (a measuring program, not a test)
  add_executable(hy4_flash_cpu_expert_bench EXCLUDE_FROM_ALL tests/hy4flash_gguf/cpu_expert_bench.cpp
                 src/hy4flash_gguf/cpu_experts.cpp)
  target_link_libraries(hy4_flash_cpu_expert_bench PRIVATE strata_hy4_flash_cpu)
  target_compile_definitions(hy4_flash_cpu_expert_bench PRIVATE BENCH_OWN_ROWS=1)
  add_executable(hy4_flash_own_rows_bench EXCLUDE_FROM_ALL tests/hy4flash_gguf/own_rows_bench.cpp)
  target_link_libraries(hy4_flash_own_rows_bench PRIVATE strata_hy4_flash_cpu)

  add_executable(hy4_flash_engram_hash_test tests/hy4flash_gguf/engram_hash_test.cpp src/hy4flash_gguf/engram.cpp)
  target_include_directories(hy4_flash_engram_hash_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME hy4_flash_engram_hash_test COMMAND hy4_flash_engram_hash_test)
  set_tests_properties(hy4_flash_engram_hash_test PROPERTIES LABELS "host-guard")
endif()
