# Fork-only test targets kept separate from upstream engine/CMakeLists.txt to preserve clean rebases.
if(STRATA_BUILD_TESTS)
  # Atomic VmmRange::map_range rollback on mid-range allocation, map, and access failures (mock VMM, no GPU).
  add_executable(vmm_rollback_test tests/core/vmm_rollback_test.cpp)
  target_include_directories(vmm_rollback_test PRIVATE include)
  add_test(NAME vmm_rollback_test COMMAND vmm_rollback_test)
endif()
