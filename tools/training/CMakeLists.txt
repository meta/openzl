# Copyright (c) Meta Platforms, Inc. and affiliates.

if (OPENZL_BUILD_TRAINING_TOOLS)
  # Glob relative to this directory so that the tests/ filter cannot match
  # a parent directory of the source tree (e.g. /build/foo-tests/openzl).
  file(
      GLOB_RECURSE training_sources
      RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
      CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

  list(FILTER training_sources EXCLUDE REGEX "(^|/)tests/.*\\.cpp$")
  list(TRANSFORM training_sources PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

  file(
      GLOB_RECURSE training_headers
      RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
      CONFIGURE_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
  )

  list(FILTER training_headers EXCLUDE REGEX "(^|/)tests/.*\\.h$")
  list(TRANSFORM training_headers PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

  add_library(tools_training
    ${training_sources}
  )
  set_property(TARGET tools_training PROPERTY POSITION_INDEPENDENT_CODE ON)

  target_include_directories(tools_training PUBLIC ${PROJECT_SOURCE_DIR})
  target_compile_definitions(tools_training PUBLIC ZDICT_STATIC_LINKING_ONLY)
  apply_openzl_compile_options_to_target(tools_training)
  target_link_libraries(
      tools_training
      PUBLIC
          openzl
          openzl_cpp
          tools_io
          logger)
  add_dependencies(
      tools_training
      openzl
      openzl_cpp
      tools_io
      logger)

  if (OPENZL_BUILD_ML_SELECTOR)
    target_compile_definitions(
        tools_training PRIVATE OPENZL_HAS_ML_SELECTOR_TRAINER=1)
    target_link_libraries(tools_training PUBLIC ml_selector)
    add_dependencies(tools_training ml_selector xgboost_external)
  endif()

  if (OPENZL_BUILD_TESTS AND OPENZL_ALLOW_INTROSPECTION)
    file(
        GLOB_RECURSE
        test_training_srcs
        CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_LIST_DIR}/tests/*.cpp")
    file(
        GLOB_RECURSE
        test_training_headers
        CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_LIST_DIR}/tests/*.h")
    add_executable(test_training ${test_training_srcs} ${test_training_headers})
    if (OPENZL_BUILD_ML_SELECTOR)
      add_dependencies(test_training xgboost_external)
    endif()
    target_link_libraries(
        test_training
        PRIVATE
            tools_training
            openzl
            openzl_cpp
            custom_parsers
            GTest::gtest_main
    )
    apply_openzl_compile_options_to_target(test_training)
    gtest_discover_tests(test_training)
  endif()
endif()
