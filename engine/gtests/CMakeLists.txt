include(FetchContent)

find_package(GTest QUIET)
if(NOT GTest_FOUND AND NOT TARGET gtest)
    message(STATUS "GoogleTest not found. Fetching from GitHub...")

    FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

    FetchContent_MakeAvailable(googletest)
endif()

include(GoogleTest)

set (CORE_SOURCES
    perft_tests.cpp
    repetitions_test.cpp
    zobrist_tests.cpp
    types_test.cpp
)
add_executable(ChePP_core_tests ${CORE_SOURCES} core_environment.cpp)

target_link_libraries(ChePP_core_tests PRIVATE GTest::gtest GTest::gtest_main ChePP_core
        options compat target warnings optimization noexcept)
enable_lto(ChePP_core_tests)

gtest_discover_tests(ChePP_core_tests)

# Layer tests also compile and register extra test-only shapes.
set(NNUE_LAYER_TESTS
        accum_test.cpp
        relu_test.cpp
        affine_test.cpp
        pairwise_test.cpp
        sqr_relu_test.cpp
)

foreach (TESTFILE IN LISTS NNUE_LAYER_TESTS)
    get_filename_component(TESTNAME ${TESTFILE} NAME_WE)
    add_executable(${TESTNAME} ${TESTFILE} core_environment.cpp)
    target_link_libraries(${TESTNAME} PRIVATE
            GTest::gtest GTest::gtest_main ChePP_core ChePP_nnue hwy
            options compat warnings optimization noexcept)
    target_include_directories(${TESTNAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    gtest_discover_tests(${TESTNAME})
endforeach ()

add_executable(nnue_test nnue_test.cpp core_environment.cpp)
target_link_libraries(nnue_test PRIVATE
        GTest::gtest GTest::gtest_main ChePP_core ChePP_nnue
        options compat warnings optimization noexcept)
gtest_discover_tests(nnue_test)

add_executable(uci_test uci_test.cpp core_environment.cpp)
target_link_libraries(uci_test PRIVATE
        GTest::gtest GTest::gtest_main ChePP_core ChePP_nnue ChePP_engine
        options compat warnings optimization noexcept)
gtest_discover_tests(uci_test)
