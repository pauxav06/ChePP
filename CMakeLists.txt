cmake_minimum_required(VERSION 3.5)

cmake_policy(SET CMP0079 NEW)
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.9")
    cmake_policy(SET CMP0069 NEW)
endif()
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
    cmake_policy(SET CMP0135 NEW)
endif()

project(ChePP LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(FetchContent)
include(CheckSourceCompiles)
include(CheckSourceRuns)

if (CMAKE_CROSSCOMPILING)
    message("Crosscompiling")
    option(HOST_TOOLS_PATH "Path to directory containing host tools")
    set(CMAKE_PREFIX_PATH ${CMAKE_PREFIX_PATH};${HOST_TOOLS_PATH})
    message(${CMAKE_PREFIX_PATH})
endif()

include(cmake/options.cmake)
include(cmake/warnings.cmake)
include(cmake/optimizations.cmake)
include(cmake/sanitizers.cmake)
include(cmake/targets.cmake)
include(cmake/compat.cmake)
include(cmake/noexcept.cmake)
include(cmake/static.cmake)

# Dependencies

FetchContent_Declare(
        argparse
        GIT_REPOSITORY https://github.com/p-ranav/argparse.git
        GIT_TAG v3.1
)
FetchContent_MakeAvailable(argparse)

FetchContent_Declare(
        hedley
        GIT_REPOSITORY https://github.com/nemequ/hedley.git
        GIT_TAG v15
)
FetchContent_MakeAvailable(hedley)

set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_TESTS ON CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
# Add at global scope to avoid ODR violation
# Requires tweaking of the nnue API to remove all hwy header
# to define this at lower scope
add_compile_definitions(PUBLIC HWY_AUTOTUNE_STDSORT)

FetchContent_Declare(
        highway
        GIT_REPOSITORY https://github.com/google/highway.git
        GIT_TAG 1.4.0
)
FetchContent_MakeAvailable(highway)
set_target_properties(hwy PROPERTIES SYSTEM TRUE)

FetchContent_Declare(
        fathom
        GIT_REPOSITORY https://github.com/jdart1/Fathom.git
        GIT_TAG c9c6fef0dddc05d2e242c183acf5833149ab676d
)
FetchContent_MakeAvailable(fathom)

include(CTest)
enable_testing()

add_subdirectory(engine)
#add_subdirectory(nnue_training)
