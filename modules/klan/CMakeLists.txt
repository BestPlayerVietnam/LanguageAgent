cmake_minimum_required(VERSION 3.20)
project(KLAN
    VERSION 2.0.0
    DESCRIPTION "KLAN - Complex Linguistic Analyzer"
    LANGUAGES CXX
)

# ──────────────────────────────────────────────
# Global C++20 settings
# ──────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/$<CONFIG>")
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

# Default build type
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

# ──────────────────────────────────────────────
# Compiler options
# ──────────────────────────────────────────────
include(cmake/CompilerOptions.cmake)

# ──────────────────────────────────────────────
# Options
# ──────────────────────────────────────────────
option(KLAN_BUILD_TESTS    "Build unit tests"          ON)
option(KLAN_BUILD_API      "Build REST API server"     OFF)
option(KLAN_BUILD_CLI      "Build CLI tool"            ON)
option(KLAN_BUILD_WORDFINDER "Build WordFinder module" ON)
option(KLAN_USE_DIALING    "Enable external Dialing sources and ICU" OFF)
set(KLAN_DIALING_SOURCE "" CACHE PATH "External Dialing morph directory containing inc and src")
set(KLAN_DIALING_TEST_DATA "" CACHE PATH "External dictionary directory for Dialing integration tests")

if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT KLAN_USE_DIALING)
    # Keep the standalone CLI runnable without the MinGW toolchain on PATH.
    add_link_options(-static)
endif()

# ──────────────────────────────────────────────
# Subdirectories
# ──────────────────────────────────────────────
add_subdirectory(core)

if(KLAN_USE_DIALING)
    add_subdirectory(lemmatizer/dialing)
endif()

if(KLAN_BUILD_WORDFINDER)
    add_subdirectory(wordfinder)
endif()

# Shared JSON schema for the command line and HTTP frontends.
if(KLAN_BUILD_API OR KLAN_BUILD_CLI)
    include(FetchContent)
    FetchContent_Declare(json
        URL https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.11.3
        URL_HASH SHA256=0d8ef5af7f9794e3263480193c491549b2ba6cc74bb018906202ada498a79406
        TLS_VERIFY TRUE
    )
    FetchContent_MakeAvailable(json)
endif()

if(KLAN_BUILD_CLI)
    add_subdirectory(cli)
endif()

if(KLAN_BUILD_API)
    add_subdirectory(api)
endif()

if(KLAN_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ──────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────
message(STATUS "")
message(STATUS "╔══════════════════════════════════════╗")
message(STATUS "║   KLAN ${PROJECT_VERSION} - Build Configuration   ║")
message(STATUS "╠══════════════════════════════════════╣")
message(STATUS "║  C++ Standard:  ${CMAKE_CXX_STANDARD}                   ║")
message(STATUS "║  Build Type:    ${CMAKE_BUILD_TYPE}              ║")
message(STATUS "║  Compiler:      ${CMAKE_CXX_COMPILER_ID}                 ║")
message(STATUS "║  Tests:         ${KLAN_BUILD_TESTS}                    ║")
message(STATUS "║  API Server:    ${KLAN_BUILD_API}                    ║")
message(STATUS "║  CLI:           ${KLAN_BUILD_CLI}                    ║")
message(STATUS "║  WordFinder:    ${KLAN_BUILD_WORDFINDER}                    ║")
message(STATUS "║  Dialing:       ${KLAN_USE_DIALING}                    ║")
message(STATUS "╚══════════════════════════════════════╝")
message(STATUS "")
