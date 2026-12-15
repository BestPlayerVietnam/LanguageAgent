include(FetchContent)

# ── cpp-httplib (header-only HTTP server) ───────────
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF)
FetchContent_Declare(httplib
    URL https://codeload.github.com/yhirose/cpp-httplib/tar.gz/refs/tags/v0.18.3
    URL_HASH SHA256=a0567bcd6c3fe5cef1b329b96245119047f876b49e06cc129a36a7a8dffe173e
    TLS_VERIFY TRUE
)
FetchContent_MakeAvailable(httplib)

add_executable(klan_api main.cpp)

target_link_libraries(klan_api
    PRIVATE
        klan_core
        httplib::httplib
        nlohmann_json::nlohmann_json
)

# Keep the web assets up to date next to the executable.
add_custom_target(klan_api_web
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/web" "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/web"
    VERBATIM
)
add_dependencies(klan_api klan_api_web)

if(KLAN_BUILD_WORDFINDER)
    target_link_libraries(klan_api PRIVATE klan_wordfinder)
    target_compile_definitions(klan_api PRIVATE KLAN_FRONTEND_WORDFINDER=1)
endif()
