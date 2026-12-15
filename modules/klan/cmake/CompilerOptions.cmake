# ──────────────────────────────────────────────
# Compiler warnings and options for KLAN
# ──────────────────────────────────────────────

# MSVC
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    add_compile_options(
        /utf-8          # Source and execution charset = UTF-8
        /W4             # Warning level 4
        /WX-            # Don't treat warnings as errors (yet)
        /permissive-    # Strict conformance mode
        /Zc:__cplusplus # Report correct __cplusplus value
        /EHsc           # Exception handling model
    )

    # Debug: Address Sanitizer
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        add_compile_options(/fsanitize=address)
    endif()

# Clang / GCC
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options(
        -Wall -Wextra -Wpedantic
        -Wno-unused-parameter
        -Wconversion
        -Wshadow
    )

    # Debug: Sanitizers
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    endif()
endif()
