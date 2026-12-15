#pragma once

/// @file klan.hpp
/// @brief Main entry point for KLAN library

#include <klan/manager.hpp>

namespace klan {

/// Library version
inline constexpr struct Version {
    int major = 2;
    int minor = 0;
    int patch = 0;
} version;

} // namespace klan
