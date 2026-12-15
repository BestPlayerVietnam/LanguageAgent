#pragma once
#include <cstddef>
#include <functional>

namespace klan::engine {

struct Progress {
    size_t files_total{};
    size_t files_processed{};
    size_t bytes_total{};
    size_t bytes_processed{};
    size_t words_found{};
    size_t phrases_found{};
    double elapsed_seconds{};

    [[nodiscard]] double percent() const noexcept {
        return files_total > 0 ? static_cast<double>(files_processed) * 100.0 / files_total : 0.0;
    }
};

using ProgressCallback = std::function<void(const Progress&)>;

} // namespace klan::engine
