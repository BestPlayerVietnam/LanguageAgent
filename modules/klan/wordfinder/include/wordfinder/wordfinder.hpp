#pragma once
#include <wordfinder/types.hpp>
#include <klan/lemmatizer/ilemmatizer.hpp>
#include <memory>
#include <string_view>
#include <string>
#include <functional>
#include <stop_token>
#include <future>

namespace klan::wordfinder {

/// Configuration for WordFinder
struct FinderConfig {
    bool use_prediction = false;   // reserved for a lemmatizer with prediction
    bool case_sensitive = false;   // preserve the case of unrecognized words
    size_t min_word_length = 2;    // minimum number of letters/digits for single terms
    size_t max_phrase_gap = 3;     // maximum UTF-8 bytes of whitespace between phrase components
};

using FinderProgressCallback = std::function<void(size_t bytes_processed, size_t bytes_total)>;

/// WordFinder - pattern-based term search in text.
/// Replaces legacy WF_Main with clean, stateless, thread-safe API.
class WordFinder {
public:
    explicit WordFinder(std::shared_ptr<klan::lemmatizer::ILemmatizer> lemmatizer,
                       FinderConfig config = {});
    ~WordFinder();
    WordFinder(WordFinder&&) noexcept;
    WordFinder& operator=(WordFinder&&) noexcept;
    WordFinder(const WordFinder&) = delete;
    WordFinder& operator=(const WordFinder&) = delete;

    /// Run term search on text (synchronous)
    [[nodiscard]] FinderResult find(
        std::string_view text,
        std::stop_token stop_token = {}) const;

    /// Run term search on text (async, returns future)
    [[nodiscard]] std::future<FinderResult> find_async(
        std::string text,
        std::stop_token stop_token = {},
        FinderProgressCallback on_progress = nullptr) const;

    /// Check if the finder is ready
    [[nodiscard]] bool is_ready() const noexcept;

    /// Get config
    [[nodiscard]] const FinderConfig& config() const noexcept;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace klan::wordfinder
