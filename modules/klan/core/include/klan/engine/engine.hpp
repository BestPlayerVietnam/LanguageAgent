#pragma once

#include "analysis_mode.hpp"
#include "analysis_result.hpp"
#include "progress.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <future>
#include <filesystem>
#include <stop_token>

#include <klan/lemmatizer/ilemmatizer.hpp>

namespace klan::vocabulary { class WordVocabulary; class PhraseVocabulary; }
namespace klan::semantic { class ThemeList; }

namespace klan::engine {

class Engine {
public:
    explicit Engine(std::shared_ptr<klan::lemmatizer::ILemmatizer> lemmatizer = nullptr);
    ~Engine();

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    /// Set vocabulary for word lookup/learning (non-owning)
    void set_vocabulary(vocabulary::WordVocabulary* words, vocabulary::PhraseVocabulary* phrases = nullptr);

    /// Set stop-word and deleted-word vocabularies
    void set_stop_del(vocabulary::WordVocabulary* stop_voc, vocabulary::WordVocabulary* del_voc);

    /// Set theme list for classification
    void set_themes(semantic::ThemeList* themes);

    // --- Synchronous API (for CLI, tests) ---
    [[nodiscard]] AnalysisResult run(
        std::string_view text,
        AnalysisMode mode = AnalysisMode::Full
    );

    // --- ASYNC API with cancellation (C++20 jthread + stop_token) ---
    [[nodiscard]] std::future<AnalysisResult> run_async(
        std::string text,
        AnalysisMode mode = AnalysisMode::Full,
        std::stop_token stop_token = {},
        ProgressCallback on_progress = nullptr
    );

    // --- Batch file processing ---
    [[nodiscard]] std::future<std::vector<AnalysisResult>> run_batch_async(
        std::vector<std::filesystem::path> files,
        AnalysisMode mode = AnalysisMode::Full,
        std::stop_token stop_token = {},
        ProgressCallback on_progress = nullptr
    );

    // Check if engine is busy
    [[nodiscard]] bool is_running() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace klan::engine
