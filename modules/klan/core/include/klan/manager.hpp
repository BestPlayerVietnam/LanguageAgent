#pragma once

/// @file manager.hpp
/// @brief KlanManager - central orchestrator connecting all KLAN subsystems

#include <memory>
#include <string>
#include <filesystem>

#include <klan/vocabulary/word_vocabulary.hpp>
#include <klan/vocabulary/phrase_vocabulary.hpp>
#include <klan/morphology/morph_table.hpp>
#include <klan/lemmatizer/ilemmatizer.hpp>
#include <klan/engine/engine.hpp>
#include <klan/semantic/theme_list.hpp>
#include <klan/semantic/syn_relation.hpp>
#include <klan/persist/serializer.hpp>

namespace klan {

/// Configuration for KlanManager
struct Config {
    std::filesystem::path dict_path;
    std::filesystem::path data_path;
    std::string lemmatizer_type = "auto"; // "auto" | "dialing" | "builtin"
    size_t thread_pool_size = 0; // 0 = auto-detect
};

struct ThemeTrainingResult {
    size_t unique_words{};
    size_t word_occurrences{};
    size_t unique_phrases{};
    size_t phrase_occurrences{};
};

/// Central orchestrator - manages all KLAN subsystems.
/// Replaces the old KNManager global singleton with dependency injection.
class KlanManager {
public:
    explicit KlanManager(Config config = {});
    KlanManager(Config config, std::shared_ptr<lemmatizer::ILemmatizer> lemmatizer);
    ~KlanManager();

    // Non-copyable, movable
    KlanManager(const KlanManager&) = delete;
    KlanManager& operator=(const KlanManager&) = delete;
    KlanManager(KlanManager&&) noexcept;
    KlanManager& operator=(KlanManager&&) noexcept;

    /// Get the configuration
    [[nodiscard]] const Config& config() const noexcept;

    /// Check if the manager is initialized
    [[nodiscard]] bool is_initialized() const noexcept;

    // ── Subsystem accessors ──────────────────────────────

    /// Word vocabulary (add/find/remove words)
    [[nodiscard]] vocabulary::WordVocabulary& words() noexcept;
    [[nodiscard]] const vocabulary::WordVocabulary& words() const noexcept;

    /// Phrase vocabulary
    [[nodiscard]] vocabulary::PhraseVocabulary& phrases() noexcept;
    [[nodiscard]] const vocabulary::PhraseVocabulary& phrases() const noexcept;

    /// Morphology table
    [[nodiscard]] morphology::MorphTable& morph_table() noexcept;
    [[nodiscard]] const morphology::MorphTable& morph_table() const noexcept;

    /// Lemmatizer
    [[nodiscard]] lemmatizer::ILemmatizer& lemmatizer() noexcept;

    /// Text analysis engine (sync + async)
    [[nodiscard]] engine::Engine& engine() noexcept;

    /// Theme/topic hierarchy
    [[nodiscard]] semantic::ThemeList& themes() noexcept;
    [[nodiscard]] const semantic::ThemeList& themes() const noexcept;

    /// Synonymy relation
    [[nodiscard]] semantic::SynRelation& synonymy() noexcept;
    [[nodiscard]] const semantic::SynRelation& synonymy() const noexcept;

    /// Stop-word vocabulary (user-managed exclusion list)
    [[nodiscard]] vocabulary::WordVocabulary& stop_words() noexcept;
    [[nodiscard]] const vocabulary::WordVocabulary& stop_words() const noexcept;

    /// Deleted-word vocabulary (never re-add these in Learning)
    [[nodiscard]] vocabulary::WordVocabulary& del_words() noexcept;
    [[nodiscard]] const vocabulary::WordVocabulary& del_words() const noexcept;

    // ── I/O operations ───────────────────────────────────

    /// Save all data to file
    bool save(const std::filesystem::path& path);

    /// Replace the current data with a complete, validated snapshot
    bool load(const std::filesystem::path& path);

    /// Add the frequencies from one labeled text to a statistical theme.
    [[nodiscard]] ThemeTrainingResult train_theme(uint32_t theme_id, std::string_view text);

    // ── Batch operations ────────────────────────────────

    /// Analyze all text files in a folder
    [[nodiscard]] std::vector<engine::AnalysisResult> batch_analyze(
        const std::filesystem::path& folder,
        engine::AnalysisMode mode = engine::AnalysisMode::Learning,
        const std::string& extension = ".txt"
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace klan
