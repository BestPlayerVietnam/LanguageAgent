#pragma once

/// @file dialing_lemmatizer.hpp
/// @brief Adapter for Dialing morphological library (SimpleAnalyzer)

#include <klan/lemmatizer/ilemmatizer.hpp>
#include <memory>

namespace klan::lemmatizer {

/// Dialing-based lemmatizer for Russian language.
/// Wraps morph::SimpleAnalyzer + dialing::MorphDict.
class DialingLemmatizer : public ILemmatizer {
public:
    DialingLemmatizer();
    ~DialingLemmatizer() override;
    DialingLemmatizer(DialingLemmatizer&&) noexcept;
    DialingLemmatizer& operator=(DialingLemmatizer&&) noexcept;

    /// Initialize with path to directory containing rmorphs.mrd and rgramtab.tab
    [[nodiscard]] bool initialize(const std::filesystem::path& dict_path = {}) override;

    /// Analyze a word: return all possible paradigms with gram tags
    [[nodiscard]] AnalysisResult analyze(std::string_view text) override;

    /// Return the normalized (lemma) form of a word
    [[nodiscard]] std::string lemmatize(std::string_view word) override;

    [[nodiscard]] std::string inflect(const MorphParadigmResult& variant,
                                      std::span<const std::string_view> features) const override;
    [[nodiscard]] bool is_initialized() const noexcept override;
    [[nodiscard]] std::string_view name() const noexcept override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace klan::lemmatizer
