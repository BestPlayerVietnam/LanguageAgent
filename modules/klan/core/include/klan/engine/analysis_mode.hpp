#pragma once
#include <cstdint>
#include <optional>
#include <string_view>

namespace klan::engine {

enum class AnalysisMode : uint8_t {
    Morphological = 0,  // Tokenize and analyze morphology
    WordSearch    = 1,  // Find words from the vocabulary
    TextAnalysis  = 2,  // Analyze morphology and classify by themes
    PhraseSearch  = 3,  // Find phrases from the vocabulary
    Full          = 4,  // Morphology, rule and vocabulary phrases, themes
    Learning      = 5,  // Full plus vocabulary updates
    TermExtraction = 6  // Read-only word and phrase analysis
};

[[nodiscard]] constexpr std::optional<AnalysisMode> parse_analysis_mode(std::string_view mode) {
    if (mode == "morphological" || mode == "quick") return AnalysisMode::Morphological;
    if (mode == "words") return AnalysisMode::WordSearch;
    if (mode == "text") return AnalysisMode::TextAnalysis;
    if (mode == "phrases") return AnalysisMode::PhraseSearch;
    if (mode == "full") return AnalysisMode::Full;
    if (mode == "learning") return AnalysisMode::Learning;
    return std::nullopt;
}

} // namespace klan::engine
