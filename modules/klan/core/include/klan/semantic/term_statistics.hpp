#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace klan {
class KlanManager;

namespace semantic {

struct ThemeTermWeight {
    uint32_t theme_id{};
    uint64_t occurrences{};
    uint64_t documents{};
    double topic_idf{};
    double absolute_raw{};
    double relative_raw{};
    double absolute{};
    double relative{};
    std::optional<double> emi;
};

struct TermStatistics {
    std::string kind;
    std::string norm;
    std::string rule;
    uint8_t type{};
    uint64_t occurrences{};
    std::optional<uint64_t> document_frequency;
    double tf{};
    std::optional<double> idf;
    std::optional<double> tf_idf;
    std::vector<ThemeTermWeight> theme_weights;
};

struct CorpusStatistics {
    std::vector<uint32_t> theme_ids;
    uint64_t documents{};
    uint64_t word_occurrences{};
    uint64_t emi_corpus_occurrences{};
    uint64_t phrase_occurrences{};
    bool document_frequencies_complete{};
    std::vector<TermStatistics> terms;
};

/// Legacy KLAN EMI, using word-occurrence marginals and the original scale of 1000.
[[nodiscard]] std::optional<double> emi_weight(uint64_t corpus_occurrences, uint64_t term_occurrences,
                                               uint64_t theme_occurrences, uint64_t in_theme);

[[nodiscard]] CorpusStatistics calculate_statistics(const KlanManager& manager,
                                                     std::optional<uint32_t> scope = std::nullopt,
                                                     std::string_view filter = {});

enum class ThemeWeightMethod { AbsoluteTfidf, RelativeTfidf, Emi };

[[nodiscard]] std::optional<ThemeWeightMethod> parse_weight_method(std::string_view name);
[[nodiscard]] std::string_view weight_method_name(ThemeWeightMethod method);

struct ThemeRank {
    uint32_t theme_id{};
    std::string name;
    double score{};
    size_t matched_words{};
    size_t matched_phrases{};
};

[[nodiscard]] std::vector<ThemeRank> rank_themes(KlanManager& manager, std::string_view input,
                                                 ThemeWeightMethod method,
                                                 std::optional<uint32_t> scope = std::nullopt);

} // namespace semantic
} // namespace klan
