#pragma once
#include <string>
#include <string_view>
#include <vector>
#include <cstdint>
#include <memory>
#include <filesystem>
#include <concepts>
#include <optional>
#include <span>

namespace klan::lemmatizer {
struct MorphParadigmResult {
    std::string norm;
    std::string form;
    uint8_t morph_type{};
    std::vector<std::string> gram_tags;
    std::optional<size_t> lexeme_id{};
};

struct PhraseMatchResult {
    std::string norm;
    std::string rule;
    uint32_t part_count{};
};

struct AnalysisResult {
    std::vector<MorphParadigmResult> paradigms;
    std::vector<PhraseMatchResult> phrases;
};

template<typename T>
concept LemmatizerLike = requires(T lem, std::string_view text) {
    { lem.analyze(text) } -> std::convertible_to<AnalysisResult>;
    { lem.lemmatize(text) } -> std::convertible_to<std::string>;
    { lem.is_initialized() } -> std::convertible_to<bool>;
};

class ILemmatizer {
public:
    virtual ~ILemmatizer() = default;
    [[nodiscard]] virtual bool initialize(const std::filesystem::path& dict_path = {}) = 0;
    [[nodiscard]] virtual AnalysisResult analyze(std::string_view text) = 0;
    [[nodiscard]] virtual std::string lemmatize(std::string_view word) = 0;
    [[nodiscard]] virtual bool is_initialized() const noexcept = 0;
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual std::string inflect(const MorphParadigmResult&,
                                               std::span<const std::string_view>) const { return {}; }
    static std::unique_ptr<ILemmatizer> create_builtin();
};
}
