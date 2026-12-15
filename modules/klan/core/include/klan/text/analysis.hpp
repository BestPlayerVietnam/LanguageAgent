#pragma once

#include <klan/lemmatizer/ilemmatizer.hpp>
#include <array>
#include <cstddef>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace klan::text {

struct Token {
    size_t start{};
    size_t end{};
    size_t characters{};
    bool separated{}; // punctuation or a line break before this token
    std::vector<lemmatizer::MorphParadigmResult> variants;
};

struct Term {
    size_t word_count{};
    std::string norm;
    std::string rule;
    unsigned rule_id{};
    std::vector<std::string> components;
    std::string normalized{};
};

struct TechnicalCandidate {
    size_t start{};
    size_t end{};
    std::string surface;
    std::string norm;
    std::string rule;
    unsigned rule_id{};
    std::vector<std::string> components;
    std::vector<std::string> evidence;
};

[[nodiscard]] std::vector<TechnicalCandidate> technical_terms(
    std::string_view input, lemmatizer::ILemmatizer* lemmatizer, size_t max_words = 5);
struct ConcordanceHit {
    size_t start{};
    size_t end{};
    size_t context_start{};
    size_t context_end{};
    std::string surface;
    std::string left;
    std::string right;
};

[[nodiscard]] std::vector<Token> tokenize(std::string_view input, std::stop_token stop = {});
[[nodiscard]] std::string fold(std::string_view input);
[[nodiscard]] std::string_view part_of_speech(const lemmatizer::MorphParadigmResult& variant);
void analyze_token(Token& token, std::string_view input, lemmatizer::ILemmatizer* lemmatizer);
[[nodiscard]] const lemmatizer::MorphParadigmResult& primary(const Token& token);
[[nodiscard]] Term match_rule(std::span<const Token> words,
                              const lemmatizer::ILemmatizer* lemmatizer = nullptr);
[[nodiscard]] std::vector<ConcordanceHit> concordance(
    std::string_view input, std::string_view query, lemmatizer::ILemmatizer* lemmatizer,
    size_t window = 5, bool case_sensitive = false);

} // namespace klan::text
