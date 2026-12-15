#pragma once
#include <klan/lemmatizer/ilemmatizer.hpp>
#include <cstdint>
#include <string>
#include <vector>
#include <chrono>

namespace klan::engine {

struct WordMatch {
    std::string norm;
    std::string form;
    std::string pos;
    size_t position{};     // UTF-8 byte offset
    size_t end_position{}; // exclusive UTF-8 byte offset
    uint8_t morph_type{};
    uint32_t count{1};
    bool is_new{false};
    bool is_stopword{false};
};

struct PhraseMatch {
    std::string norm;
    std::string rule;
    size_t position{};
    size_t end_position{};
    std::vector<std::string> components;
    uint32_t count{1};
    bool is_known{false};
    std::string surface;
    unsigned rule_id{};
    std::string normalized{};
};

enum class MentionKind { Word, Phrase };

struct Mention {
    MentionKind kind{MentionKind::Word};
    size_t start{}; // inclusive UTF-8 byte offset
    size_t end{};   // exclusive UTF-8 byte offset
    std::string surface;
    std::string norm;
    std::string pos;
    std::string rule;
    unsigned rule_id{};
    bool is_known{};
    bool is_stopword{};
    std::vector<std::string> components;
    std::vector<lemmatizer::MorphParadigmResult> variants;
    std::string normalized{};
};

struct ThemeProfile {
    uint32_t theme_id{};
    float proximity{};
    float non_proximity{};
    float relevance{};
    bool is_result{false};
};

struct AnalysisResult {
    std::vector<WordMatch> words;
    std::vector<PhraseMatch> phrases;
    std::vector<ThemeProfile> themes;
    size_t total_tokens{};
    size_t unique_words{};
    size_t unique_phrases{};
    size_t known_phrases{};
    size_t new_words{};
    size_t stop_words_skipped{};
    std::chrono::milliseconds elapsed{};
    bool cancelled{false};
    std::vector<Mention> mentions; // ordered by (start, end), including repeated occurrences
};

} // namespace klan::engine
