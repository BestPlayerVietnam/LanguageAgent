#pragma once
#include <klan/lemmatizer/ilemmatizer.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace klan::wordfinder {

struct SingleTermMatch {
    std::string norm;
    std::string surface;
    size_t position{}; // UTF-8 byte offset
    size_t length{};   // UTF-8 byte length
    uint8_t morph_type{};
    std::string gram_info;
    std::vector<lemmatizer::MorphParadigmResult> variants;
};

struct MultiTermMatch {
    std::string norm;
    std::string surface;
    size_t position{}; // UTF-8 byte offset
    size_t length{};   // UTF-8 byte length
    std::vector<std::string> components;
    std::string rule;
    unsigned rule_id{};
    std::string normalized{};
};

struct FinderResult {
    std::vector<SingleTermMatch> single_terms;
    std::vector<MultiTermMatch> multi_terms;
    size_t total_tokens{};
    size_t text_length{}; // UTF-8 bytes
    bool cancelled{};
};

} // namespace klan::wordfinder
