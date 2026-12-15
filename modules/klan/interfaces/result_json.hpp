#pragma once

#include <klan/engine/analysis_result.hpp>
#include <klan/text/analysis.hpp>
#include <klan/semantic/term_statistics.hpp>
#include <nlohmann/json.hpp>
#ifdef KLAN_FRONTEND_WORDFINDER
#include <wordfinder/types.hpp>
#endif

namespace klan::frontend {

using nlohmann::json;

inline json variants_json(const std::vector<lemmatizer::MorphParadigmResult>& variants) {
    auto result = json::array();
    for (const auto& variant : variants) {
        result.push_back({{"norm", variant.norm}, {"pos", text::part_of_speech(variant)},
                          {"gram_tags", variant.gram_tags}, {"morph_type", variant.morph_type}});
    }
    return result;
}

inline json analysis_json(const engine::AnalysisResult& result) {
    auto words = json::array();
    for (const auto& word : result.words) {
        json row{{"norm", word.norm}, {"form", word.form}, {"pos", word.pos},
                 {"position", word.position}, {"end_position", word.end_position},
                 {"count", word.count}, {"is_stopword", word.is_stopword}};
        if (word.is_new) row["is_new"] = true;
        words.push_back(std::move(row));
    }

    auto phrases = json::array();
    for (const auto& phrase : result.phrases) {
        json row{{"norm", phrase.norm}, {"surface", phrase.surface}, {"rule", phrase.rule},
                 {"rule_id", phrase.rule_id}, {"normalized", phrase.normalized.empty() ? json(nullptr) : json(phrase.normalized)},
                 {"count", phrase.count},
                 {"position", phrase.position}, {"end_position", phrase.end_position},
                 {"components", phrase.components}};
        if (phrase.is_known) row["is_known"] = true;
        phrases.push_back(std::move(row));
    }

    auto themes = json::array();
    for (const auto& theme : result.themes) {
        themes.push_back({{"theme_id", theme.theme_id}, {"proximity", theme.proximity},
                          {"relevance", theme.relevance}, {"is_result", theme.is_result}});
    }

    auto mentions = json::array();
    for (const auto& mention : result.mentions) {
        json row{{"kind", mention.kind == engine::MentionKind::Word ? "word" : "phrase"},
                 {"start", mention.start}, {"end", mention.end}, {"surface", mention.surface},
                 {"norm", mention.norm}, {"is_known", mention.is_known}};
        if (mention.kind == engine::MentionKind::Word) {
            row["pos"] = mention.pos;
            row["is_stopword"] = mention.is_stopword;
            row["variants"] = variants_json(mention.variants);
        } else {
            row["rule"] = mention.rule;
            row["rule_id"] = mention.rule_id;
            row["normalized"] = mention.normalized.empty() ? json(nullptr) : json(mention.normalized);
            row["components"] = mention.components;
        }
        mentions.push_back(std::move(row));
    }

    return {{"words", std::move(words)}, {"phrases", std::move(phrases)},
            {"themes", std::move(themes)}, {"mentions", std::move(mentions)},
            {"total_tokens", result.total_tokens}, {"unique_words", result.unique_words},
            {"unique_phrases", result.unique_phrases}, {"known_phrases", result.known_phrases},
            {"new_words", result.new_words}, {"stop_words_skipped", result.stop_words_skipped},
            {"elapsed_ms", result.elapsed.count()}, {"cancelled", result.cancelled},
            {"offset_unit", "utf8_bytes"}};
}

#ifdef KLAN_FRONTEND_WORDFINDER
inline json finder_json(const wordfinder::FinderResult& result) {
    auto singles = json::array();
    for (const auto& word : result.single_terms) {
        singles.push_back({{"norm", word.norm}, {"surface", word.surface},
                           {"position", word.position}, {"length", word.length},
                           {"start", word.position}, {"end", word.position + word.length},
                           {"pos", word.gram_info}, {"morph_type", word.morph_type},
                           {"variants", variants_json(word.variants)}});
    }
    auto phrases = json::array();
    for (const auto& phrase : result.multi_terms) {
        phrases.push_back({{"norm", phrase.norm}, {"surface", phrase.surface},
                           {"position", phrase.position}, {"length", phrase.length},
                           {"start", phrase.position}, {"end", phrase.position + phrase.length},
                           {"components", phrase.components}, {"rule", phrase.rule},
                           {"rule_id", phrase.rule_id},
                           {"normalized", phrase.normalized.empty() ? json(nullptr) : json(phrase.normalized)}});
    }
    return {{"single_terms", std::move(singles)}, {"multi_terms", std::move(phrases)},
            {"total_tokens", result.total_tokens}, {"text_length", result.text_length},
            {"cancelled", result.cancelled}, {"offset_unit", "utf8_bytes"}};
}
#endif

inline json technical_json(const std::vector<text::TechnicalCandidate>& terms) {
    auto candidates = json::array();
    for (const auto& term : terms) {
        candidates.push_back({{"start", term.start}, {"end", term.end}, {"surface", term.surface},
                              {"norm", term.norm}, {"rule", term.rule}, {"rule_id", term.rule_id},
                              {"components", term.components}, {"evidence", term.evidence}});
    }
    return {{"candidates", std::move(candidates)}, {"offset_unit", "utf8_bytes"}};
}

template<typename T>
inline json optional_number(const std::optional<T>& number) {
    return number ? json(*number) : json(nullptr);
}

inline json statistics_json(const semantic::CorpusStatistics& result) {
    auto terms = json::array();
    for (const auto& row : result.terms) {
        auto weights = json::array();
        for (const auto& weight : row.theme_weights) {
            weights.push_back({{"theme_id", weight.theme_id}, {"occurrences", weight.occurrences},
                               {"documents", result.document_frequencies_complete ? json(weight.documents) : json(nullptr)},
                               {"topic_idf", weight.topic_idf}, {"absolute_raw", weight.absolute_raw},
                               {"relative_raw", weight.relative_raw}, {"absolute", weight.absolute},
                               {"relative", weight.relative}, {"emi", optional_number(weight.emi)}});
        }
        terms.push_back({{"kind", row.kind}, {"norm", row.norm}, {"rule", row.rule}, {"type", row.type},
                         {"occurrences", row.occurrences}, {"document_frequency", optional_number(row.document_frequency)},
                         {"tf", row.tf}, {"idf", optional_number(row.idf)},
                         {"tf_idf", optional_number(row.tf_idf)}, {"theme_weights", std::move(weights)}});
    }
    return {{"theme_ids", result.theme_ids}, {"documents", result.documents},
            {"word_occurrences", result.word_occurrences}, {"phrase_occurrences", result.phrase_occurrences},
            {"emi_corpus_occurrences", result.emi_corpus_occurrences},
            {"document_frequencies_complete", result.document_frequencies_complete}, {"terms", std::move(terms)}};
}

inline json theme_ranking_json(const std::vector<semantic::ThemeRank>& result, semantic::ThemeWeightMethod method) {
    auto themes = json::array();
    for (const auto& theme : result) {
        themes.push_back({{"theme_id", theme.theme_id}, {"name", theme.name}, {"score", theme.score},
                          {"matched_words", theme.matched_words}, {"matched_phrases", theme.matched_phrases}});
    }
    return {{"method", semantic::weight_method_name(method)}, {"similarity", "cosine"}, {"themes", std::move(themes)}};
}

inline json concordance_json(const std::vector<text::ConcordanceHit>& hits) {
    auto items = json::array();
    for (const auto& hit : hits) {
        items.push_back({{"start", hit.start}, {"end", hit.end}, {"surface", hit.surface},
                         {"context_start", hit.context_start}, {"context_end", hit.context_end},
                         {"left", hit.left}, {"right", hit.right}});
    }
    return {{"hits", std::move(items)}, {"offset_unit", "utf8_bytes"}};
}

} // namespace klan::frontend
