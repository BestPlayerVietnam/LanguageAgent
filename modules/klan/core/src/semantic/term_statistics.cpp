#include <klan/semantic/term_statistics.hpp>
#include <klan/manager.hpp>
#include <klan/text/analysis.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <map>
#include <tuple>

namespace klan::semantic {

std::optional<double> emi_weight(uint64_t total, uint64_t term, uint64_t theme, uint64_t in_theme) {
    if (total == 0 || term > total || theme > total || in_theme > term || in_theme > theme) return {};
    const auto f10 = term - in_theme;
    const auto f01 = theme - in_theme;
    if (f01 > total - term) return {};
    if (in_theme == 0) return 0.0;
    const auto f00 = total - term - f01;
    struct Cell { uint64_t count; uint64_t row; uint64_t column; };
    const std::array cells{
        Cell{in_theme, term, theme},
        Cell{f01, total - term, theme},
        Cell{f10, term, total - theme},
        Cell{f00, total - term, total - theme}
    };
    const double f = static_cast<double>(total);
    double weight = 0;
    for (const auto& [count, row, column] : cells) {
        if (count == 0) continue;
        const double observed = static_cast<double>(count) / f;
        const double expected = (static_cast<double>(row) / f) * (static_cast<double>(column) / f);
        weight += observed * std::log(observed / expected);
    }
    return 1000.0 * std::max(0.0, weight);
}

CorpusStatistics calculate_statistics(const KlanManager& manager, std::optional<uint32_t> scope,
                                     std::string_view filter) {
    CorpusStatistics result;
    const auto* root = scope ? manager.themes().find_by_id(*scope) : nullptr;
    if (scope && !root) throw std::invalid_argument("Unknown statistics scope");

    std::vector<const Theme*> themes;
    result.document_frequencies_complete = true;
    for (const auto& theme : manager.themes()) {
        if (!theme->is_statistical()) continue;
        result.emi_corpus_occurrences += theme->stats().word_count;
        if (root && theme.get() != root && !theme->is_child_of(root)) continue;
        themes.push_back(theme.get());
        result.theme_ids.push_back(theme->id());
        result.documents += theme->stats().text_count;
        result.word_occurrences += theme->stats().word_count;
        result.phrase_occurrences += theme->stats().phrase_count;
        if (theme->stats().tracked_documents != theme->stats().text_count)
            result.document_frequencies_complete = false;
    }
    result.document_frequencies_complete = result.document_frequencies_complete && result.documents > 0;
    const auto filter_key = text::fold(filter);

    const auto collect = [&](const auto& concepts, std::string_view kind, const auto& phrase_rule,
                             const auto& significant_components) {
        std::vector<TermStatistics> rows;
        double absolute_sq = 0;
        double relative_sq = 0;
        for (const auto& term : concepts) {
            TermStatistics row;
            row.kind = kind;
            row.norm = term->norm();
            row.rule = phrase_rule(*term);
            row.type = static_cast<uint8_t>(term->type());
            uint64_t df = 0;
            bool valid_df = result.document_frequencies_complete;
            for (const auto* theme : themes) {
                const auto found = term->stats().find(theme->id());
                if (found == term->stats().end() || found->second.frequency == 0) continue;
                row.occurrences += found->second.frequency;
                df += found->second.documents;
                if (found->second.documents == 0 || found->second.documents > theme->stats().text_count)
                    valid_df = false;
                ThemeTermWeight weight{};
                weight.theme_id = theme->id();
                weight.occurrences = found->second.frequency;
                weight.documents = found->second.documents;
                row.theme_weights.push_back(weight);
            }
            if (row.theme_weights.empty()) continue;
            if (result.word_occurrences != 0)
                row.tf = static_cast<double>(row.occurrences) / static_cast<double>(result.word_occurrences);
            if (valid_df && df > 0 && df <= result.documents) {
                row.document_frequency = df;
                row.idf = std::log(static_cast<double>(result.documents) / static_cast<double>(df));
                row.tf_idf = row.tf * *row.idf;
            }
            uint64_t global_term_occurrences = row.occurrences;
            if (scope) {
                global_term_occurrences = 0;
                for (const auto& [id, frequency] : term->stats()) {
                    const auto* theme = manager.themes().find_by_id(id);
                    if (theme && theme->is_statistical()) global_term_occurrences += frequency.frequency;
                }
            }
            const double multiplier = static_cast<double>(significant_components(*term));
            const auto topic_idf = std::log10(static_cast<double>(themes.size()) /
                                             static_cast<double>(row.theme_weights.size()));
            for (auto& weight : row.theme_weights) {
                const auto theme_tokens = manager.themes().find_by_id(weight.theme_id)->stats().word_count;
                weight.topic_idf = topic_idf;
                weight.absolute_raw = topic_idf * static_cast<double>(weight.occurrences) *
                                      multiplier;
                if (theme_tokens != 0)
                    weight.relative_raw = weight.absolute_raw / static_cast<double>(theme_tokens);
                weight.emi = emi_weight(result.emi_corpus_occurrences, global_term_occurrences, theme_tokens, weight.occurrences);
                absolute_sq += weight.absolute_raw * weight.absolute_raw;
                relative_sq += weight.relative_raw * weight.relative_raw;
            }
            if (filter.empty() || text::fold(row.norm) == filter_key) rows.push_back(std::move(row));
        }
        const auto absolute_norm = std::sqrt(absolute_sq);
        const auto relative_norm = std::sqrt(relative_sq);
        for (auto& row : rows) {
            for (auto& weight : row.theme_weights) {
                if (absolute_norm > 0) weight.absolute = weight.absolute_raw / absolute_norm;
                if (relative_norm > 0) weight.relative = weight.relative_raw / relative_norm;
            }
            result.terms.push_back(std::move(row));
        }
    };
    collect(manager.words().all(), "word", [](const auto&) { return std::string_view{}; },
            [](const auto&) { return size_t{1}; });
    collect(manager.phrases().all(), "phrase", [](const auto& phrase) { return phrase.rule(); },
            [&](const auto& phrase) {
                size_t significant = 0;
                for (const auto* word : phrase.components()) {
                    if (!word->stats().empty() && !manager.stop_words().find(word->norm(), word->type()) &&
                        !manager.stop_words().find(word->norm(), vocabulary::ConceptType::None)) ++significant;
                }
                return std::max(size_t{1}, significant);
            });
    return result;
}

std::optional<ThemeWeightMethod> parse_weight_method(std::string_view name) {
    if (name == "tfidf_absolute") return ThemeWeightMethod::AbsoluteTfidf;
    if (name == "tfidf_relative") return ThemeWeightMethod::RelativeTfidf;
    if (name == "emi") return ThemeWeightMethod::Emi;
    return std::nullopt;
}

std::string_view weight_method_name(ThemeWeightMethod method) {
    switch (method) {
    case ThemeWeightMethod::AbsoluteTfidf: return "tfidf_absolute";
    case ThemeWeightMethod::RelativeTfidf: return "tfidf_relative";
    case ThemeWeightMethod::Emi: return "emi";
    }
    return {};
}

std::vector<ThemeRank> rank_themes(KlanManager& manager, std::string_view input, ThemeWeightMethod method,
                                  std::optional<uint32_t> scope) {
    const auto statistics = calculate_statistics(manager, scope);
    const auto analysis = manager.engine().run(input, engine::AnalysisMode::TermExtraction);
    using TermKey = std::tuple<std::string, std::string, uint8_t>;
    std::map<TermKey, uint64_t> words;
    std::map<TermKey, uint64_t> phrases;
    for (const auto& word : analysis.words) {
        if (word.is_stopword) continue;
        const auto type = static_cast<uint8_t>(vocabulary::concept_type_for_pos(word.pos));
        words[{text::fold(word.norm), {}, type}] += word.count;
    }
    for (const auto& mention : analysis.mentions) {
        if (mention.kind == engine::MentionKind::Phrase) {
            phrases[{text::fold(mention.norm), mention.rule, 0}]++;
        }
    }

    struct Projection { ThemeRank rank; double theme_norm_sq{}; double product{}; };
    std::map<uint32_t, Projection> projections;
    for (const auto id : statistics.theme_ids) {
        projections[id].rank = {id, std::string(manager.themes().find_by_id(id)->name())};
    }

    const auto selected_weight = [method](const ThemeTermWeight& weight) {
        switch (method) {
        case ThemeWeightMethod::AbsoluteTfidf: return weight.absolute;
        case ThemeWeightMethod::RelativeTfidf: return weight.relative;
        case ThemeWeightMethod::Emi: return weight.emi.value_or(0.0);
        }
        return 0.0;
    };
    double input_norm_sq = 0;
    for (const auto& term : statistics.terms) {
        const bool is_phrase = term.kind == "phrase";
        const auto& counts = is_phrase ? phrases : words;
        const auto match = counts.find({text::fold(term.norm), term.rule, is_phrase ? uint8_t{} : term.type});
        const double count = match == counts.end() ? 0.0 : static_cast<double>(match->second);
        bool positive = false;
        for (const auto& weight : term.theme_weights) {
            const auto value = selected_weight(weight);
            if (value <= 0) continue;
            auto& projection = projections.at(weight.theme_id);
            projection.theme_norm_sq += value * value;
            projection.product += value * count;
            if (count > 0) {
                if (is_phrase) ++projection.rank.matched_phrases;
                else ++projection.rank.matched_words;
            }
            positive = true;
        }
        if (positive) input_norm_sq += count * count;
    }
    std::vector<ThemeRank> result;
    for (auto& [id, projection] : projections) {
        const double length = std::sqrt(input_norm_sq * projection.theme_norm_sq);
        if (length > 0) projection.rank.score = std::min(1.0, projection.product / length);
        result.push_back(std::move(projection.rank));
    }
    std::ranges::stable_sort(result, [](const ThemeRank& first, const ThemeRank& second) {
        return first.score > second.score;
    });
    return result;
}

} // namespace klan::semantic
