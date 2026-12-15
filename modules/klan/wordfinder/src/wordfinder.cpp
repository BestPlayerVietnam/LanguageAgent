#include <wordfinder/wordfinder.hpp>
#include <klan/text/analysis.hpp>

#include <span>
#include <utility>

namespace klan::wordfinder {

struct WordFinder::Impl {
    std::shared_ptr<lemmatizer::ILemmatizer> lemmatizer;
    FinderConfig config;

    FinderResult find(std::string_view input, std::stop_token stop) const {
        FinderResult result;
        result.text_length = input.size();
        if (!lemmatizer) return result;
        auto tokens = text::tokenize(input, stop);
        for (auto& token : tokens) {
            if (stop.stop_requested()) break;
            text::analyze_token(token, input, lemmatizer.get());
            ++result.total_tokens;
            if (token.characters < config.min_word_length) continue;
            const auto& variant = text::primary(token);
            const auto surface = std::string(input.substr(token.start, token.end - token.start));
            const auto grammar = text::part_of_speech(variant);
            const auto& norm = config.case_sensitive && grammar.empty() ? surface : variant.norm;
            result.single_terms.push_back({norm, surface, token.start, token.end - token.start,
                                           variant.morph_type, std::string(grammar), token.variants});
        }
        for (size_t i = 0; i < result.total_tokens && !stop.stop_requested(); ++i) {
            for (size_t count = 2; count <= 4 && count <= result.total_tokens - i; ++count) {
                const auto words = std::span(tokens).subspan(i, count);
                const auto& previous = words[count - 2];
                const auto& last = words.back();
                if (last.separated || last.start - previous.end > config.max_phrase_gap) break;
                auto term = text::match_rule(words, lemmatizer.get());
                if (term.word_count == 0) continue;
                const auto start = words.front().start;
                const auto length = last.end - start;
                result.multi_terms.push_back({std::move(term.norm), std::string(input.substr(start, length)),
                                              start, length, std::move(term.components),
                                              std::move(term.rule), term.rule_id, std::move(term.normalized)});
            }
        }
        result.cancelled = stop.stop_requested();
        return result;
    }
};

WordFinder::WordFinder(std::shared_ptr<lemmatizer::ILemmatizer> lemmatizer, FinderConfig config)
    : impl_(std::make_shared<Impl>(Impl{std::move(lemmatizer), config})) {}

WordFinder::~WordFinder() = default;
WordFinder::WordFinder(WordFinder&&) noexcept = default;
WordFinder& WordFinder::operator=(WordFinder&&) noexcept = default;

FinderResult WordFinder::find(std::string_view input, std::stop_token stop) const {
    return impl_->find(input, stop);
}

std::future<FinderResult> WordFinder::find_async(
    std::string input, std::stop_token stop, FinderProgressCallback on_progress) const {
    return std::async(std::launch::async,
        [impl = impl_, input = std::move(input), stop, on_progress = std::move(on_progress)] {
            if (on_progress) on_progress(0, input.size());
            auto result = impl->find(input, stop);
            if (on_progress && !result.cancelled) on_progress(input.size(), input.size());
            return result;
        });
}

bool WordFinder::is_ready() const noexcept {
    return impl_ && impl_->lemmatizer;
}

const FinderConfig& WordFinder::config() const noexcept {
    return impl_->config;
}

} // namespace klan::wordfinder
