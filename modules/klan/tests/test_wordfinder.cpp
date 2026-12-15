#include <wordfinder/wordfinder.hpp>
#include <klan/klan.hpp>
#include <klan/text/analysis.hpp>

#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace klan;

namespace {

void require(bool ok, std::string_view failure) {
    if (!ok) throw std::runtime_error(std::string(failure));
}

void check_fallback_and_boundaries() {
    KlanManager manager(Config{.lemmatizer_type = "builtin"});
    auto lemmatizer = std::shared_ptr<lemmatizer::ILemmatizer>(&manager.lemmatizer(), [](auto*) {});
    auto finder = wordfinder::WordFinder(lemmatizer);
    const std::string input = "«Ёж» 👋 ИИ‑система API-v2.5 C++ C#; слово—другое. Ёж!";
    const auto result = finder.find(input);
    const std::vector<std::string> expected{
        "Ёж", "ИИ‑система", "API-v2.5", "C++", "C#", "слово", "другое", "Ёж"};
    require(result.single_terms.size() == expected.size(), "wrong UTF-8 token count");
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto& word = result.single_terms[i];
        require(word.surface == expected[i], "UTF-8 word token differs");
        require(input.substr(word.position, word.length) == word.surface, "invalid UTF-8 offsets");
        require(word.gram_info.empty(), "builtin must not invent a part of speech");
    }
    require(result.multi_terms.empty(), "builtin must not produce untyped phrases");
    require(result.single_terms.front().norm == "ёж", "wrong Russian case fold");

    wordfinder::FinderConfig config;
    config.min_word_length = 3;
    config.case_sensitive = true;
    wordfinder::WordFinder configured(lemmatizer, config);
    const auto limited = configured.find("Я ЁЖ ЛЕС");
    require(limited.total_tokens == 3 && limited.single_terms.size() == 1, "code-point word length");
    require(limited.single_terms.front().norm == "ЛЕС", "case-sensitive unknown word");

    std::stop_source stop;
    stop.request_stop();
    require(finder.find_async(input, stop.get_token()).get().cancelled, "pre-cancelled async finder");
    std::vector<size_t> progress;
    auto future = finder.find_async(input, {}, [&](size_t processed, size_t total) {
        require(total == input.size(), "progress totals use bytes");
        progress.push_back(processed);
    });
    require(future.get().single_terms.size() == expected.size(), "async finder output");
    require(progress == std::vector<size_t>{0, input.size()}, "finder progress events");

    const std::string invalid = std::string("лес") + static_cast<char>(0xc0) + "дуб";
    const auto tokens = text::tokenize(invalid);
    require(tokens.size() == 2 && tokens[1].separated, "invalid UTF-8 must break a token");
}

void check_technical_term_ranges() {
    KlanManager manager;
    const std::string input = "C++ и Node.js. Модель Random Forest и GPU‑ускорение. std::vector, HTTP/2; .NET Core.";
    const auto candidates = text::technical_terms(input, &manager.lemmatizer());
    const auto contains = [&](std::string_view surface, unsigned id) {
        return std::ranges::any_of(candidates, [=](const auto& term) {
            return term.surface == surface && term.rule_id == id;
        });
    };
    require(contains("C++", 201), "C++ identifier");
    require(contains("Node.js", 201), "dot-separated identifier");
    require(contains("std::vector", 201), "namespace identifier");
    require(contains("HTTP/2", 201), "protocol version identifier");
    require(contains("GPU‑ускорение", 201), "mixed-script identifier");
    require(contains("Random Forest", 202), "Latin multiword name");
    require(contains(".NET Core", 202), "dot-prefixed name");
#ifdef KLAN_HAS_DIALING
    require(contains("Модель Random Forest", 203), "mixed noun group");
#endif
    for (const auto& term : candidates) {
        require(input.substr(term.start, term.end - term.start) == term.surface, "technical term byte offsets");
        require(!term.evidence.empty(), "technical rule evidence");
    }
    const auto singles = text::technical_terms(input, &manager.lemmatizer(), 1);
    require(std::ranges::all_of(singles, [](const auto& candidate) { return candidate.components.size() == 1; }),
            "maximum technical span width");
}

#ifdef KLAN_HAS_DIALING
void check_dialing_and_rules() {
    KlanManager manager;
    require(manager.lemmatizer().name() == "dialing", "Dialing dictionary unavailable");
    auto lemmatizer = std::shared_ptr<lemmatizer::ILemmatizer>(&manager.lemmatizer(), [](auto*) {});
    wordfinder::WordFinder finder(lemmatizer);

    const std::string input = "«Нейронная  сеть», нейронные сети. Нейронная. Сеть! "
                              "Глубокая нейронная сеть обработки. Метод анализа текста. "
                              "вычислительные система.";
    const auto wf = finder.find(input);
    require(wf.single_terms.front().gram_info == "ПРИЛ", "Dialing POS for Нейронная");
    require(!wf.single_terms.front().variants.front().gram_tags.empty(), "missing grammatical features");

    const auto check_normalization = [&](std::string_view source, std::string_view expected) {
        const auto found = std::ranges::find(wf.multi_terms, source, &wordfinder::MultiTermMatch::surface);
        require(found != wf.multi_terms.end() && found->normalized == expected,
                std::string("Expected canonical phrase ") + std::string(expected) +
                " for " + std::string(source) + (found == wf.multi_terms.end() ? "" : " got " + found->normalized));
    };
    check_normalization("Нейронная  сеть", "нейронная сеть");
    check_normalization("нейронные сети", "нейронная сеть");
    check_normalization("Глубокая нейронная сеть обработки", "глубокая нейронная сеть обработки");
    check_normalization("Метод анализа текста", "метод анализа текста");

    const auto analyzed = manager.engine().run(input);
    const auto& mentions = analyzed.mentions;
    require(std::ranges::is_sorted(mentions, [](const auto& lhs, const auto& rhs) {
        return std::pair(lhs.start, lhs.end) < std::pair(rhs.start, rhs.end);
    }), "mentions should follow UTF-8 source order");
    for (const auto& mention : mentions) {
        require(input.substr(mention.start, mention.end - mention.start) == mention.surface,
                "engine mention must equal exact source substring");
    }

    const auto check_phrase = [&](std::string_view surface, unsigned rule_id) {
        const auto found = std::ranges::find_if(wf.multi_terms, [&](const auto& phrase) {
            return phrase.surface == surface && phrase.rule_id == rule_id;
        });
        require(found != wf.multi_terms.end(), std::string("wordfinder missed phrase ") + std::string(surface));
        require(input.substr(found->position, found->length) == found->surface, "wordfinder phrase UTF-8 span");
        require(std::ranges::any_of(mentions, [&](const auto& mention) {
            return mention.start == found->position && mention.end == found->position + found->length &&
                   mention.rule_id == found->rule_id;
        }), "engine and wordfinder rule output should agree");
    };
    check_phrase("Нейронная  сеть", 2);
    check_phrase("нейронные сети", 2);
    check_phrase("Глубокая нейронная сеть обработки", 101);
    check_phrase("Метод анализа текста", 23);
    require(std::ranges::none_of(wf.multi_terms, [](const auto& phrase) {
        return phrase.surface == "вычислительные система" || phrase.surface.find(". ") != std::string::npos;
    }), "agreement or sentence boundary failed");

    const auto aggregate = std::ranges::find_if(analyzed.phrases, [](const auto& phrase) {
        return text::fold(phrase.norm) == "нейронный сеть";
    });
    require(aggregate != analyzed.phrases.end() && aggregate->count == 3, "normalized aggregate count");
    require(aggregate->surface == "Нейронная  сеть", "aggregate retains first occurrence");

    const auto concordance = text::concordance(input, "нейронная сеть", lemmatizer.get(), 1);
    require(concordance.size() == 3 && concordance[1].surface == "нейронные сети",
            "concordance must list all matching inflections");
    for (const auto& hit : concordance) {
        require(hit.left + hit.surface + hit.right ==
                input.substr(hit.context_start, hit.context_end - hit.context_start), "concordance context");
    }
    require(text::concordance(input, "нейронная сеть", lemmatizer.get(), 0, true).size() == 1,
            "case-sensitive concordance");
}

void check_analysis_modes() {
    KlanManager manager;
    using CT = vocabulary::ConceptType;
    using Mode = engine::AnalysisMode;
    manager.words().add("СЕТЬ", CT::Noun, 0, 0, 0);
    manager.phrases().add("НЕЙРОННЫЙ СЕТЬ", CT::None, "stored-custom", {});
    manager.themes().create("Demo");
    const std::string input = "Нейронная сеть. Глубокая модель данных.";
    const auto morph = manager.engine().run(input, Mode::Morphological);
    require(!morph.words.empty() && morph.phrases.empty(), "morphological mode");
    const auto words = manager.engine().run(input, Mode::WordSearch);
    require(words.words.size() == 1 && words.words[0].norm == "СЕТЬ", "vocabulary-only word mode");
    const auto phrases = manager.engine().run(input, Mode::PhraseSearch);
    require(phrases.phrases.size() == 1 && phrases.phrases[0].rule == "stored-custom" &&
            phrases.phrases[0].is_known, "vocabulary-only phrase mode");
    const auto classification = manager.engine().run(input, Mode::TextAnalysis);
    require(classification.phrases.empty(), "text mode must not discover phrases");
    const auto full = manager.engine().run(input, Mode::Full);
    require(full.phrases.size() > 1 && full.known_phrases == 1, "full mode learns no words by default");
    const auto learning = manager.engine().run(input, Mode::Learning);
    require(learning.new_words != 0 && manager.words().size() > 1, "learning adds vocabulary words");
    require(manager.phrases().size() > 1, "learning adds linked vocabulary phrases");

    manager.del_words().add("АНАЛИЗ", CT::None, 0, 0, 0);
    const auto deleted = manager.engine().run("метод анализа текста");
    require(deleted.phrases.empty() && deleted.mentions.size() == 2, "deleted word must block phrase");
}
#endif

} // namespace

int main() {
    try {
        check_fallback_and_boundaries();
        check_technical_term_ranges();
#ifdef KLAN_HAS_DIALING
        check_dialing_and_rules();
        check_analysis_modes();
#endif
        std::cout << "WordFinder tests passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
