#include <klan/engine/engine.hpp>
#include <klan/text/analysis.hpp>
#include <klan/vocabulary/word_vocabulary.hpp>
#include <klan/vocabulary/phrase_vocabulary.hpp>
#include <klan/semantic/theme_list.hpp>

#include <atomic>
#include <thread>
#include <shared_mutex>
#include <chrono>
#include <sstream>
#include <fstream>
#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <span>

namespace klan::engine {

// ── Russian stop-words ──────────────────────────────
static const auto STOP_WORDS = [] {
    const std::unordered_set<std::string> original = {
    // Prepositions
    "В", "НА", "С", "К", "У", "О", "ОБ", "ПО", "ИЗ", "ЗА", "ОТ", "ДО", "ПОД", "НАД", "ПРИ", "ДЛЯ", "БЕЗ", "ЧЕРЕЗ", "МЕЖДУ", "ПЕРЕД",
    // Conjunctions
    "И", "А", "НО", "ИЛИ", "ЧТО", "КАК", "ЕСЛИ", "КОГДА", "ЧТОБЫ", "ХОТЯ",
    // Particles
    "НЕ", "НИ", "БЫ", "ЖЕ", "ЛИ", "ВОТ", "УЖЕ", "ЕЩЁ", "ТО",
    // Pronouns
    "Я", "ТЫ", "ОН", "ОНА", "ОНО", "МЫ", "ВЫ", "ОНИ", "ЭТО", "ТОТ", "ЭТОТ", "ВЕСЬ", "САМ", "СВОЙ",
    "ЕГО", "ЕЁ", "ИХ", "МНЕ", "НАС", "ВАМ",
    // Auxiliary verbs
    "БЫТЬ", "ЯВЛЯТЬСЯ", "СТАТЬ",
    // Common short words
    "THE", "A", "AN", "IS", "IT", "IN", "ON", "OF", "TO", "AND", "OR", "FOR", "AT", "BY", "WITH", "FROM"
};
    std::unordered_set<std::string> folded;
    for (const auto& word : original) folded.insert(text::fold(word));
    return folded;
}();

static vocabulary::Word* lookup_word(const vocabulary::WordVocabulary* vocab,
                                     std::string_view norm, std::string_view pos) {
    if (!vocab) return nullptr;
    const auto type = vocabulary::concept_type_for_pos(pos);
    if (auto word = vocab->find(norm, type)) return *word;
    if (type != vocabulary::ConceptType::None) {
        if (auto word = vocab->find(norm, vocabulary::ConceptType::None)) return *word;
    } else {
        for (const auto fallback : {vocabulary::ConceptType::Noun, vocabulary::ConceptType::Verb,
                                    vocabulary::ConceptType::Adjective, vocabulary::ConceptType::Adverb}) {
            if (auto word = vocab->find(norm, fallback)) return *word;
        }
    }
    return nullptr;
}

struct StoredPhrase {
    std::string norm;
    std::string rule;
    std::vector<std::string> words;
};

using PhraseIndex = std::unordered_map<std::string, std::vector<StoredPhrase>>;

static PhraseIndex index_phrases(const vocabulary::PhraseVocabulary* vocab) {
    PhraseIndex index;
    if (!vocab) return index;
    for (const auto& phrase : vocab->all()) {
        StoredPhrase entry{std::string(phrase->norm()), std::string(phrase->rule()), {}};
        const auto tokens = text::tokenize(entry.norm);
        if (tokens.size() < 2) continue;
        for (const auto& token : tokens) {
            entry.words.push_back(text::fold(std::string_view(entry.norm).substr(
                token.start, token.end - token.start)));
        }
        auto& bucket = index[entry.words.front()];
        bucket.push_back(std::move(entry));
    }
    return index;
}

static std::vector<text::Term> match_stored_phrases(
    const PhraseIndex& index, std::span<const text::Token> tokens, const std::vector<bool>& deleted, size_t start) {
    std::vector<text::Term> matches;
    if (index.empty()) return matches;
    size_t first_index = 0;
    for (const auto& first : tokens.front().variants) {
        const auto key = text::fold(first.norm);
        // A lemma can occur in multiple paradigms. Look it up only once.
        const auto earlier = std::span(tokens.front().variants).first(first_index++);
        if (std::ranges::any_of(earlier, [&](const auto& item) { return text::fold(item.norm) == key; }))
            continue;
        const auto found = index.find(key);
        if (found == index.end()) continue;
        for (const auto& entry : found->second) {
            if (entry.words.size() > tokens.size()) continue;
            text::Term match{entry.words.size(), entry.norm, entry.rule, 0, {first.norm}};
            for (size_t j = 1; j < entry.words.size(); ++j) {
                if (deleted[start + j] || tokens[j].separated) break;
                const auto& variants = tokens[j].variants;
                const auto normal = std::ranges::find_if(variants, [&](const auto& variant) {
                    return text::fold(variant.norm) == entry.words[j];
                });
                if (normal == variants.end()) break;
                match.components.push_back(normal->norm);
            }
            if (match.components.size() == entry.words.size()) matches.push_back(std::move(match));
        }
    }
    return matches;
}
// ── Engine Impl ─────────────────────────────────────
struct Engine::Impl {
    std::shared_ptr<klan::lemmatizer::ILemmatizer> lemmatizer_;
    vocabulary::WordVocabulary* vocab_{nullptr};
    vocabulary::PhraseVocabulary* phrase_vocab_{nullptr};
    vocabulary::WordVocabulary* stop_vocab_{nullptr};
    vocabulary::WordVocabulary* del_vocab_{nullptr};
    semantic::ThemeList* themes_{nullptr};
    std::atomic<bool> is_running_{false};

    AnalysisResult do_run(std::string_view text, AnalysisMode mode, std::stop_token stoken, ProgressCallback on_progress) {
        AnalysisResult res;
        auto start = std::chrono::steady_clock::now();
        bool learning = (mode == AnalysisMode::Learning);

        const bool search_words = mode == AnalysisMode::WordSearch;
        const bool search_phrases = mode == AnalysisMode::PhraseSearch;
        const bool read_only_terms = mode == AnalysisMode::TermExtraction;
        const bool discover_phrases = mode == AnalysisMode::Full || learning || read_only_terms;
        const bool classify = mode == AnalysisMode::TextAnalysis || mode == AnalysisMode::Full || learning;
        const auto total_bytes = text.size();
        auto tokens = klan::text::tokenize(text, stoken);
        std::unordered_map<std::string, size_t> norm_to_idx;
        std::vector<bool> deleted(tokens.size());
        std::vector<bool> explicit_stop(tokens.size());

        for (size_t i = 0; i < tokens.size() && !stoken.stop_requested(); ++i) {
            auto& token = tokens[i];
            ++res.total_tokens;
            klan::text::analyze_token(token, text, lemmatizer_.get());
            const auto* variant = &klan::text::primary(token);
            const auto surface = text.substr(token.start, token.end - token.start);
            auto word_pos = klan::text::part_of_speech(*variant);

            // Legacy vocabularies use both dictionary normal forms and surface case.
            const auto find_word = [&](const vocabulary::WordVocabulary* vocabulary,
                                       const lemmatizer::MorphParadigmResult& candidate) {
                const auto pos = klan::text::part_of_speech(candidate);
                auto* match = lookup_word(vocabulary, candidate.norm, pos);
                if (!match && candidate.gram_tags.empty()) match = lookup_word(vocabulary, surface, pos);
                return match;
            };
            deleted[i] = find_word(del_vocab_, *variant) != nullptr;
            if (deleted[i]) continue;

            auto* known = find_word(vocab_, *variant);
            if (search_words && !known) {
                for (const auto& alternative : token.variants) {
                    known = find_word(vocab_, alternative);
                    if (known) {
                        variant = &alternative;
                        word_pos = klan::text::part_of_speech(alternative);
                        break;
                    }
                }
            }
            explicit_stop[i] = find_word(stop_vocab_, *variant) != nullptr;
            const bool is_stop = explicit_stop[i] || STOP_WORDS.contains(klan::text::fold(variant->norm)) ||
                STOP_WORDS.contains(klan::text::fold(surface)) || word_pos == "ПРЕДЛ" ||
                word_pos == "СОЮЗ" || word_pos == "ЧАСТ" || word_pos == "МС" ||
                (token.characters < 2 && word_pos.empty());
            if (is_stop) ++res.stop_words_skipped;
            if (search_words && (!known || is_stop)) continue;
            const auto norm = known && search_words ? std::string(known->norm()) : variant->norm;

            auto [index, inserted] = norm_to_idx.try_emplace(norm, res.words.size());
            if (inserted) {
                WordMatch word;
                word.norm = norm;
                word.form = surface;
                word.pos = word_pos;
                word.position = token.start;
                word.end_position = token.end;
                word.morph_type = variant->morph_type;
                word.is_stopword = is_stop;
                if (vocab_ && !is_stop) {
                    if (!known && learning) {
                        known = vocab_->add(norm, vocabulary::concept_type_for_pos(word.pos), word.morph_type, 0, 0);
                        if (known) {
                            word.is_new = true;
                            ++res.new_words;
                        }
                    }
                    if (known && mode != AnalysisMode::Morphological && !search_phrases && !read_only_terms) {
                        known->increment_count();
                        known->increment_text_count();
                    }
                }
                res.words.push_back(std::move(word));
            } else {
                ++res.words[index->second].count;
            }
            res.mentions.push_back({MentionKind::Word, token.start, token.end, std::string(surface),
                                    norm, std::string(word_pos), {}, 0, known != nullptr, is_stop,
                                    {}, token.variants});

            if (on_progress) {
                Progress p;
                p.bytes_total = total_bytes;
                p.bytes_processed = token.end;
                p.words_found = res.words.size();
                p.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                on_progress(p);
            }
        }

        if ((search_phrases || discover_phrases) && !stoken.stop_requested()) {
            std::unordered_map<std::string, size_t> phrase_idx;
            const auto stored_phrases = index_phrases(phrase_vocab_);
            const auto add_phrase = [&](size_t position, const klan::text::Term& term, bool known) {
                const auto begin = tokens[position].start;
                const auto end = tokens[position + term.word_count - 1].end;
                const std::string surface(text.substr(begin, end - begin));
                res.mentions.push_back({MentionKind::Phrase, begin, end, surface, term.norm, {},
                                        term.rule, term.rule_id, known, false, term.components, {}, term.normalized});
                auto [at, inserted] = phrase_idx.try_emplace(term.norm, res.phrases.size());
                if (inserted) {
                    res.phrases.push_back({term.norm, term.rule, begin, end, term.components, 1,
                                           known, surface, term.rule_id, term.normalized});
                    if (known) ++res.known_phrases;
                } else {
                    auto& phrase = res.phrases[at->second];
                    ++phrase.count;
                    if (known && !phrase.is_known) {
                        phrase.is_known = true;
                        ++res.known_phrases;
                    }
                }
            };

            for (size_t i = 0; i < tokens.size() && !stoken.stop_requested(); ++i) {
                if (deleted[i]) continue;
                const auto tail = std::span(tokens).subspan(i);
                auto known = match_stored_phrases(stored_phrases, tail, deleted, i);
                for (size_t count = 2; (discover_phrases || !known.empty()) && count <= 4 && count <= tail.size(); ++count) {
                    if (deleted[i + count - 1] || explicit_stop[i + count - 1] || explicit_stop[i]) break;
                    const auto term = klan::text::match_rule(tail.first(count), lemmatizer_.get());
                    if (term.word_count == 0) continue;
                    const auto stored = std::ranges::find_if(known, [&](const auto& entry) {
                        return klan::text::fold(entry.norm) == klan::text::fold(term.norm);
                    });
                    if (stored != known.end()) {
                        stored->rule_id = term.rule_id;
                        stored->normalized = term.normalized;
                    } else if (discover_phrases) {
                        add_phrase(i, term, false);
                    }
                }
                for (const auto& term : known) add_phrase(i, term, true);
            }
        }
        res.cancelled = stoken.stop_requested();

        // Store phrases with resolvable component links.
        if (learning && phrase_vocab_ && vocab_ && !res.cancelled) {
            for (const auto& phrase : res.phrases) {
                if (phrase.is_known) continue;
                std::vector<vocabulary::Word*> components;
                for (const auto& name : phrase.components) {
                    vocabulary::Word* word = nullptr;
                    for (const auto type : {vocabulary::ConceptType::Noun, vocabulary::ConceptType::Verb,
                                            vocabulary::ConceptType::Adjective, vocabulary::ConceptType::Adverb,
                                            vocabulary::ConceptType::None}) {
                        if (auto found = vocab_->find(name, type)) {
                            word = *found;
                            break;
                        }
                    }
                    if (!word) break;
                    components.push_back(word);
                }
                if (components.size() == phrase.components.size()) {
                    phrase_vocab_->add(phrase.norm, vocabulary::ConceptType::None,
                                      phrase.rule, std::move(components));
                }
            }
        }
        // ── Phase 3: Theme classification ───────────────
        if (themes_ && vocab_ && classify && !res.cancelled) {
            for (const auto& theme : *themes_) {
                uint32_t theme_words = 0;
                uint32_t theme_freq = 0;
                uint32_t theme_total = 0;

                // Count how many vocab words belong to this theme
                for (const auto& w : vocab_->all()) {
                    auto& stats = w->stats();
                    auto sit = stats.find(theme->id());
                    if (sit != stats.end()) {
                        theme_total++;
                        // Check if this word appeared in the text
                        auto nit = norm_to_idx.find(std::string(w->norm()));
                        if (nit != norm_to_idx.end()) {
                            theme_words++;
                            uint32_t freq = res.words[nit->second].count;
                            theme_freq += freq;

                        }
                    }
                }

                if (theme_total == 0) continue;

                ThemeProfile tp;
                tp.theme_id = theme->id();
                tp.proximity = static_cast<float>(theme_words) / static_cast<float>(theme_total);
                tp.relevance = res.total_tokens > 0
                    ? static_cast<float>(theme_freq) / static_cast<float>(res.total_tokens)
                    : 0.0f;
                tp.is_result = tp.proximity > 0.3f; // threshold
                res.themes.push_back(tp);
            }
        }

        // ── Phase 4: Sort and finalize ──────────────────
        res.unique_words = res.words.size();
        res.unique_phrases = res.phrases.size();

        std::stable_sort(res.words.begin(), res.words.end(),
            [](const WordMatch& a, const WordMatch& b) { return a.count > b.count; });
        std::stable_sort(res.phrases.begin(), res.phrases.end(),
            [](const PhraseMatch& a, const PhraseMatch& b) { return a.count > b.count; });

        std::stable_sort(res.mentions.begin(), res.mentions.end(), [](const Mention& a, const Mention& b) {
            return a.start == b.start ? a.end < b.end : a.start < b.start;
        });
        auto end = std::chrono::steady_clock::now();
        res.elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        return res;
    }
};

Engine::Engine(std::shared_ptr<klan::lemmatizer::ILemmatizer> lemmatizer)
    : impl_(std::make_unique<Impl>()) {
    impl_->lemmatizer_ = std::move(lemmatizer);
}

Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

void Engine::set_vocabulary(vocabulary::WordVocabulary* words, vocabulary::PhraseVocabulary* phrases) {
    impl_->vocab_ = words;
    impl_->phrase_vocab_ = phrases;
}

void Engine::set_themes(semantic::ThemeList* themes) {
    impl_->themes_ = themes;
}

void Engine::set_stop_del(vocabulary::WordVocabulary* stop_voc, vocabulary::WordVocabulary* del_voc) {
    impl_->stop_vocab_ = stop_voc;
    impl_->del_vocab_ = del_voc;
}

AnalysisResult Engine::run(std::string_view text, AnalysisMode mode) {
    impl_->is_running_ = true;
    AnalysisResult res = impl_->do_run(text, mode, std::stop_token{}, nullptr);
    impl_->is_running_ = false;
    return res;
}

std::future<AnalysisResult> Engine::run_async(
    std::string text,
    AnalysisMode mode,
    std::stop_token stop_token,
    ProgressCallback on_progress) {

    impl_->is_running_ = true;

    auto promise = std::make_shared<std::promise<AnalysisResult>>();
    auto future = promise->get_future();

    std::jthread([this, text = std::move(text), mode, stoken = stop_token, on_progress, promise]() {
        AnalysisResult res = impl_->do_run(text, mode, stoken, on_progress);
        impl_->is_running_ = false;
        promise->set_value(std::move(res));
    }).detach();

    return future;
}

std::future<std::vector<AnalysisResult>> Engine::run_batch_async(
    std::vector<std::filesystem::path> files,
    AnalysisMode mode,
    std::stop_token stop_token,
    ProgressCallback on_progress) {

    impl_->is_running_ = true;

    auto promise = std::make_shared<std::promise<std::vector<AnalysisResult>>>();
    auto future = promise->get_future();

    std::jthread([this, files = std::move(files), mode, stoken = stop_token, on_progress, promise]() {
        std::vector<AnalysisResult> results;
        size_t files_processed = 0;

        auto start = std::chrono::steady_clock::now();

        for (const auto& file : files) {
            if (stoken.stop_requested()) {
                break;
            }

            std::string content;
            if (std::ifstream ifs{file, std::ios::binary}) {
                ifs.seekg(0, std::ios::end);
                auto size = ifs.tellg();
                ifs.seekg(0, std::ios::beg);
                if (size > 0) {
                    content.resize(static_cast<size_t>(size));
                    ifs.read(content.data(), size);
                }
            }

            AnalysisResult res = impl_->do_run(content, mode, stoken, nullptr);
            results.push_back(std::move(res));

            files_processed++;

            if (on_progress) {
                Progress p;
                p.files_total = files.size();
                p.files_processed = files_processed;
                auto current = std::chrono::steady_clock::now();
                p.elapsed_seconds = std::chrono::duration<double>(current - start).count();
                on_progress(p);
            }
        }

        impl_->is_running_ = false;
        promise->set_value(std::move(results));
    }).detach();

    return future;
}

bool Engine::is_running() const noexcept {
    return impl_->is_running_.load();
}

} // namespace klan::engine
