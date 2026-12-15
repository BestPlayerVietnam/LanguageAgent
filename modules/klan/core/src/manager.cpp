#include <klan/manager.hpp>
#include <klan/lemmatizer/builtin_lemmatizer.hpp>
#ifdef KLAN_HAS_DIALING
#include <klan/lemmatizer/dialing_lemmatizer.hpp>
#endif
#include <stdexcept>
#include <thread>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <limits>
#include <map>
#include <unordered_map>

namespace klan {

struct KlanManager::Impl {
    Config config;
    bool initialized = false;

    // Subsystems
    vocabulary::WordVocabulary words;
    vocabulary::PhraseVocabulary phrases;
    vocabulary::WordVocabulary stop_words;   // user-managed stop-word list
    vocabulary::WordVocabulary del_words;    // deleted words (never re-add)
    morphology::MorphTable morph_table;
    std::shared_ptr<lemmatizer::ILemmatizer> lemmatizer;
    engine::Engine engine;
    semantic::ThemeList themes;
    semantic::SynRelation synonymy;

    Impl(Config cfg, std::shared_ptr<lemmatizer::ILemmatizer> external)
        : config(std::move(cfg)), lemmatizer(std::move(external)) {
        if (config.thread_pool_size == 0) {
            config.thread_pool_size = std::thread::hardware_concurrency();
        }

        // Create lemmatizer
#ifdef KLAN_HAS_DIALING
        if (!lemmatizer && config.lemmatizer_type != "builtin") {
            auto lem = std::make_shared<lemmatizer::DialingLemmatizer>();
            if (lem->initialize(config.dict_path)) {
                lemmatizer = lem;
            }
        }
#endif
        if (!lemmatizer) {
            auto lem = std::make_shared<lemmatizer::BuiltinLemmatizer>();
            lem->initialize(config.dict_path);
            lemmatizer = lem;
        }

        // Initialize engine with lemmatizer
        engine = engine::Engine(lemmatizer);
        engine.set_vocabulary(&words, &phrases);
        engine.set_stop_del(&stop_words, &del_words);
        engine.set_themes(&themes);

        initialized = true;
    }
};

KlanManager::KlanManager(Config config)
    : KlanManager(std::move(config), nullptr) {}

KlanManager::KlanManager(Config config, std::shared_ptr<lemmatizer::ILemmatizer> lemmatizer)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(lemmatizer))) {}

KlanManager::~KlanManager() = default;
KlanManager::KlanManager(KlanManager&&) noexcept = default;
KlanManager& KlanManager::operator=(KlanManager&&) noexcept = default;

const Config& KlanManager::config() const noexcept {
    return impl_->config;
}

bool KlanManager::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

// ── Subsystem accessors ──────────────────────────────

vocabulary::WordVocabulary& KlanManager::words() noexcept {
    return impl_->words;
}
const vocabulary::WordVocabulary& KlanManager::words() const noexcept {
    return impl_->words;
}

vocabulary::PhraseVocabulary& KlanManager::phrases() noexcept {
    return impl_->phrases;
}
const vocabulary::PhraseVocabulary& KlanManager::phrases() const noexcept {
    return impl_->phrases;
}

morphology::MorphTable& KlanManager::morph_table() noexcept {
    return impl_->morph_table;
}
const morphology::MorphTable& KlanManager::morph_table() const noexcept {
    return impl_->morph_table;
}

lemmatizer::ILemmatizer& KlanManager::lemmatizer() noexcept {
    return *impl_->lemmatizer;
}

engine::Engine& KlanManager::engine() noexcept {
    return impl_->engine;
}

semantic::ThemeList& KlanManager::themes() noexcept {
    return impl_->themes;
}
const semantic::ThemeList& KlanManager::themes() const noexcept {
    return impl_->themes;
}

semantic::SynRelation& KlanManager::synonymy() noexcept {
    return impl_->synonymy;
}
const semantic::SynRelation& KlanManager::synonymy() const noexcept {
    return impl_->synonymy;
}

vocabulary::WordVocabulary& KlanManager::stop_words() noexcept {
    return impl_->stop_words;
}
const vocabulary::WordVocabulary& KlanManager::stop_words() const noexcept {
    return impl_->stop_words;
}

vocabulary::WordVocabulary& KlanManager::del_words() noexcept {
    return impl_->del_words;
}
const vocabulary::WordVocabulary& KlanManager::del_words() const noexcept {
    return impl_->del_words;
}

// ── I/O ──────────────────────────────────────────────

static std::filesystem::path auxiliary_path(const std::filesystem::path& path, const char* suffix) {
    auto name = path.stem();
    name += suffix;
    return path.parent_path() / name;
}

static bool legacy_vocabulary(const std::filesystem::path& path) {
    return path.extension() == ".vc" || path.extension() == ".VC";
}

bool KlanManager::save(const std::filesystem::path& path) {
    if (legacy_vocabulary(path)) return false;
    persist::Serializer serializer(path);
    persist::Serializer stop(auxiliary_path(path, "_stop"));
    persist::Serializer deleted(auxiliary_path(path, "_del"));
    return serializer.save_words(impl_->words) &&
           serializer.save_phrases(impl_->phrases) &&
           serializer.save_themes(impl_->themes) &&
           serializer.save_synonymy(impl_->synonymy) &&
           stop.save_words(impl_->stop_words) &&
           deleted.save_words(impl_->del_words);
}

bool KlanManager::load(const std::filesystem::path& path) {
    if (legacy_vocabulary(path)) return false;
    vocabulary::WordVocabulary words;
    vocabulary::PhraseVocabulary phrases;
    vocabulary::WordVocabulary stop_words;
    vocabulary::WordVocabulary del_words;
    semantic::ThemeList themes;
    semantic::SynRelation synonymy;
    try {
        persist::Serializer serializer(path);
        persist::Serializer stop(auxiliary_path(path, "_stop"));
        persist::Serializer deleted(auxiliary_path(path, "_del"));
        if (!serializer.load_words(words) || !serializer.load_phrases(phrases, words) ||
            !serializer.load_themes(themes) || !serializer.load_synonymy(synonymy, &themes) ||
            !stop.load_words(stop_words, true) || !deleted.load_words(del_words, true)) {
            return false;
        }
    } catch (const std::exception&) {
        return false;
    }
    impl_->synonymy = std::move(synonymy);
    impl_->themes = std::move(themes);
    impl_->phrases.swap(phrases);
    impl_->words.swap(words);
    impl_->stop_words.swap(stop_words);
    impl_->del_words.swap(del_words);
    return true;
}

ThemeTrainingResult KlanManager::train_theme(uint32_t theme_id, std::string_view text) {
    auto* theme = impl_->themes.find_by_id(theme_id);
    if (!theme || !theme->is_statistical())
        throw std::invalid_argument("A statistical theme is required");
    const auto analysis = impl_->engine.run(text, engine::AnalysisMode::TermExtraction);
    const auto& existing = theme->stats();
    ThemeTrainingResult result;
    constexpr auto max_count = std::numeric_limits<uint32_t>::max();

    const auto validate = [&](const vocabulary::Concept* term, uint32_t count) {
        if (!term) return;
        const auto stat = term->stats().find(theme_id);
        if (term->text_count() == max_count || count > max_count - term->count() ||
            (stat != term->stats().end() && (stat->second.documents == max_count ||
                                           count > max_count - stat->second.frequency)))
            throw std::overflow_error("Term statistics exceed storage capacity");
    };

    for (const auto& term : analysis.words) {
        if (term.is_stopword) continue;
        ++result.unique_words;
        result.word_occurrences += term.count;
        const auto existing_word = impl_->words.find(term.norm, vocabulary::concept_type_for_pos(term.pos));
        validate(existing_word.value_or(nullptr), term.count);
    }
    if (result.unique_words == 0) return result;

    struct PhraseDocumentCount {
        uint32_t count{};
        std::vector<std::string> components;
    };
    std::map<std::pair<std::string, std::string>, PhraseDocumentCount> phrases;
    for (const auto& mention : analysis.mentions) {
        if (mention.kind != engine::MentionKind::Phrase) continue;
        auto& count = phrases[{mention.norm, mention.rule}];
        if (count.count == max_count) throw std::overflow_error("Phrase count exceeds storage capacity");
        if (count.count++ == 0) count.components = mention.components;
        ++result.phrase_occurrences;
    }
    result.unique_phrases = phrases.size();
    if (existing.text_count == max_count || result.word_occurrences > max_count - existing.word_count ||
        result.phrase_occurrences > max_count - existing.phrase_count)
        throw std::overflow_error("Theme statistics exceed storage capacity");
    for (const auto& [key, entry] : phrases) {
        validate(impl_->phrases.find(key.first, key.second).value_or(nullptr), entry.count);
    }

    std::unordered_map<std::string, vocabulary::Word*> word_by_norm;
    for (const auto& term : analysis.words) {
        if (term.is_stopword) continue;
        const auto type = vocabulary::concept_type_for_pos(term.pos);
        auto* word = impl_->words.add(term.norm, type, term.morph_type, 0, 0);
        word->record_theme_document(theme_id, term.count);
        word_by_norm.emplace(term.norm, word);
    }
    for (const auto& [key, entry] : phrases) {
        auto phrase = impl_->phrases.find(key.first, key.second);
        if (!phrase) {
            std::vector<vocabulary::Word*> components;
            for (const auto& norm : entry.components) {
                const auto actual = word_by_norm.find(norm);
                auto* component = actual != word_by_norm.end() ? actual->second :
                    impl_->words.add(norm, vocabulary::ConceptType::None, 0, 0, 0);
                components.push_back(component);
            }
            phrase = impl_->phrases.add(key.first, vocabulary::ConceptType::None, key.second, std::move(components));
        }
        (*phrase)->record_theme_document(theme_id, entry.count);
    }
    theme->add_document(static_cast<uint32_t>(result.word_occurrences), static_cast<uint32_t>(result.phrase_occurrences));
    return result;
}

std::vector<engine::AnalysisResult> KlanManager::batch_analyze(
    const std::filesystem::path& folder,
    engine::AnalysisMode mode,
    const std::string& extension)
{
    std::vector<engine::AnalysisResult> results;
    if (!std::filesystem::exists(folder) || !std::filesystem::is_directory(folder))
        return results;

    // Collect matching files
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(folder)) {
        if (entry.is_regular_file() && entry.path().extension().string() == extension) {
            files.push_back(entry.path());
        }
    }

    // Sort for deterministic order
    std::sort(files.begin(), files.end());

    // Process each file synchronously
    for (const auto& file : files) {
        std::ifstream ifs(file, std::ios::binary);
        if (!ifs) continue;

        std::string content((std::istreambuf_iterator<char>(ifs)),
                            std::istreambuf_iterator<char>());
        if (content.empty()) continue;

        auto result = impl_->engine.run(content, mode);
        results.push_back(std::move(result));
    }

    return results;
}

} // namespace klan
