#pragma once

#include <klan/semantic/semantic.hpp>
#include <klan/vocabulary/word_vocabulary.hpp>
#include <klan/vocabulary/phrase_vocabulary.hpp>
#include <filesystem>

namespace klan::persist {

class Serializer {
public:
    explicit Serializer(std::filesystem::path file_path);

    // Save/load word vocabulary
    bool save_words(const vocabulary::WordVocabulary& words);
    bool load_words(vocabulary::WordVocabulary& words, bool optional = false);

    // Save/load phrase vocabulary
    bool save_phrases(const vocabulary::PhraseVocabulary& phrases);
    bool load_phrases(vocabulary::PhraseVocabulary& phrases, const vocabulary::WordVocabulary& words);

    // Save/load theme list
    bool save_themes(const semantic::ThemeList& themes);
    bool load_themes(semantic::ThemeList& themes);

    // Save/load synonymy
    bool save_synonymy(const semantic::SynRelation& rel);
    bool load_synonymy(semantic::SynRelation& rel, const semantic::ThemeList* themes = nullptr);

    [[nodiscard]] const std::filesystem::path& path() const noexcept;

private:
    std::filesystem::path path_;
};

} // namespace klan::persist
