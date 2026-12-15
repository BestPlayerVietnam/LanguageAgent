#include "klan/vocabulary/phrase_vocabulary.hpp"
#include <algorithm>
#include <mutex>

namespace klan::vocabulary {
void PhraseVocabulary::swap(PhraseVocabulary& other) {
    if (this == &other) return;
    std::scoped_lock lock(m_mutex, other.m_mutex);
    m_index.swap(other.m_index);
    m_phrases.swap(other.m_phrases);
}


Phrase* PhraseVocabulary::add(std::string norm, ConceptType type, std::string rule, std::vector<Word*> components) {
    std::unique_lock lock(m_mutex);
    Key key{norm, rule};
    if (auto it = m_index.find(key); it != m_index.end()) {
        return it->second;
    }

    auto phrase = std::make_unique<Phrase>(norm, type, rule, std::move(components));
    Phrase* ptr = phrase.get();
    m_index[std::move(key)] = ptr;
    m_phrases.push_back(std::move(phrase));
    return ptr;
}

bool PhraseVocabulary::remove(std::string_view norm, std::string_view rule) {
    std::unique_lock lock(m_mutex);
    Key key{std::string(norm), std::string(rule)};
    auto it = m_index.find(key);
    if (it == m_index.end()) {
        return false;
    }
    Phrase* ptr = it->second;
    m_index.erase(it);
    std::erase_if(m_phrases, [ptr](const std::unique_ptr<Phrase>& p) { return p.get() == ptr; });
    return true;
}

std::optional<Phrase*> PhraseVocabulary::find(std::string_view norm, std::string_view rule) const {
    std::shared_lock lock(m_mutex);
    Key key{std::string(norm), std::string(rule)};
    if (auto it = m_index.find(key); it != m_index.end()) {
        return it->second;
    }
    return std::nullopt;
}

size_t PhraseVocabulary::size() const noexcept {
    std::shared_lock lock(m_mutex);
    return m_phrases.size();
}

bool PhraseVocabulary::empty() const noexcept {
    std::shared_lock lock(m_mutex);
    return m_phrases.empty();
}

} // namespace klan::vocabulary
