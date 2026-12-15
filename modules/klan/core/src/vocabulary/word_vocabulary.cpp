#include "klan/vocabulary/word_vocabulary.hpp"
#include <algorithm>
#include <mutex>
#include <string_view>

namespace klan::vocabulary {
void WordVocabulary::swap(WordVocabulary& other) {
    if (this == &other) return;
    std::scoped_lock lock(m_mutex, other.m_mutex);
    m_index.swap(other.m_index);
    m_words.swap(other.m_words);
}


Word* WordVocabulary::add(std::string norm, ConceptType type, uint8_t morph_type, uint32_t paradigm_id, uint8_t flex_length) {
    std::unique_lock lock(m_mutex);
    Key key{norm, type};
    if (auto it = m_index.find(key); it != m_index.end()) {
        return it->second;
    }

    auto word = std::make_unique<Word>(norm, type, morph_type, paradigm_id, flex_length);
    Word* ptr = word.get();
    m_index[std::move(key)] = ptr;
    m_words.push_back(std::move(word));
    return ptr;
}

bool WordVocabulary::remove(std::string_view norm, ConceptType type) {
    std::unique_lock lock(m_mutex);
    Key key{std::string(norm), type};
    auto it = m_index.find(key);
    if (it == m_index.end()) {
        return false;
    }
    Word* ptr = it->second;
    m_index.erase(it);
    std::erase_if(m_words, [ptr](const std::unique_ptr<Word>& w) { return w.get() == ptr; });
    return true;
}

std::optional<Word*> WordVocabulary::find(std::string_view norm, ConceptType type) const {
    std::shared_lock lock(m_mutex);
    Key key{std::string(norm), type};
    if (auto it = m_index.find(key); it != m_index.end()) {
        return it->second;
    }
    return std::nullopt;
}

std::vector<Word*> WordVocabulary::find_by_prefix(std::string_view prefix) const {
    std::shared_lock lock(m_mutex);
    std::vector<Word*> results;
    for (const auto& w : m_words | std::views::filter([&prefix](const std::unique_ptr<Word>& w) {
        return w->norm().starts_with(prefix);
    })) {
        results.push_back(w.get());
    }
    return results;
}

size_t WordVocabulary::size() const noexcept {
    std::shared_lock lock(m_mutex);
    return m_words.size();
}

bool WordVocabulary::empty() const noexcept {
    std::shared_lock lock(m_mutex);
    return m_words.empty();
}

} // namespace klan::vocabulary
