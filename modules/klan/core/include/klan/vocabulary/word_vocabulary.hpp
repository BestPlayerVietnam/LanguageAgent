#pragma once

#include "word.hpp"
#include <vector>
#include <unordered_map>
#include <memory>
#include <shared_mutex>
#include <optional>
#include <ranges>

namespace klan::vocabulary {

/// @brief Manages a collection of words. Thread-safe.
class WordVocabulary {
public:
    WordVocabulary() = default;
    void swap(WordVocabulary& other);

    /// @brief Adds a new word to the vocabulary.
    Word* add(std::string norm, ConceptType type, uint8_t morph_type, uint32_t paradigm_id, uint8_t flex_length);

    /// @brief Removes a word from the vocabulary.
    bool remove(std::string_view norm, ConceptType type);

    /// @brief Finds a word exactly matching the norm and type.
    [[nodiscard]] std::optional<Word*> find(std::string_view norm, ConceptType type) const;

    /// @brief Finds all words with a given prefix.
    [[nodiscard]] std::vector<Word*> find_by_prefix(std::string_view prefix) const;

    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept;

    /// @brief Returns all words for iteration (read-only).
    [[nodiscard]] const std::vector<std::unique_ptr<Word>>& all() const noexcept { return m_words; }

private:
    struct Key {
        std::string norm;
        ConceptType type;
        bool operator==(const Key& other) const {
            return norm == other.norm && type == other.type;
        }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const {
            return std::hash<std::string>{}(k.norm) ^ (std::hash<uint8_t>{}(static_cast<uint8_t>(k.type)) << 1);
        }
    };

    mutable std::shared_mutex m_mutex;
    std::vector<std::unique_ptr<Word>> m_words;
    std::unordered_map<Key, Word*, KeyHash> m_index;
};

} // namespace klan::vocabulary
