#pragma once

#include "phrase.hpp"
#include <vector>
#include <unordered_map>
#include <memory>
#include <shared_mutex>
#include <optional>

namespace klan::vocabulary {

/// @brief Manages a collection of phrases. Thread-safe.
class PhraseVocabulary {
public:
    PhraseVocabulary() = default;
    void swap(PhraseVocabulary& other);

    /// @brief Adds a phrase to the vocabulary.
    Phrase* add(std::string norm, ConceptType type, std::string rule, std::vector<Word*> components);

    /// @brief Removes a phrase from the vocabulary.
    bool remove(std::string_view norm, std::string_view rule);

    /// @brief Finds a phrase by norm and rule.
    [[nodiscard]] std::optional<Phrase*> find(std::string_view norm, std::string_view rule) const;

    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept;

    /// @brief Returns all phrases for iteration (read-only).
    [[nodiscard]] const std::vector<std::unique_ptr<Phrase>>& all() const noexcept { return m_phrases; }

private:
    struct Key {
        std::string norm;
        std::string rule;
        bool operator==(const Key& other) const {
            return norm == other.norm && rule == other.rule;
        }
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const {
            return std::hash<std::string>{}(k.norm) ^ (std::hash<std::string>{}(k.rule) << 1);
        }
    };

    mutable std::shared_mutex m_mutex;
    std::vector<std::unique_ptr<Phrase>> m_phrases;
    std::unordered_map<Key, Phrase*, KeyHash> m_index;
};

} // namespace klan::vocabulary
