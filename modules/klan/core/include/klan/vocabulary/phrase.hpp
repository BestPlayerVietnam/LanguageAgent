#pragma once

#include "concept.hpp"
#include "word.hpp"
#include <vector>
#include <span>

namespace klan::vocabulary {

/// @brief Represents a phrase consisting of multiple words.
class Phrase : public Concept {
public:
    Phrase(std::string norm, ConceptType type, std::string rule, std::vector<Word*> components) noexcept;

    [[nodiscard]] std::string_view rule() const noexcept { return m_rule; }
    [[nodiscard]] std::span<Word* const> components() const noexcept { return m_components; }
    [[nodiscard]] size_t parts_count() const noexcept { return m_components.size(); }
    [[nodiscard]] Word* part(size_t index) const;

private:
    std::string m_rule;
    std::vector<Word*> m_components;
};

} // namespace klan::vocabulary
