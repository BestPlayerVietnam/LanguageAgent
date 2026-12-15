#include "klan/vocabulary/phrase.hpp"
#include <stdexcept>

namespace klan::vocabulary {

Phrase::Phrase(std::string norm, ConceptType type, std::string rule, std::vector<Word*> components) noexcept
    : Concept(std::move(norm), type),
      m_rule(std::move(rule)),
      m_components(std::move(components)) {}

Word* Phrase::part(size_t index) const {
    if (index >= m_components.size()) {
        throw std::out_of_range("Phrase component index out of range");
    }
    return m_components[index];
}

} // namespace klan::vocabulary
