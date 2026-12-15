#include "klan/vocabulary/concept.hpp"

namespace klan::vocabulary {

Concept::Concept(std::string norm, ConceptType type) noexcept
    : m_norm(std::move(norm)), m_type(type) {}

void Concept::add_stat(uint32_t theme_id, uint32_t freq, uint32_t documents) {
    auto& stat = m_stats[theme_id];
    stat.frequency += freq;
    stat.documents += documents;
}

void Concept::record_theme_document(uint32_t theme_id, uint32_t occurrences) {
    add_stat(theme_id, occurrences, 1);
    increment_count(occurrences);
    increment_text_count();
}

} // namespace klan::vocabulary
