#include "klan/vocabulary/word.hpp"

namespace klan::vocabulary {

Word::Word(std::string norm, ConceptType type, uint8_t morph_type, uint32_t paradigm_id, uint8_t flex_length) noexcept
    : Concept(std::move(norm), type),
      m_morph_type(morph_type),
      m_paradigm_id(paradigm_id),
      m_flex_length(flex_length) {}

} // namespace klan::vocabulary
