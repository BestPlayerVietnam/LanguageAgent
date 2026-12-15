#pragma once

#include "concept.hpp"
#include <compare>
#include <tuple>

namespace klan::vocabulary {

/// @brief Represents a single word in the vocabulary.
class Word : public Concept {
public:
    Word(std::string norm, ConceptType type, uint8_t morph_type, uint32_t paradigm_id, uint8_t flex_length) noexcept;

    [[nodiscard]] uint8_t morph_type() const noexcept { return m_morph_type; }
    [[nodiscard]] uint32_t paradigm_id() const noexcept { return m_paradigm_id; }
    [[nodiscard]] uint8_t flex_length() const noexcept { return m_flex_length; }

    [[nodiscard]] auto operator<=>(const Word& other) const noexcept {
        if (auto cmp = m_norm <=> other.m_norm; cmp != 0) return cmp;
        return m_type <=> other.m_type;
    }

    [[nodiscard]] bool operator==(const Word& other) const noexcept {
        return (*this <=> other) == 0;
    }

private:
    uint8_t m_morph_type;
    uint32_t m_paradigm_id;
    uint8_t m_flex_length;
};

} // namespace klan::vocabulary

// Structured binding support
template<>
struct std::tuple_size<klan::vocabulary::Word> : std::integral_constant<std::size_t, 3> {};

template<std::size_t I>
struct std::tuple_element<I, klan::vocabulary::Word> {
    using type = std::conditional_t<I == 0, std::string_view,
                 std::conditional_t<I == 1, uint8_t, uint32_t>>;
};

namespace klan::vocabulary {
    template<std::size_t I>
    [[nodiscard]] decltype(auto) get(const Word& w) noexcept {
        if constexpr (I == 0) return w.norm();
        else if constexpr (I == 1) return w.morph_type();
        else if constexpr (I == 2) return w.paradigm_id();
    }
}
