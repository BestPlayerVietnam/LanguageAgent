#pragma once

#include <string>
#include <unordered_map>
#include <cstdint>
#include <string_view>

namespace klan::vocabulary {

/// @brief Statistics for theme usage.
struct ConceptStats {
    uint32_t frequency = 0;
    uint32_t documents = 0;
};

/// @brief Flags defining the concept type.
enum class ConceptType : uint8_t {
    None = 0,
    Noun = 1 << 0,
    Verb = 1 << 1,
    Adjective = 1 << 2,
    Adverb = 1 << 3,
    // Add other flags as needed
};

constexpr ConceptType operator|(ConceptType a, ConceptType b) noexcept {
    return static_cast<ConceptType>(static_cast<uint8_t>(a) | static_cast<uint8_t>(b));
}
constexpr ConceptType operator&(ConceptType a, ConceptType b) noexcept {
    return static_cast<ConceptType>(static_cast<uint8_t>(a) & static_cast<uint8_t>(b));
}

[[nodiscard]] constexpr ConceptType concept_type_for_pos(std::string_view pos) {
    if (pos == "СУЩ") return ConceptType::Noun;
    if (pos == "ГЛ") return ConceptType::Verb;
    if (pos == "ПРИЛ" || pos == "ПРИЧАСТ") return ConceptType::Adjective;
    if (pos == "НАР" || pos == "ДЕЕПР") return ConceptType::Adverb;
    return ConceptType::None;
}

/// @brief Base class for vocabulary entries (words and phrases).
class Concept {
public:
    Concept(std::string norm, ConceptType type) noexcept;
    virtual ~Concept() = default;

    [[nodiscard]] std::string_view norm() const noexcept { return m_norm; }
    [[nodiscard]] ConceptType type() const noexcept { return m_type; }
    [[nodiscard]] uint32_t count() const noexcept { return m_count; }
    [[nodiscard]] uint32_t text_count() const noexcept { return m_text_count; }
    [[nodiscard]] const std::unordered_map<uint32_t, ConceptStats>& stats() const noexcept { return m_stats; }

    void increment_count(uint32_t occurrences = 1) noexcept { m_count += occurrences; }
    void increment_text_count() noexcept { ++m_text_count; }
    void set_counts(uint32_t count, uint32_t text_count) noexcept {
        m_count = count;
        m_text_count = text_count;
    }
    void add_stat(uint32_t theme_id, uint32_t freq, uint32_t documents = 0);
    void record_theme_document(uint32_t theme_id, uint32_t occurrences);

protected:
    std::string m_norm;
    uint32_t m_count{0};
    uint32_t m_text_count{0};
    ConceptType m_type{ConceptType::None};
    std::unordered_map<uint32_t, ConceptStats> m_stats;
};

} // namespace klan::vocabulary
