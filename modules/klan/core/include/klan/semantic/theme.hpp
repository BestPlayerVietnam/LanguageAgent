#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>
#include <span>
#include <compare>

namespace klan::semantic {

enum class ThemeType : uint8_t {
    Statistical = 0,
    StatisticalHead = 1,
    Semantic = 2,
    Attribute = 3,
    Base = 4
};

struct ThemeStats {
    uint32_t text_count{};
    uint32_t word_count{};
    uint32_t unique_terms{};
    uint32_t phrase_count{};
    uint32_t tracked_documents{};
};

class Theme {
public:
    Theme(uint32_t id, std::string name, ThemeType type = ThemeType::Statistical);

    [[nodiscard]] uint32_t id() const noexcept;
    [[nodiscard]] std::string_view name() const noexcept;
    [[nodiscard]] ThemeType type() const noexcept;
    [[nodiscard]] const ThemeStats& stats() const noexcept;

    void update_stats(uint32_t texts, uint32_t words, uint32_t phrases = 0, uint32_t tracked = 0);
    void add_document(uint32_t words, uint32_t phrases);

    // Tree structure
    void add_child(Theme* child);
    void add_parent(Theme* parent);
    void remove_parent(Theme* parent);
    void set_parent(Theme* parent);
    void set_parents(std::span<Theme* const> parents);

    [[nodiscard]] Theme* parent() const noexcept;
    [[nodiscard]] std::span<Theme* const> parents() const noexcept;
    [[nodiscard]] std::span<Theme* const> children() const noexcept;

    [[nodiscard]] bool is_child_of(const Theme* other) const;
    [[nodiscard]] bool is_statistical() const noexcept;
    [[nodiscard]] bool is_semantic() const noexcept;

    auto operator<=>(const Theme& o) const { return id_ <=> o.id_; }
    bool operator==(const Theme& o) const = default;

private:
    uint32_t id_;
    std::string name_;
    ThemeType type_;
    ThemeStats stats_{};
    std::vector<Theme*> parents_;
    std::vector<Theme*> children_;
};

} // namespace klan::semantic
