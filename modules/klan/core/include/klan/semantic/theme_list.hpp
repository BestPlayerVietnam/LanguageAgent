#pragma once

#include "theme.hpp"
#include <memory>
#include <vector>
#include <unordered_map>
#include <string>
#include <string_view>

namespace klan::semantic {

class ThemeList {
public:
    Theme& create(std::string name, ThemeType type = ThemeType::Statistical, Theme* parent = nullptr);
    /// Restore a stable identifier already referenced by a saved vocabulary.
    Theme& restore(uint32_t id, std::string name, ThemeType type);
    void remove(uint32_t id);

    [[nodiscard]] Theme* find_by_id(uint32_t id) const;
    [[nodiscard]] Theme* find_by_name(std::string_view name) const;

    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept;

    [[nodiscard]] auto begin() const { return themes_.begin(); }
    [[nodiscard]] auto end() const { return themes_.end(); }

private:
    std::vector<std::unique_ptr<Theme>> themes_;
    std::unordered_map<uint32_t, Theme*> id_index_;
    uint32_t next_id_{1};
};

} // namespace klan::semantic
