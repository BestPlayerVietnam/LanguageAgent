#pragma once

#include "theme_condition.hpp"
#include <string>
#include <string_view>
#include <vector>
#include <span>

namespace klan::semantic {

class Synset {
public:
    explicit Synset(std::string descriptor_norm);

    [[nodiscard]] std::string_view descriptor() const noexcept;
    void set_descriptor(std::string norm);

    void add_member(std::string norm);
    void remove_member(std::string_view norm);

    [[nodiscard]] bool contains(std::string_view norm) const;
    [[nodiscard]] std::span<const std::string> members() const noexcept;
    [[nodiscard]] size_t size() const noexcept;

    [[nodiscard]] ThemeCondition& condition() noexcept;
    [[nodiscard]] const ThemeCondition& condition() const noexcept;

private:
    std::string descriptor_;
    std::vector<std::string> members_;
    ThemeCondition condition_;
};

} // namespace klan::semantic
