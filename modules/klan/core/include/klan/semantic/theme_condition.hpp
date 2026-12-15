#pragma once

#include "theme.hpp"
#include <set>

namespace klan::semantic {

class ThemeCondition {
public:
    void include(Theme* t);
    void exclude(Theme* t);
    void unmark(Theme* t);

    [[nodiscard]] bool check(const Theme* t) const;
    bool operator()(const Theme* t) const { return check(t); }

    void set_default(bool val) noexcept;
    [[nodiscard]] bool get_default() const noexcept;

    [[nodiscard]] const std::set<uint32_t>& included() const noexcept;
    [[nodiscard]] const std::set<uint32_t>& excluded() const noexcept;

private:
    std::set<uint32_t> included_;
    std::set<uint32_t> excluded_;
    bool default_{true};
};

} // namespace klan::semantic
