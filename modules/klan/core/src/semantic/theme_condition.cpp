#include <klan/semantic/theme_condition.hpp>
#include <unordered_set>
#include <vector>

namespace klan::semantic {

void ThemeCondition::include(Theme* theme) {
    if (!theme) return;
    included_.insert(theme->id());
    excluded_.erase(theme->id());
}

void ThemeCondition::exclude(Theme* theme) {
    if (!theme) return;
    excluded_.insert(theme->id());
    included_.erase(theme->id());
}

void ThemeCondition::unmark(Theme* theme) {
    if (!theme) return;
    included_.erase(theme->id());
    excluded_.erase(theme->id());
}

bool ThemeCondition::check(const Theme* theme) const {
    if (!theme) return default_;
    std::unordered_set<const Theme*> visited{theme};
    std::vector<const Theme*> level{theme};
    while (!level.empty()) {
        bool included = false;
        std::vector<const Theme*> next;
        for (const auto* current : level) {
            if (excluded_.contains(current->id())) return false;
            included = included || included_.contains(current->id());
            for (const auto* parent : current->parents()) {
                if (visited.insert(parent).second) next.push_back(parent);
            }
        }
        if (included) return true;
        level = std::move(next);
    }
    return default_;
}

void ThemeCondition::set_default(bool val) noexcept { default_ = val; }
bool ThemeCondition::get_default() const noexcept { return default_; }
const std::set<uint32_t>& ThemeCondition::included() const noexcept { return included_; }
const std::set<uint32_t>& ThemeCondition::excluded() const noexcept { return excluded_; }

} // namespace klan::semantic
