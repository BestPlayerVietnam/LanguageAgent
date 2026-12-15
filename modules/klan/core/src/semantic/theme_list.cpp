#include <klan/semantic/theme_list.hpp>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace klan::semantic {

Theme& ThemeList::create(std::string name, ThemeType type, Theme* parent) {
    auto& theme = restore(next_id_, std::move(name), type);
    if (parent) parent->add_child(&theme);
    return theme;
}

Theme& ThemeList::restore(uint32_t id, std::string name, ThemeType type) {
    if (id == 0 || id == std::numeric_limits<uint32_t>::max() || id_index_.contains(id))
        throw std::invalid_argument("Invalid or duplicate theme identifier");
    auto theme = std::make_unique<Theme>(id, std::move(name), type);
    auto* raw = theme.get();
    themes_.push_back(std::move(theme));
    id_index_.emplace(id, raw);
    next_id_ = std::max(next_id_, id + 1);
    return *raw;
}
void ThemeList::remove(uint32_t id) {
    auto it = std::find_if(themes_.begin(), themes_.end(),
        [id](const auto& t) { return t->id() == id; });
    if (it != themes_.end()) {
        auto* theme = it->get();
        theme->set_parents({});
        while (!theme->children().empty()) theme->children().back()->remove_parent(theme);
        id_index_.erase(id);
        themes_.erase(it);
    }
}

Theme* ThemeList::find_by_id(uint32_t id) const {
    auto it = id_index_.find(id);
    return it != id_index_.end() ? it->second : nullptr;
}

Theme* ThemeList::find_by_name(std::string_view name) const {
    auto it = std::find_if(themes_.begin(), themes_.end(),
        [name](const auto& t) { return t->name() == name; });
    return it != themes_.end() ? it->get() : nullptr;
}

size_t ThemeList::size() const noexcept { return themes_.size(); }
bool ThemeList::empty() const noexcept { return themes_.empty(); }

} // namespace klan::semantic
