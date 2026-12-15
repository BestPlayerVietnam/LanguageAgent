#include <klan/semantic/theme.hpp>
#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_set>

namespace klan::semantic {

Theme::Theme(uint32_t id, std::string name, ThemeType type)
    : id_(id), name_(std::move(name)), type_(type) {}

uint32_t Theme::id() const noexcept { return id_; }
std::string_view Theme::name() const noexcept { return name_; }
ThemeType Theme::type() const noexcept { return type_; }
const ThemeStats& Theme::stats() const noexcept { return stats_; }

void Theme::update_stats(uint32_t texts, uint32_t words, uint32_t phrases, uint32_t tracked) {
    stats_.text_count = texts;
    stats_.word_count = words;
    stats_.phrase_count = phrases;
    stats_.tracked_documents = tracked;
}

void Theme::add_document(uint32_t words, uint32_t phrases) {
    ++stats_.text_count;
    ++stats_.tracked_documents;
    stats_.word_count += words;
    stats_.phrase_count += phrases;
}

void Theme::add_child(Theme* child) {
    if (child) child->add_parent(this);
}

void Theme::add_parent(Theme* parent) {
    if (!parent || std::ranges::find(parents_, parent) != parents_.end()) return;
    if (parent == this || parent->is_child_of(this))
        throw std::invalid_argument("Theme relationships must be acyclic");
    parents_.reserve(parents_.size() + 1);
    parent->children_.reserve(parent->children_.size() + 1);
    parents_.push_back(parent);
    parent->children_.push_back(this);
}

void Theme::remove_parent(Theme* parent) {
    if (!parent || std::erase(parents_, parent) == 0) return;
    std::erase(parent->children_, this);
}

void Theme::set_parent(Theme* parent) {
    if (parent) set_parents(std::array{parent});
    else set_parents({});
}

void Theme::set_parents(std::span<Theme* const> parents) {
    std::vector<Theme*> requested;
    for (auto* parent : parents) {
        if (!parent || parent == this || parent->is_child_of(this) ||
            std::ranges::find(requested, parent) != requested.end())
            throw std::invalid_argument("Invalid or duplicate theme parent");
        requested.push_back(parent);
    }
    for (auto* parent : requested) {
        if (std::ranges::find(parents_, parent) == parents_.end())
            parent->children_.reserve(parent->children_.size() + 1);
    }
    for (auto* parent : parents_) std::erase(parent->children_, this);
    parents_.swap(requested);
    for (auto* parent : parents_) parent->children_.push_back(this);
}

Theme* Theme::parent() const noexcept { return parents_.empty() ? nullptr : parents_.front(); }
std::span<Theme* const> Theme::parents() const noexcept { return parents_; }
std::span<Theme* const> Theme::children() const noexcept { return children_; }

bool Theme::is_child_of(const Theme* other) const {
    if (!other) return false;
    std::vector<const Theme*> pending(parents_.begin(), parents_.end());
    std::unordered_set<const Theme*> visited;
    while (!pending.empty()) {
        const auto* current = pending.back();
        pending.pop_back();
        if (current == other) return true;
        if (!visited.insert(current).second) continue;
        pending.insert(pending.end(), current->parents_.begin(), current->parents_.end());
    }
    return false;
}

bool Theme::is_statistical() const noexcept {
    return type_ == ThemeType::Statistical || type_ == ThemeType::StatisticalHead;
}

bool Theme::is_semantic() const noexcept {
    return type_ == ThemeType::Semantic;
}

} // namespace klan::semantic
