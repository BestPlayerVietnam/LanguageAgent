#include <klan/semantic/synset.hpp>
#include <algorithm>

namespace klan::semantic {

Synset::Synset(std::string descriptor_norm) : descriptor_(std::move(descriptor_norm)) {}

std::string_view Synset::descriptor() const noexcept { return descriptor_; }

void Synset::set_descriptor(std::string norm) { descriptor_ = std::move(norm); }

void Synset::add_member(std::string norm) {
    if (!contains(norm)) {
        members_.push_back(std::move(norm));
    }
}

void Synset::remove_member(std::string_view norm) {
    std::erase_if(members_, [norm](const std::string& m) { return m == norm; });
}

bool Synset::contains(std::string_view norm) const {
    return std::find(members_.begin(), members_.end(), norm) != members_.end();
}

std::span<const std::string> Synset::members() const noexcept { return members_; }
size_t Synset::size() const noexcept { return members_.size(); }
ThemeCondition& Synset::condition() noexcept { return condition_; }
const ThemeCondition& Synset::condition() const noexcept { return condition_; }

} // namespace klan::semantic
