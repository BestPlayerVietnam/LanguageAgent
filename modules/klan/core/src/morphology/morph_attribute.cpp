#include "klan/morphology/morph_attribute.hpp"
#include <algorithm>

namespace klan::morphology {

MorphAttribute::MorphAttribute(std::string name, std::vector<std::string> values)
    : name_(std::move(name)), values_(std::move(values)) {}

std::string_view MorphAttribute::name() const noexcept {
    return name_;
}

std::span<const std::string> MorphAttribute::values() const noexcept {
    return values_;
}

size_t MorphAttribute::value_count() const noexcept {
    return values_.size();
}

std::optional<size_t> MorphAttribute::find_value(std::string_view val) const {
    auto it = std::find(values_.begin(), values_.end(), val);
    if (it != values_.end()) {
        return static_cast<size_t>(std::distance(values_.begin(), it));
    }
    return std::nullopt;
}

}
