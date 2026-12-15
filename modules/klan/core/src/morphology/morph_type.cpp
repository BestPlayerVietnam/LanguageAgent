#include "klan/morphology/morph_type.hpp"

namespace klan::morphology {

MorphType::MorphType(uint8_t id, std::string part_of_speech, std::string description)
    : id_(id), part_of_speech_(std::move(part_of_speech)), description_(std::move(description)) {}

uint8_t MorphType::id() const noexcept {
    return id_;
}

std::string_view MorphType::part_of_speech() const noexcept {
    return part_of_speech_;
}

std::string_view MorphType::description() const noexcept {
    return description_;
}

void MorphType::add_lex_property(LexProperty prop) {
    lex_properties_.push_back(std::move(prop));
}

std::span<const LexProperty> MorphType::lex_properties() const noexcept {
    return lex_properties_;
}

void MorphType::set_parent(MorphType* parent) noexcept {
    parent_ = parent;
}

MorphType* MorphType::parent() const noexcept {
    return parent_;
}

}
