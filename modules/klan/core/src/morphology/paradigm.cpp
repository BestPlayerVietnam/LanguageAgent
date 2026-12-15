#include "klan/morphology/paradigm.hpp"

namespace klan::morphology {

Paradigm::Paradigm(uint32_t id) : id_(id) {}

void Paradigm::add_flexion(FlexionEntry entry) {
    flexions_.push_back(std::move(entry));
}

uint32_t Paradigm::id() const noexcept {
    return id_;
}

std::span<const FlexionEntry> Paradigm::flexions() const noexcept {
    return flexions_;
}

size_t Paradigm::size() const noexcept {
    return flexions_.size();
}

}
