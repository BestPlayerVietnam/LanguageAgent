#include "klan/morphology/morph_table.hpp"
#include <algorithm>

namespace klan::morphology {

void MorphTable::add_type(std::unique_ptr<MorphType> type) {
    if (type) {
        type_index_[type->id()] = type.get();
        types_.push_back(std::move(type));
    }
}

void MorphTable::add_attribute(std::unique_ptr<MorphAttribute> attr) {
    if (attr) {
        attributes_.push_back(std::move(attr));
    }
}

MorphType* MorphTable::find_type(uint8_t id) const {
    auto it = type_index_.find(id);
    return it != type_index_.end() ? it->second : nullptr;
}

std::optional<std::reference_wrapper<MorphType>> MorphTable::get_type(uint8_t id) const {
    if (MorphType* type = find_type(id)) {
        return *type;
    }
    return std::nullopt;
}

size_t MorphTable::type_count() const noexcept {
    return types_.size();
}

size_t MorphTable::attribute_count() const noexcept {
    return attributes_.size();
}

MorphAttribute* MorphTable::get_attribute(size_t index) const {
    if (index < attributes_.size()) {
        return attributes_[index].get();
    }
    return nullptr;
}

std::vector<std::string_view> MorphTable::parts_of_speech() const {
    std::vector<std::string_view> pos_list;
    for (const auto& type : types_) {
        std::string_view pos = type->part_of_speech();
        if (std::find(pos_list.begin(), pos_list.end(), pos) == pos_list.end()) {
            pos_list.push_back(pos);
        }
    }
    return pos_list;
}

}
