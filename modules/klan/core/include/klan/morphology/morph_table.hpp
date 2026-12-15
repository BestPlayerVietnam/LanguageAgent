#pragma once
#include <vector>
#include <string_view>
#include <memory>
#include <unordered_map>
#include <optional>
#include <functional>
#include "morph_type.hpp"
#include "morph_attribute.hpp"

namespace klan::morphology {
class MorphTable {
public:
    MorphTable() = default;
    void add_type(std::unique_ptr<MorphType> type);
    void add_attribute(std::unique_ptr<MorphAttribute> attr);
    [[nodiscard]] MorphType* find_type(uint8_t id) const;
    [[nodiscard]] std::optional<std::reference_wrapper<MorphType>> get_type(uint8_t id) const;
    [[nodiscard]] size_t type_count() const noexcept;
    [[nodiscard]] size_t attribute_count() const noexcept;
    [[nodiscard]] MorphAttribute* get_attribute(size_t index) const;
    [[nodiscard]] std::vector<std::string_view> parts_of_speech() const;
private:
    std::vector<std::unique_ptr<MorphType>> types_;
    std::vector<std::unique_ptr<MorphAttribute>> attributes_;
    std::unordered_map<uint8_t, MorphType*> type_index_;
};
}
