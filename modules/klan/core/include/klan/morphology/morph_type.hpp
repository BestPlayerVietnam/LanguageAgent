#pragma once
#include <string>
#include <string_view>
#include <vector>
#include <span>
#include <cstdint>

namespace klan::morphology {
struct LexProperty { std::string attr_name; std::string attr_value; };

class MorphType {
public:
    MorphType(uint8_t id, std::string part_of_speech, std::string description);
    [[nodiscard]] uint8_t id() const noexcept;
    [[nodiscard]] std::string_view part_of_speech() const noexcept;
    [[nodiscard]] std::string_view description() const noexcept;
    void add_lex_property(LexProperty prop);
    [[nodiscard]] std::span<const LexProperty> lex_properties() const noexcept;
    void set_parent(MorphType* parent) noexcept;
    [[nodiscard]] MorphType* parent() const noexcept;
private:
    uint8_t id_;
    std::string part_of_speech_;
    std::string description_;
    std::vector<LexProperty> lex_properties_;
    MorphType* parent_ = nullptr;
};
}
