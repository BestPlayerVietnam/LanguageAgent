#pragma once
#include <string>
#include <vector>
#include <string_view>
#include <span>
#include <optional>

namespace klan::morphology {
class MorphAttribute {
public:
    explicit MorphAttribute(std::string name, std::vector<std::string> values);
    [[nodiscard]] std::string_view name() const noexcept;
    [[nodiscard]] std::span<const std::string> values() const noexcept;
    [[nodiscard]] size_t value_count() const noexcept;
    [[nodiscard]] std::optional<size_t> find_value(std::string_view val) const;
private:
    std::string name_;
    std::vector<std::string> values_;
};
}
