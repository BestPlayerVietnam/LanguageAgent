#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <span>
#include <compare>

namespace klan::morphology {
struct MorphProperties { std::vector<std::pair<std::string, std::string>> properties; };

struct FlexionEntry {
    std::string flexion;
    std::string prefix;
    std::vector<MorphProperties> property_groups;
};

class Paradigm {
public:
    explicit Paradigm(uint32_t id);
    void add_flexion(FlexionEntry entry);
    [[nodiscard]] uint32_t id() const noexcept;
    [[nodiscard]] std::span<const FlexionEntry> flexions() const noexcept;
    [[nodiscard]] size_t size() const noexcept;
    auto operator<=>(const Paradigm& other) const { return id_ <=> other.id_; }
    bool operator==(const Paradigm& other) const { return id_ == other.id_; }
private:
    uint32_t id_;
    std::vector<FlexionEntry> flexions_;
};
}
