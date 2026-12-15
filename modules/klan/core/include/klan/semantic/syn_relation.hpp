#pragma once

#include "synset.hpp"
#include <memory>
#include <vector>
#include <string_view>
#include <span>

namespace klan::semantic {

class SynRelation {
public:
    Synset& create_synset(std::string descriptor);
    void delete_synset(std::string_view descriptor);

    [[nodiscard]] bool are_synonyms(std::string_view a, std::string_view b, const Theme* theme = nullptr) const;
    [[nodiscard]] std::vector<std::string_view> get_synonyms(std::string_view term, const Theme* theme = nullptr) const;

    [[nodiscard]] std::span<const std::unique_ptr<Synset>> all_synsets() const noexcept;
    [[nodiscard]] size_t size() const noexcept;

private:
    std::vector<std::unique_ptr<Synset>> synsets_;
};

} // namespace klan::semantic
