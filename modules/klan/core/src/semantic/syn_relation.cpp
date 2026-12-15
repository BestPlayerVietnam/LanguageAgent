#include <klan/semantic/syn_relation.hpp>
#include <algorithm>

namespace klan::semantic {

Synset& SynRelation::create_synset(std::string descriptor) {
    auto it = std::find_if(synsets_.begin(), synsets_.end(),
        [&descriptor](const auto& s) { return s->descriptor() == descriptor; });

    if (it != synsets_.end()) {
        return **it;
    }

    synsets_.push_back(std::make_unique<Synset>(std::move(descriptor)));
    return *synsets_.back();
}

void SynRelation::delete_synset(std::string_view descriptor) {
    std::erase_if(synsets_, [descriptor](const auto& s) {
        return s->descriptor() == descriptor;
    });
}

bool SynRelation::are_synonyms(std::string_view a, std::string_view b, const Theme* theme) const {
    if (a == b) return true;
    for (const auto& s : synsets_) {
        if (theme && !s->condition().check(theme)) continue;

        bool has_a = (s->descriptor() == a || s->contains(a));
        bool has_b = (s->descriptor() == b || s->contains(b));

        if (has_a && has_b) return true;
    }
    return false;
}

std::vector<std::string_view> SynRelation::get_synonyms(std::string_view term, const Theme* theme) const {
    std::vector<std::string_view> result;
    for (const auto& s : synsets_) {
        if (theme && !s->condition().check(theme)) continue;

        if (s->descriptor() == term || s->contains(term)) {
            if (s->descriptor() != term) {
                if (std::find(result.begin(), result.end(), s->descriptor()) == result.end()) {
                    result.push_back(s->descriptor());
                }
            }
            for (const auto& m : s->members()) {
                if (m != term) {
                    if (std::find(result.begin(), result.end(), std::string_view(m)) == result.end()) {
                        result.push_back(m);
                    }
                }
            }
        }
    }
    return result;
}

std::span<const std::unique_ptr<Synset>> SynRelation::all_synsets() const noexcept { return synsets_; }
size_t SynRelation::size() const noexcept { return synsets_.size(); }

} // namespace klan::semantic
