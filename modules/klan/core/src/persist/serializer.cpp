#include <klan/persist/serializer.hpp>
#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace klan::persist {
namespace {

std::filesystem::path with_extension(std::filesystem::path path, const char* extension) {
    return path.replace_extension(extension);
}

std::vector<std::string_view> split(std::string_view line, char delimiter) {
    std::vector<std::string_view> fields;
    size_t start = 0;
    for (size_t end = line.find(delimiter); end != std::string_view::npos;
         end = line.find(delimiter, start)) {
        fields.push_back(line.substr(start, end - start));
        start = end + 1;
    }
    fields.push_back(line.substr(start));
    return fields;
}

template<typename Integer>
Integer number(std::string_view text) {
    Integer value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
        throw std::invalid_argument("Invalid numeric vocabulary field");
    return value;
}

bool valid_field(std::string_view field, bool comma = false) {
    return field.find_first_of(comma ? "|\r\n," : "|\r\n") == std::string_view::npos;
}

void write_ids(std::ostream& out, const std::set<uint32_t>& ids) {
    bool first = true;
    for (const auto id : ids) {
        if (!first) out << ',';
        out << id;
        first = false;
    }
}
vocabulary::Word* find_component(const vocabulary::WordVocabulary& words, std::string_view norm) {
    using vocabulary::ConceptType;
    for (const auto type : {ConceptType::Noun, ConceptType::Verb, ConceptType::Adjective,
                            ConceptType::Adverb, ConceptType::None}) {
        if (auto found = words.find(norm, type)) return *found;
    }
    return nullptr;
}

bool read_line(std::istream& input, std::string& line) {
    if (!std::getline(input, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return true;
}

void write_stats(std::ostream& out, const vocabulary::Concept& term) {
    std::vector<uint32_t> ids;
    for (const auto& [id, stats] : term.stats()) ids.push_back(id);
    std::ranges::sort(ids);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) out << ',';
        const auto& stat = term.stats().at(ids[i]);
        out << ids[i] << ':' << stat.frequency;
        if (stat.documents) out << ':' << stat.documents;
    }
}

bool read_stats(vocabulary::Concept& term, std::string_view encoded) {
    if (encoded.empty()) return true;
    for (const auto entry : split(encoded, ',')) {
        const auto fields = split(entry, ':');
        if (fields.size() != 2 && fields.size() != 3) return false;
        const auto id = number<uint32_t>(fields[0]);
        const auto occurrences = number<uint32_t>(fields[1]);
        const auto documents = fields.size() == 3 ? number<uint32_t>(fields[2]) : 0;
        if (term.stats().contains(id) || documents > occurrences) return false;
        term.add_stat(id, occurrences, documents);
    }
    return true;
}

} // namespace

Serializer::Serializer(std::filesystem::path path) : path_(std::move(path)) {}

bool Serializer::save_words(const vocabulary::WordVocabulary& words) {
    std::ofstream out(with_extension(path_, ".words"));
    if (!out) return false;
    for (const auto& word : words.all()) {
        if (word->norm().empty() || !valid_field(word->norm())) return false;
        out << word->norm() << '|' << static_cast<int>(word->type()) << '|'
            << static_cast<int>(word->morph_type()) << '|' << word->paradigm_id() << '|'
            << static_cast<int>(word->flex_length()) << '|' << word->count() << '|'
            << word->text_count() << '|';
        write_stats(out, *word);
        out << '\n';
    }
    out.close();
    return static_cast<bool>(out);
}

bool Serializer::load_words(vocabulary::WordVocabulary& words, bool optional) {
    const auto path = with_extension(path_, ".words");
    std::ifstream in(path);
    if (!in) return optional && !std::filesystem::exists(path);
    std::string line;
    while (read_line(in, line)) {
        if (line.empty()) continue;
        const auto fields = split(line, '|');
        if (fields.size() < 2 || fields.size() > 8 || fields[0].empty()) return false;
        const auto type = static_cast<vocabulary::ConceptType>(number<uint8_t>(fields[1]));
        const auto morph = fields.size() > 2 ? number<uint8_t>(fields[2]) : uint8_t{};
        const auto paradigm = fields.size() > 3 ? number<uint32_t>(fields[3]) : uint32_t{};
        const auto flex = fields.size() > 4 ? number<uint8_t>(fields[4]) : uint8_t{};
        if (words.find(fields[0], type)) return false;
        auto* word = words.add(std::string(fields[0]), type, morph, paradigm, flex);
        const auto count = fields.size() > 5 ? number<uint32_t>(fields[5]) : 0;
        const auto text_count = fields.size() > 6 ? number<uint32_t>(fields[6]) : 0;
        word->set_counts(count, text_count);
        if (fields.size() == 8 && !read_stats(*word, fields[7])) return false;
    }
    return in.eof();
}

bool Serializer::save_phrases(const vocabulary::PhraseVocabulary& phrases) {
    std::ofstream out(with_extension(path_, ".phrases"));
    if (!out) return false;
    for (const auto& phrase : phrases.all()) {
        if (phrase->norm().empty() || !valid_field(phrase->norm()) || !valid_field(phrase->rule())) return false;
        out << phrase->norm() << '|' << static_cast<int>(phrase->type()) << '|' << phrase->rule() << '|';
        const auto components = phrase->components();
        for (size_t i = 0; i < components.size(); ++i) {
            if (!valid_field(components[i]->norm(), true)) return false;
            if (i != 0) out << ',';
            out << components[i]->norm();
        }
        if (!components.empty()) {
            out << '|';
            for (size_t i = 0; i < components.size(); ++i) {
                if (i != 0) out << ',';
                out << static_cast<int>(components[i]->type());
            }
        }
        if (phrase->count() || phrase->text_count() || !phrase->stats().empty()) {
            if (components.empty()) out << '|';
            out << '|' << phrase->count() << '|' << phrase->text_count() << '|';
            write_stats(out, *phrase);
        }
        out << '\n';
    }
    out.close();
    return static_cast<bool>(out);
}

bool Serializer::load_phrases(vocabulary::PhraseVocabulary& phrases,
                              const vocabulary::WordVocabulary& words) {
    std::ifstream in(with_extension(path_, ".phrases"));
    if (!in) return false;
    std::string line;
    while (read_line(in, line)) {
        if (line.empty()) continue;
        const auto fields = split(line, '|');
        if (fields.size() < 3 || (fields.size() > 5 && fields.size() != 8) || fields[0].empty()) return false;
        std::vector<vocabulary::Word*> components;
        if (fields.size() >= 4 && !fields[3].empty()) {
            const auto norms = split(fields[3], ',');
            const auto types = fields.size() >= 5 ? split(fields[4], ',') : std::vector<std::string_view>{};
            if (!types.empty() && types.size() != norms.size()) return false;
            for (size_t i = 0; i < norms.size(); ++i) {
                if (types.empty()) {
                    // Old rows recorded only the spelling of each component.
                    if (auto* word = find_component(words, norms[i])) components.push_back(word);
                } else {
                    const auto type = static_cast<vocabulary::ConceptType>(number<uint8_t>(types[i]));
                    const auto word = words.find(norms[i], type);
                    if (!word) return false;
                    components.push_back(*word);
                }
            }
        }
        if (phrases.find(fields[0], fields[2])) return false;
        auto* phrase = phrases.add(std::string(fields[0]), static_cast<vocabulary::ConceptType>(number<uint8_t>(fields[1])),
                    std::string(fields[2]), std::move(components));
        if (fields.size() == 8) {
            phrase->set_counts(number<uint32_t>(fields[5]), number<uint32_t>(fields[6]));
            if (!read_stats(*phrase, fields[7])) return false;
        }
    }
    return in.eof();
}

bool Serializer::save_themes(const semantic::ThemeList& themes) {
    std::ofstream out(with_extension(path_, ".themes"));
    if (!out) return false;
    for (const auto& theme : themes) {
        if (theme->name().empty() || !valid_field(theme->name())) return false;
        const uint32_t parent = theme->parent() ? theme->parent()->id() : 0;
        out << theme->id() << '|' << theme->name() << '|' << static_cast<int>(theme->type()) << '|'
            << parent << '|' << theme->stats().text_count << '|' << theme->stats().word_count << '|'
            << theme->stats().phrase_count << '|' << theme->stats().tracked_documents;
        if (theme->parents().size() > 1) {
            out << '|';
            bool first = true;
            for (const auto* linked : theme->parents()) {
                if (!first) out << ',';
                out << linked->id();
                first = false;
            }
        }
        out << '\n';
    }
    out.close();
    return static_cast<bool>(out);
}

bool Serializer::load_themes(semantic::ThemeList& themes) {
    std::ifstream in(with_extension(path_, ".themes"));
    if (!in) return false;
    semantic::ThemeList loaded;
    std::unordered_map<uint32_t, std::vector<uint32_t>> parents;
    std::string line;
    while (read_line(in, line)) {
        if (line.empty()) continue;
        const auto fields = split(line, '|');
        if ((fields.size() != 4 && fields.size() != 6 && fields.size() != 8 && fields.size() != 9) || fields[1].empty()) return false;
        const auto id = number<uint32_t>(fields[0]);
        const auto type = number<uint8_t>(fields[2]);
        if (type > static_cast<uint8_t>(semantic::ThemeType::Base)) return false;
        auto& theme = loaded.restore(id, std::string(fields[1]), static_cast<semantic::ThemeType>(type));
        auto& linked = parents[id];
        const auto primary = number<uint32_t>(fields[3]);
        if (fields.size() == 9) {
            for (const auto entry : split(fields[8], ',')) linked.push_back(number<uint32_t>(entry));
            if (linked.size() < 2 || linked.front() != primary) return false;
        } else if (primary != 0) {
            linked.push_back(primary);
        }
        if (fields.size() >= 6) {
            const auto texts = number<uint32_t>(fields[4]);
            const auto words = number<uint32_t>(fields[5]);
            const auto phrases = fields.size() >= 8 ? number<uint32_t>(fields[6]) : 0;
            const auto tracked = fields.size() >= 8 ? number<uint32_t>(fields[7]) : 0;
            if (tracked > texts) return false;
            theme.update_stats(texts, words, phrases, tracked);
        }
    }
    if (!in.eof()) return false;
    for (const auto& theme : loaded) {
        std::vector<semantic::Theme*> linked;
        for (const auto id : parents.at(theme->id())) {
            auto* parent = loaded.find_by_id(id);
            if (!parent) return false;
            linked.push_back(parent);
        }
        try {
            theme->set_parents(linked);
        } catch (const std::invalid_argument&) {
            return false;
        }
    }
    themes = std::move(loaded);
    return true;
}

bool Serializer::save_synonymy(const semantic::SynRelation& relation) {
    std::ofstream out(with_extension(path_, ".syn"));
    if (!out) return false;
    for (const auto& synset : relation.all_synsets()) {
        if (synset->descriptor().empty() || !valid_field(synset->descriptor())) return false;
        out << synset->descriptor() << '|';
        const auto members = synset->members();
        for (size_t i = 0; i < members.size(); ++i) {
            if (members[i].empty() || !valid_field(members[i], true)) return false;
            if (i != 0) out << ',';
            out << members[i];
        }
        const auto& condition = synset->condition();
        if (!condition.get_default() || !condition.included().empty() || !condition.excluded().empty()) {
            out << '|' << condition.get_default() << '|';
            write_ids(out, condition.included());
            out << '|';
            write_ids(out, condition.excluded());
        }
        out << '\n';
    }
    out.close();
    return static_cast<bool>(out);
}

bool Serializer::load_synonymy(semantic::SynRelation& relation, const semantic::ThemeList* themes) {
    std::ifstream in(with_extension(path_, ".syn"));
    if (!in) return false;
    semantic::SynRelation loaded;
    std::string line;
    while (read_line(in, line)) {
        if (line.empty()) continue;
        const auto fields = split(line, '|');
        if ((fields.size() != 2 && fields.size() != 5) || fields[0].empty()) return false;
        auto& synset = loaded.create_synset(std::string(fields[0]));
        if (!fields[1].empty()) {
            for (const auto member : split(fields[1], ',')) {
                if (member.empty()) return false;
                synset.add_member(std::string(member));
            }
        }
        if (fields.size() == 2) continue;
        if (fields[2] != "0" && fields[2] != "1") return false;
        auto& condition = synset.condition();
        condition.set_default(fields[2] == "1");
        const auto restore_marks = [&](std::string_view ids, bool included) {
            if (ids.empty()) return true;
            if (!themes) return false;
            for (const auto id : split(ids, ',')) {
                auto* theme = themes->find_by_id(number<uint32_t>(id));
                if (!theme) return false;
                if (included) condition.include(theme);
                else condition.exclude(theme);
            }
            return true;
        };
        if (!restore_marks(fields[3], true) || !restore_marks(fields[4], false)) return false;
    }
    if (!in.eof()) return false;
    relation = std::move(loaded);
    return true;
}

const std::filesystem::path& Serializer::path() const noexcept { return path_; }

} // namespace klan::persist
