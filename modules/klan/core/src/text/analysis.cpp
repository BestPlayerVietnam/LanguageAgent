#include <klan/text/analysis.hpp>

#include <algorithm>
#include <utility>
#include <stdexcept>

#ifdef KLAN_HAS_DIALING
#include <unicode/uchar.h>
#include <unicode/uscript.h>
#endif

namespace klan::text {
namespace {

struct Character {
    char32_t code{};
    size_t length{1};
};

Character decode(std::string_view text, size_t offset) {
    if (offset == text.size()) return {};
    const auto lead = static_cast<unsigned char>(text[offset]);
    if (lead < 0x80) return {lead, 1};
    if (lead < 0xc2 || lead > 0xf4) return {0xfffd, 1};
    const size_t length = lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    if (length > text.size() - offset) return {0xfffd, 1};
    char32_t code = lead & (0x7fu >> length);
    for (size_t i = 1; i < length; ++i) {
        const auto byte = static_cast<unsigned char>(text[offset + i]);
        if ((byte & 0xc0) != 0x80) return {0xfffd, 1};
        code = (code << 6) | (byte & 0x3f);
    }
    constexpr std::array<char32_t, 5> minimum{0, 0, 0x80, 0x800, 0x10000};
    if (code < minimum[length] || code > 0x10ffff || (code >= 0xd800 && code <= 0xdfff))
        return {0xfffd, 1};
    return {code, length};
}

bool word_base(char32_t code) {
#ifdef KLAN_HAS_DIALING
    return u_isalnum(static_cast<UChar32>(code));
#else
    return (code >= U'A' && code <= U'Z') || (code >= U'a' && code <= U'z') ||
           (code >= U'0' && code <= U'9') || (code >= U'А' && code <= U'я') ||
           code == U'Ё' || code == U'ё' ||
           (code >= 0xc0 && code <= 0xff && code != 0xd7 && code != 0xf7);
#endif
}

bool combining_mark(char32_t code) {
#ifdef KLAN_HAS_DIALING
    const auto type = u_charType(static_cast<UChar32>(code));
    return type == U_NON_SPACING_MARK || type == U_COMBINING_SPACING_MARK ||
           type == U_ENCLOSING_MARK;
#else
    return code >= 0x300 && code <= 0x36f;
#endif
}

bool connector(char32_t code) {
    return code == U'-' || code == 0x2010 || code == 0x2011 || code == 0xad ||
           code == U'\'' || code == 0x2019 || code == U'_';
}

bool horizontal_space(char32_t code) {
    return code == U' ' || code == U'\t' || code == 0xa0 || code == 0x1680 ||
           (code >= 0x2000 && code <= 0x200a) || code == 0x202f ||
           code == 0x205f || code == 0x3000;
}

char32_t lowercase(char32_t code) {
#ifdef KLAN_HAS_DIALING
    return static_cast<char32_t>(u_tolower(static_cast<UChar32>(code)));
#else
    if ((code >= U'A' && code <= U'Z') || (code >= U'А' && code <= U'Я') ||
        (code >= 0xc0 && code <= 0xde && code != 0xd7))
        return code + 32;
    return code == U'Ё' ? U'ё' : code;
#endif
}

void append_utf8(std::string& result, char32_t value) {
    if (value <= 0x7f) {
        result.push_back(static_cast<char>(value));
        return;
    }
    if (value <= 0x7ff) {
        result.push_back(static_cast<char>(0xc0 | (value >> 6)));
    } else {
        if (value <= 0xffff) {
            result.push_back(static_cast<char>(0xe0 | (value >> 12)));
        } else {
            result.push_back(static_cast<char>(0xf0 | (value >> 18)));
            result.push_back(static_cast<char>(0x80 | ((value >> 12) & 0x3f)));
        }
        result.push_back(static_cast<char>(0x80 | ((value >> 6) & 0x3f)));
    }
    result.push_back(static_cast<char>(0x80 | (value & 0x3f)));
}

int score(const lemmatizer::MorphParadigmResult& variant) {
    const auto pos = part_of_speech(variant);
    if (pos == "СУЩ") return 4;
    if (pos == "ГЛ" || pos == "ПРИЛ" || pos == "ПРИЧАСТ") return 3;
    if (pos == "НАР" || pos == "ДЕЕПР") return 2;
    return !pos.empty() ? 1 : 0;
}

enum class Pos { None, Noun, Adjective, Verb, Infinitive, Preposition, And };
enum class Case { Any, Nom, Gen, Dat, Acc, Ins, Prep };

struct PatternWord {
    Pos pos{Pos::None};
    Case gram_case{Case::Any};
    int agree_with{-1};
    bool plural{};
    std::string_view norm{};
};

struct Pattern {
    size_t length;
    unsigned id;
    std::string_view name;
    std::array<PatternWord, 4> words;
};

using enum Pos;
using enum Case;
constexpr PatternWord noun{Noun};
constexpr PatternWord preposition{Preposition};
constexpr PatternWord and_word{And, Any, -1, false, "и"};
constexpr PatternWord with_word{Preposition, Any, -1, false, "с"};

constexpr Pattern patterns[] = {
    {2, 2, "П+С", {{{Adjective, Any, 1}, noun}}},
    {2, 3, "С+Срд", {{noun, {Noun, Gen}}}},
    {2, 5, "С+Сдт", {{noun, {Noun, Dat}}}},
    {2, 4, "С+П", {{noun, {Adjective, Any, 0}}}},
    {2, 1, "С+Сим", {{{Noun, Nom}, {Noun, Nom}}}},
    {2, 6, "Г+Свн", {{{Verb}, {Noun, Acc}}}},
    {3, 20, "П+П+С", {{{Adjective, Any, 2}, {Adjective, Any, 2}, noun}}},
    {3, 21, "С+Прд+Срд", {{noun, {Adjective, Gen, 2}, {Noun, Gen}}}},
    {3, 22, "П+С+Срд", {{{Adjective, Any, 1}, noun, {Noun, Gen}}}},
    {3, 23, "С+Срд+Срд", {{noun, {Noun, Gen}, {Noun, Gen}}}},
    {3, 24, "С+С+П", {{noun, {Noun, Gen}, {Adjective, Gen, 1}}}},
    {3, 25, "Г+Пвн+Свн", {{{Verb}, {Adjective, Acc, 2}, {Noun, Acc}}}},
    {3, 26, "С+Гинф+Свн", {{noun, {Infinitive}, {Noun, Acc}}}},
    {3, 27, "С+Предл+С", {{noun, preposition, noun}}},
    {4, 30, "С+Срд+Срд+Срд", {{noun, {Noun, Gen}, {Noun, Gen}, {Noun, Gen}}}},
    {4, 31, "С+Предл+П+С", {{noun, preposition, {Adjective, Any, 3}, noun}}},
    {4, 32, "С+Предл+С+С", {{noun, preposition, noun, {Noun, Gen}}}},
    {4, 33, "Пмн+С+ПредлС+Ств", {{{Adjective, Any, 1, true}, noun, with_word, {Noun, Ins}}}},
    {4, 34, "Пмн+С+СоюзИ+С", {{{Adjective, Any, -1, true}, noun, and_word, {Noun, Any, 1}}}},
    {4, 35, "С+Срд+СоюзИ+Срд", {{noun, {Noun, Gen}, and_word, {Noun, Gen}}}},
    {4, 36, "С+Срд+ПредлС+Ств", {{noun, {Noun, Gen}, with_word, {Noun, Ins}}}},
    // Productive scientific noun groups beyond the old four-token forms.
    {4, 101, "П+П+С+Срд", {{{Adjective, Any, 2}, {Adjective, Any, 2}, noun, {Noun, Gen}}}},
    {4, 102, "П+С+Прд+Срд", {{{Adjective, Any, 1}, noun, {Adjective, Gen, 3}, {Noun, Gen}}}},
    {4, 103, "П+П+П+С", {{{Adjective, Any, 3}, {Adjective, Any, 3}, {Adjective, Any, 3}, noun}}}
};

const std::array<std::string_view, 7> cases{"", "им", "рд", "дт", "вн", "тв", "пр"};
const std::array<std::string_view, 2> numbers{"ед", "мн"};
const std::array<std::string_view, 4> genders{"мр", "жр", "ср", "мр-жр"};

bool has(const lemmatizer::MorphParadigmResult& variant, std::string_view tag) {
    return std::ranges::find(variant.gram_tags, tag) != variant.gram_tags.end();
}

bool matches_position(const lemmatizer::MorphParadigmResult& variant, const PatternWord& pattern) {
    const auto pos = part_of_speech(variant);
    const bool pos_matches =
        (pattern.pos == Noun && pos == "СУЩ") ||
        (pattern.pos == Adjective && (pos == "ПРИЛ" || pos == "ПРИЧАСТ")) ||
        (pattern.pos == Verb && pos == "ГЛ") ||
        (pattern.pos == Infinitive && has(variant, "ИНФИНИТИВ")) ||
        (pattern.pos == Preposition && pos == "ПРЕДЛ") ||
        (pattern.pos == And && pos == "СОЮЗ");
    if (!pos_matches) return false;
    if (pattern.gram_case != Any && !has(variant, cases[static_cast<size_t>(pattern.gram_case)]))
        return false;
    if (pattern.plural && !has(variant, "мн")) return false;
    return pattern.norm.empty() || fold(variant.norm) == pattern.norm;
}

template<size_t N>
unsigned feature_mask(const lemmatizer::MorphParadigmResult& variant,
                      const std::array<std::string_view, N>& tags) {
    unsigned mask = 0;
    for (size_t i = 0; i < tags.size(); ++i) {
        if (!tags[i].empty() && has(variant, tags[i])) mask |= 1u << i;
    }
    return mask;
}

bool agree(const lemmatizer::MorphParadigmResult& first, const lemmatizer::MorphParadigmResult& second) {
    const auto common_numbers = feature_mask(first, numbers) & feature_mask(second, numbers);
    if (common_numbers == 0 || (feature_mask(first, cases) & feature_mask(second, cases)) == 0)
        return false;
    if ((common_numbers & 2u) != 0) return true;
    auto first_gender = feature_mask(first, genders);
    auto second_gender = feature_mask(second, genders);
    if ((first_gender & 8u) != 0) first_gender |= 3u;
    if ((second_gender & 8u) != 0) second_gender |= 3u;
    return (first_gender & second_gender) != 0;
}

using Choices = std::array<const lemmatizer::MorphParadigmResult*, 4>;

bool choose(std::span<const Token> tokens, const Pattern& pattern, size_t index, Choices& choices) {
    if (index == tokens.size()) return true;
    for (const auto& variant : tokens[index].variants) {
        if (!matches_position(variant, pattern.words[index])) continue;
        const auto agreement = pattern.words[index].agree_with;
        if (agreement >= 0 && static_cast<size_t>(agreement) < index &&
            !agree(variant, *choices[static_cast<size_t>(agreement)]))
            continue;
        bool compatible = true;
        for (size_t i = 0; i < index; ++i) {
            if (pattern.words[i].agree_with == static_cast<int>(index) && !agree(variant, *choices[i])) {
                compatible = false;
                break;
            }
        }
        if (!compatible) continue;
        choices[index] = &variant;
        if (choose(tokens, pattern, index + 1, choices)) return true;
    }
    return false;
}

template<size_t N>
std::string_view first_tag(const lemmatizer::MorphParadigmResult& variant,
                           const std::array<std::string_view, N>& tags) {
    for (const auto tag : tags) {
        if (!tag.empty() && has(variant, tag)) return tag;
    }
    return {};
}

std::string canonical_phrase(const Pattern& pattern, const Choices& choices,
                             const lemmatizer::ILemmatizer& lemmatizer) {
    struct Features {
        std::string_view gram_case;
        std::string_view number;
        std::string_view gender;
        std::string_view animacy;
    };
    std::array<Features, 4> target{};
    std::array<std::string, 4> forms{};
    bool nominal_head_seen = false;
    bool preposition_seen = false;
    constexpr std::array<std::string_view, 2> animacies{"од", "но"};

    for (size_t i = 0; i < pattern.length; ++i) {
        const auto& word = pattern.words[i];
        const auto& variant = *choices[i];
        if (word.pos == Preposition) preposition_seen = true;
        if (word.pos != Noun) continue;
        auto gram_case = cases[static_cast<size_t>(word.gram_case)];
        if (gram_case.empty()) gram_case = preposition_seen ? first_tag(variant, cases) : "им";
        const auto source_number = first_tag(variant, numbers);
        const auto number = !nominal_head_seen && pattern.id != 34 ? std::string_view("ед") : source_number;
        nominal_head_seen = true;
        auto& data = target[i];
        data = {gram_case, number, first_tag(variant, genders), first_tag(variant, animacies)};
        if (word.agree_with >= 0) {
            const auto& head = target[static_cast<size_t>(word.agree_with)];
            data.gram_case = head.gram_case;
            data.number = head.number;
        }
        forms[i] = lemmatizer.inflect(variant, std::array{data.gram_case, data.number});
        if (forms[i].empty() && data.number != source_number && word.agree_with < 0) {
            data.number = source_number;
            forms[i] = lemmatizer.inflect(variant, std::array{data.gram_case, data.number});
        }
        if (forms[i].empty() && has(variant, "0")) forms[i] = variant.norm;
        if (forms[i].empty()) return {};
    }

    for (size_t i = 0; i < pattern.length; ++i) {
        const auto& word = pattern.words[i];
        const auto& variant = *choices[i];
        if (word.pos != Adjective) {
            if (forms[i].empty()) forms[i] = variant.norm;
            continue;
        }
        Features features{};
        if (word.agree_with >= 0) {
            features = target[static_cast<size_t>(word.agree_with)];
        } else {
            features = {"им", word.plural ? "мн" : first_tag(variant, numbers),
                        first_tag(variant, genders), {}};
        }
        if (features.number == "мн") features.gender = {};
        if (features.gender == "мр-жр" || (features.gender.empty() && features.number != "мн"))
            features.gender = first_tag(variant, genders);
        if (features.gram_case != "вн") features.animacy = {};
        forms[i] = lemmatizer.inflect(
            variant, std::array{features.gram_case, features.number, features.gender, features.animacy});
        if (forms[i].empty()) return {};
    }
    std::string result;
    for (size_t i = 0; i < pattern.length; ++i) {
        if (i != 0) result += ' ';
        result += fold(forms[i]);
    }
    return result;
}

bool adjacent(std::span<const Token> words) {
    return std::ranges::none_of(words.subspan(1), &Token::separated);
}

} // namespace

std::vector<Token> tokenize(std::string_view input, std::stop_token stop) {
    std::vector<Token> result;
    bool separated = false;
    size_t offset = 0;
    while (offset < input.size() && !stop.stop_requested()) {
        auto current = decode(input, offset);
        if (!word_base(current.code)) {
            if (!horizontal_space(current.code)) separated = true;
            offset += current.length;
            continue;
        }
        const size_t start = offset;
        size_t characters = 0;
        const bool latin_c = current.code == U'C' || current.code == U'c';
        const auto digit = [](char32_t code) { return code >= U'0' && code <= U'9'; };
        char32_t previous = 0;
        for (;;) {
            if (word_base(current.code)) {
                ++characters;
            } else if (!(current.code == U'.' && digit(previous) &&
                         digit(decode(input, offset + current.length).code)) &&
                       !combining_mark(current.code) &&
                       !(connector(current.code) && word_base(decode(input, offset + current.length).code))) {
                break;
            }
            previous = current.code;
            offset += current.length;
            current = decode(input, offset);
        }
        if (latin_c && offset - start == 1) {
            const auto tail = input.substr(offset);
            if (tail.starts_with("++")) offset += 2;
            else if (tail.starts_with("#")) ++offset;
            if (offset - start > 1) ++characters;
        }
        result.push_back({start, offset, characters, separated, {}});
        separated = false;
    }
    return result;
}

std::string fold(std::string_view input) {
    std::string result;
    result.reserve(input.size());
    for (size_t offset = 0; offset < input.size();) {
        auto current = decode(input, offset);
        if (current.code != 0xad) {
            if (current.code == 0x2010 || current.code == 0x2011) current.code = U'-';
            append_utf8(result, lowercase(current.code));
        }
        offset += current.length;
    }
    return result;
}

std::string_view part_of_speech(const lemmatizer::MorphParadigmResult& variant) {
    if (variant.gram_tags.empty()) return {};
    const auto& tag = variant.gram_tags.front();
    if (tag == "С" || tag == "СУЩ") return "СУЩ";
    if (tag == "Г" || tag == "ГЛ" || tag == "ИНФИНИТИВ") return "ГЛ";
    if (tag == "П" || tag == "ПРИЛ" || tag == "КР_ПРИЛ") return "ПРИЛ";
    if (tag == "Н" || tag == "НАР") return "НАР";
    if (tag == "ПРЕДЛ" || tag == "ПОСЛ") return "ПРЕДЛ";
    if (tag == "СОЮЗ" || tag == "ЧАСТ") return tag;
    if (tag == "МС" || tag == "МС-П" || tag == "МС-ПРЕДК") return "МС";
    if (tag == "ЧИСЛ" || tag == "ЧИСЛ-П") return "ЧИСЛ";
    if (tag == "ПРИЧАСТ" || tag == "ПРИЧАСТИЕ" || tag == "КР_ПРИЧАСТИЕ") return "ПРИЧАСТ";
    if (tag == "ДЕЕПР" || tag == "ДЕЕПРИЧАСТИЕ") return "ДЕЕПР";
    return {};
}

void analyze_token(Token& token, std::string_view input, lemmatizer::ILemmatizer* lemmatizer) {
    const auto surface = input.substr(token.start, token.end - token.start);
    const auto normalized = fold(surface);
    if (lemmatizer && lemmatizer->is_initialized()) {
        token.variants = lemmatizer->analyze(normalized).paradigms;
    }
    for (auto& variant : token.variants) variant.form = surface;
    if (token.variants.empty()) {
        auto norm = lemmatizer && lemmatizer->is_initialized() ? lemmatizer->lemmatize(normalized) : normalized;
        if (norm.empty()) norm = normalized;
        token.variants.push_back({std::move(norm), std::string(surface), 0, {}});
    }

}

const lemmatizer::MorphParadigmResult& primary(const Token& token) {
    return *std::ranges::max_element(token.variants, {}, score);
}

Term match_rule(std::span<const Token> words, const lemmatizer::ILemmatizer* lemmatizer) {
    if (words.size() < 2 || words.size() > 4 || !adjacent(words)) return {};
    Choices choices{};
    for (const auto& pattern : patterns) {
        if (words.size() != pattern.length || !choose(words, pattern, 0, choices)) continue;
        Term term{words.size(), {}, std::string(pattern.name), pattern.id, {}};
        for (size_t i = 0; i < words.size(); ++i) {
            if (i != 0) term.norm += ' ';
            term.norm += choices[i]->norm;
            term.components.push_back(choices[i]->norm);
        }
        if (lemmatizer) term.normalized = canonical_phrase(pattern, choices, *lemmatizer);
        return term;
    }
    return {};
}

namespace {

struct TechnicalShape {
    bool latin{};
    bool cyrillic{};
    bool cyr_identifier{};
    bool alien_script{};
    bool numeric{};
    bool initialism{};
    bool case_transition{};
    bool programming{};
    bool joined{};


    bool identifier() const {
        return (latin || cyr_identifier) && !alien_script &&
               (cyrillic || numeric || initialism || case_transition || programming || joined);
    }
};

TechnicalShape technical_shape(std::string_view word) {
    TechnicalShape shape;
    size_t latin_letters = 0;
    size_t cyrillic_letters = 0;
    size_t upper_cyrillic_prefix = 0;
    bool upper_only = true;
    bool lower_seen = false;
    for (size_t offset = 0; offset < word.size();) {
        const auto symbol = decode(word, offset);
        const auto code = symbol.code;
        offset += symbol.length;
#ifdef KLAN_HAS_DIALING
        const auto character = static_cast<UChar32>(code);
        const auto script = u_getIntPropertyValue(character, UCHAR_SCRIPT);
        const bool base = u_hasBinaryProperty(character, UCHAR_XID_START);
        const bool cyrillic = base && script == USCRIPT_CYRILLIC;
        const bool latin = base && script == USCRIPT_LATIN;
#else
        const bool cyrillic = code >= 0x0400 && code <= 0x052f && word_base(code);
        const bool latin = code <= 0xff && word_base(code) && !(code >= U'0' && code <= U'9');
#endif
        if (latin) {
            ++latin_letters;
            const bool upper = lowercase(code) != code;
            shape.case_transition = shape.case_transition || (lower_seen && upper);
            lower_seen = lower_seen || !upper;
            upper_only = upper_only && upper;
        }
        if (cyrillic) {
            ++cyrillic_letters;
            if (upper_cyrillic_prefix + 1 == cyrillic_letters && lowercase(code) != code)
                ++upper_cyrillic_prefix;
        }
        shape.latin = shape.latin || latin;
        shape.cyrillic = shape.cyrillic || cyrillic;
        const bool digit = code >= U'0' && code <= U'9';
        shape.numeric = shape.numeric || digit;
        shape.alien_script = shape.alien_script || (word_base(code) && !latin && !cyrillic && !digit);
        shape.programming = shape.programming || code == U'+' || code == U'#' ||
                            code == U'.' || code == U':' || code == U'/';
        shape.joined = shape.joined || code == U'-' || code == U'_' || code == 0x2010 || code == 0x2011;
    }
    shape.cyr_identifier = cyrillic_letters >= 2 && upper_cyrillic_prefix >= 2 &&
        (upper_cyrillic_prefix == cyrillic_letters || shape.joined);
    shape.initialism = latin_letters >= 2 && upper_only && !shape.cyrillic;
    return shape;
}

bool only_digits(std::string_view token) {
    return !token.empty() && std::ranges::all_of(token, [](char code) { return code >= '0' && code <= '9'; });
}

struct TechnicalToken {
    Token span;
    TechnicalShape shape;
    bool rus_modifier{};
    bool rus_noun{};
    bool version{};
};

} // namespace

std::vector<TechnicalCandidate> technical_terms(std::string_view input,
                                               lemmatizer::ILemmatizer* lemmatizer,
                                               size_t max_words) {
    if (max_words == 0 || max_words > 8) throw std::invalid_argument("max_words must be between 1 and 8");
    auto tokens = tokenize(input);
    std::vector<TechnicalToken> units;
    for (size_t i = 0; i < tokens.size(); ++i) {
        auto token = std::move(tokens[i]);
        auto surface = input.substr(token.start, token.end - token.start);
        auto shape = technical_shape(surface);
        if (shape.initialism && token.start > 0 && input[token.start - 1] == '.' &&
            (token.start == 1 || horizontal_space(static_cast<unsigned char>(input[token.start - 2])))) {
            --token.start;
            shape.programming = true;
        }
        while (shape.latin && i + 1 < tokens.size()) {
            const auto& next = tokens[i + 1];
            const auto between = input.substr(token.end, next.start - token.end);
            if (between != "." && between != "::" && between != "/" &&
                !(between.empty() && shape.programming)) break;
            const auto following = input.substr(next.start, next.end - next.start);
            const auto following_shape = technical_shape(following);
            if (!following_shape.latin &&
                !((between == "/" || between.empty()) && only_digits(following))) break;
            token.end = next.end;
            surface = input.substr(token.start, token.end - token.start);
            shape = technical_shape(surface);
            ++i;
        }
        bool noun = false;
        bool modifier = false;
        if (shape.cyrillic && !shape.latin && !shape.cyr_identifier) {
            analyze_token(token, input, lemmatizer);
            for (const auto& variant : token.variants) {
                const auto pos = part_of_speech(variant);
                noun = noun || pos == "СУЩ";
                modifier = modifier || pos == "ПРИЛ" || pos == "ПРИЧАСТ";
            }
        }
        units.push_back({std::move(token), shape, modifier, noun, only_digits(surface)});
    }

    std::vector<TechnicalCandidate> result;
    for (size_t start = 0; start < units.size(); ++start) {
        size_t latin = 0;
        size_t russian = 0;
        bool has_noun = false;
        bool identifier = false;
        for (size_t count = 1; count <= max_words && count <= units.size() - start; ++count) {
            const auto& unit = units[start + count - 1];
            const auto& shape = unit.shape;
            if (count > 1 && unit.span.separated) break;
            if (shape.alien_script) break;
            if (unit.version) {
                if (latin == 0 || count == 1) break;
            } else if (shape.latin || shape.cyr_identifier) {
                ++latin;
            } else if (unit.rus_noun || unit.rus_modifier) {
                ++russian;
            } else {
                break;
            }
            has_noun = has_noun || unit.rus_noun;
            identifier = identifier || shape.identifier();
            if (latin == 0 || (russian > 0 && !has_noun)) continue;
            unsigned rule_id = 0;
            std::string rule;
            if (count == 1 && identifier) { rule_id = 201; rule = "technical_identifier"; }
            else if (russian > 0) { rule_id = 203; rule = "mixed_noun_group"; }
            else if (count > 1) { rule_id = 202; rule = "latin_name"; }
            else if (shape.latin) { rule_id = 204; rule = "latin_token"; }
            if (rule_id == 0) continue;
            TechnicalCandidate candidate;
            candidate.start = units[start].span.start;
            candidate.end = unit.span.end;
            candidate.surface = input.substr(candidate.start, candidate.end - candidate.start);
            candidate.rule_id = rule_id;
            candidate.rule = std::move(rule);
            const auto evidence = [&](std::string_view value) {
                if (std::ranges::find(candidate.evidence, value) == candidate.evidence.end())
                    candidate.evidence.emplace_back(value);
            };
            if (rule_id == 202) evidence("latin_sequence");
            if (rule_id == 204) evidence("latin_script");
            if (rule_id == 203) evidence("russian_noun_context");
            for (size_t i = start; i < start + count; ++i) {
                const auto& component = units[i];
                const auto item = input.substr(component.span.start, component.span.end - component.span.start);
                const auto& properties = component.shape;
                if (properties.latin && properties.cyrillic) evidence("mixed_scripts");
                if (properties.initialism || properties.cyr_identifier) evidence("initialism");
                if (properties.case_transition) evidence("internal_capital");
                if (properties.numeric) evidence("digits");
                if (properties.programming) evidence("technical_punctuation");
                if (properties.joined) evidence("internal_connector");
                if (!candidate.norm.empty()) candidate.norm += ' ';
                auto key = component.rus_noun || component.rus_modifier ?
                    fold(primary(component.span).norm) : fold(item);
                candidate.norm += key;
                candidate.components.push_back(std::move(key));
            }
            result.push_back(std::move(candidate));
        }
    }
    return result;
}

std::vector<ConcordanceHit> concordance(std::string_view input, std::string_view query,
                                      lemmatizer::ILemmatizer* lemmatizer, size_t window,
                                      bool case_sensitive) {
    auto tokens = tokenize(input);
    auto query_tokens = tokenize(query);
    std::vector<ConcordanceHit> hits;
    if (query_tokens.empty() || query_tokens.size() > tokens.size() || !adjacent(query_tokens)) return hits;
    if (!case_sensitive) {
        for (auto& token : tokens) analyze_token(token, input, lemmatizer);
        for (auto& token : query_tokens) analyze_token(token, query, lemmatizer);
    }
    for (size_t i = 0; i <= tokens.size() - query_tokens.size(); ++i) {
        const auto candidate = std::span(tokens).subspan(i, query_tokens.size());
        if (!adjacent(candidate)) continue;
        bool matched = true;
        for (size_t j = 0; j < query_tokens.size(); ++j) {
            const auto& word = candidate[j];
            const auto& target = query_tokens[j];
            const auto surface = input.substr(word.start, word.end - word.start);
            const auto target_surface = query.substr(target.start, target.end - target.start);
            if (case_sensitive) {
                matched = surface == target_surface;
            } else {
                matched = fold(surface) == fold(target_surface) ||
                    std::ranges::any_of(word.variants, [&](const auto& variant) {
                        const auto norm = fold(variant.norm);
                        return std::ranges::any_of(target.variants, [&](const auto& other) {
                            return norm == fold(other.norm);
                        });
                    });
            }
            if (!matched) break;
        }
        if (!matched) continue;
        const size_t start = candidate.front().start;
        const size_t end = candidate.back().end;
        const size_t last = i + query_tokens.size() - 1;
        const size_t context_start = tokens[i - std::min(i, window)].start;
        const size_t context_end = tokens[last + std::min(tokens.size() - 1 - last, window)].end;
        hits.push_back({start, end, context_start, context_end,
                        std::string(input.substr(start, end - start)),
                        std::string(input.substr(context_start, start - context_start)),
                        std::string(input.substr(end, context_end - end))});
    }
    return hits;
}

} // namespace klan::text
