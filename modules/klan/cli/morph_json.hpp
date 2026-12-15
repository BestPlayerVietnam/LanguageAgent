#pragma once

#include <klan/lemmatizer/ilemmatizer.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace klan::frontend {

class JsonLemmatizer final : public lemmatizer::ILemmatizer {
public:
    explicit JsonLemmatizer(const nlohmann::json& document) {
        if (document.at("schema") != "klan-pymorphy2/1")
            throw std::runtime_error("Unsupported --morph-json schema");
        const auto& forms = document.at("lexemes");
        const auto& tokens = document.at("tokens");
        if (!forms.is_array() || !tokens.is_object())
            throw std::runtime_error("Expected morphology lexemes and tokens");
        for (const auto& lexeme : forms) {
            if (!lexeme.is_array()) throw std::runtime_error("Expected an array of lexeme forms");
            auto& target = lexemes_.emplace_back();
            for (const auto& form : lexeme)
                target.push_back({form.at("form").get<std::string>(), form.at("tags").get<std::vector<std::string>>()});
        }
        for (const auto& [token, variants] : tokens.items()) {
            if (!variants.is_array()) throw std::runtime_error("Expected an array of token variants");
            auto& parses = tokens_[token].paradigms;
            for (const auto& variant : variants) {
                const auto& index = variant.at("lexeme");
                if (!index.is_number_unsigned() || index.get<uint64_t>() >= lexemes_.size())
                    throw std::runtime_error("Morphology lexeme index out of range");
                parses.push_back({variant.at("norm").get<std::string>(), token, 0,
                    variant.at("tags").get<std::vector<std::string>>(), index.get<size_t>()});
            }
        }
    }

    [[nodiscard]] bool initialize(const std::filesystem::path&) override { return true; }
    [[nodiscard]] bool is_initialized() const noexcept override { return true; }
    [[nodiscard]] std::string_view name() const noexcept override { return "pymorphy2"; }

    [[nodiscard]] lemmatizer::AnalysisResult analyze(std::string_view word) override {
        return lookup(word);
    }

    [[nodiscard]] std::string lemmatize(std::string_view word) override {
        const auto& match = lookup(word).paradigms;
        return match.empty() ? std::string(word) : match.front().norm;
    }

    [[nodiscard]] std::string inflect(const lemmatizer::MorphParadigmResult& variant,
                                      std::span<const std::string_view> features) const override {
        if (!variant.lexeme_id || variant.gram_tags.empty() || *variant.lexeme_id >= lexemes_.size()) return {};
        const auto& forms = lexemes_[*variant.lexeme_id];
        for (const auto& form : forms) {
            if (form.tags.empty() || form.tags.front() != variant.gram_tags.front()) continue;
            if (std::ranges::all_of(features, [&](std::string_view feature) {
                    return feature.empty() || std::ranges::find(form.tags, feature) != form.tags.end();
                })) return form.word;
        }
        return {};
    }

private:
    struct Form {
        std::string word;
        std::vector<std::string> tags;
    };

    [[nodiscard]] const lemmatizer::AnalysisResult& lookup(std::string_view word) const {
        const auto found = tokens_.find(std::string(word));
        if (found == tokens_.end()) throw std::runtime_error("--morph-json is missing an input token");
        return found->second;
    }

    std::unordered_map<std::string, lemmatizer::AnalysisResult> tokens_;
    std::vector<std::vector<Form>> lexemes_;
};

} // namespace klan::frontend
