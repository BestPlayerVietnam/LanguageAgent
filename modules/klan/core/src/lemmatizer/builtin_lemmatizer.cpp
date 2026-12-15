#include "klan/lemmatizer/builtin_lemmatizer.hpp"
#include <sstream>

namespace klan::lemmatizer {

bool BuiltinLemmatizer::initialize(const std::filesystem::path&) {
    initialized_ = true;
    return true;
}

AnalysisResult BuiltinLemmatizer::analyze(std::string_view text) {
    AnalysisResult res;
    std::string text_str{text};
    std::istringstream iss(text_str);
    std::string token;
    while (iss >> token) {
        MorphParadigmResult mpr;
        mpr.form = token;
        mpr.norm = token;
        mpr.morph_type = 0;
        res.paradigms.push_back(std::move(mpr));
    }
    return res;
}

std::string BuiltinLemmatizer::lemmatize(std::string_view word) {
    return std::string{word};
}

bool BuiltinLemmatizer::is_initialized() const noexcept {
    return initialized_;
}

std::string_view BuiltinLemmatizer::name() const noexcept {
    return "builtin";
}

}
