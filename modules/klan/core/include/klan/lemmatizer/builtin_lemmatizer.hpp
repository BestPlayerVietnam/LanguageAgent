#pragma once
#include "ilemmatizer.hpp"

namespace klan::lemmatizer {
class BuiltinLemmatizer : public ILemmatizer {
public:
    bool initialize(const std::filesystem::path& dict_path = {}) override;
    AnalysisResult analyze(std::string_view text) override;
    std::string lemmatize(std::string_view word) override;
    bool is_initialized() const noexcept override;
    std::string_view name() const noexcept override;
private:
    bool initialized_ = false;
};
}
