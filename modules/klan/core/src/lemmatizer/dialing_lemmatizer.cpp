#include <klan/lemmatizer/dialing_lemmatizer.hpp>

// Dialing headers
#include <dialing/io/MrdFile.hpp>
#include <dialing/io/TabFile.hpp>
#include <SimpleAnalyzer.hpp>
#include <WordForm.hpp>

// ICU
#include <unicode/unistr.h>
#include <unicode/locid.h>

#include <filesystem>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <mutex>
#include <algorithm>

namespace klan::lemmatizer {

// ── UTF-8 ↔ ICU UnicodeString helpers ────────

static icu::UnicodeString to_ustr(std::string_view utf8) {
    return icu::UnicodeString::fromUTF8(icu::StringPiece(utf8.data(), static_cast<int32_t>(utf8.size())));
}

static std::string from_ustr(const icu::UnicodeString& us) {
    std::string result;
    us.toUTF8String(result);
    return result;
}

// ── Impl ─────────────────────────────────────

struct DialingLemmatizer::Impl {
    // Note: MorphDict owns and deletes Grammar in its destructor,
    // so we must NOT wrap grammar in unique_ptr (would cause double-delete)
    std::unique_ptr<dialing::MorphDict> dict;
    std::unique_ptr<morph::SimpleAnalyzer> analyzer;
    bool initialized = false;
    std::mutex analyzer_mutex;

    bool init(const std::filesystem::path& dict_dir) {
        try {
            auto dir = dict_dir;
            if (dir.empty()) {
#ifdef _WIN32
                const auto* configured_dir = _wgetenv(L"KLAN_DIALING_DATA");
#else
                const auto* configured_dir = std::getenv("KLAN_DIALING_DATA");
#endif
                if (!configured_dir || !*configured_dir) return false;
                dir = std::filesystem::path(configured_dir);
            }

            auto tab_path = dir / "rgramtab.tab";
            auto mrd_path = dir / "rmorphs.mrd";

            if (!std::filesystem::exists(tab_path) || !std::filesystem::exists(mrd_path)) {
                std::cerr << "[DialingLemmatizer] Dictionary files not found in: " << dir << "\n";
                return false;
            }

            // The legacy reader writes progress to stdout. Keep command output machine-readable.
            std::ostringstream ignored;
            struct RestoreOutput {
                std::streambuf* previous;
                ~RestoreOutput() { std::cout.rdbuf(previous); }
            } restore{std::cout.rdbuf(ignored.rdbuf())};
            // Load grammar table (raw ptr — MorphDict takes ownership)
            auto* grammar = dialing::io::readTabFile(
                tab_path.string().c_str(), "cp1251");

            // Load morphological dictionary (takes ownership of grammar)
            dict.reset(dialing::io::readMrdFile(
                grammar,
                mrd_path.string().c_str(), "cp1251"));

            // Create analyzer
            analyzer = std::make_unique<morph::SimpleAnalyzer>(dict.get());

            initialized = true;
            return true;
        } catch (const std::exception& e) {
            std::cerr << "[DialingLemmatizer] Init failed: " << e.what() << "\n";
            return false;
        }
    }
};

// ── Public API ───────────────────────────────

DialingLemmatizer::DialingLemmatizer() : impl_(std::make_unique<Impl>()) {}
DialingLemmatizer::~DialingLemmatizer() = default;
DialingLemmatizer::DialingLemmatizer(DialingLemmatizer&&) noexcept = default;
DialingLemmatizer& DialingLemmatizer::operator=(DialingLemmatizer&&) noexcept = default;

bool DialingLemmatizer::initialize(const std::filesystem::path& dict_path) {
    return impl_->init(dict_path);
}

std::string DialingLemmatizer::lemmatize(std::string_view word) {
    if (!impl_->initialized || !impl_->analyzer) return std::string(word);

    auto uword = to_ustr(word);
    uword.toUpper(icu::Locale::getRoot());

    const std::lock_guard lock(impl_->analyzer_mutex);
    auto results = impl_->analyzer->process(uword);
    if (results.empty()) {
        return std::string(word);  // Unknown word — return as-is
    }

    // Return the normal form of the first hypothesis
    return from_ustr(results[0].lemma->normalForm());
}

AnalysisResult DialingLemmatizer::analyze(std::string_view text) {
    AnalysisResult result;
    if (!impl_->initialized || !impl_->analyzer) return result;

    // Tokenize by whitespace and analyze each word
    std::istringstream iss{std::string(text)};
    std::string token;

    while (iss >> token) {
        auto uword = to_ustr(token);
        uword.toUpper(icu::Locale::getRoot());

        const std::lock_guard lock(impl_->analyzer_mutex);
        auto forms = impl_->analyzer->process(uword);
        for (const auto& wf : forms) {
            MorphParadigmResult pr;
            pr.norm = from_ustr(wf.lemma->normalForm());
            pr.form = token;
            pr.lexeme_id = static_cast<size_t>(wf.lemma - impl_->dict->lemmas().data());

            // Extract gram tags from the MorphForm
            if (wf.form) {
                const auto& tag = wf.form->tag();
                pr.gram_tags.push_back(from_ustr(tag.partOfSpeech()));
                for (auto it = tag.begin(); it != tag.end(); ++it) {
                    pr.gram_tags.push_back(from_ustr(*it));
                }
            }

            result.paradigms.push_back(std::move(pr));
        }
    }

    return result;
}

std::string DialingLemmatizer::inflect(const MorphParadigmResult& variant,
                                       std::span<const std::string_view> features) const {
    if (!impl_->initialized || !variant.lexeme_id || variant.gram_tags.empty() ||
        *variant.lexeme_id >= impl_->dict->lemmas().size()) return {};
    const auto& lemma = impl_->dict->lemmas()[*variant.lexeme_id];
    const auto pos = to_ustr(variant.gram_tags.front());
    std::vector<icu::UnicodeString> required;
    for (const auto feature : features) {
        if (!feature.empty()) required.push_back(to_ustr(feature));
    }
    for (const auto& form : lemma.paradigm()) {
        const auto& tag = form.tag();
        if (tag.partOfSpeech() != pos) continue;
        if (std::ranges::all_of(required, [&](const auto& feature) { return tag.contains(feature); }))
            return from_ustr(form.apply(lemma.stem()));
    }
    return {};
}

bool DialingLemmatizer::is_initialized() const noexcept {
    return impl_->initialized;
}

std::string_view DialingLemmatizer::name() const noexcept {
    return "dialing";
}

} // namespace klan::lemmatizer
