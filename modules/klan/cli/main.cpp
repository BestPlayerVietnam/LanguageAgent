#include <klan/klan.hpp>
#include "../interfaces/result_json.hpp"
#include "morph_json.hpp"
#ifdef KLAN_FRONTEND_WORDFINDER
#include <wordfinder/wordfinder.hpp>
#endif

#include <charconv>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#endif

namespace {

void print_help() {
    std::cout
        << "Usage: klan_cli [analyze|morph-input|wordfinder|concordance|train-theme|synonyms|terms|statistics|classify] [options]\n"
        << "  --file PATH             UTF-8 input file, default is stdin\n"
        << "  --mode MODE             morphological|words|text|phrases|full|learning\n"
        << "  --dictionary PATH       Dialing data directory\n"
        << "  --morph-json PATH       Prepared morphology for analyze\n"
        << "  --vocabulary PATH       Vocabulary file prefix\n"
        << "  --request PATH          UTF-8 JSON for concordance with query and optional window\n"
        << "  --query TEXT            Word or phrase for concordance, synonyms or statistics\n"
        << "  --theme ID              Theme for training, synonyms or statistics scope\n"
        << "  --output-vocabulary P   Destination prefix for trained data\n"
        << "  --method METHOD         tfidf_absolute|tfidf_relative|emi for theme ranking\n"
        << "  --max-words N           Maximum tokens in a technical candidate (1–8)\n"
        << "  --window N              Context tokens on each side, default 5\n"
        << "  --case-sensitive        Exact case and surface for concordance\n";
}

std::string read_file(const std::filesystem::path& path) {
    if (path.empty()) {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
#endif
        return {std::istreambuf_iterator<char>(std::cin), std::istreambuf_iterator<char>()};
    }
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot open input file");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

} // namespace

static int run_cli(int argc, char* argv[]) {
    try {
        std::string_view command = "analyze";
        int first_option = 1;
        if (argc > 1 && !std::string_view(argv[1]).starts_with('-')) {
            command = argv[1];
            ++first_option;
        }
        if (command != "analyze" && command != "morph-input" && command != "wordfinder" && command != "concordance" &&
            command != "train-theme" && command != "synonyms" && command != "terms" && command != "statistics" && command != "classify")
            throw std::runtime_error("Unknown command");

        klan::Config config{};
        auto mode = klan::engine::AnalysisMode::Full;
        std::filesystem::path source;
        std::filesystem::path morphology;
        std::filesystem::path vocabulary;
        std::filesystem::path request;
        std::filesystem::path output_vocabulary;
        std::optional<uint32_t> theme;
        std::string query;
        size_t window = 5;
        size_t max_words = 5;
        auto weight = klan::semantic::ThemeWeightMethod::RelativeTfidf;
        bool case_sensitive = false;
        for (int i = first_option; i < argc; ++i) {
            const std::string_view option(argv[i]);
            if (option == "--help" || option == "-h") {
                print_help();
                return 0;
            }
            if (option == "--case-sensitive") {
                case_sensitive = true;
                continue;
            }
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + std::string(option));
            const std::string_view value(argv[++i]);
            if (option == "--file") source = std::filesystem::u8path(value);
            else if (option == "--dictionary") config.dict_path = std::filesystem::u8path(value);
            else if (option == "--morph-json") morphology = std::filesystem::u8path(value);
            else if (option == "--vocabulary") vocabulary = std::filesystem::u8path(value);
            else if (option == "--request") request = std::filesystem::u8path(value);
            else if (option == "--query") query = value;
            else if (option == "--output-vocabulary") output_vocabulary = std::filesystem::u8path(value);
            else if (option == "--theme") {
                uint32_t id{};
                const auto parsed = std::from_chars(value.data(), value.data() + value.size(), id);
                if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || id == 0)
                    throw std::runtime_error("Invalid theme identifier");
                theme = id;
            }
            else if (option == "--mode") {
                const auto selected = klan::engine::parse_analysis_mode(value);
                if (!selected) throw std::runtime_error("Unknown analysis mode");
                mode = *selected;
            } else if (option == "--method") {
                const auto method = klan::semantic::parse_weight_method(value);
                if (!method) throw std::runtime_error("Unknown theme weighting method");
                weight = *method;
            } else if (option == "--max-words") {
                const auto parsed = std::from_chars(value.data(), value.data() + value.size(), max_words);
                if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || max_words == 0 || max_words > 8)
                    throw std::runtime_error("Invalid candidate size");
            } else if (option == "--window") {
                const auto parsed = std::from_chars(value.data(), value.data() + value.size(), window);
                if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
                    throw std::runtime_error("Invalid context window");
            } else {
                throw std::runtime_error("Unknown option " + std::string(option));
            }
        }

        if (command == "concordance" && !request.empty()) {
            const auto params = nlohmann::json::parse(read_file(request));
            query = params.at("query").get<std::string>();
            window = params.value("window", window);
            case_sensitive = params.value("case_sensitive", case_sensitive);
        }
        if ((command == "concordance" || command == "synonyms") && query.empty())
            throw std::runtime_error("A query is required");
        if ((command == "synonyms" || command == "statistics" || command == "classify") && vocabulary.empty())
            throw std::runtime_error("A vocabulary prefix is required");
        if (command == "train-theme" && (!theme || vocabulary.empty() || output_vocabulary.empty()))
            throw std::runtime_error("Training requires --theme, --vocabulary and --output-vocabulary");
        if (!morphology.empty() && (command != "analyze" || !config.dict_path.empty()))
            throw std::runtime_error("--morph-json requires analyze and cannot be combined with --dictionary");
        const auto input = command == "synonyms" || command == "statistics" ? std::string{} : read_file(source);
        if (command == "morph-input") {
            std::set<std::string> forms;
            for (const auto& token : klan::text::tokenize(input)) {
                forms.insert(klan::text::fold(std::string_view(input).substr(token.start, token.end - token.start)));
            }
            std::cout << nlohmann::json(forms).dump() << '\n';
            return 0;
        }
        std::shared_ptr<klan::lemmatizer::ILemmatizer> external;
        if (!morphology.empty())
            external = std::make_shared<klan::frontend::JsonLemmatizer>(nlohmann::json::parse(read_file(morphology)));
        klan::KlanManager manager(config, std::move(external));
        if (!config.dict_path.empty() && manager.lemmatizer().name() != "dialing")
            throw std::runtime_error("Could not initialize Dialing from --dictionary");
        if (!vocabulary.empty() && !manager.load(vocabulary))
            throw std::runtime_error("Cannot load vocabulary");

        nlohmann::json result;
        if (command == "concordance") {
            result = klan::frontend::concordance_json(
                klan::text::concordance(input, query, &manager.lemmatizer(), window, case_sensitive));
        } else if (command == "terms") {
            result = klan::frontend::technical_json(klan::text::technical_terms(input, &manager.lemmatizer(), max_words));
        } else if (command == "statistics") {
            result = klan::frontend::statistics_json(klan::semantic::calculate_statistics(manager, theme, query));
        } else if (command == "classify") {
            result = klan::frontend::theme_ranking_json(klan::semantic::rank_themes(manager, input, weight, theme), weight);
        } else if (command == "train-theme") {
            const auto training = manager.train_theme(*theme, input);
            if (!manager.save(output_vocabulary)) throw std::runtime_error("Cannot save trained vocabulary");
            result = {{"theme_id", *theme}, {"unique_words", training.unique_words},
                      {"word_occurrences", training.word_occurrences}, {"unique_phrases", training.unique_phrases},
                      {"phrase_occurrences", training.phrase_occurrences}};
        } else if (command == "synonyms") {
            const auto* context = theme ? manager.themes().find_by_id(*theme) : nullptr;
            if (theme && !context) throw std::runtime_error("Unknown theme identifier");
            result = {{"query", query}, {"synonyms", manager.synonymy().get_synonyms(query, context)}};
        } else if (command == "wordfinder") {
#ifdef KLAN_FRONTEND_WORDFINDER
            auto lemmatizer = std::shared_ptr<klan::lemmatizer::ILemmatizer>(&manager.lemmatizer(), [](auto*) {});
            klan::wordfinder::WordFinder finder(std::move(lemmatizer));
            result = klan::frontend::finder_json(finder.find(input));
#else
            throw std::runtime_error("WordFinder was disabled at build time");
#endif
        } else {
            result = klan::frontend::analysis_json(manager.engine().run(input, mode));
        }
        result["lemmatizer"] = manager.lemmatizer().name();
        std::cout << result.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "KLAN: " << error.what() << '\n';
        return 1;
    }
}

#ifdef _WIN32
int wmain(int argc, wchar_t* argv[]) {
    std::vector<std::string> arguments;
    arguments.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1,
                                             nullptr, 0, nullptr, nullptr);
        if (size == 0) {
            std::cerr << "KLAN: Invalid command-line argument.\n";
            return 1;
        }
        std::string utf8(static_cast<size_t>(size), '\0');
        WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1,
                            utf8.data(), size, nullptr, nullptr);
        utf8.pop_back();
        arguments.push_back(std::move(utf8));
    }
    std::vector<char*> pointers;
    pointers.reserve(arguments.size());
    for (auto& argument : arguments) pointers.push_back(argument.data());
    return run_cli(argc, pointers.data());
}
#else
int main(int argc, char* argv[]) {
    return run_cli(argc, argv);
}
#endif
