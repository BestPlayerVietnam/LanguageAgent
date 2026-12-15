#include <klan/klan.hpp>
#include <klan/engine/engine.hpp>
#include <klan/semantic/semantic.hpp>
#include "../interfaces/result_json.hpp"
#ifdef KLAN_FRONTEND_WORDFINDER
#include <wordfinder/wordfinder.hpp>
#endif
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <iostream>
#include <filesystem>
#include <algorithm>
#include <limits>

using json = nlohmann::json;

static uint32_t json_unsigned(const json& value) {
    if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<int64_t>() < 0) ||
        value.get<uint64_t>() > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("Expected an unsigned integer");
    return value.get<uint32_t>();
}

static klan::semantic::Theme* context_theme(klan::KlanManager& manager, uint32_t id) {
    auto* theme = manager.themes().find_by_id(id);
    if (!theme) throw std::invalid_argument("Unknown theme identifier");
    return theme;
}

static std::vector<klan::semantic::Theme*> parent_themes(klan::KlanManager& manager, const json& body) {
    std::vector<klan::semantic::Theme*> parents;
    if (body.contains("parent_ids")) {
        for (const auto& id : body.at("parent_ids").get<std::vector<json>>()) {
            auto* parent = context_theme(manager, json_unsigned(id));
            if (std::ranges::find(parents, parent) != parents.end())
                throw std::invalid_argument("Duplicate theme parent");
            parents.push_back(parent);
        }
        if (body.contains("parent_id")) {
            const uint32_t primary = parents.empty() ? 0 : parents.front()->id();
            if (json_unsigned(body.at("parent_id")) != primary)
                throw std::invalid_argument("parent_id must match the first parent_ids entry");
        }
    } else if (body.contains("parent_id")) {
        const auto id = json_unsigned(body.at("parent_id"));
        if (id != 0) parents.push_back(context_theme(manager, id));
    }
    return parents;
}

void add_cors(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type");
}

int main(int argc, char** argv) {
    int port = 8080;
    auto web = std::filesystem::absolute(argv[0]).parent_path() / "web";
    klan::Config config{};
    config.thread_pool_size = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--port" && i + 1 < argc)
            port = std::stoi(argv[++i]);
        else if (std::string(argv[i]) == "--dictionary" && i + 1 < argc)
            config.dict_path = argv[++i];
        else if (std::string(argv[i]) == "--web" && i + 1 < argc)
            web = argv[++i];
    }

    std::cout << "Initializing KLAN...\n";
    klan::KlanManager mgr(config);
    if (!config.dict_path.empty() && mgr.lemmatizer().name() != "dialing") {
        std::cerr << "Could not initialize Dialing from --dictionary\n";
        return 1;
    }
    const auto version = std::to_string(klan::version.major) + "." +
        std::to_string(klan::version.minor) + "." + std::to_string(klan::version.patch);

#ifdef KLAN_FRONTEND_WORDFINDER
    // WordFinder uses manager's lemmatizer
    auto lem_ptr = std::shared_ptr<klan::lemmatizer::ILemmatizer>(
        &mgr.lemmatizer(), [](auto*){} /* non-owning */);
#endif

    httplib::Server svr;
    // Vocabulary objects are shared by all routes, including mutating routes.
    svr.new_task_queue = [] { return new httplib::ThreadPool(1); };

    // Static files
    if (!svr.set_mount_point("/", web.string())) {
        std::cerr << "Warning: Cannot mount " << web << "\n";
    }

    // CORS preflight
    svr.Options(R"(.*)", [](const httplib::Request&, httplib::Response& res) {
        add_cors(res);
        res.status = 204;
    });

    // ── GET /api/status ──────────────────────
    svr.Get("/api/status", [&](const httplib::Request&, httplib::Response& res) {
        add_cors(res);
        json j = {
            {"version", version},
            {"initialized", mgr.is_initialized()},
            {"threads", mgr.config().thread_pool_size},
            {"words", mgr.words().size()},
            {"phrases", mgr.phrases().size()},
            {"themes", mgr.themes().size()},
            {"synsets", mgr.synonymy().size()},
            {"stop_words", mgr.stop_words().size()},
            {"del_words", mgr.del_words().size()},
            {"lemmatizer", std::string(mgr.lemmatizer().name())}
        };
        res.set_content(j.dump(), "application/json");
    });

    // ── POST /api/analyze ────────────────────
    svr.Post("/api/analyze", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            const auto input = body.value("text", "");
            const auto mode = klan::engine::parse_analysis_mode(body.value("mode", "full"));
            if (!mode) throw std::invalid_argument("Unknown analysis mode");
            auto output = klan::frontend::analysis_json(mgr.engine().run(input, *mode));
            output["lemmatizer"] = mgr.lemmatizer().name();
            res.set_content(output.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // ── GET /api/words ───────────────────────
    svr.Get("/api/words", [&](const httplib::Request&, httplib::Response& res) {
        add_cors(res);
        json words_arr = json::array();
        for (const auto& w : mgr.words().all()) {
            json by_theme = json::object();
            for (const auto& [id, frequency] : w->stats()) by_theme[std::to_string(id)] = frequency.frequency;
            words_arr.push_back({
                {"norm", std::string(w->norm())},
                {"type", static_cast<int>(w->type())},
                {"count", w->count()},
                {"text_count", w->text_count()}, {"theme_frequencies", by_theme}
            });
        }
        json j = {{"count", mgr.words().size()}, {"words", words_arr}};
        res.set_content(j.dump(), "application/json");
    });

    // ── POST /api/words ──────────────────────
    svr.Post("/api/words", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            auto body = json::parse(req.body);
            std::string norm = body.value("norm", "");
            uint8_t type = static_cast<uint8_t>(body.value("type", 1));
            uint8_t morph = static_cast<uint8_t>(body.value("morph_type", 0));
            auto ct = static_cast<klan::vocabulary::ConceptType>(type);
            mgr.words().add(norm, ct, morph, 0, 0);
            res.set_content(json{{"status", "added"}, {"norm", norm}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // ── DELETE /api/words ────────────────────
    svr.Delete("/api/words", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            auto body = json::parse(req.body);
            std::string norm = body.value("norm", "");
            uint8_t type = static_cast<uint8_t>(body.value("type", 1));
            auto ct = static_cast<klan::vocabulary::ConceptType>(type);
            const auto word = mgr.words().find(norm, ct);
            if (word && std::ranges::any_of(mgr.phrases().all(), [&](const auto& phrase) {
                    return std::ranges::find(phrase->components(), *word) != phrase->components().end();
                })) {
                res.status = 409;
                res.set_content(json{{"error", "The word belongs to a stored phrase"}}.dump(), "application/json");
                return;
            }
            bool removed = mgr.words().remove(norm, ct);
            res.set_content(json{{"status", removed ? "removed" : "not_found"}, {"norm", norm}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // ── GET /api/stop_words ─────────────────
    svr.Get("/api/stop_words", [&](const httplib::Request&, httplib::Response& res) {
        add_cors(res);
        json words_arr = json::array();
        for (const auto& w : mgr.stop_words().all()) {
            words_arr.push_back({{"norm", std::string(w->norm())}, {"type", static_cast<int>(w->type())}});
        }
        res.set_content(json{{"count", mgr.stop_words().size()}, {"words", words_arr}}.dump(), "application/json");
    });

    // ── POST /api/stop_words ────────────────
    svr.Post("/api/stop_words", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            auto body = json::parse(req.body);
            std::string norm = body.value("norm", "");
            auto ct = static_cast<klan::vocabulary::ConceptType>(body.value("type", 0));
            mgr.stop_words().add(norm, ct, 0, 0, 0);
            res.set_content(json{{"status", "added"}, {"norm", norm}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // ── DELETE /api/stop_words ──────────────
    svr.Delete("/api/stop_words", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            auto body = json::parse(req.body);
            std::string norm = body.value("norm", "");
            auto ct = static_cast<klan::vocabulary::ConceptType>(body.value("type", 0));
            bool ok = mgr.stop_words().remove(norm, ct);
            res.set_content(json{{"status", ok ? "removed" : "not_found"}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // ── GET /api/del_words ──────────────────
    svr.Get("/api/del_words", [&](const httplib::Request&, httplib::Response& res) {
        add_cors(res);
        json words_arr = json::array();
        for (const auto& w : mgr.del_words().all()) {
            words_arr.push_back({{"norm", std::string(w->norm())}, {"type", static_cast<int>(w->type())}});
        }
        res.set_content(json{{"count", mgr.del_words().size()}, {"words", words_arr}}.dump(), "application/json");
    });

    // ── POST /api/del_words ─────────────────
    svr.Post("/api/del_words", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            auto body = json::parse(req.body);
            std::string norm = body.value("norm", "");
            auto ct = static_cast<klan::vocabulary::ConceptType>(body.value("type", 0));
            mgr.del_words().add(norm, ct, 0, 0, 0);
            res.set_content(json{{"status", "added"}, {"norm", norm}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // ── DELETE /api/del_words ───────────────
    svr.Delete("/api/del_words", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            auto body = json::parse(req.body);
            std::string norm = body.value("norm", "");
            auto ct = static_cast<klan::vocabulary::ConceptType>(body.value("type", 0));
            bool ok = mgr.del_words().remove(norm, ct);
            res.set_content(json{{"status", ok ? "removed" : "not_found"}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // ── GET /api/themes ──────────────────────
    svr.Get("/api/themes", [&](const httplib::Request&, httplib::Response& res) {
        add_cors(res);
        json themes_arr = json::array();
        for (const auto& t : mgr.themes()) {
            std::vector<uint32_t> parents;
            for (const auto* parent : t->parents()) parents.push_back(parent->id());
            themes_arr.push_back({
                {"id", t->id()}, {"name", std::string(t->name())},
                {"type", static_cast<int>(t->type())}, {"parent_id", t->parent() ? t->parent()->id() : 0}, {"parent_ids", parents},
                {"text_count", t->stats().text_count}, {"word_count", t->stats().word_count},
                {"phrase_count", t->stats().phrase_count}, {"tracked_documents", t->stats().tracked_documents}
            });
        }
        json j = {{"count", mgr.themes().size()}, {"themes", themes_arr}};
        res.set_content(j.dump(), "application/json");
    });

    // ── POST /api/themes ─────────────────────
    svr.Post("/api/themes", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            const auto name = body.at("name").get<std::string>();
            const auto type_int = body.value("type", 0);
            if (name.empty() || name.find_first_of("|\r\n") != std::string::npos ||
                type_int < 0 || type_int > static_cast<int>(klan::semantic::ThemeType::Base)) {
                throw std::invalid_argument("Invalid theme name or type");
            }
            const auto parents = parent_themes(mgr, body);
            auto& theme = mgr.themes().create(name, static_cast<klan::semantic::ThemeType>(type_int));
            theme.set_parents(parents);
            res.set_content(json{{"status", "created"}, {"id", theme.id()}, {"name", name}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Put("/api/themes/parents", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            auto* theme = context_theme(mgr, json_unsigned(body.at("theme_id")));
            if (!body.contains("parent_ids") && !body.contains("parent_id"))
                throw std::invalid_argument("A set of parent identifiers is required");
            theme->set_parents(parent_themes(mgr, body));
            res.set_content(json{{"id", theme->id()}, {"status", "updated"}}.dump(), "application/json");
        } catch (const std::exception& error) {
            res.status = 400;
            res.set_content(json{{"error", error.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/themes/train", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            const auto id = json_unsigned(body.at("theme_id"));
            const auto input = body.at("text").get<std::string>();
            const auto result = mgr.train_theme(id, input);
            res.set_content(json{{"theme_id", id}, {"unique_words", result.unique_words},
                                 {"word_occurrences", result.word_occurrences}, {"unique_phrases", result.unique_phrases},
                                 {"phrase_occurrences", result.phrase_occurrences}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // ── GET /api/synonyms ────────────────────
    svr.Get("/api/synonyms", [&](const httplib::Request&, httplib::Response& res) {
        add_cors(res);
        json synsets_arr = json::array();
        for (const auto& s : mgr.synonymy().all_synsets()) {
            json members_arr = json::array();
            for (const auto& m : s->members()) {
                members_arr.push_back(m);
            }
            synsets_arr.push_back({
                {"descriptor", std::string(s->descriptor())},
                {"members", members_arr}, {"default", s->condition().get_default()},
                {"included", s->condition().included()}, {"excluded", s->condition().excluded()}
            });
        }
        json j = {{"count", mgr.synonymy().size()}, {"synsets", synsets_arr}};
        res.set_content(j.dump(), "application/json");
    });

    svr.Post("/api/synonyms", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            const auto descriptor = body.at("descriptor").get<std::string>();
            if (descriptor.empty() || descriptor.find_first_of("|\r\n") != std::string::npos)
                throw std::invalid_argument("Invalid synonym descriptor");
            klan::semantic::Synset replacement(descriptor);
            for (const auto& member : body.at("members").get<std::vector<std::string>>()) {
                if (member.empty() || member.find_first_of("|,\r\n") != std::string::npos)
                    throw std::invalid_argument("Invalid synonym member");
                replacement.add_member(member);
            }
            auto& condition = replacement.condition();
            condition.set_default(body.value("default", true));
            for (const auto& id : body.value("included", std::vector<json>{})) {
                condition.include(context_theme(mgr, json_unsigned(id)));
            }
            for (const auto& id : body.value("excluded", std::vector<json>{})) {
                auto* theme = context_theme(mgr, json_unsigned(id));
                if (condition.included().contains(theme->id()))
                    throw std::invalid_argument("A theme cannot be both included and excluded");
                condition.exclude(theme);
            }
            mgr.synonymy().create_synset(descriptor) = std::move(replacement);
            res.set_content(json{{"descriptor", descriptor}, {"status", "saved"}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/synonyms/lookup", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            const auto query = body.at("query").get<std::string>();
            if (query.empty()) throw std::invalid_argument("A query is required");
            const auto* theme = body.contains("theme_id") ? context_theme(mgr, json_unsigned(body.at("theme_id"))) : nullptr;
            res.set_content(json{{"query", query}, {"synonyms", mgr.synonymy().get_synonyms(query, theme)}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

#ifdef KLAN_FRONTEND_WORDFINDER
    // ── POST /api/wordfinder ─────────────────
    svr.Post("/api/wordfinder", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            klan::wordfinder::FinderConfig finder_config;
            finder_config.case_sensitive = body.value("case_sensitive", finder_config.case_sensitive);
            finder_config.min_word_length = body.value("min_word_length", finder_config.min_word_length);
            finder_config.max_phrase_gap = body.value("max_phrase_gap", finder_config.max_phrase_gap);
            auto output = klan::frontend::finder_json(
                klan::wordfinder::WordFinder(lem_ptr, finder_config).find(body.value("text", "")));
            output["lemmatizer"] = mgr.lemmatizer().name();
            res.set_content(output.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });
#endif

    svr.Post("/api/terms", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            const auto max_words = body.contains("max_words") ? json_unsigned(body.at("max_words")) : 5;
            auto output = klan::frontend::technical_json(
                klan::text::technical_terms(body.at("text").get<std::string>(), &mgr.lemmatizer(), max_words));
            output["lemmatizer"] = mgr.lemmatizer().name();
            res.set_content(output.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/statistics", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            const auto parent = body.contains("parent_id") ?
                std::optional{json_unsigned(body.at("parent_id"))} : std::nullopt;
            const auto output = klan::frontend::statistics_json(
                klan::semantic::calculate_statistics(mgr, parent, body.value("term", "")));
            res.set_content(output.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/classify", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            const auto method = klan::semantic::parse_weight_method(body.value("method", "tfidf_relative"));
            if (!method) throw std::invalid_argument("Unknown theme weighting method");
            const auto parent = body.contains("parent_id") ?
                std::optional{json_unsigned(body.at("parent_id"))} : std::nullopt;
            const auto result = klan::semantic::rank_themes(mgr, body.at("text").get<std::string>(), *method, parent);
            res.set_content(klan::frontend::theme_ranking_json(result, *method).dump(), "application/json");
        } catch (const std::exception& error) {
            res.status = 400;
            res.set_content(json{{"error", error.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/concordance", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            const auto body = json::parse(req.body);
            const auto query = body.at("query").get<std::string>();
            if (query.empty()) throw std::invalid_argument("A query is required");
            const auto window = body.value("window", size_t{5});
            auto output = klan::frontend::concordance_json(
                klan::text::concordance(body.value("text", ""), query, &mgr.lemmatizer(), window,
                                        body.value("case_sensitive", false)));
            output["lemmatizer"] = mgr.lemmatizer().name();
            res.set_content(output.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // ── Save/Load vocabulary ──────────────────────────
    svr.Post("/api/save", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            auto j = json::parse(req.body);
            std::string path = j.value("path", "klan_data");
            bool ok = mgr.save(std::filesystem::u8path(path));
            res.set_content(json{{"success", ok}, {"path", path}}.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    svr.Post("/api/load", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            auto j = json::parse(req.body);
            std::string path = j.value("path", "klan_data");
            bool ok = mgr.load(std::filesystem::u8path(path));
            res.set_content(json{
                {"success", ok},
                {"words", mgr.words().size()},
                {"themes", mgr.themes().size()}
            }.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    // ── POST /api/batch_analyze ─────────────
    svr.Post("/api/batch_analyze", [&](const httplib::Request& req, httplib::Response& res) {
        add_cors(res);
        try {
            auto body = json::parse(req.body);
            std::string folder = body.value("folder", "");
            std::string ext = body.value("extension", ".txt");
            std::string mode_str = body.value("mode", "learning");

            const auto mode = klan::engine::parse_analysis_mode(mode_str);
            if (!mode) throw std::invalid_argument("Unknown analysis mode");

            auto results = mgr.batch_analyze(std::filesystem::u8path(folder), *mode, ext);
            size_t total_words = 0, total_new = 0, total_tokens = 0;
            for (const auto& r : results) {
                total_words += r.unique_words;
                total_new += r.new_words;
                total_tokens += r.total_tokens;
            }

            json j = {
                {"files_processed", results.size()},
                {"total_tokens", total_tokens},
                {"total_unique_words", total_words},
                {"total_new_words", total_new},
                {"vocabulary_size", mgr.words().size()},
                {"phrases_size", mgr.phrases().size()}
            };
            res.set_content(j.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    std::cout << "KLAN REST API Server v" << version << '\n'
              << "http://localhost:" << port << '\n'
              << "Threads: " << mgr.config().thread_pool_size << '\n'
              << "Lemmatizer: " << mgr.lemmatizer().name() << '\n';

    return svr.listen("127.0.0.1", port) ? 0 : 1;
}
