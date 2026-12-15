#include <klan/klan.hpp>
#include <iostream>
#include <cassert>
#include <fstream>

void test_version() {
    assert(klan::version.major == 2);
    assert(klan::version.minor == 0);
    std::cout << "[PASS] test_version\n";
}

void test_manager_creation() {
    klan::Config cfg{.lemmatizer_type = "builtin"};
    klan::KlanManager manager(cfg);
    assert(manager.is_initialized());
    std::cout << "[PASS] test_manager_creation\n";
}

void test_manager_config() {
    klan::Config cfg{
        .dict_path = "test/dicts",
        .data_path = "test/data",
        .lemmatizer_type = "builtin",
        .thread_pool_size = 4
    };
    klan::KlanManager manager(cfg);
    assert(manager.config().thread_pool_size == 4);
    assert(manager.config().lemmatizer_type == "builtin");
    std::cout << "[PASS] test_manager_config\n";
}

void test_manager_move() {
    klan::Config cfg{.lemmatizer_type = "builtin"};
    klan::KlanManager m1(cfg);
    klan::KlanManager m2 = std::move(m1);
    assert(m2.is_initialized());
    std::cout << "[PASS] test_manager_move\n";
}

void test_training_and_snapshot() {
    using namespace klan;
    using vocabulary::ConceptType;
    const auto prefix = std::filesystem::current_path() / "reviewed_semantics";
    KlanManager author(Config{.lemmatizer_type = "builtin"});
    auto& root = author.themes().restore(11, "Information", semantic::ThemeType::Statistical);
    auto& child = author.themes().create("Search", semantic::ThemeType::Statistical, &root);
    auto& excluded = author.themes().restore(20, "Filtering", semantic::ThemeType::Statistical);
    root.add_child(&excluded);
    child.add_parent(&excluded);

    const auto training = author.train_theme(root.id(), "article article index and");
    assert(training.unique_words == 2 && training.word_occurrences == 3);
    const auto again = author.train_theme(root.id(), "article text");
    assert(again.word_occurrences == 2 && root.stats().text_count == 2 && root.stats().word_count == 5);
    assert(author.train_theme(root.id(), "and").word_occurrences == 0);
    assert(root.stats().text_count == 2);
    auto* index_as_noun = author.words().add("index", ConceptType::Noun, 1, 0, 0);
    auto* index_as_verb = author.words().add("index", ConceptType::Verb, 2, 0, 0);
    auto* article = *author.words().find("article", ConceptType::None);
    assert(index_as_noun != index_as_verb && article->count() == 3 && article->text_count() == 2);
    author.phrases().add("article index", ConceptType::None, "glossary", {article, index_as_verb});
    auto& synonym = author.synonymy().create_synset("article");
    synonym.add_member("paper");
    synonym.condition().set_default(false);
    synonym.condition().include(&root);
    synonym.condition().exclude(&excluded);
    synonym.condition().include(&child);
    author.stop_words().add("ignored", ConceptType::None, 0, 0, 0);
    author.del_words().add("deleted", ConceptType::None, 0, 0, 0);
    assert(author.save(prefix));

    KlanManager read(Config{.lemmatizer_type = "builtin"});
    read.themes().create("discarded");
    assert(read.load(prefix) && read.load(prefix));
    assert(read.themes().size() == 3 && read.words().size() == author.words().size());
    const auto* saved_root = read.themes().find_by_id(11);
    assert(saved_root && saved_root->stats().text_count == 2 && saved_root->stats().word_count == 5);
    const auto* saved_child = read.themes().find_by_id(child.id());
    assert(saved_child && saved_child->parent() == saved_root && saved_child->parents().size() == 2);
    assert(read.themes().find_by_id(1) == nullptr);
    assert(read.synonymy().are_synonyms("article", "paper", saved_child));
    assert(!read.synonymy().are_synonyms("article", "paper", read.themes().find_by_id(excluded.id())));
    const auto restored_article = read.words().find("article", ConceptType::None);
    assert(restored_article && (*restored_article)->count() == 3 && (*restored_article)->text_count() == 2);
    assert((*restored_article)->stats().at(11).frequency == 3);
    const auto phrase = read.phrases().find("article index", "glossary");
    assert(phrase && (*phrase)->components().size() == 2);
    assert((*phrase)->components()[1]->type() == ConceptType::Verb);
    assert(read.stop_words().size() == 1 && read.del_words().size() == 1);
    const auto classification = read.engine().run("article article", engine::AnalysisMode::TextAnalysis);
    assert(classification.themes.size() == 1);
    assert(classification.themes[0].theme_id == 11 && classification.themes[0].is_result);

    // An inconsistent snapshot must leave the current manager intact.
    std::ofstream(std::filesystem::path(prefix).replace_extension(".themes")) << "11|Cycle|0|11\n";
    assert(!read.load(prefix));
    assert(read.themes().find_by_id(11) == saved_root && read.words().size() == author.words().size());
    assert(!read.load(std::filesystem::path(prefix).replace_extension(".vc")));
    for (const auto* suffix : {".words", ".phrases", ".themes", ".syn", "_stop.words", "_del.words"}) {
        auto path = prefix;
        path += suffix;
        std::filesystem::remove(path);
    }
    std::cout << "[PASS] test_training_and_snapshot\n";
}

void test_existing_snapshot_rows() {
    using namespace klan;
    const auto prefix = std::filesystem::current_path() / "historical_native";
    std::ofstream(std::filesystem::path(prefix).replace_extension(".words")) << "fast|0|0|0|0|3|1|17:3\n";
    std::ofstream(std::filesystem::path(prefix).replace_extension(".phrases")) << "fast method|0|old|fast\n";
    std::ofstream(std::filesystem::path(prefix).replace_extension(".themes")) << "17|Topic|0|0\n";
    std::ofstream(std::filesystem::path(prefix).replace_extension(".syn")) << "fast|quick\n";
    KlanManager manager(Config{.lemmatizer_type = "builtin"});
    assert(manager.load(prefix));
    assert(manager.themes().find_by_id(17));
    const auto phrase = manager.phrases().find("fast method", "old");
    assert(phrase && (*phrase)->parts_count() == 1);
    assert(manager.synonymy().are_synonyms("fast", "quick", manager.themes().find_by_id(17)));
    for (const auto* extension : {".words", ".phrases", ".themes", ".syn"}) {
        std::filesystem::remove(std::filesystem::path(prefix).replace_extension(extension));
    }
    std::cout << "[PASS] test_existing_snapshot_rows\n";
}

int main() {
    std::cout << "=== KLAN Unit Tests ===\n\n";
    test_version();
    test_manager_creation();
    test_manager_config();
    test_manager_move();
    test_training_and_snapshot();
    test_existing_snapshot_rows();
    std::cout << "\n=== All tests passed! ===\n";
    return 0;
}
