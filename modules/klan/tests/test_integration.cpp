#include <klan/klan.hpp>
#include <iostream>
#include <cassert>
#include <filesystem>

void test_manager_subsystems() {
    klan::KlanManager mgr(klan::Config{.lemmatizer_type = "builtin"});
    assert(mgr.is_initialized());
    assert(mgr.words().size() == 0);
    assert(mgr.phrases().size() == 0);
    assert(mgr.themes().size() == 0);
    assert(mgr.synonymy().size() == 0);
    assert(mgr.lemmatizer().is_initialized());
    std::cout << "[PASS] test_manager_subsystems\n";
}

void test_vocabulary_through_manager() {
    klan::KlanManager mgr(klan::Config{.lemmatizer_type = "builtin"});
    using CT = klan::vocabulary::ConceptType;
    mgr.words().add("test", CT::Noun, 1, 0, 0);
    mgr.words().add("word", CT::Noun, 2, 0, 0);
    mgr.words().add("hello", CT::Noun, 1, 0, 0);
    assert(mgr.words().size() == 3);
    auto found = mgr.words().find("test", CT::Noun);
    assert(found.has_value());
    std::cout << "[PASS] test_vocabulary_through_manager\n";
}

void test_themes_through_manager() {
    klan::KlanManager mgr(klan::Config{.lemmatizer_type = "builtin"});
    auto& science = mgr.themes().create("Science");
    mgr.themes().create("Physics",
        klan::semantic::ThemeType::Statistical, &science);
    assert(mgr.themes().size() == 2);
    std::cout << "[PASS] test_themes_through_manager\n";
}

void test_engine_sync() {
    klan::KlanManager mgr(klan::Config{.lemmatizer_type = "builtin"});
    auto result = mgr.engine().run("hello world test");
    assert(!result.words.empty());
    assert(!result.cancelled);
    std::cout << "[PASS] test_engine_sync\n";
}

void test_engine_async() {
    std::cout << "  starting async..." << std::flush;
    klan::KlanManager mgr(klan::Config{.lemmatizer_type = "builtin"});
    auto future = mgr.engine().run_async(
        "async test",
        klan::engine::AnalysisMode::Full
    );
    std::cout << "  waiting..." << std::flush;
    auto result = future.get();
    assert(!result.cancelled);
    assert(!result.words.empty());
    std::cout << " [PASS] test_engine_async\n";
}

void test_synonymy() {
    klan::KlanManager mgr(klan::Config{.lemmatizer_type = "builtin"});
    auto& syn = mgr.synonymy().create_synset("big");
    syn.add_member("big");
    syn.add_member("large");
    assert(mgr.synonymy().are_synonyms("big", "large"));
    std::cout << "[PASS] test_synonymy\n";
}

void test_full_workflow() {
    klan::KlanManager mgr(klan::Config{.lemmatizer_type = "builtin"});
    using CT = klan::vocabulary::ConceptType;
    mgr.words().add("algorithm", CT::Noun, 1, 0, 0);
    auto& cs = mgr.themes().create("CS");
    mgr.themes().create("Algo", klan::semantic::ThemeType::Statistical, &cs);
    auto result = mgr.engine().run("test algorithm");
    assert(!result.words.empty());
    assert(mgr.words().size() == 1);
    assert(mgr.themes().size() == 2);
    std::cout << "[PASS] test_full_workflow\n";
}

int main() {
    std::cout << "=== KLAN Integration Tests ===\n\n";
    test_manager_subsystems();
    test_vocabulary_through_manager();
    test_themes_through_manager();
    test_engine_sync();
    test_engine_async();
    test_synonymy();
    test_full_workflow();
    std::cout << "\n=== All integration tests passed! ===\n";
    return 0;
}
