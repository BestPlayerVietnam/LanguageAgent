#include <iostream>
#include <cassert>
#include <stdexcept>
#include <klan/semantic/semantic.hpp>
#include <klan/persist/serializer.hpp>

using namespace klan::semantic;
using namespace klan::persist;

void test_theme_creation() {
    Theme t(1, "Test", ThemeType::Semantic);
    t.update_stats(10, 100);
    assert(t.id() == 1);
    assert(t.name() == "Test");
    assert(t.type() == ThemeType::Semantic);
    assert(t.stats().text_count == 10);
    assert(t.stats().word_count == 100);
    assert(!t.is_statistical());
    assert(t.is_semantic());
    std::cout << "[PASS] test_theme_creation\n";
}

void test_theme_hierarchy() {
    Theme parent(1, "Parent");
    Theme child(2, "Child");

    parent.add_child(&child);
    assert(child.parent() == &parent);
    assert(parent.children().size() == 1);
    assert(child.is_child_of(&parent));
    assert(!parent.is_child_of(&child));
    std::cout << "[PASS] test_theme_hierarchy\n";
}

void test_theme_list() {
    ThemeList list;
    auto& root = list.create("Root", ThemeType::Base);
    auto& child = list.create("Child", ThemeType::Semantic, &root);

    assert(list.size() == 2);
    assert(list.find_by_name("Root") != nullptr);
    assert(list.find_by_id(child.id()) != nullptr);

    list.remove(child.id());
    assert(list.size() == 1);
    std::cout << "[PASS] test_theme_list\n";
}

void test_theme_condition() {
    ThemeList list;
    auto& t1 = list.create("T1");
    auto& t2 = list.create("T2", ThemeType::Statistical, &t1);
    auto& t3 = list.create("T3");

    ThemeCondition cond;
    cond.set_default(false);
    cond.include(&t1);
    cond.exclude(&t3);

    assert(cond.check(&t1) == true);
    assert(cond.check(&t2) == true); // Inherits inclusion from T1
    assert(cond.check(&t3) == false);

    std::cout << "[PASS] test_theme_condition\n";
}

void test_multiple_inheritance() {
    ThemeList list;
    auto& root = list.create("Root");
    auto& other = list.create("Other");
    auto& left = list.create("Left", ThemeType::Statistical, &root);
    auto& shared = list.create("Shared", ThemeType::Statistical, &left);
    shared.add_parent(&other);
    assert(shared.is_child_of(&root) && shared.is_child_of(&other));
    assert(shared.parents().size() == 2 && shared.parent() == &left);
    assert(other.children().size() == 1 && other.children().front() == &shared);
    try {
        root.add_parent(&shared);
        assert(false);
    } catch (const std::invalid_argument&) {}
    assert(root.parents().empty());

    ThemeCondition condition;
    condition.set_default(false);
    condition.include(&other);
    condition.exclude(&root);
    assert(condition.check(&shared)); // The nearer included parent wins.
    condition.exclude(&left);
    assert(!condition.check(&shared)); // At equal distance, exclusion takes precedence.
    condition.include(&shared);
    assert(condition.check(&shared)); // A direct mark wins over both parents.

    list.remove(left.id());
    assert(shared.parents().size() == 1 && shared.parent() == &other);
    assert(root.children().empty());
}

void test_synset() {
    Synset s("car");
    s.add_member("auto");
    s.add_member("automobile");
    assert(s.contains("auto"));
    assert(s.size() == 2);
    s.remove_member("auto");
    assert(!s.contains("auto"));
    assert(s.size() == 1);
    std::cout << "[PASS] test_synset\n";
}

void test_syn_relation() {
    SynRelation rel;
    auto& s1 = rel.create_synset("dog");
    s1.add_member("canine");
    s1.add_member("hound");

    assert(rel.are_synonyms("dog", "canine"));
    assert(rel.are_synonyms("canine", "hound"));

    auto syns = rel.get_synonyms("dog");
    assert(syns.size() == 2);

    std::cout << "[PASS] test_syn_relation\n";
}

void test_serializer() {
    std::filesystem::path temp_file = std::filesystem::temp_directory_path() / "test_serialize.txt";

    ThemeList themes;
    auto& parent = themes.create("Parent");
    themes.create("Child", ThemeType::Semantic, &parent);

    SynRelation rel;
    auto& s1 = rel.create_synset("fast");
    s1.add_member("quick");
    s1.add_member("rapid");

    Serializer ser(temp_file);
    assert(ser.save_themes(themes));
    assert(ser.save_synonymy(rel));

    ThemeList loaded_themes;
    SynRelation loaded_rel;

    assert(ser.load_themes(loaded_themes));
    assert(ser.load_synonymy(loaded_rel));

    assert(loaded_themes.size() == 2);
    assert(loaded_themes.find_by_name("Parent") != nullptr);
    assert(loaded_rel.size() == 1);
    assert(loaded_rel.are_synonyms("fast", "quick"));

    std::filesystem::remove(temp_file);
    std::cout << "[PASS] test_serializer\n";
}

int main() {
    test_theme_creation();
    test_theme_hierarchy();
    test_theme_list();
    test_theme_condition();
    test_multiple_inheritance();
    test_synset();
    test_syn_relation();
    test_serializer();

    std::cout << "All tests passed successfully.\n";
    return 0;
}
