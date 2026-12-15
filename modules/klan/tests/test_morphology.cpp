#include "klan/morphology/morphology.hpp"
#include "klan/lemmatizer/ilemmatizer.hpp"
#include "klan/lemmatizer/builtin_lemmatizer.hpp"
#include <cassert>
#include <iostream>
#include <memory>

using namespace klan::morphology;
using namespace klan::lemmatizer;

void test_morph_attribute() {
    MorphAttribute attr("Number", {"singular", "plural"});
    assert(attr.name() == "Number");
    assert(attr.value_count() == 2);
    assert(attr.values()[0] == "singular");
    assert(attr.find_value("plural").has_value());
    assert(attr.find_value("plural").value() == 1);
    assert(!attr.find_value("dual").has_value());
    std::cout << "[PASS] test_morph_attribute\n";
}

void test_morph_type() {
    MorphType mt(1, "NOUN", "A noun");
    assert(mt.id() == 1);
    assert(mt.part_of_speech() == "NOUN");
    assert(mt.description() == "A noun");
    mt.add_lex_property({"Gender", "Masc"});
    assert(mt.lex_properties().size() == 1);
    assert(mt.lex_properties()[0].attr_name == "Gender");

    MorphType parent(2, "NOUN", "Parent noun");
    mt.set_parent(&parent);
    assert(mt.parent() == &parent);
    std::cout << "[PASS] test_morph_type\n";
}

void test_paradigm() {
    Paradigm p(42);
    assert(p.id() == 42);

    FlexionEntry fe{"s", "", {}};
    p.add_flexion(std::move(fe));
    assert(p.size() == 1);
    assert(p.flexions()[0].flexion == "s");

    Paradigm p2(42);
    assert(p == p2);

    Paradigm p3(43);
    assert((p <=> p3) < 0);
    std::cout << "[PASS] test_paradigm\n";
}

void test_morph_table() {
    MorphTable table;
    table.add_attribute(std::make_unique<MorphAttribute>("Case", std::vector<std::string>{"Nom", "Acc"}));
    assert(table.attribute_count() == 1);
    assert(table.get_attribute(0)->name() == "Case");

    table.add_type(std::make_unique<MorphType>(10, "VERB", "A verb"));
    assert(table.type_count() == 1);
    assert(table.find_type(10) != nullptr);
    assert(table.get_type(10).has_value());
    assert(table.find_type(99) == nullptr);

    auto pos = table.parts_of_speech();
    assert(pos.size() == 1);
    assert(pos[0] == "VERB");
    std::cout << "[PASS] test_morph_table\n";
}

void test_lemmatizer() {
    static_assert(LemmatizerLike<BuiltinLemmatizer>, "BuiltinLemmatizer must satisfy LemmatizerLike");

    auto lem = ILemmatizer::create_builtin();
    assert(lem->name() == "builtin");
    assert(!lem->is_initialized());
    assert(lem->initialize());
    assert(lem->is_initialized());

    assert(lem->lemmatize("testing") == "testing");

    auto res = lem->analyze("hello world");
    assert(res.paradigms.size() == 2);
    assert(res.paradigms[0].form == "hello");
    assert(res.paradigms[1].form == "world");
    std::cout << "[PASS] test_lemmatizer\n";
}

int main() {
    test_morph_attribute();
    test_morph_type();
    test_paradigm();
    test_morph_table();
    test_lemmatizer();
    std::cout << "All tests passed successfully!\n";
    return 0;
}
