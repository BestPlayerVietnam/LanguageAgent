#include "klan/vocabulary/vocabulary.hpp"
#include <iostream>
#include <cassert>

using namespace klan::vocabulary;

void test_word() {
    Word w1("apple", ConceptType::Noun, 1, 10, 0);
    assert(w1.norm() == "apple");
    assert(w1.type() == ConceptType::Noun);
    assert(w1.morph_type() == 1);
    assert(w1.paradigm_id() == 10);
    assert(w1.flex_length() == 0);

    Word w2("apple", ConceptType::Noun, 2, 20, 1);
    assert(w1 == w2); // operator== checks norm and type

    Word w3("banana", ConceptType::Noun, 1, 10, 0);
    assert(w1 != w3);
    assert(w1 < w3); // "apple" < "banana"

    std::cout << "[PASS] Word creation and comparison\n";
}

void test_phrase() {
    Word w1("red", ConceptType::Adjective, 1, 1, 0);
    Word w2("apple", ConceptType::Noun, 1, 1, 0);
    std::vector<Word*> comps = {&w1, &w2};
    Phrase p("red apple", ConceptType::Noun, "ADJ NOUN", comps);

    assert(p.norm() == "red apple");
    assert(p.rule() == "ADJ NOUN");
    assert(p.parts_count() == 2);
    assert(p.part(0) == &w1);
    assert(p.part(1) == &w2);

    std::cout << "[PASS] Phrase creation\n";
}

void test_word_vocabulary() {
    WordVocabulary vocab;
    assert(vocab.empty());

    vocab.add("apple", ConceptType::Noun, 1, 10, 0);
    vocab.add("application", ConceptType::Noun, 1, 11, 0);
    vocab.add("banana", ConceptType::Noun, 1, 12, 0);

    assert(vocab.size() == 3);
    assert(vocab.find("apple", ConceptType::Noun).has_value());
    assert(!vocab.find("orange", ConceptType::Noun).has_value());

    auto prefixed = vocab.find_by_prefix("app");
    assert(prefixed.size() == 2);

    assert(vocab.remove("apple", ConceptType::Noun));
    assert(vocab.size() == 2);
    assert(!vocab.find("apple", ConceptType::Noun).has_value());

    std::cout << "[PASS] WordVocabulary operations\n";
}

void test_phrase_vocabulary() {
    PhraseVocabulary vocab;
    assert(vocab.empty());

    Word w1("red", ConceptType::Adjective, 1, 1, 0);
    Word w2("apple", ConceptType::Noun, 1, 1, 0);
    vocab.add("red apple", ConceptType::Noun, "ADJ NOUN", {&w1, &w2});

    assert(vocab.size() == 1);
    assert(vocab.find("red apple", "ADJ NOUN").has_value());
    assert(!vocab.find("green apple", "ADJ NOUN").has_value());

    assert(vocab.remove("red apple", "ADJ NOUN"));
    assert(vocab.empty());

    std::cout << "[PASS] PhraseVocabulary operations\n";
}

int main() {
    test_word();
    test_phrase();
    test_word_vocabulary();
    test_phrase_vocabulary();

    std::cout << "[PASS] All 4 tests passed.\n";
    return 0;
}
