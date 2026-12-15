#include <klan/klan.hpp>
#include <klan/semantic/term_statistics.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>

namespace {

bool near(double actual, double expected) {
    return std::abs(actual - expected) < 1e-9;
}

} // namespace

int main() {
    using namespace klan;
    using klan::semantic::calculate_statistics;
    using klan::semantic::emi_weight;
    KlanManager manager(Config{.lemmatizer_type = "builtin"});
    auto& first = manager.themes().create("First");
    auto& second = manager.themes().create("Second");
    assert(manager.train_theme(first.id(), "apple apple banana").word_occurrences == 3);
    assert(manager.train_theme(second.id(), "banana cherry").word_occurrences == 2);
    const auto scores = calculate_statistics(manager, {}, "APPle");
    assert(scores.documents == 2 && scores.word_occurrences == 5);
    assert(scores.terms.size() == 1);
    const auto& apple = scores.terms.front();
    const auto& weight = apple.theme_weights.front();
    assert(apple.document_frequency == 1 && apple.idf && near(*apple.idf, std::log(2.0)));
    assert(near(apple.tf, 0.4) && apple.tf_idf && near(*apple.tf_idf, 0.4 * std::log(2.0)));
    assert(near(weight.topic_idf, std::log10(2.0)));
    assert(near(weight.absolute_raw, 2 * std::log10(2.0)));
    assert(near(weight.relative_raw, (2.0 / 3) * std::log10(2.0)));
    assert(near(weight.absolute, 2.0 / std::sqrt(5.0)));
    assert(near(weight.relative, 0.8));
    assert(weight.emi && near(*weight.emi, 1000 * (0.8 * std::log(5.0 / 3) + 0.2 * std::log(5.0 / 9))));
    assert(!emi_weight(5, 4, 4, 1));
    assert(!emi_weight(0, 0, 0, 0));
    assert(emi_weight(10, 2, 5, 0) == 0.0);
    assert(emi_weight(4, 2, 2, 1) == 0.0);
    assert(calculate_statistics(manager, {}, "banana").terms.front().tf_idf == 0.0);
    const auto scoped = calculate_statistics(manager, first.id(), "apple");
    assert(scoped.documents == 1 && scoped.word_occurrences == 3 && scoped.terms.size() == 1);
    assert(scoped.terms[0].theme_weights[0].absolute == 0);
    assert(scoped.emi_corpus_occurrences == 5);
    assert(scoped.terms[0].theme_weights[0].emi == weight.emi);

    const auto ranked = semantic::rank_themes(manager, "apple", semantic::ThemeWeightMethod::RelativeTfidf);
    assert(ranked.size() == 2 && ranked[0].theme_id == first.id());
    assert(near(ranked[0].score, 1.0) && ranked[0].matched_words == 1);
    assert(ranked[1].score == 0);
    const auto used = manager.engine().run("apple apple", engine::AnalysisMode::Full);
    assert(!used.words.empty());
    const auto after_analysis = calculate_statistics(manager, {}, "apple");
    assert(after_analysis.terms.front().document_frequency == 1);
    assert(after_analysis.terms.front().occurrences == 2);

    first.update_stats(2, 4);
    const auto historic = calculate_statistics(manager, {}, "apple");
    assert(!historic.document_frequencies_complete && !historic.terms.front().document_frequency);
    assert(historic.terms.front().theme_weights.front().emi.has_value());
}
