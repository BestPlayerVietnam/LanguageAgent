#include "klan/lemmatizer/ilemmatizer.hpp"
#include "klan/lemmatizer/builtin_lemmatizer.hpp"

namespace klan::lemmatizer {

std::unique_ptr<ILemmatizer> ILemmatizer::create_builtin() {
    return std::make_unique<BuiltinLemmatizer>();
}

}
