add_library(klan_core STATIC)

target_sources(klan_core
    PRIVATE
        src/manager.cpp
        src/vocabulary/concept.cpp
        src/vocabulary/word.cpp
        src/vocabulary/phrase.cpp
        src/vocabulary/word_vocabulary.cpp
        src/vocabulary/phrase_vocabulary.cpp
        src/morphology/morph_attribute.cpp
        src/morphology/morph_type.cpp
        src/morphology/paradigm.cpp
        src/morphology/morph_table.cpp
        src/lemmatizer/ilemmatizer.cpp
        src/lemmatizer/builtin_lemmatizer.cpp
        src/text/analysis.cpp
        src/engine/engine.cpp
        src/engine/analysis_result.cpp
        src/semantic/term_statistics.cpp
        src/semantic/theme.cpp
        src/semantic/theme_list.cpp
        src/semantic/theme_condition.cpp
        src/semantic/synset.cpp
        src/semantic/syn_relation.cpp
        src/persist/serializer.cpp
)

# Conditionally add Dialing lemmatizer
if(KLAN_USE_DIALING)
    target_sources(klan_core PRIVATE src/lemmatizer/dialing_lemmatizer.cpp)
    target_compile_definitions(klan_core PUBLIC KLAN_HAS_DIALING=1)
endif()

target_include_directories(klan_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_features(klan_core PUBLIC cxx_std_20)

if(KLAN_USE_DIALING)
    target_link_libraries(klan_core PUBLIC klan_dialing)
endif()
