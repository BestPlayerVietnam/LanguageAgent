# Dialing morphological library — C++ wrapper (no COM)
# Builds the existing IISLemmatizer sources into a static library

if(NOT IS_DIRECTORY "${KLAN_DIALING_SOURCE}/inc" OR NOT IS_DIRECTORY "${KLAN_DIALING_SOURCE}/src")
    message(FATAL_ERROR "Set KLAN_DIALING_SOURCE to the external Dialing morph directory containing inc and src")
endif()
set(DIALING_SRC_DIR "${KLAN_DIALING_SOURCE}")

add_library(klan_dialing STATIC
    "${DIALING_SRC_DIR}/src/dialing/Grammar.cpp"
    "${DIALING_SRC_DIR}/src/dialing/Lemma.cpp"
    "${DIALING_SRC_DIR}/src/dialing/MorphDict.cpp"
    "${DIALING_SRC_DIR}/src/dialing/MorphForm.cpp"
    "${DIALING_SRC_DIR}/src/dialing/MorphTag.cpp"
    "${DIALING_SRC_DIR}/src/dialing/MorphTagIO.cpp"
    "${DIALING_SRC_DIR}/src/dialing/Paradigm.cpp"
    "${DIALING_SRC_DIR}/src/dialing/io/MrdFile.cpp"
    "${DIALING_SRC_DIR}/src/dialing/io/TabFile.cpp"
    "${DIALING_SRC_DIR}/src/morph/ioutils.cpp"
    "${DIALING_SRC_DIR}/src/morph/SimpleAnalyzer.cpp"
    "${DIALING_SRC_DIR}/src/morph/WordForm.cpp"
    "${DIALING_SRC_DIR}/src/morph/WordFormIO.cpp"
)

target_include_directories(klan_dialing
    PUBLIC
        "${DIALING_SRC_DIR}/inc"
)

target_compile_features(klan_dialing PUBLIC cxx_std_20)

find_package(ICU REQUIRED COMPONENTS uc i18n data io)
target_link_libraries(klan_dialing PUBLIC ICU::uc ICU::i18n ICU::data ICU::io)

# Suppress warnings in legacy code
if(MSVC)
    target_compile_options(klan_dialing PRIVATE /W0)
endif()
