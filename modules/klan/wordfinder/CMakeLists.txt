add_library(klan_wordfinder STATIC)

target_sources(klan_wordfinder
    PRIVATE
        src/wordfinder.cpp
)

target_include_directories(klan_wordfinder
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(klan_wordfinder
    PUBLIC klan_core
)
