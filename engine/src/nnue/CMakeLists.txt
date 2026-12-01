# Network release; the local file is named after the version so a new release is downloaded.
set(NNUE_VERSION "v0.3.1-v9-sb120")
set(NNUE_URL "https://github.com/pauxav06/chepp_NNUE/releases/download/${NNUE_VERSION}/weights.net")
set(NNUE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/weights-${NNUE_VERSION}.net")

if(NOT EXISTS "${NNUE_FILE}")
    message(STATUS "Downloading NNUE network...")
    file(DOWNLOAD
            "${NNUE_URL}"
            "${NNUE_FILE}"
            SHOW_PROGRESS
            STATUS download_status
            LOG log_download
            TLS_VERIFY ON
    )
    list(GET download_status 0 status_code)
    if(NOT status_code EQUAL 0)
        message(FATAL_ERROR "Failed to download NNUE: ${log_download}")
    endif()
endif()

add_library(ChePP_nnue_core INTERFACE)

embed_bin(TARGET ChePP_nnue_core NAME weights BIN ${NNUE_FILE} DIR ${CMAKE_CURRENT_BINARY_DIR} QUALIFIER "")
target_include_directories(ChePP_nnue_core INTERFACE include)
target_include_directories(ChePP_nnue_core INTERFACE .)

add_library(ChePP_nnue STATIC
        layer.cpp
        utils.cpp
        accumulator.cpp
        relu.cpp
        affine.cpp
        pairwise.cpp
        sqr_relu.cpp
        nnue.cpp
)
target_link_libraries(ChePP_nnue PRIVATE compat options warnings optimization noexcept hwy)
target_link_libraries(ChePP_nnue PUBLIC ChePP_core ChePP_nnue_core)
