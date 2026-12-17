# ==============================================================================
# Source style checks
# ==============================================================================

if(NOT DEFINED NCNN_MOE_SOURCE_DIR)
    message(FATAL_ERROR "NCNN_MOE_SOURCE_DIR is required")
endif()

get_filename_component(NCNN_MOE_SOURCE_DIR "${NCNN_MOE_SOURCE_DIR}" ABSOLUTE)

file(GLOB_RECURSE NCNN_MOE_STYLE_FILES
    LIST_DIRECTORIES false
    "${NCNN_MOE_SOURCE_DIR}/include/*.h"
    "${NCNN_MOE_SOURCE_DIR}/include/*.hpp"
    "${NCNN_MOE_SOURCE_DIR}/src/*.h"
    "${NCNN_MOE_SOURCE_DIR}/src/*.hpp"
    "${NCNN_MOE_SOURCE_DIR}/src/*.cpp"
    "${NCNN_MOE_SOURCE_DIR}/tests/*.h"
    "${NCNN_MOE_SOURCE_DIR}/tests/*.hpp"
    "${NCNN_MOE_SOURCE_DIR}/tests/*.cpp"
    "${NCNN_MOE_SOURCE_DIR}/examples/*.h"
    "${NCNN_MOE_SOURCE_DIR}/examples/*.hpp"
    "${NCNN_MOE_SOURCE_DIR}/examples/*.cpp"
)

if(NOT NCNN_MOE_STYLE_FILES)
    message(FATAL_ERROR "No C++ source files found in ${NCNN_MOE_SOURCE_DIR}")
endif()

set(NCNN_MOE_STYLE_ERRORS "")

# --- Source policy ------------------------------------------------------------
# These regex checks do not parse C++ or resolve transitive includes.
foreach(SOURCE_FILE IN LISTS NCNN_MOE_STYLE_FILES)
    file(READ "${SOURCE_FILE}" NCNN_MOE_BOM_HEX LIMIT 3 HEX)
    if(NCNN_MOE_BOM_HEX STREQUAL "efbbbf")
        string(APPEND NCNN_MOE_STYLE_ERRORS "${RELATIVE_FILE}: UTF-8 BOM is not allowed\n")
    endif()
    file(READ "${SOURCE_FILE}" SOURCE_TEXT)
    # Normalize CRLF for line-anchored checks without rewriting source files.
    string(REPLACE "\r\n" "\n" SOURCE_TEXT "${SOURCE_TEXT}")
    file(RELATIVE_PATH RELATIVE_FILE "${NCNN_MOE_SOURCE_DIR}" "${SOURCE_FILE}")

    string(REGEX MATCHALL "(^|\n)[ \t]*#[ \t]*include[ \t]*[<\"][^>\"]+[>\"]" INCLUDE_DIRECTIVES "${SOURCE_TEXT}")
    foreach(INCLUDE_DIRECTIVE IN LISTS INCLUDE_DIRECTIVES)
        if(RELATIVE_FILE MATCHES "^include/" AND INCLUDE_DIRECTIVE MATCHES "[<\"]((src/)?(engine|graph|kernels|models|storage|backends)/|\\.\\./)")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: public headers must not include runtime internals\n")
        elseif(RELATIVE_FILE MATCHES "^src/models/" AND INCLUDE_DIRECTIVE MATCHES "[<\"](src/|\\.\\./)?(engine|graph|backends)/")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: model adapters must not include execution or backend internals\n")
        elseif(RELATIVE_FILE MATCHES "^src/backends/"
               AND INCLUDE_DIRECTIVE MATCHES "[<\"]((\\.\\./)*(src/)?models/|ncnn/moe/modeladapter\\.h)")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: backend code must not include model adapters\n")
        elseif(RELATIVE_FILE MATCHES "^src/graph/(graph|layerplan)\\.h$"
               AND INCLUDE_DIRECTIVE MATCHES "[<\"]((\\.\\./)*(src/)?(backends|engine|kernels|models)/[^>\"]+|((\\.\\./)*(src/)?graph/)?compiledoperator\\.h)[>\"]")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: graph foundation headers must not include backend or execution implementations\n")
        elseif(RELATIVE_FILE MATCHES "^src/kernels/cpu/"
               AND INCLUDE_DIRECTIVE MATCHES "[<\"]((\\.\\./)*(src/)?(backends|models|graph)/[^>\"]+)[>\"]")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: CPU kernel implementations must not include backend, model, or graph internals\n")
        elseif(RELATIVE_FILE MATCHES "^src/(engine|graph)/"
               AND INCLUDE_DIRECTIVE MATCHES "<(allocator|cpu|layer|layer_type|mat|net|option|platform)\\.h>")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: engine and graph files must not include ncnn headers directly\n")
        endif()
    endforeach()

    if(SOURCE_TEXT MATCHES "namespace[ \t]*\\{")
        string(APPEND NCNN_MOE_STYLE_ERRORS "${RELATIVE_FILE}: anonymous namespace is not allowed\n")
    endif()
    if(SOURCE_TEXT MATCHES "namespace[ \t]+(detail|internal)([ \t]*\\{|[ \t]*:)")
        string(APPEND NCNN_MOE_STYLE_ERRORS "${RELATIVE_FILE}: auxiliary namespace is not allowed\n")
    endif()
    if(SOURCE_TEXT MATCHES "namespace[ \t]+ncnn::moe")
        string(APPEND NCNN_MOE_STYLE_ERRORS "${RELATIVE_FILE}: use explicit nested ncnn/moe namespaces\n")
    endif()
    string(REGEX MATCHALL "namespace[ \t]+[A-Za-z_][A-Za-z0-9_]*" NAMESPACE_DECLARATIONS "${SOURCE_TEXT}")
    foreach(NAMESPACE_DECLARATION IN LISTS NAMESPACE_DECLARATIONS)
        string(REGEX REPLACE "namespace[ \t]+" "" NAMESPACE_NAME "${NAMESPACE_DECLARATION}")
        if(NOT NAMESPACE_NAME STREQUAL "ncnn" AND NOT NAMESPACE_NAME STREQUAL "moe")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: project symbols must use the explicit ncnn/moe namespace nesting\n")
        endif()
    endforeach()

    if(SOURCE_TEXT MATCHES "#pragma[ \t]+once")
        string(APPEND NCNN_MOE_STYLE_ERRORS "${RELATIVE_FILE}: use an include guard instead of pragma once\n")
    endif()
    if(SOURCE_TEXT MATCHES "R[ \t]+\"[A-Za-z0-9_]*\\(")
        string(APPEND NCNN_MOE_STYLE_ERRORS "${RELATIVE_FILE}: malformed raw string literal\n")
    endif()
    if(SOURCE_TEXT MATCHES "(^|[^A-Za-z0-9_])(1[uUlL]*|UINT(32|64)_C\\(1\\))[ \t]*<<[ \t]*[0-9]+")
        string(APPEND NCNN_MOE_STYLE_ERRORS
            "${RELATIVE_FILE}: name bitmap positions with NCNN_MOE_*_BIT macros\n")
    endif()

    # Allow clang-format to place a pure virtual '= 0;' on its own line.
    string(REGEX REPLACE "\n[ \t]+= 0;" "" ASSIGNMENT_CHECK_TEXT "${SOURCE_TEXT}")
    if(ASSIGNMENT_CHECK_TEXT MATCHES "\n[ \t]+(=|\\+=|-=|\\*=|/=|%=|&=|\\|=|\\^=)[ \t]+")
        string(APPEND NCNN_MOE_STYLE_ERRORS
            "${RELATIVE_FILE}: keep an assignment operator with its left-hand side\n")
    endif()
    if(SOURCE_TEXT MATCHES "\n[ \t]+(\\.|->)[A-Za-z_]")
        string(APPEND NCNN_MOE_STYLE_ERRORS
            "${RELATIVE_FILE}: keep chained member access with the preceding expression\n")
    endif()
    if(SOURCE_TEXT MATCHES "\\}[ \t]+(else|catch)([ \t]|\\()")
        string(APPEND NCNN_MOE_STYLE_ERRORS "${RELATIVE_FILE}: text after a closing brace must start on a new line\n")
    endif()

    set(TEMPLATE_CHECK_TEXT "${SOURCE_TEXT}")
    if(RELATIVE_FILE STREQUAL "src/kernels/qnk.cpp")
        # Isolate scalar OpenMP captures while keeping one QnK math implementation.
        string(REPLACE "template<bool paired>\nstatic void qnk_gemm("
            "static void qnk_gemm(" TEMPLATE_CHECK_TEXT "${TEMPLATE_CHECK_TEXT}")
    endif()
    if(NOT (RELATIVE_FILE STREQUAL "include/ncnn/moe/result.h"
            OR RELATIVE_FILE STREQUAL "include/ncnn/moe/compat.h")
       AND TEMPLATE_CHECK_TEXT MATCHES "template[ \t]*<")
        string(APPEND NCNN_MOE_STYLE_ERRORS "${RELATIVE_FILE}: avoid templates when a concrete implementation is sufficient\n")
    endif()

    string(FIND "${SOURCE_TEXT}" "namespace ncnn" NCNN_MOE_NS_POS)
    if(NOT NCNN_MOE_NS_POS EQUAL -1)
        string(SUBSTRING "${SOURCE_TEXT}" ${NCNN_MOE_NS_POS} -1 NCNN_MOE_AFTER_NS_TEXT)
        if(NCNN_MOE_AFTER_NS_TEXT MATCHES "(^|\n)[ \t]*#[ \t]*define[ \t]+")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: #define directives must appear before namespace ncnn\n")
        endif()
    endif()

    if(RELATIVE_FILE MATCHES "^src/")
        if(SOURCE_TEXT MATCHES "std::lock_guard[ \t]*<")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: use explicit lock()/unlock() instead of std::lock_guard\n")
        endif()
        if(SOURCE_TEXT MATCHES "(^|\n)[ \t]*(class|struct)[ \t]+(Scoped[A-Z]|[A-Za-z0-9_]*Guard)([^A-Za-z0-9_]|$)")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: avoid Scoped* / *Guard RAII classes; use explicit cleanup\n")
        endif()
        if(SOURCE_TEXT MATCHES "unique_ptr[ \t]*<[ \t]*void")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: avoid unique_ptr<void> scope guards; use explicit cleanup\n")
        endif()
    endif()

    if(SOURCE_TEXT MATCHES "\n[ \t]{8,}(struct|class)[ \t]+[A-Za-z_][A-Za-z0-9_]*[ \t]*(\\{|:|\n)")
        string(APPEND NCNN_MOE_STYLE_ERRORS
            "${RELATIVE_FILE}: do not define struct or class inside a function body\n")
    endif()

    if(RELATIVE_FILE MATCHES "^include/ncnn/moe/(platform|runtime|model|session|scheduler|sampler)\\.h$")
        if(SOURCE_TEXT MATCHES "(ModelPtr|SessionPtr|BatchSchedulerPtr|Result<|std::shared_ptr|std::unique_ptr|std::function|std::future|std::mutex|std::unique_lock|Span<|StringView|Optional<|FilePath)")
            string(APPEND NCNN_MOE_STYLE_ERRORS
                "${RELATIVE_FILE}: public core header must keep the non-RAII C++03+ API\n")
        endif()
    endif()
endforeach()

# --- Formatting ---------------------------------------------------------------
if(NCNN_MOE_STYLE_ERRORS)
    message(FATAL_ERROR "ncnn_moe style violations:\n${NCNN_MOE_STYLE_ERRORS}")
endif()

# ColumnLimit: 0 cannot enforce keeping the first argument on the opening line.
find_package(Python3 3.10 COMPONENTS Interpreter REQUIRED)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${NCNN_MOE_SOURCE_DIR}/cmake/check_format.py"
        --source-dir "${NCNN_MOE_SOURCE_DIR}"
    RESULT_VARIABLE NCNN_MOE_FORMAT_RESULT
)
if(NOT NCNN_MOE_FORMAT_RESULT EQUAL 0)
    message(FATAL_ERROR "ncnn_moe argument placement or clang-format check failed")
endif()
