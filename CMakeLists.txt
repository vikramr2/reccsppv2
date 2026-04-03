cmake_minimum_required(VERSION 3.15)
project(reccs_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(OpenMP REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 REQUIRED HINTS "${PYBIND11_CMAKE_DIR}")

# ---------------------------------------------------------------------------
# VieCut / tlx (header-only algorithms + tlx static lib)
# ---------------------------------------------------------------------------
set(VIECUT_DIR "${CMAKE_SOURCE_DIR}/extlib/VieCut")
set(TLX_DIR    "${VIECUT_DIR}/extlib/tlx")

# Build tlx as a static library (it is not header-only)
add_subdirectory(${TLX_DIR} ${CMAKE_BINARY_DIR}/tlx EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# RECCS Python extension
# ---------------------------------------------------------------------------
pybind11_add_module(reccs_cpp
    lib/reccs_bindings.cpp
)

target_include_directories(reccs_cpp PRIVATE
    # Our own lib headers
    ${CMAKE_SOURCE_DIR}/lib

    # VieCut algorithm headers (both from project root and from VieCut/lib)
    ${CMAKE_SOURCE_DIR}           # for "extlib/VieCut/lib/..." paths in mincut.h
    ${VIECUT_DIR}/lib             # for bare VieCut header includes

    # VieCut external dependencies
    ${TLX_DIR}
    ${VIECUT_DIR}/extlib/growt
)

target_link_libraries(reccs_cpp PRIVATE
    OpenMP::OpenMP_CXX
    tlx
)

target_compile_options(reccs_cpp PRIVATE
    -O3
    -march=native
    -DNDEBUG
    # Suppress warnings from VieCut headers
    -Wno-unused-parameter
    -Wno-sign-compare
)

# Needed by VieCut's configuration.h to locate its data directory
target_compile_definitions(reccs_cpp PRIVATE
    VIECUT_PATH="${VIECUT_DIR}"
)

# ---------------------------------------------------------------------------
# Install: put the .so next to the Python source for easy import
# ---------------------------------------------------------------------------
install(TARGETS reccs_cpp
        LIBRARY DESTINATION ${CMAKE_SOURCE_DIR})

message(STATUS "Build type:    ${CMAKE_BUILD_TYPE}")
message(STATUS "Python:        ${Python3_EXECUTABLE}")
message(STATUS "pybind11:      ${pybind11_VERSION}")
message(STATUS "VieCut dir:    ${VIECUT_DIR}")
