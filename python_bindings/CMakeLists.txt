# Phase 27: qre_native, the C++ engine as a Python extension (pybind11), built by scikit-build-core.
#   pip install ./python_bindings          (from a checkout; wheels are built in CI)
cmake_minimum_required(VERSION 3.20)
project(qre_native LANGUAGES CXX)

# the engine is header-only: reuse its CMake target, without its tests, apps or experiments
set(QRE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(QRE_BUILD_APPS OFF CACHE BOOL "" FORCE)
set(QRE_BUILD_EXPERIMENTS OFF CACHE BOOL "" FORCE)
set(QRE_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../cpp qre_engine EXCLUDE_FROM_ALL)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_core MODULE src/bindings.cpp)
target_link_libraries(_core PRIVATE qre qre_warnings)
target_compile_definitions(_core PRIVATE QRE_NATIVE_VERSION="${SKBUILD_PROJECT_VERSION}")
install(TARGETS _core DESTINATION qre_native)
