cmake_minimum_required(VERSION 3.18)
project(klfield LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP)

# --- CPU backend (always built) ---------------------------------------------
pybind11_add_module(_cpu ${CMAKE_CURRENT_SOURCE_DIR}/src/klfield/_core/cpu.cpp)
target_include_directories(_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/klfield/_core)
target_compile_options(_cpu PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-O3>)
if(OpenMP_CXX_FOUND)
  target_link_libraries(_cpu PRIVATE OpenMP::OpenMP_CXX)
endif()
install(TARGETS _cpu LIBRARY DESTINATION klfield)

# The GPU backend is not compiled here: klfield/gpu.py compiles _core/kernels.hpp
# at runtime with NVRTC through CuPy (pip install klfield[cuda]), so no CUDA
# toolkit is needed at install time.
