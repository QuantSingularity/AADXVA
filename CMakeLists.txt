cmake_minimum_required(VERSION 3.16)
project(AADXVA VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

include_directories(${CMAKE_SOURCE_DIR}/include)

add_executable(aadxva_demo apps/main.cpp)

enable_testing()
add_executable(test_aad tests/test_aad.cpp)
add_executable(test_sensitivities tests/test_sensitivities.cpp)
add_executable(test_mva tests/test_mva.cpp)
add_executable(test_integration tests/test_integration.cpp)

add_test(NAME AadCore COMMAND test_aad)
add_test(NAME AdjointSensitivities COMMAND test_sensitivities)
add_test(NAME MvaByAad COMMAND test_mva)
add_test(NAME FullIntegration COMMAND test_integration)

option(AADXVA_BUILD_PYTHON "Build pybind11 Python bindings" OFF)
if(AADXVA_BUILD_PYTHON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(aadxva_py python/bindings.cpp)
endif()
