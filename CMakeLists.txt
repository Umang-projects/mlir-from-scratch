cmake_minimum_required(VERSION 3.20)
project(mlir-from-scratch LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 17)

find_package(MLIR REQUIRED CONFIG
  PATHS /workspace/llvm-project/build/lib/cmake/mlir)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${LLVM_INCLUDE_DIRS})
include_directories(/workspace/llvm-project/mlir/examples/toy/Ch3/include)
include_directories(/workspace/llvm-project/build/tools/mlir/examples/toy/Ch3/include)

add_subdirectory(passes)
