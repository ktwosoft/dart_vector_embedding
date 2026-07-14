cmake_minimum_required(VERSION 3.16)
project(dart_vector_embedding LANGUAGES C CXX)

option(DVE_BUILD_TESTS "Build native regression tests" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Path to vendored llama.cpp
set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/llama.cpp")

# --- llama.cpp, CPU + GPU --------------------------------------------------
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS    OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE         OFF CACHE BOOL "" FORCE)

option(DVE_ENABLE_METAL "Enable Metal on Apple platforms" ON)
option(DVE_ENABLE_CUDA "Enable CUDA when a CUDA compiler is available" ON)
option(DVE_ENABLE_VULKAN "Enable Vulkan when its SDK and SPIR-V headers are available" ON)

if(APPLE)
  set(GGML_METAL ${DVE_ENABLE_METAL} CACHE BOOL "" FORCE)
endif()

if(NOT APPLE AND DVE_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
    message(STATUS "CUDA compiler found; enabling CUDA backend")
  else()
    message(STATUS "CUDA compiler not found; using other available backends")
  endif()
endif()

if(NOT APPLE AND DVE_ENABLE_VULKAN)
  find_package(Vulkan QUIET COMPONENTS glslc)
  find_package(SPIRV-Headers CONFIG QUIET)
  if(Vulkan_FOUND AND Vulkan_GLSLC_EXECUTABLE AND "${SPIRV-Headers_FOUND}")
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
    message(STATUS "Vulkan SDK found; enabling Vulkan backend")
  else()
    message(STATUS "Complete Vulkan SDK not found; using other available backends")
  endif()
endif()

if(EXISTS ${LLAMA_CPP_DIR}/CMakeLists.txt)
  add_subdirectory(${LLAMA_CPP_DIR} llama.cpp)
endif()

# --- our wrapper -----------------------------------------------------------
add_library(dart_vector_embedding SHARED
  dart_vector_embedding_native.cpp
  llama_embedding_engine.cpp
  shared_model.cpp
)

if(EXISTS ${LLAMA_CPP_DIR})
  target_link_libraries(dart_vector_embedding PRIVATE llama)
  target_include_directories(dart_vector_embedding PRIVATE
    ${LLAMA_CPP_DIR}/include
    ${LLAMA_CPP_DIR}/common)
endif()

if(NOT MSVC)
  target_compile_options(dart_vector_embedding PRIVATE -O3)
  find_package(Threads REQUIRED)
  target_link_libraries(dart_vector_embedding PRIVATE Threads::Threads)
endif()

if(WIN32)
  set(DVE_LIBRARY_PREFIX "")
else()
  set(DVE_LIBRARY_PREFIX "lib")
endif()

if(NOT DEFINED DVE_OUTPUT_DIR)
  set(DVE_OUTPUT_DIR "${CMAKE_SOURCE_DIR}/../build")
endif()

set_target_properties(dart_vector_embedding PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${DVE_OUTPUT_DIR}"
  RUNTIME_OUTPUT_DIRECTORY "${DVE_OUTPUT_DIR}"
  LIBRARY_OUTPUT_DIRECTORY_RELEASE "${DVE_OUTPUT_DIR}"
  RUNTIME_OUTPUT_DIRECTORY_RELEASE "${DVE_OUTPUT_DIR}"
  OUTPUT_NAME "dart_vector_embedding"
  PREFIX "${DVE_LIBRARY_PREFIX}"
)

if(DVE_BUILD_TESTS)
  add_executable(dve_reentrant_close_test
    ../test/native/reentrant_close_test.cpp
  )
  target_include_directories(dve_reentrant_close_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(dve_reentrant_close_test PRIVATE
    dart_vector_embedding
  )
endif()
