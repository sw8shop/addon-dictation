# The voice for calls. It is a program of its own because its ggml and the one of whisper.cpp have the same names.
# ZONOS is a checkout of github.com/Zyphra/ZONOS3-Mini with its submodules servers/ggml/ggml and
# third_party/zyphra-textnorm. Only its engine is built.
# The engine can load espeak-ng, only when ZONOS3_ESPEAK_NG_LIBRARY names it. It is GPL-3.0, so the package must
# never contain it.
cmake_minimum_required(VERSION 3.21)
project(sw8shop-voice CXX C)
set(CMAKE_CXX_STANDARD 20)
set(BUILD_SHARED_LIBS OFF)
set(GGML_NATIVE OFF)
add_subdirectory(${ZONOS}/servers/ggml zonos EXCLUDE_FROM_ALL)
add_executable(sw8shop-voice main.cpp)
target_include_directories(sw8shop-voice PRIVATE ${ZONOS}/servers/ggml/src)
target_link_libraries(sw8shop-voice PRIVATE zonos3 zonos3-audio)
if (WIN32)
    # Its macros min and max break those of C++.
    target_compile_definitions(sw8shop-voice PRIVATE NOMINMAX)
    # A computer without a graphics chip has no vulkan-1.dll, and Windows would not start the program.
    target_link_libraries(sw8shop-voice PRIVATE delayimp)
    target_link_options(sw8shop-voice PRIVATE /DELAYLOAD:vulkan-1.dll)
endif()
