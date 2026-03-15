cmake_minimum_required(VERSION 3.10)
project(miniml LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler-specific flags
if(MSVC)
    add_compile_options(/W4 /GR- /EHs-c-)
    add_definitions(-D_CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -fno-exceptions -fno-rtti)
endif()

# All examples link against nothing — miniml.h is header-only.
# Just need to know where the header is.
set(MINIML_HEADER ${CMAKE_SOURCE_DIR}/miniml.h)

function(add_example name)
    add_executable(${name} examples/${name}.cpp)
    target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR})
    set_target_properties(${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
endfunction()

add_example(xor)
add_example(regression)
add_example(classify)
add_example(autoencoder)
add_example(grad_check)
add_example(srgb)
add_example(srgb_hybrid)
add_example(conv_test)
add_example(conv_edges)
add_example(conv_digits)
add_example(quantize_test)
add_example(serialize_test)
