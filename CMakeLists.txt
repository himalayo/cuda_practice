cmake_minimum_required(VERSION 4.1)
project(cuda_practice CUDA)

set(CMAKE_CUDA_STANDARD 20)

add_executable(cuda_practice main.cu
        moving_average.cu
        moving_average.cuh
        convolution.cu
        convolution.cuh
        utils.cu
        utils.cuh)

set_target_properties(cuda_practice PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)

set_property(TARGET cuda_practice PROPERTY CUDA_ARCHITECTURES native)
