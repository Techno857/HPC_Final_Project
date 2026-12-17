.RECIPEPREFIX := >

CXX := g++
NVCC := nvcc
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra
SSL_FLAGS := $(shell pkg-config --cflags --libs openssl)

.PHONY: all clean

all: build/sequential build/openmp build/cuda

build:
>mkdir -p build

build/sequential: src/sequential.cpp src/benchmark.hpp | build
>$(CXX) $(CXXFLAGS) $< -o $@ $(SSL_FLAGS)

build/openmp: src/openmp.cpp src/benchmark.hpp | build
>$(CXX) $(CXXFLAGS) -fopenmp $< -o $@ $(SSL_FLAGS)

build/cuda: src/cuda_benchmark.cu src/benchmark.hpp | build
>$(NVCC) -std=c++17 -O3 -arch=native $< -o $@ $(SSL_FLAGS)

clean:
>rm -rf build
