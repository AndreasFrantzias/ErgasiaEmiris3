CXX      = g++
# EIGEN_INC: extra include flag if eigen3 is not visible to pkg-config, e.g. make EIGEN_INC=-I/path/to/eigen
EIGEN_INC ?=
# OpenCV: use opencv4 if pkg-config knows it, otherwise opencv5
OPENCV   := $(shell pkg-config --exists opencv4 && echo opencv4 || echo opencv5)
CXXFLAGS = -std=c++17 -O2 -Wall -fopenmp -I. -Iinclude -Iinclude/image_search \
           $(shell pkg-config --cflags $(OPENCV)) \
           $(shell pkg-config --cflags eigen3 2>/dev/null) $(EIGEN_INC)
LDLIBS   = -fopenmp $(shell pkg-config --libs $(OPENCV))

SRCS = $(wildcard src/*.cpp)
OBJS = $(patsubst src/%.cpp,build/%.o,$(SRCS))

all: verify

verify: $(OBJS)
	$(CXX) $^ -o $@ $(LDLIBS)

build/%.o: src/%.cpp | build
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

build:
	mkdir -p build

test: tests/test_cache.cpp src/cache.cpp | build
	$(CXX) -std=c++17 -Wall -Iinclude $^ -o build/test_cache && ./build/test_cache

clean:
	rm -rf build verify

-include $(wildcard build/*.d)

.PHONY: all clean test
