CXX      = g++
# EIGEN_INC: extra include flag if eigen3 is not visible to pkg-config, e.g. make EIGEN_INC=-I/path/to/eigen
EIGEN_INC ?=
# OpenCV: use opencv4 if pkg-config knows it, otherwise opencv5
OPENCV   := $(shell pkg-config --exists opencv4 && echo opencv4 || echo opencv5)
CXXFLAGS = -std=c++17 -O2 -Wall -I. -Iinclude -Iinclude/image_search \
           $(shell pkg-config --cflags $(OPENCV)) \
           $(shell pkg-config --cflags eigen3 2>/dev/null) $(EIGEN_INC)
LDLIBS   = $(shell pkg-config --libs $(OPENCV))

# shared objects (everything except the two entry points)
SHARED_SRCS = src/cache.cpp        \
              src/dataset_loader.cpp \
              src/hypercube.cpp    \
              src/imgutils.cpp     \
              src/ivfflat.cpp      \
              src/ivfpq.cpp        \
              src/kmeans.cpp       \
              src/lsh.cpp          \
              src/parse_args.cpp   \
              src/pipeline.cpp     \
              src/search.cpp       \
              src/split.cpp        \
              src/lowe.cpp         \
              src/dlt.cpp          \
              src/ransac.cpp       \
              src/rerank.cpp

SHARED_OBJS = $(patsubst src/%.cpp,build/%.o,$(SHARED_SRCS))

all: search verify

search: $(SHARED_OBJS) build/main.o
	$(CXX) $^ -o $@ $(LDLIBS)

verify: $(SHARED_OBJS) build/verify_main.o
	$(CXX) $^ -o $@ $(LDLIBS)

build/%.o: src/%.cpp | build
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

build:
	mkdir -p build

test: tests/test_cache.cpp src/cache.cpp | build
	$(CXX) -std=c++17 -Wall -Iinclude $^ -o build/test_cache && ./build/test_cache

clean:
	rm -rf build search verify

-include $(wildcard build/*.d)

.PHONY: all clean test
