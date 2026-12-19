# The adapter against NeuralAmpModelerCore's own A2 implementation.
#
#   make check CORE=/path/to/NeuralAmpModelerCore NAM=/path/to/capture.nam
#   make check ... TARGET=cortex-a76          # another engine (default: simd)
#   make check ... CXXFLAGS=-DNAM_SAMPLE_FLOAT # core built for float samples
#   make check-constant CORE=/path/to/NeuralAmpModelerCore # SIMD, bundled captures
#   make bench-constant CORE=/path/to/NeuralAmpModelerCore
#
# NAM is an A2 capture as TONE3000 distributes it; LITE_NAMB and FULL_NAMB are
# the same capture's two models (default: the deluxe capture in test/captures,
# whose .nam is in the nam-wasm repository).

ROOT      := ../../..
TARGET    ?= simd
CC        ?= cc
CXX       ?= c++
CFLAGS    ?= -O2
CXXFLAGS  ?=
LITE      := $(ROOT)/engines/$(TARGET)/a2lite
FULL      := $(ROOT)/engines/$(TARGET)/a2full
LITE_NAMB ?= $(ROOT)/test/captures/deluxe-a2lite.namb
FULL_NAMB ?= $(ROOT)/test/captures/deluxe-a2full.namb
DI        := $(ROOT)/test/golden_input.raw
ADAPTER   ?= ../a2_engine_dsp.cpp

INCLUDES  = -I.. -I$(LITE) -I$(FULL) -I$(ROOT)/namb -I$(CORE) -I$(CORE)/Dependencies/eigen \
            -I$(CORE)/Dependencies/nlohmann
CORE_SRC  = $(wildcard $(CORE)/NAM/*.cpp $(CORE)/NAM/*/*.cpp $(CORE)/NAM/*/*/*.cpp)

check: objects
	@test -f "$(NAM)" || { echo "set NAM to an A2 capture (.nam)"; exit 1; }
	$(CXX) -std=c++20 -O2 $(CXXFLAGS) -DNAM_ENABLE_A2_FAST $(INCLUDES) adapter_test.cpp $(ADAPTER) \
	    $(CORE_SRC) build/nam_a2lite.o build/nam_a2full.o build/namb_reader.o -o build/adapter_test
	@./build/adapter_test "$(NAM)" $(LITE_NAMB) $(FULL_NAMB) $(DI)

objects: FORCE
	@test -f "$(CORE)/NAM/dsp.h" || { echo "set CORE to a NeuralAmpModelerCore checkout"; exit 1; }
	@mkdir -p build
	$(CC) $(CFLAGS) -I$(LITE) -c $(LITE)/nam_a2lite.c -o build/nam_a2lite.o
	$(CC) $(CFLAGS) -I$(FULL) -c $(FULL)/nam_a2full.c -o build/nam_a2full.o
	$(CC) $(CFLAGS) -c $(ROOT)/namb/namb_reader.c -o build/namb_reader.o

build/constant_input: objects
	$(CXX) -std=c++20 -O2 $(CXXFLAGS) $(INCLUDES) constant_input.cpp $(ADAPTER) $(CORE)/NAM/dsp.cpp \
	    build/nam_a2lite.o build/nam_a2full.o build/namb_reader.o -o $@

check-constant: build/constant_input
	@./build/constant_input check $(ROOT)/test

bench-constant: build/constant_input
	@./build/constant_input bench $(ROOT)/test

clean:
	rm -rf build

FORCE:
.PHONY: objects check check-constant bench-constant clean FORCE
