# Accuracy test: the engines of one target against the reference model.
#
#   make check                        # Cortex-A76 engines (default)
#   make check TARGET=cortex-m7       # Cortex-M7 engines (C tiles on a host)
#   make check TARGET=cortex-m7 TUNE=-b16
#   make check V=1                    # print every check, not only failures
#   make check-reference              # the reference model against NeuralAmpModelerCore
#   make check-all                    # check-reference, then every engine in engines/
#   make check-wasm                   # the SIMD engines as WebAssembly simd128, under Node
#                                     # (needs emcc and node)
#
# An engine is a directory holding nam_a2lite.{c,h} or nam_a2full.{c,h}. To
# test one that is not under engines/, point LITE and FULL at it:
#   make check LITE=/path/to/a2lite FULL=/path/to/a2full
#
# Extra compiler settings go in DEFS, e.g. DEFS="-DNAM_A2LITE_MAX_BUFFER_SIZE=16".

CC      ?= cc
CFLAGS  ?= -O2
DEFS    ?=
TARGET  ?= cortex-a76
TUNE    ?=
ROOT    := ../..
ENGINES := $(ROOT)/engines/$(TARGET)

# The engine directory of a model: the tuned one if it exists.
engine = $(firstword $(wildcard $(ENGINES)/$(1)$(TUNE)) $(ENGINES)/$(1))
LITE ?= $(call engine,a2lite)
FULL ?= $(call engine,a2full)

REFERENCE := $(ROOT)/reference
NAMB      := $(ROOT)/namb
DI        := $(ROOT)/test/golden_input.raw
CAPTURES  := $(sort $(wildcard $(ROOT)/test/captures/*.namb))

SOURCES := accuracy.c a2_reference_f32.c $(REFERENCE)/a2_reference.c $(NAMB)/namb_reader.c $(LITE)/nam_a2lite.c $(FULL)/nam_a2full.c
HEADERS := a2_reference_f32.h $(REFERENCE)/a2_reference.h $(NAMB)/namb_reader.h $(LITE)/nam_a2lite.h $(FULL)/nam_a2full.h

out := build

# The reference and the harness are built without -ffast-math whatever CFLAGS
# says; only the engines take CFLAGS and DEFS as given.
$(out)/accuracy: $(SOURCES) $(HEADERS) FORCE
	@mkdir -p $(out)
	$(CC) -O2 $(DEFS) -I$(REFERENCE) -I$(NAMB) -I$(LITE) -I$(FULL) -c accuracy.c -o $(out)/accuracy.o
	$(CC) -O2 -I$(REFERENCE) -c $(REFERENCE)/a2_reference.c -o $(out)/a2_reference.o
	$(CC) -O2 -ffp-contract=off -I$(REFERENCE) -c a2_reference_f32.c -o $(out)/a2_reference_f32.o
	$(CC) -O2 -I$(NAMB) -c $(NAMB)/namb_reader.c -o $(out)/namb_reader.o
	$(CC) $(CFLAGS) $(DEFS) -I$(LITE) -c $(LITE)/nam_a2lite.c -o $(out)/nam_a2lite.o
	$(CC) $(CFLAGS) $(DEFS) -I$(FULL) -c $(FULL)/nam_a2full.c -o $(out)/nam_a2full.o
	$(CC) $(out)/accuracy.o $(out)/a2_reference.o $(out)/a2_reference_f32.o $(out)/namb_reader.o $(out)/nam_a2lite.o $(out)/nam_a2full.o -lm -o $@

check: $(out)/accuracy
	@./$< $(if $(V),-v) $(DI) $(CAPTURES)

check-reference: $(out)/accuracy
	@./$< --reference $(DI) $(ROOT)/weights/a2lite.namb $(ROOT)/test/golden_a2lite_output.raw
	@./$< --reference $(DI) $(ROOT)/weights/a2full.namb $(ROOT)/test/golden_a2full_output.raw

# Give each check its own objects and log so make -j can run engines in parallel.
# Each configuration still waits for the reference check to pass.
targets := $(notdir $(wildcard $(ROOT)/engines/*))
variants := $(foreach t,$(targets),$(t) $(if $(wildcard $(ROOT)/engines/$(t)/*-b16),$(t)-b16))
checks := $(foreach v,$(variants),$(v)-default $(v)-small)

check-all: check-reference $(checks)
	@cat $(foreach c,$(checks),build/$(c)/out.txt)

.PHONY: $(checks)
$(checks): check-reference
	@mkdir -p build/$@
	@set -e; variant=$@; variant=$${variant%-*}; \
	target=$${variant%-b16}; tune=$${variant#$$target}; \
	defs=""; label="$$variant"; \
	if [ "$@" = "$$variant-small" ]; then \
	  defs="-DNAM_A2LITE_MAX_BUFFER_SIZE=16 -DNAM_A2FULL_MAX_BUFFER_SIZE=16"; \
	  label="$$label, largest block 16"; \
	fi; \
	log=build/$@/out.txt; \
	echo "== $$label" > $$log; \
	$(MAKE) -s check out=build/$@ TARGET=$$target TUNE=$$tune DEFS="$$defs" >> $$log 2>&1 || \
	  { cat $$log; exit 1; }; \
	echo "$$label passed" >&2

# WebAssembly: the same harness and files, compiled by Emscripten and run by
# Node with access to the file system.
EMCC      ?= emcc
NODE      ?= node
WASM_LITE := $(ROOT)/engines/simd/a2lite
WASM_FULL := $(ROOT)/engines/simd/a2full
check-wasm:
	@mkdir -p build
	$(EMCC) -O2 -msimd128 $(DEFS) -sNODERAWFS=1 -sALLOW_MEMORY_GROWTH=1 -I. -I$(REFERENCE) -I$(NAMB) \
	    -I$(WASM_LITE) -I$(WASM_FULL) accuracy.c a2_reference_f32.c $(REFERENCE)/a2_reference.c \
	    $(NAMB)/namb_reader.c $(WASM_LITE)/nam_a2lite.c $(WASM_FULL)/nam_a2full.c -o build/accuracy.js
	@$(NODE) build/accuracy.js $(if $(V),-v) $(DI) $(CAPTURES)

clean:
	rm -rf build

FORCE:
.PHONY: check check-reference check-all check-wasm clean FORCE
