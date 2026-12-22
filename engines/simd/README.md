# simd engine

A2-Lite and A2-Full in C, for whatever the compiler targets:

| Target | Instruction set | Chosen |
|---|---|---|
| AArch64 (Apple Silicon, Linux, Windows on ARM) | NEON | at compile time |
| ARMv7-A with NEON | NEON, with fused multiply-add where the build has VFPv4 | at compile time |
| x86-64 | AVX-512, AVX2 + FMA, AVX, or SSE2 | at run time, per machine |
| WebAssembly with `-msimd128` | simd128 | at compile time |
| anything else | plain C | at compile time |

The API is in the [top-level README](../../README.md#api). The engines need
only `<stdint.h>` and `<string.h>`. Compile a model's `.c` file and include
its header:

```sh
cc -O3 -c engines/simd/a2lite/nam_a2lite.c
cc -O3 -c engines/simd/a2full/nam_a2full.c
```

No flag selects the instruction set, except `-msimd128` for WebAssembly. On
x86-64 one object file holds a kernel for each, and `nam_a2*_init` picks the
best one that the processor and the operating system support.
`nam_a2*_instruction_set()` names the one in use. [AVX-512](#avx-512) needs a
Zen 4, a Sapphire Rapids or a later processor.

## Layout

```
a2lite/nam_a2lite.{c,h}     the A2-Lite engine: 3 channels
a2full/nam_a2full.{c,h}     the A2-Full engine: 8 channels
src/a2_simd_api.h           the structs and functions, for either model
src/a2_simd_engine.h        weights, state, prewarm, and the choice of instruction set
src/a2_simd_kernel.h        the kernel: one block through the 23 layers and the head
```

The two models share `src/`; a model's `.c` and `.h` set the channel count
and the name prefix. `a2_simd_kernel.h` is written against seven vector
operations (`V_LOAD`, `V_MADD`, ...), and `a2_simd_engine.h` includes it once
per instruction set with those operations defined.

## Settings

| Setting | Effect |
|---|---|
| `NAM_A2LITE_MAX_BUFFER_SIZE`, `NAM_A2FULL_MAX_BUFFER_SIZE` | The largest `num_frames` that `process` accepts; default 64. Split larger blocks across calls. |
| `NAM_A2_SIMD_SCALAR` | Build the plain C kernel on any target. |
| `NAM_A2_SIMD_X86_LEVEL` | On x86-64, use nothing above SSE2 (`0`), AVX (`1`) or AVX2 + FMA (`2`). |

## Memory

| Struct | A2-Lite | A2-Full | |
|---|---:|---:|---|
| `nam_a2*_weights_t` | 7.3 KB | 47.4 KB | the capture |
| `nam_a2*_state_t` | 169 KB | 451 KB | each layer's input history, at the default largest block of 64 |
| `nam_a2*_t` | 0.6 KB | 0.6 KB | one block of input and output |

Each frame of `MAX_BUFFER_SIZE` adds 23 frames per channel to the state.

## How the kernel works

Every buffer is planar: each channel is one contiguous run of frames. A vector
holds consecutive frames of one channel, and each lane computes one frame in
the order the reference model does. A layer is computed a tile at a time: a
few vectors of frames go through the whole layer with every channel's
accumulator in a register.

A layer writes its residual into the next layer's history and its activation
into the head's history, so nothing is copied between layers. A history is a
linear buffer written forwards; when it is full, its newest part moves back
to the front.

A block that is not a whole number of vectors is rounded up. The extra frames
are written to a pad that every buffer has, where the next block overwrites
them before anything reads them.

## Tile widths

Vectors of frames per tile in a layer, per instruction set:

| | A2-Lite | A2-Full |
|---|---:|---:|
| NEON, AArch64 | 4 | 2 |
| NEON, ARMv7 | 2 | 1 |
| SSE2, AVX, AVX2 (except below) | 2 | 1 |
| AVX2 + FMA, MSVC | 3 | 2 |
| AVX2 + FMA, Clang except Apple's | 2 or 3 | 1 |
| AVX-512, except MSVC | 4 | 2 |
| AVX-512, MSVC | 4 | 1 |
| simd128 | 2 | 1 |
| plain C | 4 | 2 |

They are set in `a2_simd_engine.h` (`NV_LAYER`). The AArch64 widths are the
fastest measured on an Apple M4 Max. The original x86-64 widths came from
measurements on a Core i5-8500T under MSVC.
`bench/host` times a build.

On MSVC with AVX2, A2-Lite uses three vectors for nine independent
accumulators. When four vectors remain, two pairs avoid a final tile
with only three accumulators. Lite normally prepares a pointer per tap
and channel, and runs 9 to 15 frames as two single vectors. MSVC 19.44 and older
do better with one offset per tap and a pair of vectors at 9 to 15
frames. The layout is selected at compile time.

A2-Full takes two vectors through the same weights,
four output channels at a time.
Each group uses eight accumulators. Each output still visits every tap and
input channel in the same order. See [the paired comparison](../../bench/host/compare.md)
for measurements and exact audio checks on a Ryzen 5 3600.

Clang builds hold two AVX2 kernels for A2-Lite. Blocks of 1 to 8, 16 and 32
frames use the one with two vectors per tile. Other sizes use one with three,
which also pairs the vectors at 9 to 15 frames. They are separate `noinline`
functions, so blocks that gain nothing from the wide tiles keep their previous
code. Both keep one offset per tap. See
[the Clang timings](../../bench/results/clang-avx2-pairs.md).

### AVX-512

The kernel is the same source with vectors of 16 frames, and its output is the
same bit for bit as with AVX2 + FMA. An AVX2 vector takes the last 1 to 8
frames of a block. The engine uses it where it was measured to be faster, and
the AVX2 kernel everywhere else:

| | AVX-512 at |
|---|---|
| A2-Full, on AMD and Intel | 9 frames and up |
| A2-Lite, on AMD | 25 frames and up |
| A2-Lite, on Intel | no size: it can be slower after the idle time between two callbacks |

It needs AVX512F and AVX512VL. The engine also asks for AVX512_BF16, which it
does not use, to tell the processors apart. Zen 4, Sapphire Rapids and later
have it. Ice Lake, Tiger Lake and Rocket Lake do not: on an Ice Lake Xeon,
A2-Lite was slower with AVX-512. Cooper Lake servers have BF16 as well and are
unmeasured. See [the timings](../../bench/results/avx512-pairs.md).

### Accumulators

A tile's accumulators must stay in registers, so the kernel writes the
statements over them out one by one (`A2_EACH`) instead of looping. MSVC keeps
a short loop as a loop and its array in memory, at more than half the speed.

## Tested

`make -C test/accuracy check TARGET=simd` passes with:

| Instruction set | Compiler, machine |
|---|---|
| NEON, AArch64 | Apple clang 17 (M4 Max); GCC 13 (Linux arm64); GCC 14 (Raspberry Pi 5) |
| NEON, ARMv7 | GCC 12, `-march=armv7-a -mfpu=neon-vfpv4` (Raspberry Pi 5, 32-bit) |
| AVX-512 | MSVC 19.52 and Clang 21 (EPYC 9V45, 9V74); GCC 15 (EPYC 9V74; A2-Full on a Xeon 8573C) |
| AVX2 + FMA, AVX, SSE2 | MSVC 19, GCC 13, Clang 18 (Core i5-8500T); Apple clang 13 (Core i7-8850H) |
| simd128 | Emscripten 6 under Node 24 (`make check-wasm`) |
| plain C | Apple clang 17, GCC 13 |
