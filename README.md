# NAM A2 Engine

Dependency-free C engines for NAM **A2-Lite** (3 channels) and **A2-Full**
(8 channels) captures, for microcontrollers, single-board computers,
desktops, phones and the browser.

| Engine | Runs on |
|---|---|
| [`simd`](engines/simd/README.md) | AArch64 and ARMv7 NEON; x86-64 SSE2, AVX and AVX2 + FMA, chosen at run time; WebAssembly simd128; plain C anywhere else |
| [`cortex-a76`](engines/cortex-a76/README.md) | Cortex-A76, with AArch64 NEON tap loops in assembly |
| [`cortex-m7`](engines/cortex-m7/README.md) | Cortex-M7, with register-tiled Thumb-2/FPv5 assembly |

- **Engines.** An engine is one `.c` + `.h` pair per model. All engines have
  the same C API, need only the C standard library, allocate nothing and keep
  no state of their own.
- **Weights.** No capture is compiled in. An engine runs any capture of its
  model, from the weights of a `.nam` file or from a `.namb` file read with
  the C99 reader in `namb/`.
- **Adapter.** `adapters/nam-core` makes an engine a NeuralAmpModelerCore
  `DSP`, for projects that load `.nam` files through core.

A firmware project takes an engine and `namb/`. A plugin or a web player takes
`engines/simd` and the adapter.

Every engine passes [`test/accuracy`](test/accuracy/README.md), and
[`bench/results`](bench/results/README.md) records its speed on each machine
measured. Upgrading from 1.x: see [MIGRATION.md](MIGRATION.md).

## Contents

```
engines/
  simd/               NEON, SSE2/AVX/AVX2, WebAssembly simd128, plain C
  cortex-a76/         a2lite, a2full
  cortex-m7/          a2lite, a2lite-b16 (tuned for 16-frame blocks), a2full
namb/                 .namb reader
adapters/nam-core/    an engine as a NeuralAmpModelerCore DSP; its test and an example host
reference/            the A2 model in scalar C, double precision
test/
  accuracy/           every engine against the reference
  captures/           the captures the accuracy test runs
  m7emu/              the Cortex-M7 assembly under emulation
  golden_*.raw        2 s of input and NeuralAmpModelerCore's output for the captures in weights/
bench/
  report.sh           every engine that runs on this machine, as one table
  results/            that table, per machine
  host/               times one engine
  a2_fast/            times NeuralAmpModelerCore's A2 fast path
  cortex-m7/          cycle counts on a Cortex-M7 board; Daisy Seed port
  cortex-a76/         cycle counts on Linux
example/
  a2_engine.{c,h}     one engine slot for either model
  host_example.c      load a .namb, check it, render a file
  m7_integration.c    Cortex-M7 audio callback
weights/              one example capture per model
CMakeLists.txt        the engine, the reader and the adapter as CMake targets
```

## Quick start

With a C compiler and `make`:

```sh
cd example
make check-all
```

builds the Cortex-M7 and Cortex-A76 engines for the host and checks both
captures in `weights/` against NeuralAmpModelerCore's output, at several
block sizes. `make -C test/accuracy check TARGET=simd` checks the `simd`
engine against the reference model.

To render audio (headerless mono float32, 48 kHz) through a capture of either
model:

```sh
make                      # TARGET=cortex-a76 (default) or cortex-m7
./host_example render ../weights/a2lite.namb di.raw out.raw
```

## API

Shown for A2-Lite. A2-Full is the same with `nam_a2full_` and `NAM_A2FULL_`.

```c
#include "nam_a2lite.h"

static nam_a2lite_weights_t weights;  /* a capture; any number of instances can share it */
static nam_a2lite_t         inst;     /* one per running engine */
static nam_a2lite_state_t   state;    /* one per running engine: its signal history */

nam_a2lite_load_weights(&weights, w, n);  /* 0, or -1 for a wrong weight count */
nam_a2lite_init(&inst, &weights, &state);
nam_a2lite_prewarm(&inst);

const float* in[1]  = { input };
float*       out[1] = { output };
nam_a2lite_process(&inst, in, out, n);    /* 1 <= n <= NAM_A2LITE_MAX_BUFFER_SIZE */

nam_a2lite_reset(&inst);                  /* clear the signal state; prewarm afterwards */
nam_a2lite_set_weights(&inst, &other);    /* switch captures; reset and prewarm afterwards */
```

| Constant | Value |
|---|---|
| `NAM_A2*_MAX_BUFFER_SIZE` | The largest `n` that `process` accepts: 64 unless set with `-D`. It sizes the structs, so use one value in every file that includes the header. |
| `NAM_A2*_PREWARM_SAMPLES` | 6347: the receptive field plus one |
| `NAM_A2*_IN_CHANNELS`, `NAM_A2*_OUT_CHANNELS` | 1, 1 |
| `NAM_A2*_SAMPLE_RATE` | 48000 |

- **Memory.** The caller owns all three structs and places them. They are
  complete types of fixed size; the state is too large for the stack. Each
  engine's README gives the sizes.
- **Instances.** Each running engine has its own instance and state.
  Instances can share a capture and do not interact, so a stereo pair, or
  A2-Lite and A2-Full side by side, both work.
- **Prewarm.** `prewarm` puts the engine in the state that silence settles it
  to, so that output starts without a transient. Call it after `init`,
  `reset` or `set_weights`. The Cortex engines run `NAM_A2*_PREWARM_SAMPLES`
  of silence through the model, which is not real-time safe. The `simd`
  engine computes the state directly, in about the time of one frame, and has
  `prewarm_constant(inst, x)`, which does the same for an input held at `x`
  and returns the settled output. A header with `prewarm_constant` defines
  `NAM_A2*_HAS_PREWARM_CONSTANT`.
- **Block size.** `n` can change from call to call and does not affect the
  output. Nothing checks it: with `n` above `NAM_A2*_MAX_BUFFER_SIZE` the
  engine writes past its buffers.
- **Threading.** `process` is real-time safe: no allocation, locks or system
  calls. No other function may run at the same time as `process` on the same
  instance, and `load_weights` may not write a capture that a running
  instance uses. Different instances can run on different threads.
- **Both models in one product.** `example/a2_engine.{c,h}` loads either
  model from its `.namb` file and overlays the two engines' memory, so it
  costs as much as A2-Full alone.

The model is fixed; the weights are not:

| | |
|---|---|
| Architecture | 23 layers of 3 (A2-Lite) or 8 (A2-Full) channels, kernel sizes 6 and 15, dilations 1 to 239, LeakyReLU (slope 0.01), head kernel 16 |
| Weights | 1,871 floats (A2-Lite) or 12,146 (A2-Full), loaded at run time |
| Precision | float32 |
| Sample rate | 48 kHz |

## Weights

`load_weights` takes a capture's weights as a `.nam` file's `weights` array
holds them. Firmware reads them from a **`.namb`** file: the binary NAM
format of
[tone-3000/nam-binary-loader](https://github.com/tone-3000/nam-binary-loader),
which holds the model's configuration and weights under a CRC. An A2-Lite
capture is 7,980 bytes and an A2-Full one 49,080.

`namb/namb_reader.{c,h}` reads it. The reader is C99, allocates nothing and
is about 0.8 KB of Cortex-M7 code.

```c
namb_model_t m;
namb_status_t s = namb_parse(data, size, &m);       /* container and header */
if (s == NAMB_OK) s = namb_verify_crc(data, size);
if (s == NAMB_OK) s = namb_check_a2full(&m);        /* or namb_check_a2lite */
if (s != NAMB_OK) { log(namb_status_str(s)); return; }

nam_a2full_load_weights(&weights, m.weights, (int)m.weight_count);
```

- **Zero copy.** `m.weights` points into `data`, so a `.namb` in
  memory-mapped flash needs no RAM buffer. `data` must be 4-byte aligned;
  otherwise `namb_parse` returns `NAMB_ERR_ALIGN`.
- **`load_weights` copies.** It lays the weights out for the kernels in the
  `weights` struct, after which `data` is no longer needed.
- **Which model.** `namb_check_a2lite` and `namb_check_a2full` tell the two
  apart.
- **Cost.** `namb_parse` and the checks take constant time. `namb_verify_crc`
  reads the whole file: run it at boot or after a flash write.
- **Errors.** A file of the wrong shape, or a wrong weight count, is rejected
  before anything is written, so a failed load leaves the previous capture
  intact.

**Switching captures.** Stop calling `process`, load the capture, `reset`,
`prewarm`, and resume; `switch_capture()` in `example/m7_integration.c` shows
the sequence. To switch without a gap, load into a second `weights` struct
and a second instance while the first keeps running, then swap.

**Making a `.namb`.** `nam2namb`, from nam-binary-loader, converts an A2
`.nam`:

```sh
nam2namb capture.nam capture.namb
```

## With NeuralAmpModelerCore

`adapters/nam-core` makes an engine NeuralAmpModelerCore's A2 implementation.
A host calls `install()` once, before it loads models:

```cpp
#include "a2_engine_install.h"

nam_a2_engine::install();
auto model = nam::get_dsp("capture.nam"); // A2 models run on the engine
```

Core reads the file, recognises an A2 model and handles every other kind; the
engine is given which model it is, Lite or Full, and the weights. The resulting `DSP` takes
blocks of any size, and prewarms in about the time of one frame with an
engine that has `prewarm_constant`.

`install()` needs NeuralAmpModelerCore 0.7.0 or later, built with
`NAM_ENABLE_A2_FAST`; core hands the engine the A2 models whose file gives
48 kHz. With any core,
`nam_a2_engine::create_dsp(channels, weights, sampleRate)` in
`a2_engine_dsp.h` builds the same `DSP` directly.

With CMake, link `nam_a2::nam_core` (see [Building](#building));
[`adapters/nam-core/example`](adapters/nam-core/example) is a complete host.
Otherwise compile `a2_engine_dsp.cpp` and one engine's two `.c` files, with
core and the engine's `a2lite/` and `a2full/` directories on the include
path.

`make -C adapters/nam-core/test check CORE=... NAM=...` compares the adapter
with core's own A2 implementation, at block sizes from 1 to 4096.

On x86-64 the SIMD adapter can skip processing once a finite input has
stayed bit-identical for 6347 frames (about 132 ms at 48 kHz). Only whole
constant host blocks count. Each layer and the head then have constant
histories, so the adapter can repeat the last kernel output until the input
changes. Silence can produce a nonzero output. Prewarm, a change in rounding
or denormal controls, or a single different sample restarts the count.
Build both the C kernels and the adapter without fast math.

With NeuralAmpModelerCore 0.7.0 and the default `simd` engine:

```sh
make -C adapters/nam-core/test check-constant CORE=/path/to/NeuralAmpModelerCore
make -C adapters/nam-core/test bench-constant CORE=/path/to/NeuralAmpModelerCore
```

`check-constant` compares the adapter bit for bit with uninterrupted kernels
on all seven bundled captures, both sizes. Add `CXXFLAGS=-DNAM_SAMPLE_FLOAT`
for a float host. `bench-constant` times the Deluxe models on the bundled DI
and on settled silence. After 256 warmup calls each row reports the median
and 99th percentile in nanoseconds per host block. The DI uses 4096 individual
calls. To resolve very short silence calls, the silence rows use 512 batches
of 64 calls and report percentiles of the batch averages. To time another
revision with the same harness, set `ADAPTER=/path/to/previous/a2_engine_dsp.cpp`.

## Building

An engine is two `.c` files: add them to any build, with their directories on
the include path. With CMake, add the repository as a subdirectory:

```cmake
add_subdirectory(nam-a2-engine)
target_link_libraries(firmware PRIVATE nam_a2::engine nam_a2::namb)
target_link_libraries(plugin PRIVATE nam_a2::nam_core)
```

| Target | |
|---|---|
| `nam_a2::engine` | A2-Lite and A2-Full of one engine: `simd`, or the directory under `engines/` that `NAM_A2_ENGINE` names |
| `nam_a2::namb` | the `.namb` reader |
| `nam_a2::nam_core` | the engine and the adapter. The adapter is compiled in the target that links it, with that target's core headers and settings. |

Each engine's README has its compiler flags.

## Accuracy

[`test/accuracy`](test/accuracy/README.md) is the test an engine must pass:

```sh
make -C test/accuracy check-all
```

It runs every engine against the reference model in `reference/` (scalar C,
double precision) on seven amplifier captures and three sets of random
weights per model, at every block size from 1 to the maximum, through resets,
capture switches and two interleaved instances. An engine passes when its
error is within 12 dB (ESR) and a factor of 4 (peak) of the same model
evaluated in float32.

`make -C test/m7emu check` runs the Cortex-M7 assembly itself, under
emulation. Continuous integration (`.github/workflows/ci.yml`) runs both, the
example checks and warning-free builds on x86-64 Linux and AArch64 macOS, for
every release tag.

## Performance

[`bench/results`](bench/results/README.md) has every engine on every machine
measured, in nanoseconds per sample, beside NeuralAmpModelerCore's A2 fast
path. `bench/report.sh` prints that table for the machine it runs on. The
[`cortex-m7`](engines/cortex-m7/README.md#performance) and
[`cortex-a76`](engines/cortex-a76/README.md#performance) READMEs have cycle
counts from the boards.

## Adding an engine

An engine is a directory under `engines/` with `a2lite/nam_a2lite.{c,h}` and
`a2full/nam_a2full.{c,h}` that implement the [API](#api). It is accepted when

```sh
make -C test/accuracy check TARGET=<its directory>
```

passes on the hardware it is for, and `bench/report.sh` there gives a row for
[`bench/results`](bench/results/README.md) that beats the engines already in
it, on that machine or for that block size.

## Version

Release 2.1.0; see [CHANGELOG.md](CHANGELOG.md). Releases are tagged
(`v2.1.0`): pin one in your build.

Questions and bug reports: open an issue.

## License

MIT; see [LICENSE](LICENSE). Third-party material is listed in
[NOTICE](NOTICE).
