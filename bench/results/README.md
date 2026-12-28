# Benchmark results

How fast each engine is, machine by machine, beside NeuralAmpModelerCore's A2
fast path (`a2_fast`) built on the same machine with the same compiler.

All figures are **nanoseconds per sample, lower is better**: the best of 7
runs over 10 s of audio, one instance on one core, with the deluxe capture in
`test/captures`, at 16- and 64-frame blocks. At 48 kHz one core has 20,833 ns
per sample, so 208 ns/sample is 1% of a core.

| Machine | | a2_fast, Lite / Full | Fastest engine, Lite / Full |
|---|---|---:|---:|
| [Apple M4 Max](apple-m4-max.md) | Apple clang 17 | 85 / 572 | 47 / 248 |
| [Apple M4 Max, WebAssembly](apple-m4-max.md#webassembly) | Emscripten 6, Node 24 | 248 / 1725 | 83 / 596 |
| [Raspberry Pi 5](raspberry-pi-5.md) | GCC 14 | 679 / 2492 | 190 / 946 |
| [Intel Core i7-8850H](intel-core-i7-8850h.md) | Apple clang 13 | 307 / 2159 | 59 / 336 |
| [Intel Core i5-8500T](intel-core-i5-8500t.md) | MSVC 19.44 | 708 / 2615 | 71 / 399 |
| | GCC 13 | 435 / 2186 | 70 / 393 |
| | Clang 18 | 409 / 2409 | 69 / 460 |

64-frame blocks. The `cortex-m7` and `cortex-a76` READMEs under `engines/`
have cycle counts from a Daisy Seed and an Orange Pi 5.

## Reproducing a table, or adding a machine

```sh
CORE=/path/to/NeuralAmpModelerCore NAM=/path/to/deluxe-a2.nam bench/report.sh
```

prints a machine's table: `a2_fast`, then every engine that runs there. `NAM`
is the deluxe capture's `.nam` from the nam-wasm repository
(`library/models`); `CORE` is a checkout with its submodules. Without them
the table has the engines only. `CC` and `CXX` choose the compiler.

Run it on an idle machine on mains power, and check that the processor was
not throttled. A results file states the processor, the operating system, the
compiler and the date, then the table as printed.

`report.sh` needs a POSIX shell and make. With MSVC, build
`bench/host/host_bench.c` and `bench/a2_fast/a2_fast_bench.cpp` with `/O2` and
run them with the same captures and block sizes; `/DNAM_A2_SIMD_X86_LEVEL=0`,
`1` or `2` holds the simd engine to SSE2, AVX or AVX2 + FMA, and without it
the engine uses AVX-512 where it can. For WebAssembly,
`make -C bench/host run-wasm` and `make -C bench/a2_fast run-wasm`.
