# AVX-512 paired comparison, 2026-12-23

These measurements compare `3f774b0` with the AVX-512 kernel of `0876fdb` on
GitHub's shared runners. Each cell is the median paired speedup over the
baseline, which uses AVX2 + FMA on these machines. Above 1 is faster. The
timings come from [compare.c](../host/compare.md) on the deluxe captures, three
launches per job, at the default block limit of 64.

| Name below | Processor | Jobs, Windows / Linux |
|---|---|---:|
| Zen 5 | AMD EPYC 9V45 | 6 / 3 |
| Zen 4 | AMD EPYC 9V74 | 6 / 5 |
| Xeon 8573C | Intel Xeon Platinum 8573C, Emerald Rapids | 0 / 3 |
| Xeon 6 | Intel Xeon 6973P-C and 6975P-C, Granite Rapids | 1 / 6 |

The compilers are MSVC 19.52 and clang-cl 20.1.8 at `/O2`, and GCC 15.2 and
Clang 21.1.8 at `-O3`.

## A2-Full

| Frames | Zen 5, MSVC | Zen 5, clang-cl | Zen 5, GCC | Zen 5, Clang | Zen 4, MSVC | Zen 4, clang-cl | Zen 4, GCC | Zen 4, Clang |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 9 | 2.78 | 2.21 | 1.70 | 2.04 | 2.09 | 1.85 | 1.27 | 1.62 |
| 12 | 2.77 | 2.19 | 1.69 | 2.03 | 2.08 | 1.84 | 1.27 | 1.62 |
| 16 | 2.76 | 2.18 | 1.69 | 2.03 | 2.09 | 1.83 | 1.28 | 1.61 |
| 24 | 1.67 | 1.80 | 1.38 | 1.67 | 1.47 | 1.67 | 1.20 | 1.46 |
| 31 | 2.87 | 2.87 | 2.16 | 2.65 | 2.12 | 1.82 | 1.28 | 1.57 |
| 32 | 2.88 | 2.83 | 2.12 | 2.62 | 2.12 | 1.78 | 1.25 | 1.54 |
| 48 | 2.90 | 2.68 | 2.00 | 2.47 | 2.12 | 1.80 | 1.28 | 1.57 |
| 64 | 2.96 | 3.00 | 2.25 | 2.76 | 2.13 | 1.80 | 1.27 | 1.56 |

| Frames | Xeon 8573C, GCC | Xeon 8573C, Clang | Xeon 6, MSVC | Xeon 6, clang-cl | Xeon 6, GCC | Xeon 6, Clang |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 9 | 1.62 | 1.76 | 2.15 | 1.65 | 1.56 | 1.72 |
| 12 | 1.61 | 1.75 | 2.12 | 1.63 | 1.55 | 1.72 |
| 16 | 1.62 | 1.78 | 2.12 | 1.65 | 1.56 | 1.71 |
| 24 | 1.15 | 1.21 | 1.60 | 1.33 | 1.15 | 1.22 |
| 31 | 1.96 | 2.14 | 2.20 | 1.93 | 1.82 | 2.01 |
| 32 | 1.94 | 2.10 | 2.21 | 1.89 | 1.79 | 1.96 |
| 48 | 1.91 | 2.06 | 2.22 | 1.85 | 1.78 | 1.92 |
| 64 | 2.05 | 2.20 | 2.23 | 1.99 | 1.87 | 2.05 |

Blocks of 10 to 15 frames measured within 0.1 of the row for 9. At 24
frames the block ends in an AVX2 vector, so it gains less than at 16 or 32.

## A2-Lite

A2-Lite uses AVX-512 on AMD only, from 25 frames.

| Frames | Zen 5, MSVC | Zen 5, clang-cl | Zen 5, GCC | Zen 5, Clang | Zen 4, MSVC | Zen 4, clang-cl | Zen 4, GCC | Zen 4, Clang |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 31 | 1.44 | 1.45 | 1.59 | 1.43 | 1.15 | 1.17 | 1.33 | 1.15 |
| 32 | 1.44 | 1.47 | 1.36 | 1.46 | 1.15 | 1.14 | 1.07 | 1.14 |
| 48 | 1.48 | 1.47 | 1.60 | 1.48 | 1.22 | 1.11 | 1.20 | 1.09 |
| 64 | 1.51 | 1.62 | 1.77 | 1.62 | 1.19 | 1.18 | 1.22 | 1.16 |

## Time per sample

Baseline to AVX-512. The runners differ in clock speed and load, so compare
within a cell only.

| ns/sample at 64 frames | MSVC | clang-cl | GCC | Clang |
|---|---:|---:|---:|---:|
| A2-Full, Zen 5 | 427 to 145 | 310 to 103 | 238 to 106 | 289 to 105 |
| A2-Full, Zen 4 | 517 to 242 | 412 to 228 | 289 to 228 | 352 to 226 |
| A2-Full, Xeon 8573C |  |  | 282 to 139 | 303 to 135 |
| A2-Full, Xeon 6 | 495 to 221 | 355 to 179 | 263 to 141 | 282 to 137 |
| A2-Lite, Zen 5 | 66 to 44 | 35 to 22 | 41 to 23 | 36 to 22 |
| A2-Lite, Zen 4 | 86 to 72 | 46 to 39 | 50 to 41 | 46 to 40 |

## Between audio callbacks

A benchmark loop keeps the processor busy, and a plugin does not. This test
runs one callback per block period at 48 kHz and idles in between, half of the
time asleep and half in a busy wait. It compares GCC builds. Each cell is the
median speedup of the median callback, with the range over all runs. Two Xeon
6 runs were slower at 16 frames.

| | Zen 5 | Zen 4 | Xeon 8573C | Xeon 6 |
|---|---:|---:|---:|---:|
| A2-Full, 16 frames | 1.65 (1.50 to 1.70) | 1.32 (1.26 to 1.39) | 1.24 (1.12 to 1.62) | 1.35 (0.91 to 1.49) |
| A2-Full, 32 frames | 2.01 (1.88 to 2.15) | 1.29 (1.25 to 1.35) | 1.50 (1.45 to 1.89) | 1.50 (1.16 to 1.52) |
| A2-Full, 64 frames | 2.18 (1.92 to 2.36) | 1.29 (1.25 to 1.38) | 1.81 (1.70 to 2.02) | 1.61 (1.38 to 1.72) |
| A2-Lite, 32 frames | 1.28 (1.22 to 1.32) | 1.08 (1.05 to 1.13) | | |
| A2-Lite, 64 frames | 1.68 (1.54 to 1.76) | 1.23 (1.18 to 1.29) | | |

In an [earlier revision][early] A2-Lite used AVX-512 on Intel as well. In the
loop it measured 1.28 to 1.62 from 31 frames. Between idle gaps, a Xeon 6973P-C
measured 0.64 to 0.67 at 32 frames and 0.85 at 64, and an 8573C 0.87 to 0.96 at
32. Three Xeon 6975P-C runners had medians of 1.01 or above. That is why
A2-Lite keeps AVX2 on Intel. The driver for this test is not in the repository.

## Where nothing should change

The AVX2, AVX and SSE2 kernels keep their code. With GCC 16.2, and with Clang
23.1 at `-O2`, they compile to the same instructions as in `3f774b0`. With
Clang at `-O3`, two AVX2 kernels get a different register allocation: the one
for A2-Full, and the one for A2-Lite blocks of up to 8, 16 and 32 frames.

Sizes and machines that stay with AVX2 include an EPYC 7763 (Zen 3, 13 jobs)
and runners that hide AVX-512 from the guest. Their medians are all between
0.96 and 1.02. The baseline against itself gave 0.99 to 1.02. The two lowest are
A2-Lite at 8 frames with Clang 21 `-O3`: 0.96 on Zen 5 and 0.985 on Zen 3.

## What did not work

- **Ice Lake.** On a Xeon Platinum 8370C, A2-Lite measured 0.63 to 1.29
  depending on size and compiler. A2-Full measured 1.08 to 1.81. The engine
  keeps AVX2 there. Tiger Lake and Rocket Lake are related and unmeasured, and
  keep AVX2 too.
- **A2-Lite at 9 to 16 frames.** One vector of 16 measured up to 1.61 with
  MSVC, but 0.92 at 16 frames with GCC on Zen 4.
- **A larger pad.** Room for 15 frames past a block would save the AVX2 vector
  at the end. It also moves the histories in memory, and A2-Lite then measured
  0.95 to 1.00 on processors without AVX-512.
- **Aligned histories.** Starting every plane on a cache line gave up to 6% more
  in an early test. It is not included.

## Audio checks

`compare.c` found no difference in 16 files at every block size from 1 to the
limit and with varying in-place blocks. That covers build limits of 1, 7, 8, 9,
15, 16, 17, 24, 25, 31, 32, 33, 40, 48, 64, 100 and 128 with GCC and Clang,
and eight limits from 9 to 64 with MSVC and clang-cl. Builds with
`-march=native` and `/arch:AVX512`, and MinGW GCC, matched too. The accuracy
suite passed at each `NAM_A2_SIMD_X86_LEVEL` with GCC and Clang, and at 2 and 3
with MSVC. AddressSanitizer and UndefinedBehaviorSanitizer reported nothing. On AArch64, GCC and Clang compile
both models to the same objects as before.

## Limits

All timings are from shared virtual machines. No desktop processor with
AVX-512 was measured. The callback test covers the engine only, not a host or
an audio driver.

The [timing run][time] has two attempts, and both are in the tables.

[time]: https://github.com/Majkey25/nam-a2-engine/actions/runs/51196861828
[early]: https://github.com/Majkey25/nam-a2-engine/actions/runs/51193051498
