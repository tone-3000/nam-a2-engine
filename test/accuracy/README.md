# Accuracy test

An engine is correct when its output matches the reference model to within
float32 rounding, for every capture, signal and block size below.

```sh
make check-all                   # the reference, then every engine under engines/
make check TARGET=cortex-m7      # the engines of one target
make check V=1                   # print every check, not only the failures
make check LITE=/path/to/a2lite FULL=/path/to/a2full    # engines kept elsewhere
```

It needs only a C compiler and `make`. Use `make -j4 check-all` to test up to
four configurations at a time after the reference passes. Each configuration
writes to its own directory under `build/`. Progress goes to standard error.
The final report lists the configurations in the same order as a serial run.

```
limits: within +12 dB ESR and x4 peak error of the model in float32; block sizes 1 to 64
  A2-Lite 5153           float32 ESR  -89.9 dB   engine, worst check: ESR  +1.3 dB, peak error x1.3   ok
  A2-Lite jc             float32 ESR -131.4 dB   engine, worst check: ESR  -0.1 dB, peak error x1.2   ok
  ...
accuracy: 20 captures, 0 failed checks: PASS
```

## The reference

[`reference/a2_reference.c`](../../reference/a2_reference.c) is the A2 model in
about 200 lines of scalar C, in double precision, one sample at a time.
`make check-reference` checks it against NeuralAmpModelerCore's output for the
two captures in `weights/` (`test/golden_*_output.raw`). They agree to −139 dB
and −141 dB ESR, the rounding of NeuralAmpModelerCore's float32 arithmetic.

## The limit

What float32 arithmetic costs depends on the capture: a model feeds its
rounding error through 23 layers, and a high-gain capture amplifies it more
than a clean one.

| Capture (A2-Full) | Any float32 evaluation, ESR against the reference |
|---|---:|
| `jc` (clean) | −133 dB |
| `dumble` | −127 dB |
| `deluxe` | −119 dB |
| `ac10` | −105 dB |
| `5153` (high gain) | −89 dB |

The test therefore measures that cost. It evaluates the reference model in
float32 as well (`a2_reference_f32.c`: the same code, single precision), and
that evaluation's distance from the double-precision reference is the
yardstick for the capture and signal. An engine passes a check when its own
distance from the reference is within a margin of the yardstick, on two
measures:

| Measure | Definition | Margin over float32 |
|---|---|---:|
| ESR | error energy / reference energy | +12 dB |
| Peak error | largest abs error / reference peak | ×4 |

The margins cover correct float32 evaluations that round in a different order,
such as with fused multiply-adds. Across every check of the engines in this
repository, on AArch64 and x86-64, the median is 0.2 dB below the yardstick
and the worst is +7.4 dB and ×1.9.

The test fails when one of an A2-Lite capture's 1,871 weights is wrong by 1
part in 100,000.

## What is tested

**Captures.** Every `.namb` in [`test/captures/`](../captures), each as A2-Lite
and A2-Full: seven amplifiers from clean to high gain, guitar and bass. Then
three sets of random weights per model, in which no weight is small.

**Signal.** One 2.2 s signal, in parts:

| Part | Why |
|---|---|
| Guitar DI | what the engines are for |
| Silence | the state decays through denormals |
| Impulses, both signs | every tap of every layer, in isolation |
| Sine sweep, 20 Hz to 20 kHz at 0.9 | full-scale drive at every frequency |
| Noise at full scale | every sample differs from its neighbours |
| Noise at −80 dB | small signals on top of the model's bias |
| DC steps | sustained offset, then a jump |
| Silence | decay again, from a different state |

**Checks**, each against the reference:

- every block size from 1 to `NAM_A2*_MAX_BUFFER_SIZE`, and block sizes that
  change on every call;
- each part of the signal on its own, so that a quiet part is not hidden by a
  loud one;
- a reset in the middle of the signal, then the whole signal;
- two instances with different captures, called alternately with different
  block sizes;
- an instance switched to another capture with `set_weights`, `reset`,
  `prewarm`;
- `prewarm_constant`, in an engine that has it: the state it leaves and the
  output it returns;
- `load_weights` refusing a wrong weight count and leaving the loaded capture
  intact.

`check-all` runs all of this for every target and tuning under `engines/`, at
the default `NAM_A2*_MAX_BUFFER_SIZE` and at 16.

## Testing a new engine

An engine is a directory with `nam_a2lite.{c,h}` or `nam_a2full.{c,h}` that
implements the [API](../../README.md#api). `make check-all` runs every engine
under `engines/<target>/<model>/`; `LITE` and `FULL` point at one kept
elsewhere. Compiler settings for the engine go in `CFLAGS` and `DEFS`:

```sh
make check TARGET=cortex-a76 CFLAGS="-O3 -ffast-math -mcpu=cortex-a76"
```

The reference and the harness are built without `-ffast-math`, whatever
`CFLAGS` says.

To add a capture, convert it with `nam2namb` (`--slim 0` for the A2-Lite
submodel of a container file, `--slim 0.75` for A2-Full) and put the `.namb` in
`test/captures/`.
