# Comparing two SIMD builds

`compare.c` links the old and new kernels into one executable per model.
Use two revisions with identical public structs, weight layout, maximum
block size and instruction set. The test stops on the first bitwise
difference in the output.

## Reproduce with MSVC

Run this in an x64 Developer PowerShell from the repository root with Git
and tar available. It builds in a fresh temporary directory. The baseline
symbols get a different prefix so the two versions can run side by side.

```powershell
$Root = (Get-Location).Path
$Build = Join-Path $env:TEMP ("a2-compare-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $Build | Out-Null
git archive --format=tar --output="$Build\base.tar" 69e58b7 engines/simd
if ($LASTEXITCODE) { throw 'Archive failed' }
tar -xf "$Build\base.tar" -C $Build
if ($LASTEXITCODE) { throw 'Unpack failed' }

Push-Location $Build
try {
    foreach ($model in 'a2lite','a2full') {
        $current = "$Root\engines\simd\$model"
        $defs = @('/nologo','/std:c11','/O2','/fp:precise','/utf-8','/bigobj',
                  '/D_CRT_SECURE_NO_WARNINGS',"/I$current","/I$Root\namb")
        $rename = 'init','set_weights','prewarm','prewarm_constant','reset',
                  'load_weights','process','instruction_set' |
            ForEach-Object { "/Dnam_${model}_${_}=old_$_" }
        cl @defs @rename /c "engines\simd\$model\nam_$model.c" /Foold.obj
        if ($LASTEXITCODE) { throw 'Baseline build failed' }
        if ($model -eq 'a2full') { $defs += '/DA2_FULL' }
        cl @defs "$Root\bench\host\compare.c" "$current\nam_$model.c" "$Root\namb\namb_reader.c" old.obj "/Fe$model.exe"
        if ($LASTEXITCODE) { throw 'Candidate build failed' }
    }
} finally { Pop-Location }

foreach ($model in 'a2lite','a2full') {
    $captures = (Get-ChildItem "test/captures/*-$model.namb").FullName
    & "$Build\$model.exe" test/golden_input.raw "weights/$model.namb" @captures
    if ($LASTEXITCODE) { throw "Comparison failed for $model" }
    & "$Build\$model.exe" --time test/golden_input.raw "test/captures/deluxe-$model.namb"
    if ($LASTEXITCODE) { throw "Timing failed for $model" }
}
```

## What it checks

Each run uses the first 24,000 frames of the guitar DI in `test/golden_input.raw`.
The exact check visits every block size from 1 to the build limit. It also
cycles through the sizes in one stream, with in-place processing on the
candidate and separate input and output buffers on the baseline. This
exercises the transition between partial and full tiles as the histories
wrap. With the default limit of 64, the 16 files give 24,960,000 samples.

The timed run alternates which build runs first. Initialization, prewarm
and output comparison are outside the timed interval. Two warm-up pairs
precede 31 measured pairs per block size. The executable prints each
build's median time in nanoseconds per sample, plus the median and 20th
and 80th percentiles of the paired speedups. The ratio of the two medians
can differ from the median paired speedup.

## Windows measurement on 2026-12-19

This run used an AMD Ryzen 5 3600, Windows 11 Pro, x64 MSVC 19.51.36260,
`/O2 /fp:precise`, AVX2 + FMA, and the deluxe captures. Both builds ran
on logical processor 4. Other work was active on the machine. The table
reports paired speedups over `69e58b7` with the middle 60% of pairs in
parentheses. Values above 1 indicate a faster candidate.

| Frames | Lite (p20 to p80) | Full (p20 to p80) |
|------:|-------------------:|------------------:|
| 8 | 1.030 (0.825 to 1.173) | 0.981 (0.545 to 1.891) |
| 9 | 1.561 (1.490 to 1.665) | 1.057 (0.963 to 1.151) |
| 15 | 1.584 (1.354 to 1.657) | 1.071 (0.981 to 1.332) |
| 16 | 1.237 (1.106 to 1.321) | 1.076 (0.959 to 1.299) |
| 24 | 1.629 (1.482 to 1.679) | 1.065 (0.923 to 1.245) |
| 31 | 1.550 (1.501 to 1.591) | 1.164 (1.024 to 1.300) |
| 32 | 1.292 (1.184 to 1.346) | 1.133 (1.004 to 1.217) |
| 48 | 1.459 (1.359 to 1.546) | 1.153 (1.001 to 1.343) |
| 64 | 1.505 (1.384 to 1.563) | 1.021 (0.917 to 1.179) |

Lite improved consistently at 9 to 64 frames in this run. Full gains
were smaller and often within run-to-run variation. Its eight-frame
median was slightly slower and the variation was particularly large.
Repeat on the target machine before drawing conclusions about small
differences or real-time scheduling. These measurements cover the raw
engine only. They are separate from the best-of-seven synthetic signal
benchmarks in `bench/results`.

Both models passed the default exact check above. The deluxe captures
also matched with maximum blocks of 15 and 16 and with the AVX, SSE2 and
scalar builds at 64. The repository accuracy test passed all 20 real and
random captures at the default maximum block size. Only MSVC on x64 was
tested here.
