# Comparing two SIMD builds

`compare.c` links the old and new kernels into one executable per model.
Use two revisions with identical public structs, weight layout and maximum
block size. The test stops on the first bitwise difference in the output. It
prints the instruction set of each build. They may differ, as AVX2 + FMA and
AVX-512 do, but a build with fused multiply-adds does not match one without.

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

The timed run alternates which build runs first. Both builds initialize
the same instance and history storage before each pass. This keeps cache
alignment from favoring one build. The outputs stay separate for the
bitwise check. Initialization, prewarm and comparison are outside the timed
interval. Two warm-up pairs
precede 31 measured pairs per block size. The executable prints each
build's median time in nanoseconds per sample, plus the median and 20th
and 80th percentiles of the paired speedups. The ratio of the two medians
can differ from the median paired speedup.

The [Windows results](../results/msvc-avx2-pairs.md) include all sizes
from 9 through 15, where Lite processes a partial second vector.
