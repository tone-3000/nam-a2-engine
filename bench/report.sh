#!/bin/sh
# Time every engine that runs on this machine, and NeuralAmpModelerCore's A2
# fast path beside them, and print the table bench/results/ records.
#
#   bench/report.sh                                   # the engines
#   CORE=/path/to/NeuralAmpModelerCore NAM=/path/to/deluxe-a2.nam bench/report.sh
#                                                     # and the a2_fast baseline
#   CC=clang CXX=clang++ bench/report.sh              # another compiler
#
# ns per sample, best of 7 runs over 10 s of audio, at 16- and 64-frame
# blocks, with the deluxe capture in test/captures. NAM is that capture's
# .nam, from the nam-wasm repository (library/models).
# Run it on an idle machine.
set -e
cd "$(dirname "$0")"
CC=${CC:-cc}
CXX=${CXX:-c++}
captures="LITE_NAMB=../../test/captures/deluxe-a2lite.namb FULL_NAMB=../../test/captures/deluxe-a2full.namb"

# The four timings of one run, as table cells: Lite 16, Lite 64, Full 16, Full 64.
cells() { awk '/block/ { printf " %s |", $3 } END { print "" }'; }

engine() { # label, target, extra defines
    make -s -C host clean
    printf '| %s |' "$1"
    make -s -C host run CC="$CC" TARGET="$2" DEFS="$3" BLOCKS="16 64" $captures 2>/dev/null | cells
}

echo "$(uname -sm), $($CC --version | head -1)"
echo
echo "| ns/sample | A2-Lite, 16 | A2-Lite, 64 | A2-Full, 16 | A2-Full, 64 |"
echo "|---|---:|---:|---:|---:|"
if [ -n "$CORE" ] && [ -n "$NAM" ]; then
    printf '| NeuralAmpModelerCore a2_fast |'
    make -s -C a2_fast run CXX="$CXX" CORE="$CORE" NAM="$NAM" BLOCKS="16 64" 2>/dev/null | cells
fi
case "$(uname -m)" in
    x86_64 | amd64)
        # Only where the engine uses AVX-512, which for A2-Lite is AMD.
        if grep -qw avx512_bf16 /proc/cpuinfo 2>/dev/null; then
            engine "simd, as chosen at run time" simd ""
        fi
        engine "simd, AVX2 + FMA" simd -DNAM_A2_SIMD_X86_LEVEL=2
        engine "simd, AVX" simd -DNAM_A2_SIMD_X86_LEVEL=1
        engine "simd, SSE2" simd -DNAM_A2_SIMD_X86_LEVEL=0
        ;;
    aarch64 | arm64)
        engine "simd, NEON" simd ""
        engine "cortex-a76" cortex-a76 ""
        ;;
    *)
        engine "simd" simd ""
        ;;
esac
engine "simd, plain C" simd -DNAM_A2_SIMD_SCALAR
make -s -C host clean
